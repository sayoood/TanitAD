"""R10-RL WP-B2 part 1: the trainer-mode FLAGS (`--r10-rl` ...), their G-DVB entries, the build hook (`refcv10_rl_train.attach`) and the optimiser branch.

CPU only, on the REAL tiny refcv8-type `RefCV3Model` with the gen / rank split ON (the `Rig` of `test_refcv10_rl_train.py`: K = 4 candidates x G = 4 chains, B = 3 clips) and a
scripted synthetic labeller.  RUN AS A WHOLE FILE (module fixtures).

THE HOPS, per flag (a flag that stops at "parsed" is the `--w-tac-goal default=0.0` defect: built, tested, never run):

    argv -> `refc_v3_train.build_parser()` dest -> `refcv10_rl_train.attach(model, args)` -> `RlTrainConfig` (`model._r10rl_cfg`) -> `propose` / `finish` read `state.cfg`
         -> the term in `refcv10_rl_loss.r10rl_loss` (`total = w_rl * rl + beta * kl`, `gamma` in the reward, `dose` in the chain roll-out) -> `.backward()` on the gen tensors

* OFF (no `--r10-rl`) builds exactly as before: nothing frozen, no stamp, no config, every default is the zero-default, a stray RL flag is refused (28 dests, one by one);
* `--w-r10-rl 0` gives EXACTLY 0.0 on every gen tensor (control: weight 1.0 gives non-zero on every one); `--r10-rl-kl-beta`, `--r10-rl-gamma`, `--r10-rl-dose`, `--r10-rl-groups`,
  `--r10-rl-k-top` / `-k-rand`, `--r10-rl-accum` and `--seed` each change what the micro-step computes, measured at the loss or the backward;
* `--halt-k1` / `--halt-k2` / `--r10-rl-grad-clip` reach the config and are REFUSED when absent or <= 0; their consumer (the step loop) is WP-B2 part 2 and is NOT tested here;
* the optimiser: ONE AdamW group `gen`, weight decay 0.0, exactly the gen list; weight decay > 0 (and the supervised default 1e-4) is refused; a step moves gen and nothing else, bit for bit;
* G-DVB: every new dest has an entry; the built / loss entries read the build, and go RED when the argv and the build disagree; a removed entry fails the coverage check;
* MUTATIONS (a COPY of the source exec'd in a subprocess; the same check must go RED, the unmutated control GREEN): the LEGAL stamp, the freeze, the weight-decay refusal, the
  optimiser's decay, and a G-DVB entry reading the wrong config field.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

B, K, G = 3, 4, 4
BASE = {"--r10-rl-split": None, "--r10-rl": None, "--w-r10-rl": "1.0", "--r10-rl-kl-beta": "0.04", "--r10-rl-gamma": "0.8", "--r10-rl-dose": "D1", "--r10-rl-groups": "4",
        "--r10-rl-k-top": "3", "--r10-rl-k-rand": "1", "--r10-rl-accum": "4", "--r10-rl-grad-clip": "2.0", "--halt-k1": "1.0", "--halt-k2": "0.1", "--weight-decay": "0",
        "--lr": "5e-05", "--batch": "3", "--seed": "0"}
#: dest -> (flag, a value of the right type that is NOT the default)
FILE_FLAGS = ("init", "pool", "hold", "human", "row9", "row9-knots", "probe-tokens", "probe-base")
NEW_DESTS = ("r10_rl", "w_r10_rl", "r10_rl_kl_beta", "r10_rl_gamma", "r10_rl_dose", "r10_rl_groups", "r10_rl_k_top", "r10_rl_k_rand", "r10_rl_accum", "r10_rl_grad_clip",
             "halt_k1", "halt_k2", "r10_rl_init", "r10_rl_init_md5", "r10_rl_pool", "r10_rl_pool_sha256", "r10_rl_hold", "r10_rl_hold_sha256", "r10_rl_human", "r10_rl_human_sha256",
             "r10_rl_row9", "r10_rl_row9_sha256", "r10_rl_row9_knots", "r10_rl_row9_knots_sha256", "r10_rl_probe_tokens", "r10_rl_probe_tokens_sha256", "r10_rl_probe_base",
             "r10_rl_probe_base_sha256", "r10_rl_probe_code")


def argv(drop=(), **over):
    """The RL argv of the tiny rig; ``over`` maps a flag (with ``__`` for ``-``... or the literal ``"--x"`` key via dict) to a value; ``drop`` removes flags."""
    d = dict(BASE)
    for k in drop:
        d.pop(k)
    d.update(over)
    out = ["--arm", "hier", "--out", "_x"]
    for k, v in d.items():
        out.append(k)
        if v is not None:
            out.append(str(v))
    return out


def parse(argv_):
    import refc_v3_train as T
    return T.build_parser().parse_args(argv_)


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# the rig and the checks (shared by the pytest tests and the mutation subprocess): each check returns FAILURE lines, [] = green                #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
class RlRig:
    def __init__(self):
        from test_refcv10_rl_train import Rig
        self.b1 = Rig()
        for n in ("m", "TR", "RL", "LS", "V", "gen", "out", "inputs", "metas", "human", "ref0", "saved"):
            setattr(self, n, getattr(self.b1, n))

    def detach(self):
        """Back to the BUILT-but-unattached model: every tensor trainable, no stamp, no config (what `attach` receives)."""
        for p in self.m.parameters():
            p.requires_grad_(True)
        self.m.__dict__.pop("_r8_legal_row", None)
        self.m.__dict__.pop("_r10rl_cfg", None)
        self.m.zero_grad(set_to_none=True)

    def restore(self):
        self.b1.restore()

    def attach(self, **kw):
        args = parse(argv(**kw))
        cfg = self.TR.attach(self.m, args)
        return args, cfg

    def label_arr(self, cfg, seed=0):
        k, g = cfg.n_cand, cfg.groups
        lab = torch.ones(B, cfg.layout.n, 5)
        gg = torch.Generator().manual_seed(seed)
        ch = torch.ones(B, k, g, 5)
        ch[..., 3] = 0.5 + 0.5 * torch.rand(B, k, g, generator=gg)
        ch[..., 4] = 0.2 + 0.8 * torch.rand(B, k, g, generator=gg)
        lab[:, :k * g] = ch.reshape(B, k * g, 5)
        lab[:, k * g + k, 2:] = 0.0                                                 # human plan PDMS 0: the bar below every reward
        lab[:, k * g + k + 1, 2:] = 0.0
        return lab.numpy()

    def state(self, cfg, seed=0):
        from test_refcv10_rl_train import Scripted
        arr = self.label_arr(cfg, seed)
        pipe = self.TR.RlLabelPipe(Scripted(cfg.layout.n, lambda _k: arr), cfg.layout)
        return self.TR.RlTrainState(cfg=cfg, reference=self.ref0, pipe=pipe, human=self.human, row9=self.TR.Row9(frozenset(), {}))

    def step(self, cfg, idx=0, seed=0, **kw):
        st = self.state(cfg, seed)
        return st, self.TR.micro_step(self.m, st, self.out, self.inputs, self.metas, idx, **kw)

    def grads(self):
        return {n: (0.0 if p.grad is None else float(p.grad.abs().sum())) for n, p in self.m.named_parameters()}

    def zero(self):
        self.m.zero_grad(set_to_none=True)

    def perturb_gen(self, scale=0.05, seed=9):
        gs = set(self.gen)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for n, p in self.m.named_parameters():
                d = scale * torch.randn(p.shape, generator=g)
                if n in gs:
                    p.add_(d)


def _fresh_rig():
    r = RlRig()
    r.detach()
    return r


def check_attach_stamps_legal_row() -> list:
    r = _fresh_rig()
    _a, cfg = r.attach()
    f = []
    if getattr(r.m, "_r8_legal_row", False) is not True:
        f.append("attach left model._r8_legal_row unset: the policy would train on nav arguments that never exist at deployment")
    if cfg is None or getattr(r.m, "_r10rl_cfg", None) is not cfg:
        f.append("attach did not set model._r10rl_cfg")
    return f


def check_attach_freezes_all_but_gen() -> list:
    r = _fresh_rig()
    r.attach()
    bad = r.RL.check_trainable(r.RL.trainable_names(r.m), r.m)
    return [f"after attach the trainable set is not the gen list: {bad[0]}"] if bad else []


def check_weight_decay_refused() -> list:
    r = _fresh_rig()
    f = []
    for wd in ("0.01", "0.0001"):
        try:
            r.attach(**{"--weight-decay": wd})
            f.append(f"--weight-decay {wd} was accepted")
        except r.TR.RlInputError:
            pass
    r.detach()
    r.attach()                                                                      # the control: 0 is accepted
    return f


def check_optimizer_group_decay() -> list:
    r = _fresh_rig()
    args, _cfg = r.attach()
    try:
        opt = r.TR.build_optimizer(r.m, args)
    except Exception as e:                                                          # noqa: BLE001
        return [f"build_optimizer raised on the right argv: {e}"]
    wd = [g["weight_decay"] for g in opt.param_groups]
    return [f"optimiser weight decay {wd}, not [0.0]"] if wd != [0.0] else []


def check_dvb_gamma_reads_gamma() -> list:
    r = _fresh_rig()
    args, _cfg = r.attach()
    from tanitad.train import declared_vs_built as D
    got = D.REGISTRY["r10_rl_gamma"].check(r.m, args)
    return [f"the gamma entry disagrees with a correct build: {got[0]}"] if got else []


def check_dvb_freeze_is_declared() -> list:
    """D-R10RL-KTRL-DVB-1 (MEASURED on Thor 2026-12-16: the real trainer's G-DVB refused the first RL launch, 820 'undeclared' frozen parameters):
    after attach the RL freeze is DECLARED (``FREEZE_ATTR``), so the frozen-parameter mismatch is absent; and the exemption is SCOPED -- a tensor frozen
    INSIDE the gen modules is still an undeclared freeze (the control that the exemption is not a blanket pass)."""
    r = _fresh_rig()
    args, _cfg = r.attach()
    from tanitad.train import declared_vs_built as D
    f = []
    rec = getattr(r.m, r.TR.FREEZE_ATTR, None)
    if not isinstance(rec, dict) or not rec.get("modules"):
        f.append(f"attach left no freeze record {r.TR.FREEZE_ATTR!r}: G-DVB reads the RL freeze as undeclared")
    if r.TR.FREEZE_ATTR != D._R10RL_ATTR:
        f.append(f"the record name {r.TR.FREEZE_ATTR!r} is not the one G-DVB reads ({D._R10RL_ATTR!r})")
    got = [m for m in D.check_grad_unreachable(r.m, args) if m.lever == "frozen parameters"]
    if got:
        f.append(f"G-DVB still reads the RL freeze as undeclared: {got[0].built} {got[0].why[:200]}")
    g0 = next(p for n, p in r.m.named_parameters() if n in set(r.gen))
    g0.requires_grad_(False)
    try:
        inside = [m for m in D.check_grad_unreachable(r.m, args) if m.lever == "frozen parameters"]
    finally:
        g0.requires_grad_(True)
    if not inside:
        f.append("a gen tensor frozen INSIDE the declared trainable modules passed G-DVB: the exemption is a blanket pass")
    return f


def check_attach_stamps_no_rc() -> list:
    """D-R10RL-KTRL-DVB-1 (MEASURED on Thor 2026-12-16): the supervised loop's per-step body was the only place `model._r8_no_rc` was set, and the RL launch returns
    before that loop, so KT-RL's trainer path fed `r8_rc` to an --r8-no-rc model.  attach must stamp it FROM THE ARGV, both ways, over a stale value."""
    f = []
    for want in (True, False):
        r = _fresh_rig()
        args = parse(argv())
        args.r8_no_rc = want
        r.m._r8_no_rc = not want                                         # the stale value attach must overwrite
        r.TR.attach(r.m, args)
        if getattr(r.m, "_r8_no_rc", None) is not want:
            f.append(f"attach left model._r8_no_rc = {getattr(r.m, '_r8_no_rc', None)!r} for args.r8_no_rc = {want}: the trainer path feeds a route checkpoint the "
                     "deployed model never reads")
    return f


CHECKS = {"legal": check_attach_stamps_legal_row, "freeze": check_attach_freezes_all_but_gen, "wd": check_weight_decay_refused, "optwd": check_optimizer_group_decay,
          "dvbgamma": check_dvb_gamma_reads_gamma, "dvbfreeze": check_dvb_freeze_is_declared,
          "norc": check_attach_stamps_no_rc}

MOD = "tanitad.refs.refcv10_rl_train"
MOD_PATH = "tanitad/refs/refcv10_rl_train.py"
MUT_LEGAL = {"module": MOD, "path": MOD_PATH, "old": "    model._r8_legal_row = True\n    model._r10rl_cfg = cfg\n", "new": "    model._r10rl_cfg = cfg\n"}
MUT_FREEZE = {"module": MOD, "path": MOD_PATH, "old": "    RL.freeze_all_but_gen(model)\n    model._r8_legal_row = True\n", "new": "    model._r8_legal_row = True\n"}
MUT_WD = {"module": MOD, "path": MOD_PATH, "old": "or float(wd) != 0.0:", "new": "or False:"}
MUT_OPTWD = {"module": MOD, "path": MOD_PATH, "old": '"weight_decay": 0.0}], lr=float(args.lr), weight_decay=0.0)\n    probs = optimizer_problems(opt, model, args)\n',
             "new": '"weight_decay": 0.01}], lr=float(args.lr), weight_decay=0.01)\n    probs = []\n'}      # decay 0.01 AND the guard gone
MUT_FREEZE_RECORD = {"module": MOD, "path": MOD_PATH, "old": "    setattr(model, FREEZE_ATTR, freeze_record(model))", "new": "    pass"}
MUT_NO_RC = {"module": MOD, "path": MOD_PATH, "old": "    model._r8_no_rc = bool(getattr(args, \"r8_no_rc\", False))\n", "new": ""}
MUT_DVB = {"module": "tanitad.train.declared_vs_built", "path": "tanitad/train/declared_vs_built.py", "old": '("r10_rl_gamma", "gamma", float)', "new": '("r10_rl_gamma", "kl_beta", float)'}


def _install_mutant(modname: str, path: Path, old: str, new: str) -> None:
    text = path.read_bytes().decode("utf-8").replace("\r\n", "\n")
    assert text.count(old) == 1, f"{path.name}: the mutated line moved ({text.count(old)} hits): {old!r}"
    mod = type(sys)(modname)
    mod.__file__ = str(path)
    mod.__package__ = modname.rpartition(".")[0]
    sys.modules[modname] = mod
    exec(compile(text.replace(old, new), str(path), "exec"), mod.__dict__)
    setattr(sys.modules[modname.rpartition(".")[0]], modname.rpartition(".")[2], mod)


def _main(spec: dict) -> None:
    import tanitad.refs                                                      # noqa: F401  (the parent packages first)
    import tanitad.models                                                    # noqa: F401
    import tanitad.rl                                                        # noqa: F401
    import tanitad.train                                                     # noqa: F401
    for ms in spec["mutations"]:
        _install_mutant(ms["module"], STACK / ms["path"], ms["old"], ms["new"])
    print("RESULT:" + json.dumps(CHECKS[spec["check"]]()))


def _run(check: str, mutations: list) -> list:
    _pp = [str(STACK), str(STACK / "scripts"), str(STACK / "tests")] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=os.pathsep.join(_pp))
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), json.dumps({"check": check, "mutations": mutations})],
                       capture_output=True, text=True, env=env, timeout=900, encoding="utf-8", errors="replace")
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT:")]
    assert lines, f"the mutation runner printed no RESULT (rc {p.returncode}):\n{p.stderr[-3000:]}"
    return json.loads(lines[-1][len("RESULT:"):])


@pytest.fixture(scope="module")
def rig():
    r = RlRig()
    r.detach()
    return r


@pytest.fixture()
def fresh(rig):
    rig.restore()
    rig.detach()
    yield rig
    rig.restore()


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 1. OFF is a no-op, and every default is the zero-default                                                                                    #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_every_new_dest_exists_with_its_pinned_default_and_off_parses_to_the_zero_default():
    import refc_v3_train as T
    from tanitad.refs import refcv10_rl_train as TR
    a = T.build_parser().parse_args(["--arm", "hier", "--out", "_x"])
    assert a.r10_rl is False
    assert set(TR.FLAG_DEFAULTS) | {"r10_rl"} == set(NEW_DESTS) | {"r10_rl_veto_only"} and len(NEW_DESTS) == 29      # the veto-only switch has its own file (test_r10rl_veto_only.py)
    for d, dflt in TR.FLAG_DEFAULTS.items():
        assert getattr(a, d) == dflt, d
    assert a.w_r10_rl == 0.0 and TR.flags_set(a) == [] and not TR.is_on(a)
    # the literals have NO default: only the weight is 0.0, everything else None (the argv must name it)
    assert [d for d, v in TR.FLAG_DEFAULTS.items() if v is not None] == ["w_r10_rl", "r10_rl_veto_only"]


def test_off_attach_touches_nothing_and_the_model_builds_exactly_as_before(fresh):
    rg = fresh
    sd0 = {k: v.clone() for k, v in rg.m.state_dict().items()}
    a = parse(["--arm", "hier", "--out", "_x", "--r10-rl-split"])
    assert rg.TR.attach(rg.m, a) is None
    assert all(p.requires_grad for p in rg.m.parameters())                         # nothing frozen
    assert not hasattr(rg.m, "_r8_legal_row") and not hasattr(rg.m, "_r10rl_cfg")   # no stamp, no config
    sd1 = rg.m.state_dict()
    assert list(sd0) == list(sd1) and all(torch.equal(sd0[k], sd1[k]) for k in sd0)
    import refc_v3_train as T
    assert T.build_optimizer(rg.m, a).__class__.__name__ == "Adam"                  # the supervised optimiser, untouched
    assert not any("r10_rl" in k or "r10rl" in k for k in sd1)                      # the flags add no module


@pytest.mark.parametrize("dest", sorted(set(NEW_DESTS) - {"r10_rl"}))
def test_a_stray_rl_flag_without_the_switch_is_refused(fresh, dest):
    rg = fresh
    a = parse(["--arm", "hier", "--out", "_x", "--r10-rl-split"])
    setattr(a, dest, 0.5 if dest == "w_r10_rl" else "x")
    with pytest.raises(rg.TR.RlInputError, match="without --r10-rl"):
        rg.TR.attach(rg.m, a)
    assert all(p.requires_grad for p in rg.m.parameters()) and not hasattr(rg.m, "_r10rl_cfg")


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 2. ON: the build hook                                                                                                                       #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_on_attach_freezes_all_but_gen_stamps_the_legal_row_and_builds_the_config_from_the_argv(fresh):
    rg = fresh
    args, cfg = rg.attach()
    assert rg.RL.check_trainable(rg.RL.trainable_names(rg.m), rg.m) == [] and len(rg.RL.trainable_names(rg.m)) == 27
    assert rg.m._r8_legal_row is True and rg.m._r10rl_cfg is cfg
    assert (cfg.w_rl, cfg.kl_beta, cfg.gamma, cfg.dose, cfg.groups, cfg.k_top, cfg.k_rand, cfg.accum, cfg.grad_clip, cfg.halt_k1, cfg.halt_k2, cfg.seed, cfg.batch) == \
           (1.0, 0.04, 0.8, "D1", 4, 3, 1, 4, 2.0, 1.0, 0.1, 0, 3)
    with pytest.raises(Exception):                                                  # the frozen config refuses an undeclared attribute (G-HYG)
        cfg.extra = 1


def test_on_without_the_split_flag_or_on_an_unsplit_model_is_refused(fresh):
    rg = fresh
    with pytest.raises(rg.TR.RlInputError, match="--r10-rl-split"):
        rg.attach(drop=("--r10-rl-split",))
    import _refcv8_rig as R
    _cfg, unsplit = R.build(R.trainer(), True, n_alloc=8)                           # built WITHOUT the split: the flag is in the argv, the module is not
    rg0 = {n: p.requires_grad for n, p in unsplit.named_parameters()}
    with pytest.raises(rg.TR.RlTrainError, match="not split"):
        rg.TR.attach(unsplit, parse(argv()))
    assert {n: p.requires_grad for n, p in unsplit.named_parameters()} == rg0 and not hasattr(unsplit, "_r10rl_cfg")      # refused before anything was frozen


@pytest.mark.parametrize("flag", ["--r10-rl-kl-beta", "--r10-rl-gamma", "--r10-rl-dose", "--r10-rl-groups", "--r10-rl-k-top", "--r10-rl-k-rand", "--r10-rl-accum",
                                  "--r10-rl-grad-clip", "--halt-k1", "--halt-k2"])
def test_a_literal_the_argv_does_not_name_is_refused(fresh, flag):
    rg = fresh
    with pytest.raises(rg.TR.RlInputError, match="does not name"):
        rg.attach(drop=(flag,))
    assert all(p.requires_grad for p in rg.m.parameters())                          # refused BEFORE anything was frozen


@pytest.mark.parametrize("flag", ["--halt-k1", "--halt-k2"])
@pytest.mark.parametrize("val", ["0", "-1"])
def test_a_halt_literal_of_zero_or_less_is_refused_on_a_pilot_and_on_the_control(fresh, flag, val):
    rg = fresh
    for w in ("1.0", "0.0"):
        with pytest.raises(rg.TR.RlInputError, match="halt"):
            rg.attach(**{flag: val, "--w-r10-rl": w})


def test_the_pilot_needs_a_positive_weight_semantics_pilot_w1_and_control_w0_both_build(fresh):
    rg = fresh
    _a, c1 = rg.attach()
    assert c1.w_rl == 1.0
    rg.detach()
    _a, c0 = rg.attach(**{"--w-r10-rl": "0.0"})
    assert c0.w_rl == 0.0                                                           # the control arm builds: `--w-r10-rl 0` is a legal argv
    rg.detach()
    with pytest.raises(rg.TR.RlInputError):
        rg.attach(**{"--w-r10-rl": "-1"})


@pytest.mark.parametrize("fl", FILE_FLAGS)
def test_a_file_flag_and_its_hash_are_given_together_or_not_at_all(fresh, fl):
    rg = fresh
    h = "md5" if fl == "init" else "sha256"
    with pytest.raises(rg.TR.RlInputError, match="together"):
        rg.attach(**{f"--r10-rl-{fl}": "some/file"})
    with pytest.raises(rg.TR.RlInputError, match="together"):
        rg.attach(**{f"--r10-rl-{fl}-{h}": "ab" * 16})
    rg.detach()
    _a, cfg = rg.attach(**{f"--r10-rl-{fl}": "some/file", f"--r10-rl-{fl}-{h}": "ab" * 16})      # a pair builds: no file is read here
    assert cfg is not None


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 3. argv -> config -> loss -> backward, per flag                                                                                             #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_w_r10_rl_zero_gives_exactly_0_on_every_gen_tensor_and_weight_one_gives_nonzero_on_every_one(fresh):
    rg = fresh
    _a, c1 = rg.attach()                                                            # hop 1-2: argv -> dest -> cfg.w_rl = 1.0
    rg.zero()
    _s, out = rg.step(c1)                                                           # hop 3-5: finish -> r10rl_loss -> total = w*rl + beta*kl -> backward(total/accum)
    g1 = rg.grads()
    assert out["live"] and [n for n in rg.gen if not g1[n] > 0.0] == [], [n for n in rg.gen if not g1[n] > 0.0]
    assert all(g1[n] == 0.0 for n in g1 if n not in set(rg.gen))                    # nothing outside gen got a gradient
    rg.detach()
    _a, c0 = rg.attach(**{"--w-r10-rl": "0.0"})
    rg.zero()
    _s, out0 = rg.step(c0)
    g0 = rg.grads()
    assert out0["live"] and out0["w_rl"] == 0.0
    assert [n for n in g0 if g0[n] != 0.0] == [] and all(float(p.grad.abs().sum()) == 0.0 for p in rg.m.parameters() if p.grad is not None)
    assert not any(bool(torch.isnan(p.grad).any()) for p in rg.m.parameters() if p.grad is not None)      # an exact 0.0, not a NaN read as one


def test_kl_beta_reaches_the_backward_through_the_kl_term_when_gen_has_moved(fresh):
    rg = fresh
    rg.perturb_gen()                                                                # gen != reference: the KL has a gradient
    _a, c = rg.attach(**{"--w-r10-rl": "0.0", "--r10-rl-kl-beta": "0.0"})
    rg.zero()
    rg.step(c)
    assert [n for n, v in rg.grads().items() if v != 0.0] == []                    # beta 0 and w 0: exactly 0.0 (the KL term is multiplied by the flag)
    rg.detach()
    _a, c2 = rg.attach(**{"--w-r10-rl": "0.0", "--r10-rl-kl-beta": "0.5"})
    rg.zero()
    _s, out = rg.step(c2)
    g = rg.grads()
    assert out["kl"].item() > 0.0 and sum(1 for n in rg.gen if g[n] > 0.0) > 0 and out["kl_term"].item() == pytest.approx(0.5 * out["kl"].item())
    assert [n for n in g if n not in set(rg.gen) and g[n] != 0.0] == []


def test_gamma_changes_the_rl_term_and_the_cfg_value_is_the_one_the_loss_got(fresh):
    rg = fresh
    _a, c8 = rg.attach()
    _s, o8 = rg.step(c8, backward=False)
    rg.detach()
    _a, c5 = rg.attach(**{"--r10-rl-gamma": "0.5"})
    _s, o5 = rg.step(c5, backward=False)
    assert c5.gamma == 0.5 and c8.gamma == 0.8
    assert float(o8["rl"].detach()) != float(o5["rl"].detach())      # the discount enters the loss, it is not parsed and dropped


def test_dose_changes_the_roll_out_chains(fresh):
    rg = fresh
    _a, c1 = rg.attach()
    p1 = rg.TR.propose(rg.m, rg.state(c1), rg.out, rg.inputs, rg.metas, 0)
    rg.detach()
    _a, c3 = rg.attach(**{"--r10-rl-dose": "D3"})
    p3 = rg.TR.propose(rg.m, rg.state(c3), rg.out, rg.inputs, rg.metas, 0)
    assert c1.dose_obj.name == "D1" and c3.dose_obj.name == "D3"
    assert not torch.equal(p1.rec.fan, p3.rec.fan)                                  # same micro-step, same candidates: only the dose differs
    assert np.array_equal(p1.cand, p3.cand)
    with pytest.raises(rg.TR.RlInputError, match="dose"):
        rg.detach()
        rg.attach(**{"--r10-rl-dose": "D9"})


def test_groups_k_top_k_rand_set_the_plan_layout_the_candidates_and_the_loss_shape(fresh):
    rg = fresh
    _a, c = rg.attach(**{"--r10-rl-groups": "2", "--r10-rl-k-top": "2", "--r10-rl-k-rand": "2"})
    assert c.layout.n == 4 * 2 + 4 + 2 and c.n_cand == 4
    st = rg.state(c)
    p = rg.TR.propose(rg.m, st, rg.out, rg.inputs, rg.metas, 0)
    assert p.cand.shape == (B, 4) and p.knots.shape[:2] == (B, 14)
    rg.zero()
    _s, out = rg.step(c)
    assert out["live"] and out["advantage"].numel() == B * 4 * 2 and sum(1 for v in rg.grads().values() if v > 0.0) > 0
    rg.detach()
    _a, c0 = rg.attach(**{"--r10-rl-k-top": "4", "--r10-rl-k-rand": "0"})
    p0 = rg.TR.propose(rg.m, rg.state(c0), rg.out, rg.inputs, rg.metas, 0)
    assert c0.n_cand == 4 and p0.cand.shape == (B, 4)
    rg.detach()
    with pytest.raises(rg.TR.RlInputError):
        rg.attach(**{"--r10-rl-groups": "1"})                                       # a group of one has no relative signal


def test_accum_divides_the_backward(fresh):
    rg = fresh
    _a, c1 = rg.attach(**{"--r10-rl-accum": "1"})
    rg.zero()
    rg.step(c1)
    g1 = {n: p.grad.clone() for n, p in rg.m.named_parameters() if p.grad is not None}
    rg.detach()
    _a, c4 = rg.attach()
    rg.zero()
    rg.step(c4)
    g4 = {n: p.grad.clone() for n, p in rg.m.named_parameters() if p.grad is not None}
    assert set(g1) == set(g4) == set(rg.gen) and c4.accum == 4
    assert all(torch.allclose(g1[n], 4.0 * g4[n], rtol=1e-4, atol=1e-12) for n in g1)
    assert sum(float(v.abs().sum()) for v in g1.values()) > 0.0


def test_seed_reaches_the_exploration_draw(fresh):
    rg = fresh
    _a, c0 = rg.attach()
    p0 = rg.TR.propose(rg.m, rg.state(c0), rg.out, rg.inputs, rg.metas, 0)
    rg.detach()
    _a, c1 = rg.attach(**{"--seed": "1"})
    p1 = rg.TR.propose(rg.m, rg.state(c1), rg.out, rg.inputs, rg.metas, 0)
    assert c0.seed == 0 and c1.seed == 1 and not torch.equal(p0.rec.fan, p1.rec.fan)


def test_grad_clip_and_the_halt_literals_reach_the_config_their_consumer_is_part_2(fresh):
    rg = fresh
    _a, c = rg.attach(**{"--r10-rl-grad-clip": "1.5", "--halt-k1": "3.0", "--halt-k2": "0.25"})
    assert (c.grad_clip, c.halt_k1, c.halt_k2) == (1.5, 3.0, 0.25)
    rg.detach()
    with pytest.raises(rg.TR.RlInputError, match="grad_clip"):
        rg.attach(**{"--r10-rl-grad-clip": "0"})


def test_removing_the_legal_stamp_stops_the_micro_step(fresh):
    rg = fresh
    _a, c = rg.attach()
    st = rg.state(c)
    del rg.m._r8_legal_row
    with pytest.raises(rg.TR.RlTrainError, match="_r8_legal_row"):
        rg.TR.propose(rg.m, st, rg.out, rg.inputs, rg.metas, 0)


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 4. the optimiser                                                                                                                            #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_the_optimiser_is_one_adamw_group_gen_with_weight_decay_0_and_a_step_moves_gen_only(fresh):
    import refc_v3_train as T
    rg = fresh
    args, c = rg.attach()
    opt = T.build_optimizer(rg.m, args)                                            # through the TRAINER's build_optimizer branch
    assert type(opt).__name__ == "AdamW" and [g["name"] for g in opt.param_groups] == ["gen"]
    assert [g["weight_decay"] for g in opt.param_groups] == [0.0] and opt.defaults["weight_decay"] == 0.0 and opt.param_groups[0]["lr"] == 5e-05
    assert rg.RL.optimizer_names(rg.m, opt) == tuple(sorted(rg.gen))
    assert rg.TR.optimizer_problems(opt, rg.m, args) == []
    assert T.assert_optimizer_matches_recipe(opt, args, model=rg.m)["r10_rl"] is True
    before = {n: p.detach().clone() for n, p in rg.m.named_parameters()}
    rg.zero()
    rg.step(c)
    opt.step()
    moved = [n for n, p in rg.m.named_parameters() if not torch.equal(p, before[n])]
    assert len(moved) > 0
    assert set(moved) <= set(rg.gen)                                                # every non-gen tensor is bit-identical after a step


def test_weight_decay_above_zero_and_the_supervised_default_are_refused(fresh):
    import refc_v3_train as T
    rg = fresh
    for wd in ("0.01", "1e-4"):
        with pytest.raises(rg.TR.RlInputError, match="weight decay"):
            rg.attach(**{"--weight-decay": wd})
    rg.detach()
    a = parse(argv(drop=("--weight-decay",)))                                      # not named: the supervised default 1e-4 would apply
    assert a.weight_decay == 1e-4
    with pytest.raises(rg.TR.RlInputError, match="weight decay"):
        rg.TR.attach(rg.m, a)
    # the optimiser built by hand with decay, or the wrong set, or the wrong class, is caught by the recipe check the trainer runs
    rg.detach()
    args, _c = rg.attach()
    bad_wd = torch.optim.AdamW([{"params": [rg.m.get_parameter(n) for n in rg.gen], "name": "gen", "lr": 5e-05, "weight_decay": 0.01}], lr=5e-05, weight_decay=0.01)
    assert any("weight_decay" in s for s in rg.TR.optimizer_problems(bad_wd, rg.m, args))
    with pytest.raises(SystemExit):
        T.assert_optimizer_matches_recipe(bad_wd, args, model=rg.m)
    extra = next(n for n, _ in rg.m.named_parameters() if n.startswith("core.encoder."))
    bad_set = torch.optim.AdamW([{"params": [rg.m.get_parameter(n) for n in list(rg.gen) + [extra]], "name": "gen", "lr": 5e-05, "weight_decay": 0.0}], lr=5e-05, weight_decay=0.0)
    assert any("outside the gen list" in s for s in rg.TR.optimizer_problems(bad_set, rg.m, args))
    assert any("Adam" in s for s in rg.TR.optimizer_problems(torch.optim.Adam([rg.m.get_parameter(n) for n in rg.gen], lr=5e-05), rg.m, args))
    with pytest.raises(rg.TR.RlTrainError, match="before attach"):
        rg.detach()
        rg.TR.build_optimizer(rg.m, args)


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 5. G-DVB                                                                                                                                    #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_every_new_dest_has_a_registry_entry_of_the_declared_kind_and_the_registry_equals_the_parser():
    import refc_v3_train as T
    from tanitad.train import declared_vs_built as D
    assert not [d for d in NEW_DESTS if d not in D.REGISTRY]
    kinds = {d: D.REGISTRY[d].kind for d in NEW_DESTS}
    assert kinds["r10_rl"] == "built" and kinds["w_r10_rl"] == "loss"
    assert all(kinds[d] == "built" for d in ("r10_rl_kl_beta", "r10_rl_gamma", "r10_rl_dose", "r10_rl_groups", "r10_rl_k_top", "r10_rl_k_rand", "r10_rl_accum", "r10_rl_grad_clip",
                                             "halt_k1", "halt_k2"))
    assert sum(1 for v in kinds.values() if v == "elsewhere") == 17 and all(D.REGISTRY[d].reason for d in NEW_DESTS if kinds[d] == "elsewhere")
    p = T.build_parser()
    assert D.coverage(p) == [] and set(D.REGISTRY) == {a.dest for a in p._actions if a.dest != "help"}


BUILT = [("r10_rl_kl_beta", "--r10-rl-kl-beta", "0.07"), ("r10_rl_gamma", "--r10-rl-gamma", "0.5"), ("r10_rl_dose", "--r10-rl-dose", "D2"), ("r10_rl_groups", "--r10-rl-groups", "2"),
         ("r10_rl_k_top", "--r10-rl-k-top", "2"), ("r10_rl_k_rand", "--r10-rl-k-rand", "2"), ("r10_rl_accum", "--r10-rl-accum", "2"), ("r10_rl_grad_clip", "--r10-rl-grad-clip", "9.0"),
         ("halt_k1", "--halt-k1", "7.0"), ("halt_k2", "--halt-k2", "7.0"), ("w_r10_rl", "--w-r10-rl", "0.3")]


@pytest.mark.parametrize("dest,flag,other", BUILT, ids=[b[0] for b in BUILT])
def test_a_built_or_loss_entry_is_clean_on_the_right_build_and_goes_red_when_the_argv_disagrees(fresh, dest, flag, other):
    from tanitad.train import declared_vs_built as D
    rg = fresh
    args, _c = rg.attach()
    assert D.REGISTRY[dest].check(rg.m, args) == []
    lie = parse(argv(**{flag: other}))                                              # the argv says one thing, the model was built from another
    got = D.REGISTRY[dest].check(rg.m, lie)
    assert got and got[0].lever == flag, f"{dest}: the entry did not see the disagreement"


def test_the_r10_rl_entry_reads_the_config_the_legal_stamp_and_the_trainable_set(fresh):
    from tanitad.train import declared_vs_built as D
    rg = fresh
    args, _c = rg.attach()
    assert D.REGISTRY["r10_rl"].check(rg.m, args) == []
    del rg.m._r8_legal_row
    assert any("_r8_legal_row" in m.read_from for m in D.REGISTRY["r10_rl"].check(rg.m, args))
    rg.m._r8_legal_row = True
    p = next(p for n, p in rg.m.named_parameters() if n.startswith("core.encoder."))
    p.requires_grad_(True)                                                          # one non-gen tensor trainable
    assert any("gen list" in m.read_from for m in D.REGISTRY["r10_rl"].check(rg.m, args))
    p.requires_grad_(False)
    del rg.m._r10rl_cfg
    assert D.REGISTRY["r10_rl"].check(rg.m, args)                                   # declared on, nothing built
    assert D.REGISTRY["r10_rl_kl_beta"].check(rg.m, args)
    # the OFF side: a config built without the switch is a mismatch, and so is a literal named without it
    rg.detach()
    off = parse(["--arm", "hier", "--out", "_x", "--r10-rl-split"])
    assert D.REGISTRY["r10_rl"].check(rg.m, off) == [] and D.REGISTRY["r10_rl_gamma"].check(rg.m, off) == [] and D.REGISTRY["w_r10_rl"].check(rg.m, off) == []
    off.r10_rl_gamma = 0.8
    assert D.REGISTRY["r10_rl_gamma"].check(rg.m, off)
    rg.attach()
    assert D.REGISTRY["r10_rl"].check(rg.m, off)                                    # off argv, on build


def test_removing_a_registry_entry_fails_the_coverage_check_that_test_declared_vs_built_runs(monkeypatch):
    import refc_v3_train as T
    from tanitad.train import declared_vs_built as D
    p = T.build_parser()
    assert D.coverage(p) == []
    for dest in ("r10_rl_gamma", "w_r10_rl", "halt_k2", "r10_rl_pool_sha256"):
        reg = dict(D.REGISTRY)
        del reg[dest]
        monkeypatch.setattr(D, "REGISTRY", reg)
        assert D.coverage(p) == [dest]                                              # the exact assertion of test_declared_vs_built, red
        assert set(D.REGISTRY) != {a.dest for a in p._actions if a.dest != "help"}
        monkeypatch.undo()
    assert D.coverage(p) == []


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 6. mutations                                                                                                                               #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("check,muts", [("legal", [MUT_LEGAL]), ("freeze", [MUT_FREEZE]), ("wd", [MUT_WD]), ("optwd", [MUT_OPTWD]), ("dvbgamma", [MUT_DVB]), ("dvbfreeze", [MUT_FREEZE_RECORD]),
                                        ("norc", [MUT_NO_RC])],
                         ids=["legal_stamp_removed", "freeze_removed", "wd_refusal_removed", "optimiser_decay_unguarded", "dvb_gamma_reads_wrong_field",
                              "rl_freeze_record_removed", "rl_no_rc_stamp_removed"])
def test_mutation_makes_the_check_go_red_and_the_unmutated_control_stays_green(check, muts):
    red = _run(check, muts)
    assert red != [], f"the mutated tree PASSED {check}: the check cannot see this defect"
    assert _run(check, []) == []                                                    # the control: the same subprocess, no mutation


if __name__ == "__main__":
    _main(json.loads(sys.argv[1]))
