"""R10-RL veto-only arm (`--r10-rl-veto-only`, H-RL-VETO-1, PREREG_R10RL_VETO.md): the lever RUNS, not only exists.  CPU, the tiny rig of test_refcv10_rl_train.py.

  (a) the advantage: positive=False reads 0 or -1 and vetoes exactly the samples the full reward vetoes; the default is bit-identical to an explicit positive=True;
  (b) the chain argv -> parser -> RlTrainConfig -> `finish` -> loss -> gradient, each hop read; no veto = gradient exactly 0.0, some veto = every gen tensor non-zero;
  (c) deleting the ONE line in `finish` that passes the switch turns the run RED (a subprocess on a mutated copy), and the unmutated control stays green;
  (d) the gate: profile `r10rl-veto` accepts the committed argv, `r10rl` refuses the switch, the live judge and the deliberate-regression arm go RED;
  (e) the committed argv is nt-r10rl-s0's with exactly the four edits it lists; the kit picks argv and profile together.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_gate as LG  # noqa: E402
import test_launch_gate_r10rl as TG  # noqa: E402
import test_refcv10_rl_train as TT  # noqa: E402

S0 = STACK / "ops/runs.d/nt-r10rl-s0.argv.json"
VETO = STACK / "ops/runs.d/nt-r10rl-veto-s0.argv.json"
VETO1 = STACK / "ops/runs.d/nt-r10rl-veto-s1.argv.json"
PROF = LG.PROFILES["r10rl-veto"]
FLAG = "--r10-rl-veto-only"


def argv_of(p) -> list:
    return list(json.loads(p.read_text(encoding="utf-8"))["argv"])


def filled_veto(path=VETO) -> list:
    """The committed veto argv with s0's stand-ins at the same markers."""
    a, s = argv_of(path), TG.filled()
    for i, t in enumerate(a):
        if "@@FILL" in t:
            a[i] = s[s.index(a[i - 1]) + 1]
    return a


def rig(veto_only: bool):
    import dataclasses
    rg = TT.Rig() if hasattr(TT, "Rig") else TT.RigT()
    rg.tc = dataclasses.replace(rg.tc, veto_only=veto_only)
    return rg


def mixed(rg):
    """Chain terms with a spread of rewards in which every group holds one TTC failure: both signs exist under the full reward."""
    t = rg.terms("spread", seed=4)
    t[:, :, 0, 2] = 0.0
    return t


# (a) ------------------------------------------------------------------------------------------------------------------------------------- #
def test_the_advantage_without_a_positive_part_is_the_veto_alone():
    from tanitad.rl import ddv2_refcv10 as V
    g = torch.Generator().manual_seed(3)
    terms = torch.ones(2, 5, 4, 5)
    terms[..., 4] = torch.rand(2, 5, 4, generator=g)
    terms[..., :3] = (torch.rand(2, 5, 4, 3, generator=g) > 0.2).float()
    rew, base, bar = V.pdms_from_terms(terms), torch.zeros(2, 5, 5), torch.zeros(2)
    full = V.proposed_advantage(rew, terms, base, bar)
    same = V.proposed_advantage(rew, terms, base, bar, positive=True)
    vo = V.proposed_advantage(rew, terms, base, bar, positive=False)
    assert torch.equal(full["advantage"], same["advantage"]) and full["frac_positive"] > 0.0 and full["frac_veto"] > 0.0          # control: both signs exist
    assert torch.equal(vo["advantage"], torch.where(full["fail"], -torch.ones_like(rew), torch.zeros_like(rew)))
    assert vo["frac_positive"] == 0.0 and vo["frac_veto"] == full["frac_veto"] and vo["frac_admitted"] == full["frac_admitted"]


# (b) ------------------------------------------------------------------------------------------------------------------------------------- #
def test_the_flag_reaches_the_config_and_defaults_off():
    from tanitad.refs import refcv10_rl_train as TR
    T = TG.trainer()
    on, off = T.build_parser().parse_args(filled_veto()), T.build_parser().parse_args(TG.filled())
    assert on.r10_rl_veto_only is True and off.r10_rl_veto_only is False
    assert TR.RlTrainConfig.from_args(on).veto_only is True and TR.RlTrainConfig.from_args(off).veto_only is False
    bare = argparse.Namespace(**{k: v for k, v in vars(on).items() if k != "r10_rl_veto_only"})
    with pytest.raises(TR.RlInputError, match="r10_rl_veto_only"):
        TR.RlTrainConfig.from_args(bare)
    on.r10_rl = False
    with pytest.raises(TR.RlInputError, match="without --r10-rl"):
        TR.check_flags(on)


def test_the_run_hash_of_an_argv_without_the_switch_is_unchanged_and_the_switch_moves_it():
    from tanitad.refs import refcv10_rl_train as TR
    T = TG.trainer()
    off = T.build_parser().parse_args(TG.filled())
    h = TR.run_hash(off)
    legacy = argparse.Namespace(**{k: v for k, v in vars(off).items() if k != "r10_rl_veto_only"})      # the namespace nt-r10rl-s0 was hashed from
    assert TR.run_hash(legacy) == h
    off.r10_rl_veto_only = True
    assert TR.run_hash(off) != h


def test_a_veto_without_a_weight_or_with_a_non_bool_is_refused():
    from tanitad.refs import refcv10_rl_train as TR
    kw = dict(w_rl=1.0, kl_beta=0.04, gamma=0.8, dose="D1", groups=4, k_top=16, k_rand=4, accum=4, grad_clip=2.0, seed=0, batch=16)
    assert TR.RlTrainConfig(**kw, veto_only=True).veto_only is True
    for bad in ({"w_rl": 0.0, "veto_only": True}, {"veto_only": 1}):
        with pytest.raises(TR.RlInputError):
            TR.RlTrainConfig(**{**kw, **bad})


def test_through_finish_only_the_veto_trains():
    rg = rig(True)
    _s, out = rg.step(rg.lab(mixed(rg)), backward=False)
    assert out["frac_positive"] == 0.0 and 0.0 < out["frac_veto"] < 1.0 and out["veto_only"] is True
    assert set(out["advantage"].unique().tolist()) == {-1.0, 0.0}
    gr = TT._rl_grads(rg, out)
    assert [n for n in rg.gen if not gr[n] > 0.0] == []                                       # every gen tensor is reached
    _s, none = rg.step(rg.lab(rg.terms("spread")), backward=False)                             # nothing vetoed, a spread of rewards: exactly no signal
    gz = TT._rl_grads(rg, none)
    assert float(none["rl"]) == 0.0 and [n for n in rg.gen if gz[n] != 0.0] == []


def test_control_the_same_labels_without_the_switch_do_reward():
    rg = rig(False)
    _s, out = rg.step(rg.lab(mixed(rg)), backward=False)
    assert out["frac_positive"] > 0.0 and out["veto_only"] is False
    _s, spread = rg.step(rg.lab(rg.terms("spread")), backward=False)
    assert [n for n in rg.gen if not TT._rl_grads(rg, spread)[n] > 0.0] == []


def test_a_veto_only_arm_that_rewards_anything_stops():
    rg = rig(True)
    with pytest.raises(rg.TR.RlTrainError, match="not veto-only"):
        rg.step(rg.lab(mixed(rg)), backward=False, loss_kw={"positive": True})


# (c) ------------------------------------------------------------------------------------------------------------------------------------- #
CHILD = """
import dataclasses, sys, types, importlib
from pathlib import Path
stack, old, new = sys.argv[1:4]
for p in (stack, stack + '/scripts', stack + '/tests'):
    sys.path.insert(0, p)
import torch
import tanitad.refs.refcv10_rl_train as TR
src = Path(TR.__file__).read_text(encoding='utf-8')
if old:
    assert src.count(old) == 1, 'the anchor moved'
    exec(compile(src.replace(old, new), TR.__file__, 'exec'), TR.__dict__)
import test_r10rl_veto_only as M
rg = M.rig(True)
try:
    _s, out = rg.step(rg.lab(M.mixed(rg)), backward=False)
    print('ZZOUT', out['frac_positive'])
except Exception as e:
    print('ZZOUT raised', type(e).__name__)
"""
LINE = '    kw.setdefault("positive", not cfg.veto_only)'
GUARD = '    if cfg.veto_only and o["frac_positive"] != 0.0:'


def child(old="", new="") -> str:
    r = subprocess.run([sys.executable, "-c", CHILD, str(STACK), old, new], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    got = [ln for ln in r.stdout.splitlines() if ln.startswith("ZZOUT")]
    assert got, r.stdout[-800:] + r.stderr[-1500:]
    return got[-1]


def test_mutation_deleting_the_line_that_passes_the_switch_is_caught():
    assert child() == "ZZOUT 0.0"                                                              # control: unmutated
    assert child(LINE, '    kw.setdefault("positive", True)') == "ZZOUT raised RlTrainError"   # the guard sees the loss that ran


def test_mutation_deleting_the_guard_leaves_the_switch_working():
    assert child(GUARD, "    if False:") == "ZZOUT 0.0"                                        # the zero comes from the switch, not from the guard


# (d) ------------------------------------------------------------------------------------------------------------------------------------- #
def test_the_veto_profile_accepts_its_argv_and_each_profile_refuses_the_other_arm():
    assert TG.rules(filled_veto(), PROF) == [] and PROF["open_items"] == ()
    assert TG.rules(TG.filled()) == []                                                         # control: s0's argv under s0's profile
    assert TG.has_reason(TG.rules(TG.filled() + [FLAG]), FLAG, "must be OFF")
    assert TG.has_reason(TG.rules(TG.drop(filled_veto(), FLAG), PROF), FLAG)
    for f, v in (("--steps", "1422"), ("--snapshot-steps", "284,569,853,1138,1422"), ("--out", "/x/nt-r10rl-s0"), ("--r10-rl-kl-beta", "0.2"), ("--halt-k1", "1.0")):
        assert TG.has_reason(TG.rules(TG.setv(filled_veto(), f, v), PROF), f), f
    assert TG.has_reason(TG.rules(filled_veto()), "--out")                                     # the veto argv under r10rl


def test_the_seed_1_replicate_is_accepted_and_the_seed_must_match_the_run_directory():
    s0, s1 = filled_veto(), filled_veto(VETO1)
    assert TG.rules(s1, PROF) == [] and TG.rules(s0, PROF) == []                                 # both registered seeds, each under its own name
    assert TG.has_reason(TG.rules(TG.setv(s1, "--seed", "0"), PROF), "different training seeds")  # seed 0 trained under seed 1's name
    assert TG.has_reason(TG.rules(TG.setv(s0, "--seed", "1"), PROF), "different training seeds")
    for bad in ("2", "01", "-1"):
        assert TG.has_reason(TG.rules(TG.setv(s1, "--seed", bad), PROF), "--seed", "registered training seeds"), bad
    assert TG.has_reason(TG.rules(TG.setv(TG.setv(s1, "--seed", "2"), "--out", "/x/nt-r10rl-veto-s2"), PROF), "registered training seeds")   # an unregistered seed, well named
    assert TG.has_reason(TG.rules(TG.drop(s1, "--seed"), PROF), "--seed")                          # never the trainer's default
    assert TG.has_reason(TG.rules(s1), "--seed") and "seeds" not in LG.PROFILES["r10rl"]["r10rl"]    # control: the pilot profile still pins seed 0
    assert LG.PROFILES["r10rl"]["required_values"]["--seed"] == "0" and "--seed" not in PROF["required_values"]


def test_the_seed_reaches_the_clip_order_the_candidates_and_the_noise():
    """The replicate differs from seed 0 in what the trainer DRAWS; the run hash (latch and checkpoint) moves with it, so one seed never resumes the other."""
    from tanitad.refs import refcv10_rl_train as TR
    T = TG.trainer()
    n0, n1 = (T.build_parser().parse_args(filled_veto(p)) for p in (VETO, VETO1))
    c0, c1 = TR.RlTrainConfig.from_args(n0), TR.RlTrainConfig.from_args(n1)
    assert (c0.seed, c1.seed) == (0, 1) and dataclasses.replace(c1, seed=0) == c0                 # nothing else in the config differs
    assert TR.run_hash(n0) != TR.run_hash(n1)
    assert TR._tok_hash("t", "r10rl-cand", 0) != TR._tok_hash("t", "r10rl-cand", 1) and TR._tok_hash("r10rl-explore", 0, 5) != TR._tok_hash("r10rl-explore", 1, 5)
    src = (STACK / "tanitad/refs/refcv10_rl_data.py").read_text(encoding="utf-8")
    assert src.count("seed=int(args.seed), epoch=0") == 1 and "manual_seed(self.seed * 1_000_003 + self.epoch)" in src


def test_the_probe_grid_of_the_profile_is_the_trainers():
    from tanitad.refs import refcv10_rl_train as TR
    assert ",".join(str(u) for u in TR.probe_updates(int(LG.R10RLV_VALUES["--steps"]))) == LG.R10RLV_VALUES["--snapshot-steps"]


def test_dvb_reads_the_built_config():
    from tanitad.train import declared_vs_built as D
    import types
    chk = D.REGISTRY["r10_rl_veto_only"].check
    m = types.SimpleNamespace(_r10rl_cfg=types.SimpleNamespace(veto_only=True))
    ns = lambda on, v: argparse.Namespace(r10_rl=on, r10_rl_veto_only=v)                       # noqa: E731
    assert chk(m, ns(True, True)) == [] and chk(m, ns(True, False)) and chk(types.SimpleNamespace(), ns(True, True))
    assert chk(types.SimpleNamespace(), ns(False, False)) == [] and chk(types.SimpleNamespace(), ns(False, True))


def _judge(mic, **kw):
    r, d = LG.judge_r10rl_live([], [], {"micro": mic}, {}, [], None, expect_updates=1, accum=len(mic), exit_msg=None, **kw)
    return [x for x in r if "veto-only" in x], d


def test_the_live_judge_reads_the_positive_share_of_the_loss_that_ran():
    row = lambda p, v, live=True: {"keys": [], "vals": {}, "n_clips": 1, "n_labelled": 1, "mask_sum": 1, "zero_label_unmasked": 0, "live": live, "frac_positive": p, "frac_veto": v}  # noqa: E731
    ok, d = _judge([row(0.0, 0.2), row(0.0, 0.3), row(None, None, live=False)], veto_only=True)
    assert ok == [] and d["veto_only"]["n_live"] == 2 and d["veto_only"]["frac_positive_max"] == 0.0
    assert _judge([row(0.0, 0.2), row(0.01, 0.3)], veto_only=True)[0] and _judge([row(None, 0.2)], veto_only=True)[0]
    assert _judge([row(0.0, 0.0)], veto_only=True)[0]                                          # nothing vetoed: no training signal
    assert _judge([row(0.4, 0.2)])[0] == [] and "veto_only" not in _judge([row(0.4, 0.2)])[1]    # control: the pilot profile is untouched


def test_the_semantics_check_and_the_regression_arm():
    from tanitad.refs import refcv10_rl_train as TR
    from tanitad.rl import ddv2_refcv10 as V
    reasons, det = LG.r10rl_semantics_reasons(V)
    assert reasons == [] and det["adv_veto_only"] == [-1.0, -1.0, -1.0, 0.0] and det["adv"][3] > 0.0
    pat, rg = LG._Patcher(), rig(True)
    try:
        rr = LG.r10rl_new_record()
        LG.r10rl_observe_install(pat, rr, TR, V, "r10rl_veto_positive")
        assert rr["arm_notes"] and any("veto-only" in r for r in LG.r10rl_semantics_reasons(V)[0])
        with pytest.raises(TR.RlTrainError, match="not veto-only"):
            rg.step(rg.lab(mixed(rg)), backward=False)
    finally:
        pat.restore()
    _s, out = rg.step(rg.lab(mixed(rg)), backward=False)                                       # control: the arm removed, the same step runs
    assert out["frac_positive"] == 0.0


# (e) ------------------------------------------------------------------------------------------------------------------------------------- #
def test_the_committed_argv_is_s0s_with_exactly_its_four_listed_edits():
    d = json.loads(VETO.read_text(encoding="utf-8"))
    a = list(d["argv"])
    s = argv_of(S0)
    a.remove(FLAG)
    diff = [(a[i - 1], s[i], a[i]) for i in range(len(s)) if a[i] != s[i]]
    assert len(a) == len(s) and [x[0] for x in diff] == ["--steps", "--snapshot-steps", "--out"] or sorted(x[0] for x in diff) == ["--out", "--snapshot-steps", "--steps"]
    assert sorted(e["flag"] for e in d["edits"]) == sorted(["--out", "--snapshot-steps", "--steps", FLAG])
    assert a[a.index("--out") + 1].endswith("/nt-r10rl-veto-s0") and d["run"] == "nt-r10rl-veto-s0"


def test_the_seed_1_argv_is_seed_0s_with_exactly_two_edits():
    d, a, s = json.loads(VETO1.read_text(encoding="utf-8")), argv_of(VETO1), argv_of(VETO)
    assert len(a) == len(s) and sorted((a[i - 1], s[i], a[i]) for i in range(len(s)) if a[i] != s[i]) == [
        ("--out", "/home/nvidia/r8ns/nt/runs/nt-r10rl-veto-s0", "/home/nvidia/r8ns/nt/runs/nt-r10rl-veto-s1"), ("--seed", "0", "1")]
    assert sorted(e["flag"] for e in d["edits"]) == ["--out", "--seed"] and d["run"] == "nt-r10rl-veto-s1"
    assert d["base"] == {"path": "stack/ops/runs.d/nt-r10rl-veto-s0.argv.json", "argv_sha256": LG.argv_sha256(s)}


def test_the_kit_picks_the_argv_and_the_profile_together():
    sh = (STACK / "scripts/r10rl_prelaunch.sh").read_text(encoding="utf-8")
    assert 'nt-r10rl-veto-s[0-9]) PROFILE=r10rl-veto;; nt-r10rl-s[0-9]) PROFILE=r10rl;;' in sh
    assert 'run --profile "$PROFILE" --stage thor' in sh and "nt-r10rl-s0.argv.json" not in sh
