"""R10-RL WP-B1: the micro-step module (`tanitad.refs.refcv10_rl_train`) and its data readers.

CPU only, on the REAL tiny refcv8-type `RefCV3Model` with the gen / rank split ON (the rig of `test_refcv10_rl_loss.py`; K = 4 candidates x G = 4 here, 20 x 4 on A1X-C), with a
SYNTHETIC labeller (a scripted one for designed terms, `OnlineLabeller(backend="synthetic")` for the plumbing).  RUN AS A WHOLE FILE.

* the 102-plan layout is pinned (count AND order), and the micro-step lays the plans out that way (chains, A1X-C's own plans, human, bar);
* `micro_step` runs end to end and CALLS THE LANDED LOSS (`refcv10_rl_loss.r10rl_loss`); the bar slot of a row-9 clip is A1X-C's pick, scored in the same call;
* an all-masked batch (no clip labelled) gives a gen gradient of exactly 0.0 (control: a labelled batch is non-zero); an unlabelled clip NEVER gets advantage -1 (control: the landed loss on
  the raw zeros DOES -- the hop is real);
* a reader given a file whose sha256 differs from the pinned one refuses (pool, hold, human, row-9 list and knots), and so does every other disagreement the readers check;
* PREREG sec. 8 controls 1-5 reproduced THROUGH the micro-step (zero reward / veto on / bar above / bar below bit-identical / middle bar);
* the pipe: one micro-step in flight, the 2 % missing-label stop, a stale label fan refused, n_cand pinned;
* MUTATIONS (a COPY of the source exec'd in a subprocess; the same check must go RED, the unmutated control GREEN): the mask removed, the sha check removed, the row-9 bar ignored,
  the frozen-set check removed, the LEGAL-stamp check removed.
"""
from __future__ import annotations

import hashlib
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

SPLIT = ["--r10-rl-split"]
B, K, G = 3, 4, 4
N_PLANS = K * G + K + 2                                         # 22 on the tiny rig, 102 at K = 20
TOKENS = ["tokA", "tokB", "tokC"]


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# the rig and the checks (shared by the pytest tests and the mutation subprocess): each check returns FAILURE lines, [] = green                #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
class Scripted:
    """A synthetic labeller with designed output: ``fn(knots) -> labels [B, n, 5]``; ``mask`` per clip.  Records every fan it was handed."""

    def __init__(self, n_cand, fn, mask=None):
        self.n_cand, self.fn, self.mask, self.calls = n_cand, fn, mask, []

    def label(self, metas, knots):
        self.calls.append(np.array(knots))
        lab = np.asarray(self.fn(knots), np.float32)
        mask = np.ones(len(metas), np.float32) if self.mask is None else np.asarray(self.mask, np.float32)
        return lab, mask, {"reasons": [], "latency_s": 0.0}


class Rig:
    def __init__(self, seed=3):
        import _refcv8_rig as R
        import _r10rl_digest as DG
        from tanitad.refs import refcv10_rl as RL
        from tanitad.refs import refcv10_rl_loss as LS
        from tanitad.refs import refcv10_rl_resume as RR
        from tanitad.refs import refcv10_rl_train as TR
        from tanitad.rl import ddv2_refcv10 as V
        self.R, self.RL, self.LS, self.TR, self.V = R, RL, LS, TR, V
        T = R.trainer()
        self.cfg, self.m = R.build(T, True, n_alloc=8, extra_argv=SPLIT)
        DG.open_model(self.m)
        g = torch.Generator().manual_seed(5)
        with torch.no_grad():
            for _n, p in self.m.named_parameters():                                     # an A1X-C stand-in: every tensor off its init
                p.add_(0.02 * torch.randn(p.shape, generator=g))
            sd = self.m.state_dict()
            for rk, sk in RR.rank_pairs(sd.keys()):                                      # the warm start: rank == gen
                sd[rk].copy_(sd[sk])
        self.gen = RL.freeze_all_but_gen(self.m)                                          # the trainer freezes ONCE, before its first roll-out
        self.m._r8_legal_row = True                                                       # B1's stamp
        self.bt = R.batch(self.cfg)
        self.dec = self.m.core.decoder
        self.out, self.inputs = TR.capture_forward(self.m, lambda: R.forward(self.cfg, self.m, self.bt))
        n = self.inputs.n_total
        gg = torch.Generator().manual_seed(seed)
        self.out = {"sel_score_v3": torch.randn(B, n, generator=gg)}                      # a deterministic rank key (the tiny rig emits none)
        self.tc = TR.RlTrainConfig(w_rl=1.0, kl_beta=0.04, gamma=0.8, dose="D1", groups=G, k_top=K - 1, k_rand=1, accum=4, grad_clip=2.0, seed=0, batch=B,
                                   halt_k1=1.0, halt_k2=0.1)
        hg = np.random.default_rng(1)
        self.human = {t: np.cumsum(np.abs(hg.normal(size=(8, 2))), 0) for t in TOKENS}
        self.metas = [{"token": t, "log_name": "logX", "path": None} for t in TOKENS]
        self.saved = {n_: p.detach().clone() for n_, p in self.m.named_parameters()}
        self.ref0 = self.LS.GenReference(self.m)                                      # A1X-C = the model as built (B4: never rebuilt from a live, moved model)

    # ---- helpers ----
    def state(self, labeller, row9=None, **kw):
        TR = self.TR
        pipe = TR.RlLabelPipe(labeller, self.tc.layout)
        return TR.RlTrainState(cfg=self.tc, reference=self.ref0, pipe=pipe, human=self.human,
                               row9=row9 or TR.Row9(frozenset(), {}), **kw)

    def terms(self, kind="spread", seed=0):
        t = torch.ones(B, K, G, 5)
        if kind == "spread":
            g = torch.Generator().manual_seed(seed)
            t[..., 3] = 0.5 + 0.5 * torch.rand(B, K, G, generator=g)
            t[..., 4] = 0.2 + 0.8 * torch.rand(B, K, G, generator=g)
        elif kind == "ttc0":
            t[..., 2] = 0.0
        return t

    def labels(self, chain_terms, human=None, bar=None):
        """[B, n, 5] with the plan blocks in layout order; ``human`` / ``bar``: [B] PDMS (NC = DAC = 1, the other three set to it, so PDMS == it), default 0.0 (no bar)."""
        lab = torch.ones(B, N_PLANS, 5)
        lab[:, :K * G] = chain_terms.reshape(B, K * G, 5)
        h = torch.zeros(B) if human is None else human                # default: a human plan of PDMS 0, the bar below every reward
        b_ = h if bar is None else bar
        lab[:, K * G + K, 2:] = h[:, None]                                         # NC = DAC = 1, TTC = C = EP = x: PDMS == x
        lab[:, K * G + K + 1, 2:] = b_[:, None]
        return lab.numpy()

    def lab(self, chain_terms, human=None, bar=None, mask=None):
        arr = self.labels(chain_terms, human, bar)
        return Scripted(N_PLANS, lambda _k: arr, mask)

    def step(self, labeller, idx=0, row9=None, **kw):
        st = self.state(labeller, row9)
        return st, self.TR.micro_step(self.m, st, self.out, self.inputs, self.metas, idx, **kw)

    def grads(self):
        return {n: (0.0 if p.grad is None else float(p.grad.abs().sum())) for n, p in self.m.named_parameters()}

    def zero(self):
        self.m.zero_grad(set_to_none=True)

    def restore(self):
        with torch.no_grad():
            for n, p in self.m.named_parameters():
                p.copy_(self.saved[n])
        self.RL.freeze_all_but_gen(self.m)
        self.m._r8_legal_row = True
        self.zero()

    def perturb(self, scale=0.05, seed=9):
        g = torch.Generator().manual_seed(seed)
        gs = set(self.gen)
        with torch.no_grad():
            for n, p in self.m.named_parameters():
                d = scale * torch.randn(p.shape, generator=g)
                if n in gs:
                    p.add_(d)


def check_unlabelled_neutral() -> list:
    """Clip 1 unlabelled (mask 0, zero labels): its advantage must be exactly 0, never -1.  The mask removed -> RED."""
    rg = Rig()
    lab = rg.lab(rg.terms("spread"), mask=[1, 0, 1])
    arr = rg.labels(rg.terms("spread"))
    arr[1] = 0.0                                                                # what the labeller returns for a clip it could not score
    lab.fn = lambda _k: arr
    _st, out = rg.step(lab, backward=False)
    adv = out["advantage"].reshape(B, K * G)
    f = []
    if bool((adv[1] != 0).any()):
        f.append(f"the unlabelled clip carries advantage {float(adv[1].min())}")
    if not bool((adv[[0, 2]] > 0).any()):
        f.append("the labelled clips carry no positive advantage (the check is vacuous)")
    return f


def check_sha_refusal() -> list:
    """A pool file whose sha256 differs from the pinned one must be refused.  The check removed -> RED."""
    import tempfile
    from tanitad.refs import refcv10_rl_train as TR
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "pool.json"
        p.write_text(json.dumps({"tokens": ["a", "b", "c"]}), encoding="utf-8")
        good = TR.sha256_file(p)
        f = []
        try:
            TR.read_pool(p, "0" * 64, n_expected=3)
            f.append("a wrong sha256 was accepted")
        except TR.RlInputError:
            pass
        try:
            TR.read_pool(p, good, n_expected=3)
        except TR.RlInputError as e:
            f.append(f"the right sha256 was refused: {e}")
    return f


def check_row9_bar() -> list:
    """On a row-9 clip the bar is the PICK's PDMS (slot 101), not the human plan's (slot 100).  The row-9 bar ignored -> RED."""
    rg = Rig()
    TR = rg.TR
    row9 = TR.Row9(frozenset({TOKENS[1]}), {TOKENS[1]: np.cumsum(np.ones((8, 2)), 0)})
    human = torch.tensor([0.5, 0.0, 0.5])                                       # the human plan of clip 1 fails (PDMS 0) ...
    bar = torch.tensor([0.5, 0.8, 0.5])                                         # ... and A1X-C's pick scores 0.8
    _st, out = rg.step(rg.lab(rg.terms("spread"), human, bar), row9=row9, backward=False)
    rb = out["reward_bar"]
    f = []
    if abs(float(rb[1]) - 0.8) > 1e-6:
        f.append(f"the row-9 clip's bar is {float(rb[1])}, not the pick's 0.8")
    if abs(float(rb[0]) - 0.5) > 1e-6:
        f.append(f"a plain clip's bar is {float(rb[0])}, not the human plan's 0.5")
    return f


def check_frozen_set() -> list:
    """A model with one non-gen tensor trainable must be refused at the micro-step.  The frozen-set check removed -> RED."""
    rg = Rig()
    extra = next(n for n, _ in rg.m.named_parameters() if n.startswith("core.encoder."))
    dict(rg.m.named_parameters())[extra].requires_grad_(True)
    try:
        rg.step(rg.lab(rg.terms("spread")), backward=False)
    except rg.TR.RlTrainError:
        return []
    return ["a micro-step ran with a non-gen tensor trainable"]


def check_legal_stamp() -> list:
    """Without ``model._r8_legal_row = True`` the micro-step must refuse.  The stamp check removed -> RED."""
    rg = Rig()
    rg.m._r8_legal_row = False
    try:
        rg.step(rg.lab(rg.terms("spread")), backward=False)
    except rg.TR.RlTrainError:
        return []
    return ["a micro-step ran without the LEGAL stamp"]


CHECKS = {"unlabelled": check_unlabelled_neutral, "sha": check_sha_refusal, "row9": check_row9_bar, "frozen": check_frozen_set, "legal": check_legal_stamp}

MOD = "tanitad.refs.refcv10_rl_train"
MOD_PATH = "tanitad/refs/refcv10_rl_train.py"
MUT_MASK = {"module": MOD, "path": MOD_PATH, "old": "    terms[neutral] = 1.0\n", "new": "    pass\n"}
MUT_SHA = {"module": MOD, "path": MOD_PATH, "old": "    if got != want.lower():\n", "new": "    if False:\n"}
MUT_BAR = {"module": MOD, "path": MOD_PATH, "old": "    bar = pdms_b.clone()\n", "new": "    bar = pdms_h.clone()\n"}
MUT_FROZEN = {"module": MOD, "path": MOD_PATH, "old": "    bad = RL.check_trainable(RL.trainable_names(model), model)\n", "new": "    bad = []\n"}
MUT_LEGAL = {"module": MOD, "path": MOD_PATH, "old": 'getattr(model, "_r8_legal_row", False) is not True', "new": "False"}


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
    for ms in spec["mutations"]:
        _install_mutant(ms["module"], STACK / ms["path"], ms["old"], ms["new"])
    print("RESULT:" + json.dumps(CHECKS[spec["check"]]()))


def _run(check: str, mutations: list) -> list:
    _pp = [str(STACK), str(STACK / "scripts"), str(STACK / "tests")] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONPATH=os.pathsep.join(_pp))
    p = subprocess.run([sys.executable, str(Path(__file__).resolve()), json.dumps({"check": check, "mutations": mutations})],
                       capture_output=True, text=True, env=env, timeout=900, encoding="utf-8", errors="replace")
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT:")]
    assert lines, f"the mutation runner printed no RESULT (rc {p.returncode}):\n{p.stderr[-3000:]}"
    return json.loads(lines[-1][len("RESULT:"):])


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# fixtures                                                                                                                                    #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def rig():
    return Rig()


@pytest.fixture()
def fresh(rig):
    rig.restore()
    yield rig
    rig.restore()


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 1. the layout                                                                                                                              #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_the_102_plan_layout_is_pinned_count_and_order():
    from tanitad.refs import refcv10_rl_train as TR
    assert TR.PLAN_NAMES == ("chains", "a1xc", "human", "bar")
    lay = TR.plan_layout(20, 4)
    assert lay.n == 102
    assert [nm for nm, _ in lay.blocks] == ["chains", "a1xc", "human", "bar"]
    assert lay.as_dict() == {"chains": (0, 80), "a1xc": (80, 100), "human": (100, 101), "bar": (101, 102), "n": 102}
    prod = TR.RlTrainConfig(w_rl=1.0, kl_beta=0.04, gamma=0.8, dose="D1", groups=4, k_top=16, k_rand=4, accum=4, grad_clip=2.0, seed=0, batch=16)
    assert prod.layout == lay and prod.n_cand == 20
    assert TR.plan_layout(K, G).n == N_PLANS == 22
    assert (TR.POOL_N, TR.HOLD_N_LOGS, TR.ROW9_N) == (91042, 108, 410)
    assert TR.ROW9_LIST_SHA256 == "750b01b42e7a339a22d24cf615539b00e0fffea1071880b2559fbd5598bbd0a8"


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 2. the micro-step end to end                                                                                                               #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_micro_step_runs_end_to_end_calls_the_landed_loss_and_lays_the_plans_out_in_layout_order(fresh, monkeypatch):
    rg = fresh
    calls = []
    real = rg.LS.r10rl_loss

    def spy(*a, **kw):
        calls.append(kw)
        return real(*a, **kw)
    monkeypatch.setattr(rg.LS, "r10rl_loss", spy)
    lab = rg.lab(rg.terms("spread"), human=torch.full((B,), 0.4))
    st, out = rg.step(lab, idx=3)
    assert len(calls) == 1 and calls[0]["w_rl"] == 1.0 and calls[0]["beta"] == 0.04 and calls[0]["gamma"] == 0.8
    assert out["live"] and out["n_labelled"] == B and out["n_unlabelled"] == 0
    assert float(out["total"].detach()) == float((out["rl_term"] + out["kl_term"]).detach()) and bool(torch.isfinite(out["total"]))
    gr = rg.grads()                                                              # backward ran: every gen tensor moved, nothing else
    assert [n for n in rg.gen if not gr[n] > 0.0] == [] and [n for n, v in gr.items() if v != 0.0 and n not in set(rg.gen)] == []
    kn = lab.calls[0]
    assert kn.shape == (B, N_PLANS, 8, 2) and kn.dtype == np.float64
    prop = rg.TR.propose(rg.m, rg.state(lab), rg.out, rg.inputs, rg.metas, 3)
    lay = rg.tc.layout
    assert np.array_equal(kn, prop.knots)                                        # deterministic in (seed, micro-step)
    assert np.array_equal(kn[:, lay.sl("chains")], prop.rec.fan.float().numpy().astype(np.float64))
    for i in range(B):
        assert np.array_equal(kn[i, lay.sl("a1xc")], prop.ref_rec.fan[i, prop.cand[i]].float().numpy().astype(np.float64))
        assert np.array_equal(kn[i, K * G + K], rg.human[TOKENS[i]]) and np.array_equal(kn[i, K * G + K + 1], rg.human[TOKENS[i]])
    assert prop.cand.shape == (B, K) and all(len(set(r)) == K for r in prop.cand)
    other = rg.TR.propose(rg.m, rg.state(lab), rg.out, rg.inputs, rg.metas, 4)
    assert not np.array_equal(other.knots[:, :K * G], kn[:, :K * G]) and np.array_equal(other.knots[:, K * G:K * G + K], kn[:, K * G:K * G + K])


def test_the_candidate_draw_is_stage_zeros_own_hash():
    import r10rl_probe
    from tanitad.refs import refcv10_rl_train as TR
    assert TR._tok_hash("tokA", "r10rl-cand", 0) == r10rl_probe.tok_hash("tokA", "r10rl-cand", 0)


def test_a_row9_clip_scores_a1xcs_pick_in_the_bar_slot_and_its_bar_is_the_picks_pdms(fresh):
    rg = fresh
    row9 = rg.TR.Row9(frozenset({TOKENS[1]}), {TOKENS[1]: np.cumsum(np.ones((8, 2)), 0)})
    lab = rg.lab(rg.terms("spread"), human=torch.tensor([0.5, 0.0, 0.5]), bar=torch.tensor([0.5, 0.8, 0.5]))
    _st, out = rg.step(lab, row9=row9, backward=False)
    kn = lab.calls[0]
    assert np.array_equal(kn[1, -1], np.cumsum(np.ones((8, 2)), 0)) and np.array_equal(kn[1, -2], rg.human[TOKENS[1]])
    assert np.array_equal(kn[0, -1], rg.human[TOKENS[0]])
    assert [round(float(x), 6) for x in out["reward_bar"]] == [0.5, 0.8, 0.5] and out["n_row9"] == 1
    assert check_row9_bar() == []


def test_a_human_plan_scored_twice_to_two_values_is_a_build_failure(fresh):
    rg = fresh
    with pytest.raises(rg.TR.RlHalt) as ei:
        rg.step(rg.lab(rg.terms("spread"), human=torch.tensor([0.5, 0.5, 0.5]), bar=torch.tensor([0.5, 0.6, 0.5])), backward=False)
    assert ei.value.rule == "FAIL-BUILD"


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 3. the unlabelled-clip mask                                                                                                                #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_an_all_masked_batch_gives_a_gen_gradient_of_exactly_zero_and_a_labelled_batch_does_not(fresh):
    rg = fresh
    zeros = np.zeros((B, N_PLANS, 5), np.float32)
    _st, out = rg.step(Scripted(N_PLANS, lambda _k: zeros, mask=[0, 0, 0]))
    assert out["live"] is False and out["n_labelled"] == 0 and not out["total"].requires_grad
    gr = rg.grads()
    assert len(rg.gen) > 0 and [n for n in rg.gen if gr[n] != 0.0] == [] and all(v == 0.0 for v in gr.values())
    rg.zero()
    _st, ctl = rg.step(rg.lab(rg.terms("spread")))                               # the control: the same pipeline, labelled
    assert ctl["live"] and all(rg.grads()[n] > 0.0 for n in rg.gen)


def test_the_real_synthetic_labeller_with_no_labels_gives_an_all_masked_micro_step(fresh, monkeypatch):
    rg = fresh
    from tanitad.refs import refcv10_labeller as L
    monkeypatch.setenv(L.MUTATE_ENV, "no_labels")
    lb = L.OnlineLabeller(backend="synthetic", workers=2, n_cand=rg.tc.layout.n)
    st, out = rg.step(lb)
    assert out["n_labelled"] == 0 and out["live"] is False and all(v == 0.0 for v in rg.grads().values())
    assert st.pipe.tot_missing == B
    lb.close()
    monkeypatch.delenv(L.MUTATE_ENV)
    rg.zero()
    lb2 = L.OnlineLabeller(backend="synthetic", workers=2, n_cand=rg.tc.layout.n)    # the control: the same labeller, nothing mutated, labels everything
    st2, out2 = rg.step(lb2)
    assert out2["n_labelled"] == B and out2["live"] and sum(rg.grads().values()) > 0.0
    lb2.close()


def test_an_unlabelled_clip_never_gets_advantage_minus_one_and_the_raw_zeros_would(fresh):
    rg = fresh
    assert check_unlabelled_neutral() == []                                      # the same check the mutation test turns RED
    # the hop is real: the LANDED loss on the labeller's raw zeros gives that clip advantage -1 everywhere
    terms = rg.terms("spread")
    terms[1] = 0.0
    prop = rg.TR.propose(rg.m, rg.state(rg.lab(rg.terms("spread"))), rg.out, rg.inputs, rg.metas, 0)
    raw = rg.LS.r10rl_loss(rg.dec, rg.inputs, prop.layout, prop.rec, rg.tc.dose_obj, terms=terms, terms_base=torch.ones(B, K, 5), reward_bar=torch.zeros(B),
                           ref_rec=prop.ref_rec)
    assert bool((raw["advantage"][1] == -1.0).all())


def test_a_partly_labelled_batch_takes_the_rl_mean_over_the_labelled_clips_and_leaves_their_kl_out(fresh):
    rg = fresh
    rg.perturb()                                                                 # KL > 0
    ct = rg.terms("spread", seed=2)
    ct[1] = 1.0                                                                  # clip 1 neutral in BOTH runs
    full_lab = rg.lab(ct)
    _s, full = rg.step(full_lab, idx=2, backward=False)
    arr = rg.labels(ct)
    arr[1] = 0.0
    part_lab = Scripted(N_PLANS, lambda _k: arr, mask=[1, 0, 1])
    _s, part = rg.step(part_lab, idx=2, backward=False)
    assert abs(float(part["rl"]) - float(full["rl"]) * 1.5) < 1e-6 * max(1.0, abs(float(full["rl"]))) and float(part["rl"]) != 0.0
    prop = rg.TR.propose(rg.m, rg.state(full_lab), rg.out, rg.inputs, rg.metas, 2)
    klb = rg.LS.kl_to_reference(rg.dec, rg.inputs, prop.ref_rec, rg.tc.dose_obj)["kl_b"]
    assert float(klb.min()) > 0.0 and abs(float(part["kl"]) - float(klb[[0, 2]].mean())) < 1e-7
    assert abs(float(part["total"]) - (float(part["rl_term"]) + float(part["kl_term"]))) < 1e-5 * max(1.0, abs(float(part["total"])))
    assert part["n_labelled"] == 2 and part["n_unlabelled"] == 1 and 0.0 < part["frac_admitted"] <= 1.0


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 4. the readers                                                                                                                             #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def _w(path, obj):
    Path(path).write_text(json.dumps(obj), encoding="utf-8")
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_a_pool_list_whose_sha256_differs_from_the_pinned_one_is_refused(tmp_path):
    from tanitad.refs import refcv10_rl_train as TR
    toks = ["a", "b", "c", "d"]
    sha = _w(tmp_path / "pool.json", {"tokens": toks})
    spec = TR.read_pool(tmp_path / "pool.json", sha, n_expected=4)               # the control: the right sha reads
    assert spec.tokens == tuple(toks) and spec.sorted_sha256 == TR.sorted_tokens_sha256(toks) and "a" in spec and len(spec) == 4
    with pytest.raises(TR.RlInputError, match="sha256"):
        TR.read_pool(tmp_path / "pool.json", "0" * 64, n_expected=4)
    with pytest.raises(TR.RlInputError, match="pinned"):
        TR.read_pool(tmp_path / "pool.json", "", n_expected=4)
    with pytest.raises(TR.RlInputError, match="holds 4"):
        TR.read_pool(tmp_path / "pool.json", sha, n_expected=5)                  # the count
    with pytest.raises(TR.RlInputError, match="sorted-token"):
        TR.read_pool(tmp_path / "pool.json", sha, n_expected=4, sorted_sha256="1" * 64)
    assert TR.read_pool(tmp_path / "pool.json", sha, n_expected=4, sorted_sha256=spec.sorted_sha256).tokens == spec.tokens
    sha2 = _w(tmp_path / "dup.json", {"tokens": ["a", "a", "b", "c"]})
    with pytest.raises(TR.RlInputError, match="duplicate"):
        TR.read_pool(tmp_path / "dup.json", sha2, n_expected=4)
    sha3 = _w(tmp_path / "lie.json", {"tokens": toks, "sha256_sorted_tokens": "2" * 64})
    with pytest.raises(TR.RlInputError, match="sha256_sorted_tokens"):
        TR.read_pool(tmp_path / "lie.json", sha3, n_expected=4)
    assert check_sha_refusal() == []


def test_the_hold_human_and_row9_readers_refuse_a_wrong_sha256_and_every_disagreement(tmp_path):
    from tanitad.refs import refcv10_rl_train as TR
    toks = ["a", "b", "c", "d"]
    pool = TR.read_pool(tmp_path / "p.json", _w(tmp_path / "p.json", {"tokens": toks}), n_expected=4)
    # hold
    (tmp_path / "hold.txt").write_text("logH1\nlogH2\n", encoding="utf-8")
    hs = TR.sha256_file(tmp_path / "hold.txt")
    assert TR.read_hold(tmp_path / "hold.txt", hs, n_expected=2) == frozenset({"logH1", "logH2"})
    with pytest.raises(TR.RlInputError):
        TR.read_hold(tmp_path / "hold.txt", "3" * 64, n_expected=2)
    with pytest.raises(TR.RlInputError, match="holds 2"):
        TR.read_hold(tmp_path / "hold.txt", hs, n_expected=108)
    # human
    plan = [[float(i), 0.0] for i in range(8)]
    hsha = _w(tmp_path / "h.json", {t: plan for t in toks})
    h = TR.read_human(tmp_path / "h.json", hsha, pool)
    assert set(h) == set(toks) and h["a"].shape == (8, 2) and h["a"].dtype == np.float64
    with pytest.raises(TR.RlInputError):
        TR.read_human(tmp_path / "h.json", "4" * 64, pool)
    sh2 = _w(tmp_path / "h2.json", {t: plan for t in toks[:3]})
    with pytest.raises(TR.RlInputError, match="no human plan"):
        TR.read_human(tmp_path / "h2.json", sh2, pool)
    sh3 = _w(tmp_path / "h3.json", {**{t: plan for t in toks}, "a": [[0.0, float("nan")]] * 8})
    with pytest.raises(TR.RlInputError):
        TR.read_human(tmp_path / "h3.json", sh3, pool)
    # row 9
    lsha = _w(tmp_path / "r9.json", ["b", "c"])
    ksha = _w(tmp_path / "r9k.json", {"b": plan, "c": plan})
    r9 = TR.read_row9(tmp_path / "r9.json", tmp_path / "r9k.json", ksha, pool, list_sha256=lsha, n_expected=2)
    assert r9.tokens == frozenset({"b", "c"}) and set(r9.knots) == {"b", "c"}
    with pytest.raises(TR.RlInputError, match="row-9 list"):
        TR.read_row9(tmp_path / "r9.json", tmp_path / "r9k.json", ksha, pool, n_expected=2)           # the DEFAULT pin is the row-9 literal: this list is not it
    with pytest.raises(TR.RlInputError, match="row-9 pick knots"):
        TR.read_row9(tmp_path / "r9.json", tmp_path / "r9k.json", "5" * 64, pool, list_sha256=lsha, n_expected=2)
    with pytest.raises(TR.RlInputError, match="names 3"):
        TR.read_row9(tmp_path / "r9.json", tmp_path / "r9k.json", ksha, pool, list_sha256=lsha, n_expected=3)
    k2 = _w(tmp_path / "r9k2.json", {"b": plan})
    with pytest.raises(TR.RlInputError, match="keys differ"):
        TR.read_row9(tmp_path / "r9.json", tmp_path / "r9k2.json", k2, pool, list_sha256=lsha, n_expected=2)
    l3 = _w(tmp_path / "r93.json", ["b", "zzz"])
    with pytest.raises(TR.RlInputError, match="not in the pool"):
        TR.read_row9(tmp_path / "r93.json", tmp_path / "r9k.json", ksha, pool, list_sha256=l3, n_expected=2)


def test_pool_restriction_and_the_hold_guard_refuse(tmp_path):
    from tanitad.refs import refcv10_rl_train as TR
    pool = TR.read_pool(tmp_path / "p.json", _w(tmp_path / "p.json", {"tokens": ["a", "b", "c"]}), n_expected=3)
    assert TR.pool_dataset_indices(["z", "a", "y", "b", "c"], pool) == [1, 3, 4]
    with pytest.raises(TR.RlInputError):
        TR.pool_dataset_indices(["a", "b"], pool)                                # a pool token the dataset lacks
    with pytest.raises(TR.RlInputError):
        TR.pool_dataset_indices(["a", "b", "c", "c"], pool)                      # a dataset row twice
    t2l = {"a": "log1", "b": "logH", "c": "log2"}
    TR.check_batch_tokens(["a", "c"], pool, t2l, frozenset({"logH"}))
    with pytest.raises(TR.RlTrainError, match="RL-HOLD"):
        TR.check_batch_tokens(["a", "b"], pool, t2l, frozenset({"logH"}))
    with pytest.raises(TR.RlTrainError, match="not in the pool"):
        TR.check_batch_tokens(["a", "q"], pool, t2l, frozenset({"logH"}))


def test_the_config_refuses_undeclared_attributes_absent_dests_and_a_switched_off_halt():
    from tanitad.refs import refcv10_rl_train as TR
    import argparse
    kw = dict(w_rl=1.0, kl_beta=0.04, gamma=0.8, dose="D1", groups=4, k_top=16, k_rand=4, accum=4, grad_clip=2.0, seed=0, batch=16, halt_k1=2.0, halt_k2=0.05, veto_only=False)
    c = TR.RlTrainConfig(**kw)
    with pytest.raises(Exception):
        c.w_rl = 2.0
    with pytest.raises(Exception):
        c.undeclared = 1                                                         # G-HYG: no undeclared attribute
    assert c.validate_for_launch() is c and c.dose_obj.name == "D1"
    for bad in ({"halt_k1": 0.0}, {"halt_k2": None}, {"w_rl": 0.0}):
        with pytest.raises(TR.RlInputError):
            TR.RlTrainConfig(**{**kw, **bad}).validate_for_launch()
    TR.RlTrainConfig(**{**kw, "w_rl": 0.0, "halt_k1": 1.0}).validate_for_launch(pilot=False)         # the A1X-C control arm
    for bad in ({"dose": "D9"}, {"gamma": 0.0}, {"groups": 1}, {"grad_clip": 0.0}, {"kl_beta": -1.0}):
        with pytest.raises(TR.RlInputError):
            TR.RlTrainConfig(**{**kw, **bad})
    ns = argparse.Namespace(**{d: kw[f] for f, d in TR._ARGS.items()})
    assert TR.RlTrainConfig.from_args(ns) == c
    del ns.r10_rl_kl_beta
    with pytest.raises(TR.RlInputError, match="r10_rl_kl_beta"):
        TR.RlTrainConfig.from_args(ns)


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 5. preconditions                                                                                                                           #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_the_legal_stamp_the_frozen_set_and_eval_mode_are_required(fresh):
    rg = fresh
    assert check_legal_stamp() == [] and check_frozen_set() == []
    with pytest.raises(rg.TR.RlTrainError, match="train mode"):
        rg.m.train(True)
        try:
            rg.TR.capture_forward(rg.m, lambda: None)
        finally:
            rg.m.eval()
    with pytest.raises(rg.TR.RlTrainError, match="human plan"):
        st = rg.state(rg.lab(rg.terms("spread")))
        st.human = {}
        rg.TR.propose(rg.m, st, rg.out, rg.inputs, rg.metas, 0)
    with pytest.raises(rg.TR.RlTrainError, match="sel_score_v3"):
        rg.TR.propose(rg.m, rg.state(rg.lab(rg.terms("spread"))), {}, rg.inputs, rg.metas, 0)


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 6. the pipe                                                                                                                                #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_the_pipe_has_one_micro_step_in_flight_pins_n_cand_and_stops_on_two_percent_missing(fresh):
    rg = fresh
    TR = rg.TR
    arr = rg.labels(rg.terms("spread"))
    st = rg.state(Scripted(N_PLANS, lambda _k: arr))
    prop = TR.propose(rg.m, st, rg.out, rg.inputs, rg.metas, 0)
    assert st.pipe.collect() is None and not st.pipe.in_flight
    st.pipe.submit(prop)
    with pytest.raises(TR.RlTrainError, match="in flight"):
        st.pipe.submit(prop)
    labels, mask, info = st.pipe.collect()
    assert labels.shape == (B, N_PLANS, 5) and mask.tolist() == [1.0] * B and "collect_wait_s" in info and "label_total_s" in info
    # n_cand pinned: 0 (pin-on-first-fan) and a wrong size are refused
    from tanitad.refs import refcv10_labeller as L
    with pytest.raises(TR.RlTrainError, match="n_cand"):
        TR.RlLabelPipe(L.OnlineLabeller(backend="synthetic", workers=1, n_cand=0), rg.tc.layout)
    assert TR.make_labeller(rg.tc, backend="synthetic", workers=1).n_cand == N_PLANS
    # 2 % missing after >= 200 sets: a missing parts file is not rate-guarded by the labeller itself, the pipe does it
    pipe = TR.RlLabelPipe(Scripted(N_PLANS, lambda _k: arr, mask=[1, 0, 1]), rg.tc.layout, min_sets=6)
    pipe.submit(prop)
    pipe.collect()                                                               # 3 sets, 1 missing: below min_sets, silent
    pipe.submit(prop)
    with pytest.raises(TR.RlHalt) as ei:
        pipe.collect()                                                           # 6 sets, 2 missing = 33 % > 2 %
    assert ei.value.rule == "LABELS"
    ok = TR.RlLabelPipe(Scripted(N_PLANS, lambda _k: arr, mask=[1, 1, 1]), rg.tc.layout, min_sets=3)
    ok.submit(prop)
    ok.collect()                                                                 # the control: nothing missing never fires
    for p_ in (pipe, ok):
        p_.close()


def test_a_stale_label_fan_is_refused_as_fail_build(fresh, monkeypatch):
    rg = fresh
    from tanitad.refs import refcv10_labeller as L
    monkeypatch.setenv(L.MUTATE_ENV, "stale")
    lb = L.OnlineLabeller(backend="synthetic", workers=2, n_cand=rg.tc.layout.n)
    st = rg.state(lb)
    p0 = rg.TR.propose(rg.m, st, rg.out, rg.inputs, rg.metas, 0)
    st.pipe.submit(p0)
    st.pipe.collect()                                                            # the first call has no previous fan to mislabel
    p1 = rg.TR.propose(rg.m, st, rg.out, rg.inputs, rg.metas, 1)
    st.pipe.submit(p1)
    with pytest.raises(rg.TR.RlHalt) as ei:
        st.pipe.collect()
    assert ei.value.rule == "FAIL-BUILD"
    lb.close()


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 7. PREREG sec. 8 controls 1-5, THROUGH the micro-step                                                                                       #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def _rl_grads(rg, out):
    rg.zero()
    out["rl"].backward(retain_graph=True)
    return rg.grads()


def test_control1_zero_reward_veto_off_gives_exactly_zero_on_every_gen_tensor_and_a_spread_of_rewards_does_not(fresh):
    rg = fresh
    _s, out = rg.step(rg.lab(rg.terms("zero")), backward=False, loss_kw={"veto": False})
    gr = _rl_grads(rg, out)
    assert len(rg.gen) == 27 and [n for n in rg.gen if gr[n] != 0.0] == [] and float(out["rl"]) == 0.0
    rg.zero()
    out["total"].backward(retain_graph=True)                                      # the KL at the start is 0 too
    assert [n for n in rg.gen if rg.grads()[n] != 0.0] == []
    _s, ctl = rg.step(rg.lab(rg.terms("spread")), backward=False, loss_kw={"veto": False})
    assert [n for n in rg.gen if not _rl_grads(rg, ctl)[n] > 0.0] == []


def test_control2_zero_reward_veto_on_is_not_zero_and_is_logged_as_veto_only(fresh):
    rg = fresh
    _s, out = rg.step(rg.lab(rg.terms("ttc0")), backward=False)
    assert out["veto_only"] is True and out["frac_veto"] == 1.0 and out["frac_positive"] == 0.0
    assert [n for n in rg.gen if not _rl_grads(rg, out)[n] > 0.0] == []
    _s, spread = rg.step(rg.lab(rg.terms("spread")), backward=False)
    assert spread["veto_only"] is False


def test_control3_bar_above_every_reward_veto_off_is_exactly_zero(fresh):
    rg = fresh
    terms = rg.terms("spread", seed=1)
    above = rg.lab(terms, human=torch.ones(B))                                   # the human plan scores PDMS 1.0: no sample (PDMS < 1) reaches it
    _s, out = rg.step(above, backward=False, loss_kw={"veto": False})
    assert out["frac_admitted_bar"] == 0.0 and out["frac_nonzero"] == 0.0 and float(out["reward"].max()) < 1.0 - 1e-6
    assert [n for n in rg.gen if _rl_grads(rg, out)[n] != 0.0] == [] and float(out["rl"]) == 0.0
    _s, ctl = rg.step(rg.lab(terms, human=torch.zeros(B)), backward=False, loss_kw={"veto": False})     # the control: the same rewards, the bar below
    assert ctl["frac_nonzero"] > 0.0 and float(ctl["rl"]) != 0.0


def test_control4_bar_below_every_reward_is_bit_identical_to_the_loss_without_the_bar(fresh):
    rg = fresh
    terms = rg.terms("spread", seed=2)
    lab = rg.lab(terms, human=torch.zeros(B))                                    # the human plan scores PDMS 0: every sample is above it
    rg.zero()
    _s, a = rg.step(lab, idx=5, loss_kw={"use_bar": True})
    ga = {n: p.grad.clone() for n, p in rg.m.named_parameters() if p.grad is not None}
    rg.zero()
    _s, b_ = rg.step(lab, idx=5, loss_kw={"use_bar": False})
    gb = {n: p.grad.clone() for n, p in rg.m.named_parameters() if p.grad is not None}
    assert torch.equal(a["total"], b_["total"]) and torch.equal(a["rl"], b_["rl"]) and torch.equal(a["advantage"], b_["advantage"])
    assert set(ga) == set(gb) == set(rg.gen) and all(torch.equal(ga[n], gb[n]) for n in ga)
    assert any(float(v.abs().sum()) > 0.0 for v in ga.values())                  # not an identity of zeros


def test_control5_a_middle_bar_admits_a_share_strictly_between_zero_and_one(fresh):
    rg = fresh
    terms = rg.terms("spread", seed=3)
    rew = rg.LS.rewards_from_terms(terms)
    mid = torch.quantile(rew.reshape(B, -1), 0.7, dim=1)                         # a human plan whose PDMS admits only the top ~30 % of each clip's samples
    _s, out = rg.step(rg.lab(terms, human=mid), backward=False, loss_kw={"veto": False})
    assert 0.0 < out["frac_admitted_bar"] < 1.0 and 0.0 < out["frac_admitted"] < 1.0
    _s, lo = rg.step(rg.lab(terms, human=torch.zeros(B)), backward=False, loss_kw={"veto": False})
    assert float(lo["rl"]) != float(out["rl"])                                   # the bar changes the loss, it is not a switch


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# 8. mutations                                                                                                                               #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("check,mut", [("unlabelled", MUT_MASK), ("sha", MUT_SHA), ("row9", MUT_BAR), ("frozen", MUT_FROZEN), ("legal", MUT_LEGAL)],
                         ids=["mask_removed", "sha_check_removed", "row9_bar_ignored", "frozen_check_removed", "legal_stamp_check_removed"])
def test_mutation_makes_the_check_go_red_and_the_unmutated_control_stays_green(check, mut):
    red = _run(check, [mut])
    assert red != [], f"the mutated tree PASSED {check}: the check cannot see this defect"
    assert _run(check, []) == []                                                 # the control: the same subprocess, no mutation


if __name__ == "__main__":
    _main(json.loads(sys.argv[1]))
