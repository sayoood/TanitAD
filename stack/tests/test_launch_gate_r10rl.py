"""R10-RL WP-B4: the launch-gate profile `r10rl` -- argv rules, open items, G-LIVE (declared terms, the pure judge and the DELIBERATE-REGRESSION arms), G-CKPT judge, G-EVAL replay / isolation,
G-DVB reads.  CPU; the arms run on the REAL tiny refcv8-type rig of `test_refcv10_rl_train.py` with a scripted labeller (the gate's own observer installed on the real update loop).  RUN AS A WHOLE FILE.

What is proven, each with its control:
  (a) the committed `nt-r10rl-s0.argv.json` (its @@FILL markers filled with stand-ins) is accepted; every required flag / value removed or drifted is refused BY NAME; every forbidden lever is refused;
  (b) each open item keeps a token from PASS and is closed only by its own pin; the K12 pin becomes two required values;
  (c) G-LIVE: `declared_terms` under `--r10-rl` is the RL set (not the planner's); the pure judge is GREEN on a real tiny-rig run and RED on every mutated field;
  (d) the TWELVE regression arms of WPB_TRAINER_PLAN sec. 4 each turn the gate RED (argv arms at the argv, build arms at G-DVB / G-EVAL, smoke arms at G-LIVE / G-CKPT), the unmutated control GREEN;
  (e) reachability pins: the observed hooks and the lever-attach needles exist in the trainer source.
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_gate as LG  # noqa: E402

ARGV_PATH = STACK / "ops/runs.d/nt-r10rl-s0.argv.json"
TAU = STACK / "tanitad/configs/refcv8_nav_compliance_tau_train4572.json"
ACK_PMAP = [("/home/nvidia/r8ns/nt/inputs", str(STACK / "tanitad/configs/refcv8_nt"))]
PROF = LG.PROFILES["r10rl"]


def raw_argv() -> list:
    return list(json.loads(ARGV_PATH.read_text(encoding="utf-8"))["argv"])


def filled() -> list:
    """The committed argv with every @@FILL marker replaced by a well-formed STAND-IN (tests only; the real values are Thor's)."""
    a = raw_argv()
    hexlen = {h: n for _p, h, n in LG.R10RL_FILE_PAIRS}
    for i, t in enumerate(a):
        if "@@FILL" not in t:
            continue
        f = a[i - 1]
        if f in hexlen:
            a[i] = ("a" if hexlen[f] == 64 else "b") * hexlen[f]
        elif f == "--halt-k1":
            a[i] = "1.0" if LG._R10RL_HALT[0] is None else str(LG._R10RL_HALT[0])   # once R10RL-K12 is closed the gate REQUIRES the pinned literal
        elif f == "--halt-k2":
            a[i] = "0.1" if LG._R10RL_HALT[1] is None else str(LG._R10RL_HALT[1])
        else:
            a[i] = "/standin/" + f.strip("-")
    return a


def rules(argv, prof=None) -> list:
    return LG.profile_argv_rules(prof or PROF, argv, {"nav_tau_record": str(TAU)}, ACK_PMAP)[0]


def drop(argv, flag) -> list:
    return LG.set_flag(argv, flag, None)


def setv(argv, flag, v) -> list:
    return LG.set_flag(argv, flag, [v])


def has_reason(rs, *needles) -> bool:
    return any(all(n in r for n in needles) for r in rs)


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# (a) argv                                                                                                                                   #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_the_committed_argv_carries_markers_and_the_gate_refuses_it_until_filled():
    rs = rules(raw_argv())
    assert has_reason(rs, "FILL-PLACEHOLDER")
    # nothing else is wrong with it: a REQUIRED value may only be reported where the committed argv holds that value's own @@FILL marker
    # (R10RL-K12 closed 2026-12-16: --halt-k1/--halt-k2 are required literals now, and the committed argv carries their markers)
    other = [r for r in rs if ("requires" in r or "REQUIRED" in r) and not re.search(r"and the argv has \['@@FILL:[a-z0-9_]+@@'\]$", r)]
    assert other == [], other
    if None not in LG._R10RL_HALT:
        assert has_reason(rs, "--halt-k1", str(LG._R10RL_HALT[0]), "REQUIRED", "@@FILL:halt_k1@@")
        assert has_reason(rs, "--halt-k2", str(LG._R10RL_HALT[1]), "REQUIRED", "@@FILL:halt_k2@@")


def test_the_filled_argv_is_accepted():
    assert rules(filled()) == []


def test_every_marker_is_a_thor_fact_not_an_invented_value():
    marks = [t for t in raw_argv() if "@@FILL" in t]
    assert len(marks) == len(set(marks)) == 20 and all(re.fullmatch(r"@@FILL:[a-z0-9_]+@@", t) for t in marks)
    a = raw_argv()
    assert a[a.index("--r10-rl-row9-sha256") + 1] == LG.R10RL_ROW9_SHA256                    # the ONE hash that is a repo constant
    assert not re.search(r"[0-9a-f]{32}", " ".join(t for t in a if t not in (LG.R10RL_ROW9_SHA256, "65bf1f62461913d05732944d51ba13c2", "6b5c7f207cffc3b7eb3cd527fd433599",
                                                                              "4b5b1aee2be780026c3df58ffc7924f8220459e4d9aa603ef801d76d8af95652")))


@pytest.mark.parametrize("flag", sorted(set(PROF["required_flags"]) - {"--init-from"}))
def test_every_required_flag_removed_is_refused_by_name(flag):
    rs = rules(drop(filled(), flag))
    assert has_reason(rs, flag) or has_reason(rs, "requires", flag), (flag, rs[:3])


@pytest.mark.parametrize("flag", sorted(LG.R10RL_VALUES))
def test_every_required_value_drifted_is_refused_by_name(flag):
    a = filled()
    v = a[a.index(flag) + 1]
    bad = v + "9" if not v.isalpha() else "D9"
    rs = rules(setv(a, flag, bad))
    assert has_reason(rs, flag), (flag, rs[:3])


@pytest.mark.parametrize("flag,val", [("--init-from", "/x/ckpt.pt"), ("--grad-share-every", "50"), ("--grad-share-terms", "tac_v6"), ("--grad-share-at", "10"), ("--conflict-every", "50")]
                         + [(f, "1") for f in LG.R10RL_OFF_FLAGS])
def test_every_forbidden_lever_is_refused_by_name(flag, val):
    rs = rules(filled() + [flag, val])
    assert has_reason(rs, flag, "must be OFF"), (flag, rs[:3])


def test_a_compiled_trunk_is_refused_by_name():
    """D-R10RL-KTRL-DVB-1: the deployed trunk is eager; the compiled one broke KT-RL's bit identity on Thor."""
    assert "--trunk-compile" not in filled()
    rs = rules(filled() + ["--trunk-compile"])
    assert has_reason(rs, "--trunk-compile", "must be OFF"), rs[:3]


def test_the_synthetic_labeller_is_never_a_launch():
    rs = rules(setv(filled(), "--r10-label-backend", "synthetic"))
    assert has_reason(rs, "--r10-label-backend", "REFUSED")


def test_wrong_run_directory_and_bad_hash_forms_and_save_every():
    assert has_reason(rules(setv(filled(), "--out", "/x/nt-r10scr-s0")), "--out")
    assert has_reason(rules(setv(filled(), "--r10-rl-pool-sha256", "abc")), "--r10-rl-pool-sha256", "64")
    assert has_reason(rules(setv(filled(), "--r10-rl-init-md5", "a" * 64)), "--r10-rl-init-md5", "32")
    assert has_reason(rules(setv(filled(), "--save-every", "0")), "--save-every")
    assert rules(setv(filled(), "--out", "/x/nt-r10rl-s1")) == []                            # a seed-1 run is allowed by the pattern


# ---- (d) the argv-level regression arms of WPB_TRAINER_PLAN sec. 4 ---------------------------------------------------------------------- #
def test_ARM_2_weight_decay_above_zero_is_refused():
    assert has_reason(rules(setv(filled(), "--weight-decay", "1e-4")), "--weight-decay")
    assert has_reason(rules(drop(filled(), "--weight-decay")), "--weight-decay")


def test_ARM_5_w_r10_rl_absent_or_zero_is_refused():
    assert has_reason(rules(drop(filled(), "--w-r10-rl")), "--w-r10-rl")
    assert has_reason(rules(setv(filled(), "--w-r10-rl", "0.0")), "--w-r10-rl")
    assert has_reason(rules(setv(filled(), "--w-r10-rl", "0.0")), "must be passed with a value > 0") or has_reason(rules(setv(filled(), "--w-r10-rl", "0.0")), "REQUIRED")


@pytest.mark.parametrize("flag", ["--halt-k1", "--halt-k2", "--r10-rl-kl-beta"])
def test_ARM_10_a_halt_literal_or_beta_of_zero_is_refused(flag):
    assert has_reason(rules(setv(filled(), flag, "0")), flag, "> 0")


# ---- (b) open items --------------------------------------------------------------------------------------------------------------------- #
def test_the_registered_profile_has_exactly_the_four_open_items():
    assert [i["id"] for i in PROF["open_items"]] == [i for i in ("R10RL-PREREG", "R10RL-COST", "R10RL-K12", "R10RL-KTRL")
                                                    if i in {x["id"] for x in PROF["open_items"]}]
    ids = {i["id"] for i in PROF["open_items"]}
    reg = {"R10RL-PREREG": LG._R10RL_PREREG_BLOB, "R10RL-COST": LG._R10RL_COST_CAP, "R10RL-K12": None if None in LG._R10RL_HALT else 1, "R10RL-KTRL": LG._R10RL_KTRL_SHA256}
    assert ids == {k for k, v in reg.items() if v is None}


def test_each_pin_closes_exactly_its_own_item():
    base = LG._r10rl_profile()
    assert {i["id"] for i in base["open_items"]} == {"R10RL-PREREG", "R10RL-COST", "R10RL-K12", "R10RL-KTRL"}
    for kw, gone in (({"prereg_blob": "1" * 40}, "R10RL-PREREG"), ({"cost_cap": "8.5"}, "R10RL-COST"), ({"halt": ("1.0", "0.1")}, "R10RL-K12"), ({"ktrl": "2" * 64}, "R10RL-KTRL")):
        p = LG._r10rl_profile(**kw)
        assert {i["id"] for i in p["open_items"]} == {"R10RL-PREREG", "R10RL-COST", "R10RL-K12", "R10RL-KTRL"} - {gone}, kw


def test_the_k12_pin_becomes_two_required_values():
    p = LG._r10rl_profile(halt=("1.0", "0.1"))
    assert p["required_values"]["--halt-k1"] == "1.0" and p["required_values"]["--halt-k2"] == "0.1"
    ok = setv(setv(filled(), "--halt-k1", "1.0"), "--halt-k2", "0.1")                         # this profile's own literals, not the shipped pin's
    assert has_reason(rules(setv(ok, "--halt-k1", "2.0"), p), "--halt-k1")
    assert rules(ok, p) == []


# ---- profile shape ----------------------------------------------------------------------------------------------------------------------- #
def test_the_overfit_records_are_dropped_and_not_re_added_by_the_map_head():
    assert "G-MAP-OVERFIT" not in PROF["required_checks"] and "G-BOX-OVERFIT" not in PROF["required_checks"]
    assert all("OVERFIT" not in c for v in PROF["stages"].values() for c in v)
    argv = filled()
    assert LG.hires_on(PROF, argv)                                                          # the 10 cm head IS built (A1X-C's build) ...
    assert "G-MAP-OVERFIT" not in LG.required_checks_of(PROF, argv)                         # ... and does not re-add the record under r10rl
    assert "G-MAP-OVERFIT" in LG.required_checks_of(LG.PROFILES["refcv8-nt-x4c"], argv)      # control: every other profile keeps the re-add
    for c in ("G-HYG", "G-DVB", "G-LIVE", "G-CLOCK", "G-EVAL", "G-CKPT", "G-SUITE"):
        assert c in PROF["required_checks"], c


def test_the_replaced_literals_are_replaced_not_added():
    base = LG.PROFILES["refcv8-nt-x4c"]["required_values"]
    for f in ("--steps", "--warmup", "--ema-decay", "--snapshot-steps"):
        assert PROF["required_values"][f] == LG.R10RL_VALUES[f] != base[f]
    assert "--init-from" not in PROF["required_values"] and "--init-from" not in PROF["required_flags"]
    assert "--grad-share-every" not in PROF["required_values"] and "--grad-share-at" not in PROF["required_values"]
    assert PROF["smoke_steps"] == 3 and PROF["refuse_fill_placeholders"] is True


def test_pinned_constants_equal_the_trainer_modules():
    from tanitad.refs import refcv10_rl_data as RD
    from tanitad.refs import refcv10_rl_train as TR
    assert LG.R10RL_ROW9_SHA256 == TR.ROW9_LIST_SHA256 and LG.R10RL_MAX_MISSING_FRAC == TR.MAX_MISSING_FRAC
    assert tuple(LG.R10RL_CKPT_KEYS) == tuple(RD.CKPT_KEYS)
    for pf, hf, _n in LG.R10RL_FILE_PAIRS:
        assert pf.replace("-", "_")[2:] in TR.PINNED_FILES and TR.PINNED_FILES[pf.replace("-", "_")[2:]] == hf.replace("-", "_")[2:]
    assert len(set(LG.R10RL_ARMS)) == len(LG.R10RL_ARMS) == 13


def test_off_identity_no_other_profile_carries_r10rl():
    assert [n for n, p in LG.PROFILES.items() if p.get("r10rl")] == ["r10rl", "r10rl-veto"]
    for n in ("refcv8-nt-x4c", "r10scr", "r10s3-h"):
        assert LG.r10rl_argv_reasons(LG.PROFILES[n], [])[0] == [] and LG.r10rl_argv_reasons(LG.PROFILES[n], [])[1] == {"on": False}


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# (c) G-LIVE declared terms, eval argv, reachability                                                                                           #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def trainer():
    import refc_v3_train as T
    return T


def test_declared_terms_under_r10_rl_are_the_rl_set_not_the_planners():
    T = trainer()
    args = T.build_parser().parse_args(filled())
    terms, problems = LG.declared_terms(T, args)
    assert problems == [] and [t["id"] for t in terms] == ["r10rl"] and terms[0]["keys"] == list(LG.R10RL_LIVE_KEYS)
    off = T.build_parser().parse_args([a for a in filled() if a not in ("--r10-rl",)][:0] + ["--arm", "hier", "--out", "_x"])
    t0, _p0 = LG.declared_terms(T, off)
    assert t0[0]["id"] == "planner"                                                         # control: OFF is the planner set, untouched
    assert LG.r10rl_absent_terms(off) == [] and LG.r10rl_absent_terms(args)[0]["exact"]


def test_the_eval_argv_removes_every_rl_flag_but_the_split():
    T = trainer()
    from tanitad.refs import refcv10_rl_train as TR
    e = LG.r10rl_eval_argv(filled())
    flags = {f for f, _ in LG.flag_pairs(e)}
    assert "--r10-rl-split" in flags and "--r10-rl" not in flags
    for d in TR.FLAG_DEFAULTS:
        assert "--" + d.replace("_", "-") not in flags, d
    a = T.build_parser().parse_args(e)
    TR.check_flags(a)                                                                       # OFF: no stray RL flag, so the loader's G-DVB sees a plain split build
    assert a.r10_rl is False and a.r10_rl_split is True
    assert len(e) < len(filled())


def test_the_trainer_hooks_the_gate_observes_and_the_attach_needles_exist():
    src = (STACK / "scripts/refc_v3_train.py").read_bytes().decode("utf-8").replace("\r\n", "\n")
    rs, det = LG.lever_attach_reasons(PROF, filled(), src)
    assert rs == [] and all(det["checked"].values()) and set(det["checked"]) == {"--r10-rl", "--r10-rl-split"}
    for old in ("_rldata.launch(", "_rlt.attach(model, args)"):
        assert LG.lever_attach_reasons(PROF, filled(), src.replace(old, "pass  # gone"))[0], old
    assert "_rlt.run(" not in " ".join(PROF["lever_attach_needles"]["--r10-rl"])             # the dispatch calls `_rldata.launch(`, never `_rlt.run(`
    from tanitad.refs import refcv10_rl_train as TR
    for n in ("finish", "propose", "build_optimizer", "_backward", "RlLabelPipe"):
        assert hasattr(TR, n), n


def test_smoke_argv_counts_updates_and_keeps_every_other_literal():
    a, dep = LG.smoke_argv(filled(), 3, 1)
    assert LG.flag_values(a, "--steps") == ["3"] and LG.flag_values(a, "--save-every") == ["1"] and LG.flag_values(a, "--warmup") == ["1"] and not LG.has_flag(a, "--snapshot-steps")
    assert LG.flag_values(a, "--r10-rl-accum") == ["4"] and LG.flag_values(a, "--r10-rl-k-top") == ["16"] and LG.flag_values(a, "--lr") == ["5e-5"]
    T = trainer()
    assert LG.smoke_step_count(T, filled(), 3) == (3, 50)                                    # NOT max(3, 2 x log-every)
    assert LG.smoke_step_count(T, [x for x in filled() if x != "--r10-rl"], 3)[0] == 100     # control: the supervised rule is unchanged


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# (c, d) the tiny-rig runs: the gate's OBSERVER on the real update loop                                                                        #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def rig():
    import test_refcv10_rl_train as T1
    return T1.Rig()


class Smoke:
    """Run the real `refcv10_rl_train.run` (injected batches, scripted labeller) under the gate's observer; the judge's inputs are what `run_smoke` would hand it."""

    def __init__(self, rig, tmp, arm=None, steps=2, mask=None, monkeypatch=None):
        import test_refcv10_rl_run as RUN
        from tanitad.rl import ddv2_refcv10 as V
        self.rig, self.arm, self.steps = rig, arm, steps
        self.env = RUN.Env(rig, rig.TR, steps=steps, halt_k1=1e9, halt_k2=0.99, lr=1e-3, mask=mask)
        self.args = self.env.args
        self.rr = LG.r10rl_new_record()
        self.pat = LG._Patcher()
        self.grads: dict = {}
        orig = torch.optim.AdamW.step
        names = {id(p): n for n, p in rig.m.named_parameters()}
        grads = self.grads

        def step(opt, *a, **k):
            for g in opt.param_groups:
                for p in g["params"]:
                    r = grads.setdefault(names[id(p)], {"numel": p.numel(), "steps": 0, "nz_steps": 0, "nonfinite": False})
                    r["steps"] += 1
                    if p.grad is not None and bool(torch.count_nonzero(p.grad) > 0):
                        r["nz_steps"] += 1
            LG.r10rl_step_hook(self.rr, rig.m, {id(p) for g in opt.param_groups for p in g["params"]})
            return orig(opt, *a, **k)
        self.pat.set(torch.optim.AdamW, "step", step)
        LG.r10rl_observe_install(self.pat, self.rr, rig.TR, V, arm, self.args)
        self.exit = None
        self.res = None
        try:
            self.res = self.env.run(tmp)
        except BaseException as e:                                 # noqa: BLE001 -- the verdict records it, as the gate's smoke does
            self.exit = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            self.pat.restore()
            LG.r10rl_finalize(self.rr, rig.m)
        self.rows = [json.loads(x) for x in (Path(tmp) / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()] if (Path(tmp) / "metrics.jsonl").exists() else []
        done = self.res is not None and self.res.get("halted") is None and self.res.get("updates_done") == steps
        self.summary = {"done": True, "step": steps} if done else None

    def judge(self, **kw):
        terms = [{"id": "r10rl", "keys": list(LG.R10RL_LIVE_KEYS), "min_frac": 1.0, "why": "RL"}]
        absent = LG.r10rl_absent_terms(type("A", (), {"r10_rl": True})())
        return LG.judge_r10rl_live(terms, [], self.rr, self.grads, self.rows, self.summary, expect_updates=self.steps, accum=2, exit_msg=self.exit,
                                   absent_terms=absent, lr=float(self.args.lr), w_rl=1.0, **kw)


def run_smoke_tiny(rig, tmp_path_factory, arm=None, **kw):
    return Smoke(rig, tmp_path_factory.mktemp("r10rl_smoke"), arm, **kw)


@pytest.fixture(scope="module")
def control(rig, tmp_path_factory):
    s = run_smoke_tiny(rig, tmp_path_factory)
    yield s
    rig.restore()


def test_CONTROL_the_unmutated_real_run_is_green(control):
    rs, det = control.judge()
    assert rs == [], rs
    assert det["n_micro"] == 4 and det["n_gen"] > 0 and det["gen_moved"] > 0 and det["parity"]["ok"] and det["opt"]["groups"][0]["name"] == "gen"
    assert det["cost"]["n"] == 4 and det["frozen"]["trunk"] and det["frozen"]["layer"] and det["frozen"]["rank"]
    assert control.rr["micro"][0]["vals"]["r10_rl_kl"] <= 1e-6 and set(control.rr["micro"][0]["keys"]) == set(LG.R10RL_LIVE_KEYS)


def mutated(control, **edits):
    """A deep copy of the control's observed record with `edits` applied (a callable per key)."""
    rr = copy.deepcopy(control.rr)
    grads = copy.deepcopy(control.grads)
    rows = copy.deepcopy(control.rows)
    return rr, grads, rows


def judge_with(control, rr=None, grads=None, rows=None, summary="keep", exit_msg=None, **kw):
    terms = [{"id": "r10rl", "keys": list(LG.R10RL_LIVE_KEYS), "min_frac": 1.0, "why": "RL"}]
    absent = LG.r10rl_absent_terms(type("A", (), {"r10_rl": True})())
    return LG.judge_r10rl_live(terms, [], rr if rr is not None else control.rr, grads if grads is not None else control.grads, rows if rows is not None else control.rows,
                               control.summary if summary == "keep" else summary, expect_updates=control.steps, accum=2, exit_msg=exit_msg, absent_terms=absent,
                               lr=kw.pop("lr", float(control.args.lr)), w_rl=kw.pop("w_rl", 1.0), **kw)[0]


def test_every_judged_field_goes_red_when_mutated(control):
    def red(needle, **kw):
        rs = judge_with(control, **kw)
        assert any(needle in r for r in rs), (needle, rs)
    rr, g, rows = mutated(control)
    rr["micro"][1]["vals"]["r10_rl"] = float("nan"); rr["micro"][1]["nonfinite"] = ["r10_rl"]
    red("non-finite", rr=rr)
    rr, g, rows = mutated(control)
    del rr["micro"][2]
    red("micro-steps observed", rr=rr)
    rr, g, rows = mutated(control)
    for s in rr["micro"]:
        s["keys"] = [k for k in s["keys"] if k != "r10_rl_frac_admitted"]
    red("r10_rl_frac_admitted", rr=rr)
    rr, g, rows = mutated(control)
    n = rr["gen"][0]
    g[n]["nz_steps"] = 0
    red("ZERO gradient", rr=rr, grads=g)
    rr, g, rows = mutated(control)
    g["core.encoder.x"] = {"numel": 1, "steps": 2, "nz_steps": 2, "nonfinite": False}
    red("not the gen list", rr=rr, grads=g)
    rr, g, rows = mutated(control)
    rr["nongen_grad_nz"] = {"core.encoder.w": 1}
    red("outside the gen list held a non-zero gradient", rr=rr)
    rr, g, rows = mutated(control)
    rr["frozen_after"][rr["frozen"]["rank"]] = "changed"
    red("CHANGED", rr=rr)
    rr, g, rows = mutated(control)
    rr["gen_after"] = dict(rr["gen_before"])
    red("stepped nothing", rr=rr)
    rr, g, rows = mutated(control)
    rr["legal_row"] = False
    red("_r8_legal_row", rr=rr)
    rr, g, rows = mutated(control)
    rr["parity"] = {"ok": False, "n_wrong": 3}
    red("parity FAILED", rr=rr)
    rr, g, rows = mutated(control)
    rr["micro"][0]["vals"]["r10_rl_kl"] = 0.5
    red("KL at the first micro-step", rr=rr)
    rr, g, rows = mutated(control)
    rr["opt"]["groups"][0]["wd"] = 1e-4
    red("weight decay is not 0.0", rr=rr)
    rr, g, rows = mutated(control)
    rr["opt"]["type"] = "Adam"
    red("recipe is AdamW", rr=rr)
    rr, g, rows = mutated(control)
    rows.append({"kind": "micro", "update": 1, "traj": 0.3})
    red("SUPERVISED term", rows=rows)
    rr, g, rows = mutated(control)
    for r in rows:
        r.pop("micro_step_s", None)
    red("pace is unmeasured", rows=rows)
    red("summary.json", summary=None)
    red("did not complete", exit_msg="RuntimeError: boom")
    red("exceeds the PI's cap", cost_cap=1e-9)
    red("--lr", lr=0.5)
    red("control arm", w_rl=0.0)
    rr, g, rows = mutated(control)
    rows = [r for r in rows if not (r.get("kind") == "update" and r["update"] == 2)]
    red("no `update` row for update 2", rows=rows)
    rr, g, rows = mutated(control)
    for r in rows:
        if r.get("kind") == "update":
            r["r10_rl"] = r["r10_rl"] + 1.0
    red("gate observed different calls", rows=rows)


# ---- the SMOKE arms: each must make the judge RED ---------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("arm,needle", [
    ("r10rl_no_backward", "ZERO gradient"),                                   # arm 6: the loss / backward line deleted
    ("r10rl_wd_positive", "weight decay"),                                    # arm 2 at the optimiser that RUNS
    ("r10rl_veto_no_ttc", None),                                              # arm 3: judged by the semantics probe (below), the smoke itself runs
    ("r10rl_unmasked", "UNMASKED"),                                           # arm 12
])
def test_SMOKE_ARM_turns_the_gate_red(rig, tmp_path_factory, arm, needle):
    s = run_smoke_tiny(rig, tmp_path_factory, arm)
    rig.restore()
    if needle is None:
        return
    rs, _ = s.judge()
    assert any(needle in r for r in rs) or (s.exit and "refus" in s.exit.lower() or s.exit), (arm, rs[:4], s.exit)
    assert rs, arm


def test_ARM_4_drop_phi_breaks_the_bind_parity(rig, tmp_path_factory, monkeypatch):
    s = run_smoke_tiny(rig, tmp_path_factory, "r10rl_drop_phi")
    rig.restore()
    rs, _ = s.judge()
    assert rs and (any("parity" in r for r in rs) or s.exit), (rs[:3], s.exit)
    assert os.environ.get("R10RL_BIND_MUTATE") in (None, "")                       # the patcher restored the env


def test_ARM_11_the_stale_labeller_arm_sets_the_env_the_labeller_checks_and_restores_it():
    pat = LG._Patcher()
    from tanitad.refs import refcv10_rl_train as TR
    from tanitad.rl import ddv2_refcv10 as V
    assert os.environ.get("REFCV10_LAB_MUTATE") in (None, "")
    try:
        LG.r10rl_observe_install(pat, LG.r10rl_new_record(), TR, V, "r10rl_lab_stale")
        assert os.environ["REFCV10_LAB_MUTATE"] == "stale"
    finally:
        pat.restore()
    assert os.environ.get("REFCV10_LAB_MUTATE") in (None, "")
    src = (STACK / "tanitad/refs/refcv10_labeller.py").read_text(encoding="utf-8")
    assert "REFCV10_LAB_MUTATE" in src and "stale" in src                          # the RED itself is the labeller's own label-time check (tests/test_r10rl_probe.py)


def test_ARM_3_the_semantics_probe_goes_red_without_ttc_in_the_veto():
    from tanitad.rl import ddv2_refcv10 as V
    assert LG.r10rl_semantics_reasons(V)[0] == []
    pat = LG._Patcher()
    try:
        pat.set(V, "veto_mask", lambda terms, tol=1e-6: (terms[..., 0] < 1.0 - tol) | (terms[..., 1] < 1.0 - tol))
        rs = LG.r10rl_semantics_reasons(V)[0]
    finally:
        pat.restore()
    assert any("TTC" in r for r in rs) and not any("NC" in r for r in rs), rs
    assert LG.r10rl_semantics_reasons(V)[0] == []                                  # restored


# ---- BUILD arms: G-DVB and G-EVAL (the isolation probe) --------------------------------------------------------------------------------- #
def fresh_attached(rig, arm=None):
    """The tiny model as the trainer leaves it after `_rlt.attach` (with the gate's build arm acting after it)."""
    import types
    rig.restore()
    T = types.SimpleNamespace(_rlt=rig.TR)
    pat = LG._Patcher()
    ctx = types.SimpleNamespace(arm=arm)
    LG.apply_r10rl_build_arm(ctx, pat, T)
    for p in rig.m.parameters():
        p.requires_grad_(True)
    rig.m.__dict__.pop("_r8_legal_row", None)
    rig.m.__dict__.pop("_r10rl_cfg", None)
    args = types.SimpleNamespace(**{**{d: v for d, v in rig.TR.FLAG_DEFAULTS.items()}, "r10_rl": True, "r10_rl_split": True, "w_r10_rl": 1.0, "r10_rl_kl_beta": 0.04, "r10_rl_gamma": 0.8,
                                     "r10_rl_dose": "D1", "r10_rl_groups": 4, "r10_rl_k_top": 3, "r10_rl_k_rand": 1, "r10_rl_accum": 4, "r10_rl_grad_clip": 2.0, "halt_k1": 1.0,
                                     "halt_k2": 0.1, "weight_decay": 0.0, "lr": 5e-5, "batch": 3, "seed": 0})
    try:
        rig.TR.attach(rig.m, args)
    finally:
        pat.restore()
    return args


def isolation(rig):
    fwd = lambda m: rig.R.forward(rig.cfg, m, rig.bt)                              # noqa: E731
    return LG.r10rl_isolation_reasons(fwd, rig.m, rig.RL.gen_tensor_names(rig.m))[0]


def test_CONTROL_build_and_isolation_are_green_on_the_attached_model(rig):
    args = fresh_attached(rig)
    assert LG.r10rl_build_reasons(rig.m, args)[0] == []
    assert isolation(rig) == []
    rig.restore()


def test_ARM_1_confidence_re_attached_to_gen_turns_the_isolation_probe_red(rig):
    fresh_attached(rig, "r10rl_conf_on_gen")
    rs = isolation(rig)
    rig.restore()
    assert any("MOVED" in r for r in rs), rs


def test_ARM_9_one_map_tensor_trainable_turns_g_dvb_red(rig):
    names = [n for n, _ in rig.m.named_parameters() if "hires" in n or n.startswith("_map")]
    if not names:
        pytest.skip("the tiny rig builds no 10 cm map head (a name-token arm needs one); the full-build mutation is the trainable-literal check below")
    args = fresh_attached(rig, "r10rl_map_trainable")
    rs = LG.r10rl_build_reasons(rig.m, args)[0]
    rig.restore()
    assert any("trainable set is not the literal gen list" in r for r in rs), rs


def test_ARM_9b_any_non_gen_tensor_trainable_turns_g_dvb_red(rig):
    args = fresh_attached(rig)
    victim = next(n for n, p in rig.m.named_parameters() if n.startswith("core.encoder"))
    dict(rig.m.named_parameters())[victim].requires_grad_(True)
    rs = LG.r10rl_build_reasons(rig.m, args)[0]
    rig.restore()
    assert any("trainable set is not the literal gen list" in r and "outside the gen list" in r for r in rs), rs


def test_ARM_7_legal_stamp_removed_turns_g_dvb_and_g_eval_red(rig):
    args = fresh_attached(rig, "r10rl_no_legal")
    rs = LG.r10rl_build_reasons(rig.m, args)[0]
    assert any("_r8_legal_row" in r for r in rs), rs
    loader_model = rig.R.build(rig.R.trainer(), True, n_alloc=8, extra_argv=["--r10-rl-split"])[1]
    rs2 = LG.r10rl_eval_replay_reasons("r10rl_geval_no_replay", rig.m, loader_model)[0]
    assert any("LEGAL" in r for r in rs2), rs2
    rig.restore()


def test_G_EVAL_replay_stamps_the_loader_model_and_states_the_known_gap(rig):
    args = fresh_attached(rig)
    loader_model = rig.R.build(rig.R.trainer(), True, n_alloc=8, extra_argv=["--r10-rl-split"])[1]
    assert getattr(loader_model, "_r8_legal_row", False) is not True                # the loader replays no `_rlt.attach`
    rs, det = LG.r10rl_eval_replay_reasons(None, rig.m, loader_model)
    assert rs == [] and det["replayed"] and loader_model._r8_legal_row is True and loader_model._r10rl_eval_build is True and "refcv7_loader" in det["known_gap"]
    other = rig.R.build(rig.R.trainer(), True, n_alloc=8, extra_argv=["--r10-rl-split"])[1]
    rs, det = LG.r10rl_eval_replay_reasons("r10rl_geval_no_replay", rig.m, other)
    assert rs and not det["replayed"]
    rig.restore()


# ---- G-CKPT ----------------------------------------------------------------------------------------------------------------------------- #
def ckpt_fixture(gen):
    ref = "c" * 64
    mid_model = {n: torch.full((2,), float(i)) for i, n in enumerate(gen)}
    c1 = {"model": {}, "ema": {}, "opt": {}, "update": 3, "step": 3, "history": [], "micro_step_s": [], "reference_sha256": ref, "config": {"run_hash": "H"}}
    mid = dict(c1, update=2, model=mid_model)
    rr2 = {"gen_before": {n: LG.tensor_digest(v) for n, v in mid_model.items()}, "micro": [0] * 4}
    run2 = {"exit": None, "summary": {"done": True, "step": 3}, "ckpt": dict(c1), "rr": rr2}
    return c1, mid, run2, ref


def ck(c1, mid, run2, ref, **kw):
    g = ["core.decoder.layers.1.a", "core.decoder.adaln.1.b"]
    return LG.judge_r10rl_ckpt(c1, mid, run2, steps=3, accum=4, run_hash=kw.pop("run_hash", "H"), init_ref_sha=kw.pop("init", ref), gen=g)[0]


def test_G_CKPT_judge_green_and_every_clause_red():
    g = ["core.decoder.layers.1.a", "core.decoder.adaln.1.b"]
    c1, mid, run2, ref = ckpt_fixture(g)
    assert ck(c1, mid, run2, ref) == []
    assert any("lacks" in r for r in ck({k: v for k, v in c1.items() if k != "reference_sha256"}, mid, run2, ref))
    assert any("update" in r for r in ck(dict(c1, update=2), mid, run2, ref))
    assert any("run_hash" in r for r in ck(c1, mid, run2, ref, run_hash="X"))
    assert any("anchored somewhere else" in r for r in ck(c1, mid, run2, ref, init="d" * 64))                     # a reference not equal to the INIT file's
    assert any("not recomputed" in r for r in ck(c1, mid, run2, ref, init=None))
    r2 = dict(run2, ckpt=dict(run2["ckpt"], reference_sha256="e" * 64))                                           # ARM 8: the reference rebuilt after the resume
    assert any("rebuilt from a trained model" in r for r in ck(c1, mid, r2, ref))
    r2 = dict(run2, exit="RlInputError: resume REFUSED")
    assert any("resume leg did not complete" in r for r in ck(c1, mid, r2, ref))
    r2 = dict(run2, rr={"gen_before": {n: "x" for n in g}, "micro": [0] * 4})
    assert any("did not load the weights" in r for r in ck(c1, mid, r2, ref))
    r2 = dict(run2, rr=dict(run2["rr"], micro=[0] * 3))
    assert any("micro-steps, expected 4" in r for r in ck(c1, mid, r2, ref))
    assert any("no checkpoint of update" in r for r in ck(c1, None, run2, ref))
    assert any("no ckpt.pt" in r for r in LG.judge_r10rl_ckpt(None, None, {}, steps=3, accum=4, run_hash="H", init_ref_sha=None, gen=g)[0])


def test_ARM_8_reference_built_after_the_resume_makes_the_arm_load_trained_weights(tmp_path):
    """The arm patches `load_init` so a RESUME (a ckpt.pt in --out) loads the trained weights BEFORE the reference is taken: the sha256 the resumed run would stamp differs."""
    import types
    from tanitad.refs import refcv10_rl_data as RD
    pat = LG._Patcher()
    orig = RD.load_init
    ctx = types.SimpleNamespace(arm="r10rl_ref_after_resume")
    try:
        LG.r10rl_resume_arm(ctx, pat, ["--out", str(tmp_path)])
        assert RD.load_init is not orig
    finally:
        pat.restore()
    assert RD.load_init is orig
    pat2 = LG._Patcher()
    try:
        LG.r10rl_resume_arm(types.SimpleNamespace(arm=None), pat2, ["--out", str(tmp_path)])
        assert RD.load_init is orig                                                  # inert without the arm
    finally:
        pat2.restore()


def test_the_reference_is_recomputed_from_the_init_file_alone(rig, tmp_path):
    from tanitad.refs import refcv10_rl_data as RD
    rig.restore()
    gen = list(rig.RL.gen_tensor_names(rig.m))
    p = tmp_path / "init.pt"
    torch.save({"model": {n: t.detach().clone() for n, t in rig.m.state_dict().items()}}, p)
    want = RD.reference_sha256(rig.LS.GenReference(rig.m))
    assert LG.r10rl_reference_from_init(p, gen, {n: str(dict(rig.m.named_parameters())[n].dtype) for n in gen}) == want
    with torch.no_grad():
        dict(rig.m.named_parameters())[gen[0]].add_(1.0)
    assert RD.reference_sha256(rig.LS.GenReference(rig.m)) != want                    # control: a reference taken from a MOVED model reads differently
    rig.restore()


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# (f) LITERALS row 24 (seal v2 D4, D5): the schedule is pinned, and the cost pin must be the trainer's PACE literal                          #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_ROW24_the_schedule_and_warmup_are_pinned_and_named_in_the_argv():
    assert LG.R10RL_VALUES["--lr-schedule"] == "cosine" and LG.R10RL_VALUES["--warmup"] == "100"
    assert "--lr-schedule" in PROF["required_flags"] and PROF["required_values"]["--lr-schedule"] == "cosine"
    a = raw_argv()
    assert a[a.index("--lr-schedule") + 1] == "cosine" and a[a.index("--warmup") + 1] == "100"          # the committed argv names both
    assert not has_reason(rules(filled()), "--lr-schedule")                                              # control: green
    base = json.loads((STACK / "ops/runs.d/nt-a1x-cont-s0.argv.json").read_text(encoding="utf-8"))["argv"]
    assert "--lr-schedule" not in base                                                                   # A1X-C names none: the trainer default (cosine) is what it ran


def test_ROW24_ARM_a_changed_or_unnamed_schedule_is_refused():
    assert has_reason(rules(setv(filled(), "--lr-schedule", "wsd")), "--lr-schedule")
    assert has_reason(rules(drop(filled(), "--lr-schedule")), "--lr-schedule")
    assert has_reason(rules(setv(filled(), "--warmup", "1000")), "--warmup")                             # A1X-C's own warm-up is not the RL one


def test_ROW24_the_trainer_default_schedule_is_cosine():
    ap = trainer().build_parser()
    assert ap.get_default("lr_schedule") == "cosine"                                                    # what A1X-C ran (its argv names none)


def test_ROW24_the_cost_pin_must_equal_the_trainers_pace_literal():
    from tanitad.rl import ddv2_refcv10 as V
    assert LG.r10rl_pace_mismatch(None) is None                                                          # unset = the open item R10RL-COST itself, not a mismatch
    assert LG.r10rl_pace_mismatch(str(V.PACE_CAP_S)) is None and LG.r10rl_pace_mismatch("8.50") is None   # control: equal as numbers
    ok = LG._r10rl_profile(cost_cap=str(V.PACE_CAP_S))
    assert "R10RL-COST-PACE" not in {i["id"] for i in ok["open_items"]} and "R10RL-COST" not in {i["id"] for i in ok["open_items"]}
    assert rules(filled(), ok) == []
    assert LG._r10rl_profile()["r10rl"]["cost_cap"] is None                                              # the builder default stays unset
    assert LG._R10RL_COST_CAP == "8.5" and "R10RL-COST" not in {i["id"] for i in PROF["open_items"]}   # the PI's cap 2026-12-16 ("Yes up to 8.5") closes it


def test_ROW24_ARM_a_cost_pin_the_trainer_does_not_enforce_is_refused(monkeypatch):
    from tanitad.rl import ddv2_refcv10 as V
    bad = LG._r10rl_profile(cost_cap="9.0")                                                              # the PI's number differs from the trainer's literal
    assert "R10RL-COST-PACE" in {i["id"] for i in bad["open_items"]}
    assert has_reason(rules(filled(), bad), "R10RL-COST pin", "PACE")
    assert LG._r10rl_trainer_pace_cap() == (float(V.PACE_CAP_S), None)                                  # control: the AST read IS the module's literal
    monkeypatch.setattr(LG, "_r10rl_trainer_pace_cap", lambda src=None: (9.0, None))                     # the other direction: the trainer's literal moved, the pin did not
    p = LG._r10rl_profile(cost_cap="8.5")
    assert "R10RL-COST-PACE" in {i["id"] for i in p["open_items"]} and has_reason(rules(filled(), p), "R10RL-COST pin")
    assert LG.r10rl_pace_mismatch("not-a-number") is not None
    monkeypatch.setattr(LG, "_r10rl_trainer_pace_cap", lambda src=None: (None, "unreadable"))           # an unreadable literal fails closed, never passes
    assert "cannot be checked" in (LG.r10rl_pace_mismatch("8.5") or "")


@pytest.mark.parametrize("body, reason", [("X = 1\n", "0 times"), ("PACE_CAP_S = 8.5\nPACE_CAP_S = 9.0\n", "2 times"),
                                          ("PACE_CAP_S = float('8.5')\n", "not a literal"), ("PACE_CAP_S = '8.5'\n", "not a number"),
                                          ("PACE_CAP_S = True\n", "not a number")])
def test_ROW24_ARM_the_pace_reader_refuses_a_literal_it_cannot_trust(tmp_path, body, reason):
    f = tmp_path / "ddv2_refcv10.py"
    f.write_text(body, encoding="utf-8")
    val, why = LG._r10rl_trainer_pace_cap(f)
    assert val is None and reason in why
    f.write_text("PACE_CAP_S = 8.5           # row 4\n", encoding="utf-8")                                 # control: the real form reads
    assert LG._r10rl_trainer_pace_cap(f) == (8.5, None)
    assert "cannot read" in LG._r10rl_trainer_pace_cap(tmp_path / "absent.py")[1]


def test_ROW24_importing_the_gate_isolated_loads_no_trainer_module():
    """MEASURED 2026-12-16: with the cost pin set, building the r10rl profile at import time imported tanitad.rl.ddv2_refcv10; a `python -I` caller
    (thor gate scripts, the e1rig/r9gate3 test subprocesses) has only stack/scripts on sys.path, so `tanitad` resolved to a stale editable install and
    launch_gate could not be imported at all. The gate must import, and build every profile, with NO tanitad module loaded."""
    import subprocess
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import launch_gate as L; "
            "assert L._R10RL_COST_CAP is not None; "
            "bad = sorted(m for m in sys.modules if m == 'tanitad' or m.startswith('tanitad.')); "
            "print('LOADED', bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-I", "-c", code, str(STACK / "scripts")], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    assert r.returncode == 0, (r.stdout[-800:], r.stderr[-1500:])
    assert "LOADED []" in r.stdout


def test_ROW24_the_pace_literal_is_where_the_halt_rule_reads_it():
    src = (STACK / "tanitad/rl/ddv2_refcv10.py").read_text(encoding="utf-8")
    assert re.search(r"if m > PACE_CAP_S:", src), "halt_check_r10 no longer compares the median against PACE_CAP_S"
