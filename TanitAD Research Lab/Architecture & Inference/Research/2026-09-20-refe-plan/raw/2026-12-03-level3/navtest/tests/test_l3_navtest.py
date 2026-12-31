"""Level 3 navtest stage: CPU tests on the tiny REAL REFe (random LoRA adapters, tests/tiny3.py) + a fake planner (dry/l3_fixture.py), 20 tokens.  No GPU, no navtest, no network.
Run WHOLE, as a script:  python tests/test_l3_navtest.py   (pytest-compatible too: plain test_* functions, module-scoped world).

DELIBERATE-REGRESSION arms (each must turn its check RED): skip the adapter swap (c), a swapped identity scorer / perturbed proposal (arms), a chunk whose file changed after DONE (d),
a tie-less miss and a sub-99.5 % rate (e).  MUTATION of the tested code is run by hand and recorded in HANDOFF.md.
"""
import argparse
import json
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAVD = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(NAVD))
sys.path.insert(0, str(NAVD / "dry"))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import l3_fixture as FX  # noqa: E402
import l3_nav_arms as ARMS  # noqa: E402
import l3_nav_common as NC  # noqa: E402
import l3_nav_seam as SEAM  # noqa: E402
import l3_select as SEL  # noqa: E402
import l3_navtest_read as RD  # noqa: E402

P5C = "F:/TanitAD_p5cread_tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/eval/p5c"   # the read tip the chain uses (p5c_read.Boot)

_ROOT = None
_WORLD = {}


def _z(p):
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def world():
    global _ROOT
    if not _WORLD:
        _ROOT = Path(tempfile.mkdtemp(prefix="l3nav_", dir=str(NAVD / "tmp_tests")))
        cfg = FX.build(_ROOT)
        _WORLD.update(root=_ROOT, run=Path(cfg["run"]), cfg=cfg)
    return _WORLD


def run_pass(tag, models, regress=None, only=None, every=5, out=None):
    """One in-process seam pass on the fake planner with the REAL l3_select.install.  -> (out dir, dump dict)."""
    w = world()
    out = Path(out or (w["root"] / f"pass_{tag}"))
    model = FX.tiny_c1()
    PL = FX.fake_planner_module(model)
    ns = argparse.Namespace(model=models, scorer_precision="fp32", trunk_precision="fp32", path_check_every=every, dump=str(out / "l3_dump.npz"), _regress=regress)
    st = SEL.State(ns)
    SEL.install(ns, st, PL)
    FX.run_seam_loop(PL, out, "l3_c1pass", only=only)
    SEL.write_dump(ns, st, {"fixture": "test"}, 0)
    return out, _z(out / "l3_dump.npz")


def ck(step, seed_dir):
    return str(world()["run"] / seed_dir / "ckpt" / f"step{step:05d}.pt")


def lora_only_ckpt(name, step=100, lora_scale=0.3):
    """A checkpoint whose scorer == C1's and whose LoRA adapters are perturbed: the ONLY change is in the trunk."""
    p = world()["root"] / name / "ckpt" / f"step{step:05d}.pt"
    FX.write_ckpt(p, step, {"s0/full": FX.member_state(FX.tiny_c1(), 5, scale=0.0, lora_scale=lora_scale)})
    return str(p)


# ---------------------------------------------------------------------------------------------------- (a)
def test_a_c1_adapters_reproduce_c1_bit_exactly():
    out, d = run_pass("a", [f"s0={ck(0, 'l3_seed0')}::s0"])
    assert np.array_equal(d["logits_s0"], d["score_planner"]), "L3 path with C1's adapters+scorer must reproduce the planner's own logits bit for bit"
    assert np.array_equal(d["logits_s0"], d["logits_id"])
    ag = lambda L: NC.D.agg32(L)                                                         # noqa: E731
    assert np.array_equal(ag(d["logits_s0"]), ag(d["score_planner"]))
    assert np.array_equal(d["k_s0"], d["k_ship"]) and np.array_equal(d["k_id"], d["k_ship"])
    meta = json.loads(str(d["meta"]))
    assert meta["path_check"]["n"] >= 1 and meta["path_check"]["all_pick_equal"] and meta["path_check"]["max_abs_dctx"] == 0.0, meta["path_check"]
    assert meta["trunk_state_sha256_before"] == meta["trunk_state_sha256_after"]


# ---------------------------------------------------------------------------------------------------- (b)
def test_b_changed_adapter_changes_agg32_and_pick():
    out, d = run_pass("b", [f"s0={lora_only_ckpt('lo')}::s0", f"s1={ck(500, 'l3_seed0').replace('s1', 's1')}::s0"])
    assert not np.array_equal(d["logits_s0"], d["logits_id"]), "a LoRA-only change must change the logits (scorer == C1's)"
    assert not np.array_equal(NC.D.agg32(d["logits_s0"]), NC.D.agg32(d["logits_id"]))
    assert np.array_equal(d["logits_id"], d["score_planner"])                            # the identity pass is untouched by the swap
    # head + adapters changed (s1 label = the step-500 full-pool model): picks move on at least one token
    assert int((d["k_s1"] != d["k_id"]).sum()) >= 1, "the perturbed model must pick differently from C1 on some token"
    meta = json.loads(str(d["meta"]))
    assert meta["trunk_state_sha256_before"] == meta["trunk_state_sha256_after"], "the swap must restore C1's trunk exactly"


# ---------------------------------------------------------------------------------------------------- (c) deliberate regression
def test_c_skipped_swap_is_detected():
    """With the adapter swap skipped (the mutation), the LoRA-only model collapses onto C1: the check of (b) must turn RED."""
    out, d = run_pass("c", [f"s0={lora_only_ckpt('lo')}::s0"], regress="skip_adapter_swap")
    changed = not np.array_equal(d["logits_s0"], d["logits_id"])
    assert changed is False, "mutation must make s0 identical to C1 (so test b's assertion would fail)"
    try:
        assert not np.array_equal(d["logits_s0"], d["logits_id"])                        # test b's assertion, under the mutation
    except AssertionError:
        return
    raise AssertionError("the deliberate regression (skip adapter swap) did NOT turn the check RED")


# ---------------------------------------------------------------------------------------------------- (d)
def _chunk_runner(models, tokens_json, calls):
    def run_chunk(i, P, ch):
        calls.append(i)
        argv = ["seam", "--fx", "-", "--out", str(P["dir"]), "--tokens", str(P["tokens"]), "--path-check-every", "5"]
        for m in models:
            argv += ["--model", m]
        return FX.main(argv)
    return run_chunk


def _eq_dumps(a, b, skip=("meta",)):
    assert set(a) == set(b), (sorted(set(a) ^ set(b)))
    for k in a:
        if k in skip:
            continue
        assert np.array_equal(a[k], b[k]), f"dump key {k} differs"


def test_d_chunked_resume_equals_one_shot_bitwise():
    w = world()
    models = [f"s0={ck(500, 'l3_seed0')}::s0", f"s1={ck(250, 'l3_seed1')}::s1"]
    one_dir, one = run_pass("oneshot", models)
    toks = [str(t) for t in one["token"]]
    tj = {"tokens": toks}
    work = w["root"] / "chunkwork"
    a = argparse.Namespace(chunk=6, work=str(work))
    calls = []
    base = _chunk_runner(models, tj, calls)

    def dying(i, P, ch):
        if i == 2:
            raise RuntimeError("killed mid-run")
        return base(i, P, ch)
    try:
        SEAM.run_chunks(a, tj, dying, log=lambda s: None)
        raise AssertionError("expected the simulated kill")
    except RuntimeError:
        pass
    assert calls == [0, 1]
    calls.clear()
    # a corrupted finished chunk is NOT trusted: chunk 0's seam changes after DONE
    P0 = SEAM.chunk_paths(work, 0)
    P0["seam"].write_bytes(P0["seam"].read_bytes()[:-8] + b"\x00" * 8)
    recs = SEAM.run_chunks(a, tj, base, log=lambda s: None)
    assert calls == [0, 2, 3], f"chunk 0 (corrupt) and 2,3 must run; chunk 1 skipped: {calls}"
    assert [r["skipped"] for r in recs] == [False, True, False, False]
    final = argparse.Namespace(chunk=6, work=str(work), seam_out=str(w["root"] / "m" / "seam.npz"), props_out=str(w["root"] / "m" / "seam.proposals.npz"), dump=str(w["root"] / "m" / "l3_dump.npz"))
    meta = SEAM.merge(final, toks, toks, recs)
    _eq_dumps(_z(final.dump), one)
    _eq_dumps(_z(final.seam_out), _z(one_dir / "seam.npz"), skip=())
    _eq_dumps(_z(final.props_out), _z(one_dir / "seam.proposals.npz"), skip=())
    assert meta["n_chunks"] == 4 and meta["id_pick_match"] == len(toks) and meta["trunk_unchanged_every_chunk"]
    # reversed merge order = the one-shot permuted
    rev = toks[::-1]
    f2 = argparse.Namespace(chunk=6, work=str(work), seam_out=str(w["root"] / "m2" / "seam.npz"), props_out=str(w["root"] / "m2" / "seam.proposals.npz"), dump=str(w["root"] / "m2" / "l3_dump.npz"))
    SEAM.merge(f2, toks, rev, recs)
    d2 = _z(f2.dump)
    assert [str(t) for t in d2["token"]] == rev and np.array_equal(d2["logits_s0"], one["logits_s0"][::-1])
    # a seam of the wrong token set is refused
    try:
        SEAM.merge(f2, toks, rev[:-1] + ["zz"], recs)
        raise AssertionError("merge accepted a wrong token set")
    except SystemExit:
        pass


def test_d2_dry_command_has_models_and_chunk_tokens():
    a = argparse.Namespace(pkg="PK", scorer_precision="fp32", tf32="on", path_check_every=50, model=["s0=a::s0", "s1=b::s1"], yaw_table="Y", ckpt="C", tokens="T")
    c = SEAM.build_cmd(a, "PY", "EX", "FR", "tok.json", "s.npz", "p.npz", "d.npz")
    assert c.count("--model") == 2 and "--tokens" in c and c[c.index("--tokens") + 1] == "tok.json" and c[c.index("--tf32") + 1] == "on"


# ---------------------------------------------------------------------------------------------------- (e)
def _logits_with(best_gap, n, ties, tie_margin_big=0):
    """banked logits [n,64,6] + id logits whose pick differs from the banked on `ties` near-tie tokens and `tie_margin_big` clear-margin tokens."""
    B = np.full((n, 64, 6), -8.0, np.float32)
    B[:, 0, :] = 3.0                                              # proposal 0 clearly best (large margin)
    I = B.copy()
    bank_pick = np.zeros(n, np.int64)
    for i in range(ties):                                         # near tie: proposals 0 and 1 differ by ~1e-6 in agg32
        B[i, 1, :] = B[i, 0, :]
        B[i, 1, 2] = B[i, 0, 2] - 1e-5
        I[i] = B[i]
        I[i, 1, 2] = I[i, 0, 2] + 1e-5                            # id flips the argmax inside the tie
    for i in range(ties, ties + tie_margin_big):                  # clear margin, id picks another proposal
        I[i, 1, :] = 5.0
    return B, I, bank_pick


def test_e_ctrl_id_x_logic():
    B, I, bp = _logits_with(0, 1000, ties=4)
    assert (NC.top2_margin(B)[:4] <= 1e-3).all()
    r = NC.ctrl_id_x(bp, B, I)
    assert r["status"] == "PASS" and r["n_miss"] == 4 and r["n_miss_over_margin"] == 0, r
    B, I, bp = _logits_with(0, 1000, ties=6)                       # 99.4 % < 99.5 %
    r = NC.ctrl_id_x(bp, B, I)
    assert r["status"] == "FAIL" and r["reproduced_rate"] < 0.995, r
    B, I, bp = _logits_with(0, 1000, ties=0, tie_margin_big=1)     # one miss, rate 99.9 %, but NOT a tie
    r = NC.ctrl_id_x(bp, B, I)
    assert r["status"] == "FAIL" and r["n_miss_over_margin"] == 1, r
    B, I, bp = _logits_with(0, 1000, ties=0)                       # no miss
    assert NC.ctrl_id_x(bp, B, I)["status"] == "PASS"
    # devbox CTRL-ID is exact: ONE tie miss is a FAIL there
    B, I, bp = _logits_with(0, 1000, ties=1)
    assert NC.identity_control(bp, B, I)["status"] == "FAIL"


# ---------------------------------------------------------------------------------------------------- arms stage on the fixture
def _arms_args(w, out, labels, names, dump, device="devbox", seams=None):
    bd = w["root"] / "data" / "seams"
    return ["arms", "--banked-seam", str(bd / "stage2_p5c_c1.npz"), "--banked-props", str(bd / "stage2_p5c_c1.proposals.npz"), "--new-seam", str(out / "seam.npz"),
            "--new-props", str(out / "seam.proposals.npz"), "--dump", str(dump), "--labels", labels, "--names", names, "--seams-dir", str(seams or w["root"] / "armseams"),
            "--out-dir", str(w["root"] / "armout"), "--report-src", str(bd / "stage2_p5c_c1.report.json"), "--expect-n", "20", "--device", device]


def test_f_arms_pass_builds_seams_and_regressions_fail():
    w = world()
    out, d = run_pass("f", [f"s0={ck(500, 'l3_seed0')}::s0", f"s1={ck(250, 'l3_seed1')}::s1"])
    assert ARMS.main(_arms_args(w, out, "s0,s1", "l3_s0,l3_s1", out / "l3_dump.npz")) == 0
    ctl = json.loads((w["root"] / "armout" / "ctrl_det_s0_s1.json").read_text())
    for k in ("CTRL-DET", "CTRL-ID", "CTRL-PATH", "CTRL-SWAP-FROZEN", "CTRL-N", "CTRL-PICK-RECOMPUTE"):
        assert ctl[k]["pass"] is True, (k, ctl[k])
    sd = w["root"] / "armseams"
    s0 = _z(sd / "stage2_l3_s0.proposals.npz")
    pk = _z(w["root"] / "armout" / "picks_s0_s1.npz")
    assert np.array_equal(s0["pick"], pk["k_s0"]) and np.array_equal(_z(sd / "stage2_l3_s0.npz")["poses"], s0["proposals"][np.arange(20), s0["pick"]])
    # regression: a swapped identity scorer -> FAIL, builds nothing
    dd = dict(d)
    dd["logits_id"] = dd["logits_s0"].copy()                   # the identity slot holds a model that is NOT C1
    np.savez(w["root"] / "bad_dump.npz", **dd)
    sd2 = w["root"] / "armseams_bad"
    assert ARMS.main(_arms_args(w, out, "s0,s1", "l3_s0,l3_s1", w["root"] / "bad_dump.npz", seams=sd2)) == 3 and not sd2.exists()
    # pod: CTRL-ID-X binds, CTRL-DET is descriptive
    assert ARMS.main(_arms_args(w, out, "s0", "l3x_s0", out / "l3_dump.npz", device="pod", seams=w["root"] / "armseams_pod")) == 0
    ctl = json.loads((w["root"] / "armout" / "ctrl_det_s0.json").read_text())
    assert "CTRL-ID-X" in ctl and ctl["device"] == "pod"
    # regression: the swap skipped -> the model is C1 on the lora-only checkpoint: CTRL-PATH still passes (C1's own adapters), but the picks equal C1's (no effect): detected by (c)


def test_g_gate_null_cv_and_s1_not_trained():
    w = world()
    run = w["run"]
    g = w["root"] / "gate.json"
    assert ARMS.main(["gate", "--cv-s0", str(run / "cv_select_l3_s0.json"), "--cv-s1", str(run / "cv_select_l3_s1.json"), "--cv-red", str(run / "cv_select_l3_red.json"), "--out", str(g)]) == 0
    j = json.loads(g.read_text())
    assert j["verdict"] == "ELIGIBLE" and j["s0"]["step"] == 500 and j["red"]["pass"] is True and not j["s1"]["not_trained"]
    nul = w["root"] / "cv_null.json"
    nul.write_text(json.dumps({"chosen_step": 0, "eligible_steps": [], "ctrl_cv": {"pass": True}}))
    assert ARMS.main(["gate", "--cv-s0", str(nul), "--out", str(w["root"] / "gate_null.json")]) == ARMS.RC_NULL_CV
    nt = w["root"] / "cv_s1_nt.json"
    nt.write_text(json.dumps({"status": "NOT TRAINED (Amendment 1 sec 3)"}))
    assert ARMS.main(["gate", "--cv-s0", str(run / "cv_select_l3_s0.json"), "--cv-s1", str(nt), "--out", str(w["root"] / "gate_nt.json")]) == 0
    assert json.loads((w["root"] / "gate_nt.json").read_text())["s1"]["not_trained"] is True


def _read_world(tag, labels, models, names):
    """seam pass -> arms (devbox) -> harness stand-in CSVs -> reader on the fixture.  -> (read_L3.json dict, out dir)."""
    w = world()
    out, d = run_pass(f"h_{tag}", models)
    od = w["root"] / f"out_{tag}"
    args = _arms_args(w, out, labels, names, out / "l3_dump.npz", seams=w["root"] / f"seams_{tag}")
    args[args.index("--out-dir") + 1] = str(od)
    assert ARMS.main(args) == 0
    assert ARMS.main(["gate", "--cv-s0", str(w["run"] / "cv_select_l3_s0.json"), "--cv-s1", str(w["run"] / ("cv_select_l3_s1.json")), "--cv-red", str(w["run"] / "cv_select_l3_red.json"), "--out", str(od / "gate.json")]) == 0
    if tag == "nos1":
        g = json.loads((od / "gate.json").read_text())
        g["s1"] = {"step": None, "eligible": False, "eligible_steps": [], "not_trained": True}
        (od / "gate.json").write_text(json.dumps(g))
    pk = od / f"picks_{labels.replace(',', '_')}.npz"
    for lb, nm in zip(labels.split(","), names.split(",")):
        assert FX.main(["score", "--fx", "-", "--name", nm, "--data", str(w["root"] / "data"), "--picks", str(pk)]) == 0
    l2 = w["root"] / f"l2out_{tag}"
    l2.mkdir(exist_ok=True)
    z = _z(pk)
    np.savez(l2 / "picks.npz", token=z["token"], k_s0=z["k_c1_banked"])                 # a Level 2 'arm' whose picks are C1's: the paired delta is then L3_s0 - C1
    (l2 / "read_L2.json").write_text(json.dumps({"outcome": "ADOPT"}))
    cfg = dict(w["cfg"], l2_out=str(l2).replace("\\", "/"), device="devbox")
    cp = w["root"] / f"cfg_{tag}.json"
    cp.write_text(json.dumps(cfg))
    assert RD.main(["--p5c-dir", P5C, "--out-dir", str(od), "--config", str(cp)]) == 0
    return json.loads((od / "read_L3.json").read_text()), od


def test_h_reader_both_arms_outcome7_and_deploy_cost():
    j, od = _read_world("full", "s0,s1", [f"s0={ck(500, 'l3_seed0')}::s0", f"s1={ck(250, 'l3_seed1')}::s1"], "l3_s0,l3_s1")
    assert j["run_stamp"].startswith("REHEARSAL") and j["s1_present"] is True and j["bars"]["P2"] is not None
    assert j["controls"]["CTRL-ID"]["pass"] is True and j["controls"]["CTRL-DET"]["pass"] is True and j["controls"]["CTRL-PATH"]["pass"] is True
    assert j["controls"]["CTRL-T-c"]["pass"] is True                                      # table at the pick == harness stand-in CSV
    o7 = j["outcome7_L3_vs_L2"]
    assert o7["status"] == "OK" and "lo" in o7["paired_l3s0_minus_l2s0_pdms"] and o7["both_adopt"] is False and "second vit-l" in j["deployment_cost"].lower()
    assert "OUTCOME 7" in (od / "report_L3.txt").read_text() and "second ViT-L trunk pass" in (od / "VERDICT_L3.txt").read_text()


def test_h2_reader_without_s1_is_pending_not_a_pass():
    j, od = _read_world("nos1", "s0", [f"s0={ck(500, 'l3_seed0')}::s0"], "l3_s0")
    assert j["s1_present"] is False and j["bars"]["P2"] is None and j["bars"]["R"] is None
    assert j["outcome"].startswith(("PENDING", "NULL", "ADVERSE", "INVALID")) and not j["outcome"].startswith("ADOPT"), j["outcome"]
    assert "PENDING (L3_s1 absent)" in (od / "report_L3.txt").read_text()


def test_h3_reader_null_cv_never_reads_navtest():
    w = world()
    od = w["root"] / "out_null"
    od.mkdir(exist_ok=True)
    nul = w["root"] / "cv_null2.json"
    nul.write_text(json.dumps({"chosen_step": 0, "eligible_steps": []}))
    assert ARMS.main(["gate", "--cv-s0", str(nul), "--out", str(od / "gate.json")]) == ARMS.RC_NULL_CV
    assert RD.main(["--p5c-dir", P5C, "--out-dir", str(od)]) == 0
    j = json.loads((od / "read_L3.json").read_text())
    assert j["outcome"] == "NULL-CV" and "deployment_cost" in j


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]


def main() -> int:
    (NAVD / "tmp_tests").mkdir(exist_ok=True)
    bad = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS {t.__name__}", flush=True)
        except Exception:  # noqa: BLE001
            bad += 1
            print(f"FAIL {t.__name__}\n{traceback.format_exc()}", flush=True)
    if _ROOT is not None:
        shutil.rmtree(_ROOT, ignore_errors=True)
    print(f"ZZL3NAV_TESTS {len(TESTS) - bad} passed, {bad} failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
