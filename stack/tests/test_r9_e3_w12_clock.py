"""test_r9_e3_w12_clock.py -- the corrected-clock W1 / W2 read (H-R9-W12-CLOCK-1, DECISION_W12_GT_CLOCK_2026-11-30.md): ``r9_e3_w12.py --b-gt-from-a`` and the judge's read of ``ci_conservative``.
CPU only, SYNTHETIC dumps with hand-computed answers.  No refcv9 output is read.

Constructed case (8 identical episodes x 6 windows, S6 grid).  GT classes per window (C cruise / D decel / A accel):
    baseline's OWN GT   "CDDACD"   (cruise 0,4; decel 1,2,5)         a's (corrected-clock) GT  "CCCACD"   (cruise 0,1,2,4; decel 5)
    baseline plan       "CDDACC"   (decel at 1,2; accel 3; cruise 4,5)     refcv9 plan (a)  "CDCACC"   (decel at 1 only)
  baseline FD: own GT 0/2 = 0.0, a's GT 2/4 = 0.5   -> bias +0.5 ;   baseline MD: own GT (decel 1,2,5: hit 1,2, miss 5) 1/3, a's GT (decel 5: miss) 1.0 -> bias +2/3
  refcv9 MD on a's GT 1.0 -> raw delta 0, conservative +2/3 -> separated WORSE => W2 FAILS.   refcv9 FD on a's GT 1/4 = 0.25 -> raw delta -0.25 (degenerate CI [-0.25, -0.25]: separated LOWER); conservative delta -0.25 + 0.5 = +0.25 -> NOT separated lower => W1 FAILS.
A second case with NEGATIVE bias (the swap flatters the baseline): conservative == raw (shift 0, "a bias that makes the baseline better is not credited").
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve()
SCRIPTS = HERE.parents[1] / "scripts"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


W = _load("r9_e3_w12_clk", SCRIPTS / "r9_e3_w12.py")
V = _load("r9_e3_verdict_clk", SCRIPTS / "r9_e3_verdict.py")
try:
    W._defs()
    HAVE_BATTERY = True
except W.Refused:
    HAVE_BATTERY = False
pytestmark = pytest.mark.skipif(not HAVE_BATTERY, reason="the refcv8 battery code is not in this tree (FD / MD definitions are imported, never re-implemented)")

NEP, NWIN = 8, 6
OWN_GT, A_GT = "CDDACD", "CCCACD"
B_PLAN, A_PLAN = "CDDACC", "CDCACC"
V0_SHIFT = 0.05


def _path(v0, v_last):
    sp = np.linspace(v0, v_last, 6)
    return np.stack([np.cumsum(sp), np.zeros(6)], axis=-1)


def _vl(cls, v0):
    return {"C": v0, "D": v0 - 3.0, "A": v0 + 3.0}[cls]


def write_dump(root: Path, name: str, plan_cls: str, gt_cls: str, *, v0_off=0.0, seed=0, nep=NEP, drop_last_window=False):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    eps = []
    for e in range(nep):
        v0 = np.array([8.0 + e + 0.5 * w for w in range(NWIN)]) + v0_off
        G = np.stack([_path(v0[w], _vl(gt_cls[w], v0[w])) for w in range(NWIN)])
        P = np.stack([_path(v0[w], _vl(plan_cls[w], v0[w])) for w in range(NWIN)])
        ws = np.arange(NWIN) + 10 * e
        if drop_last_window and e == nep - 1:
            G, P, ws, v0 = G[:-1], P[:-1], ws[:-1], v0[:-1]
        np.savez(d / f"ep{e:03d}.npz", g=G, os=P, ws=ws, v0=v0)
        eps.append({"file_index": e, "episode_index": e, "clip_id": f"clip-{e:03d}", "n_windows": int(len(ws))})
    man = {"tiers": {"os": "T1"}, "grid": {"name": "6s", "dt_s": 1.0, "k": 6}, "episodes": eps, "inference_seed": {"seed": seed}}
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return d


@pytest.fixture()
def pos(tmp_path):
    """positive-bias case: a on the corrected clock (GT + v0 differ), baseline on its own."""
    return write_dump(tmp_path, "a", A_PLAN, A_GT, v0_off=V0_SHIFT), write_dump(tmp_path, "b", B_PLAN, OWN_GT)


def build(mod, a, b, **kw):
    kw.setdefault("seed", 0)
    kw.setdefault("expect_episodes", NEP)
    kw.setdefault("population", "all")
    return mod.build(a, b, **kw)


def judge(doc):
    res, _ = V.planner_bars("0", {"w12": doc, "_prov": {}})
    return res["W1"][0]["status"], res["W2"][0]["status"]


# ------------------------------------------------------------------------------------------------------------------ 1. flag off: unchanged refusal
def test_flag_off_clock_mismatch_still_refuses(pos):
    a, b = pos
    with pytest.raises(W.Refused, match="differ"):
        build(W, a, b)
    with pytest.raises(W.Refused, match="differ"):
        build(W, a, b, b_gt_from_a=False)


def test_flag_off_matching_clock_has_no_new_keys(tmp_path):
    a, b = write_dump(tmp_path, "a", A_PLAN, OWN_GT), write_dump(tmp_path, "b", B_PLAN, OWN_GT)
    doc = build(W, a, b)
    assert "gt_source" not in doc and "gt_override" not in doc
    for r in doc["rows"].values():
        assert not ({"clock_bias", "ci_conservative", "delta_conservative"} & set(r))


# ------------------------------------------------------------------------------------------------------------------ 2. flag on: runs, G and v0 from a
def test_flag_on_takes_gt_and_v0_from_a(pos):
    a, b = pos
    doc = build(W, a, b, b_gt_from_a=True)
    assert doc["gt_source"] == "a"
    ov = doc["gt_override"]
    assert ov["max_abs_dG_m"] > 1e-4 and abs(ov["max_abs_dv0_mps"] - V0_SHIFT) < 1e-9 and ov["n_windows"] == NEP * NWIN
    assert doc["lon_indicators"]["FD"]["rate_b"] == 0.5          # baseline on a's GT (own GT would read 0.0)
    assert doc["lon_indicators"]["MD"]["rate_b"] == 1.0          # (own GT would read 1/3)
    assert doc["lon_indicators"]["FD"]["n_windows"] == 32        # cruise windows 0,1,2,4 x 8 episodes: a's GT population, not the own-GT 16
    assert doc["lon_indicators"]["MD"]["n_windows"] == 8


def test_flag_on_window_set_mismatch_still_refuses(tmp_path):
    a = write_dump(tmp_path, "a", A_PLAN, A_GT, drop_last_window=True)
    b = write_dump(tmp_path, "b", B_PLAN, OWN_GT)
    with pytest.raises(W.Refused, match="window-set mismatch"):
        build(W, a, b, b_gt_from_a=True)


# ------------------------------------------------------------------------------------------------------------------ 3. the bias arithmetic (known answer)
def test_bias_arithmetic_positive(pos):
    a, b = pos
    doc = build(W, a, b, b_gt_from_a=True)
    for k, own, agt in (("FD", 0.0, 0.5), ("MD", 1 / 3, 1.0)):
        r = doc["rows"][k]
        cb, cons, raw = r["clock_bias"], r["ci_conservative"], r["summary"]
        assert abs(cb["rate_b_own_gt"] - own) < 1e-12 and abs(cb["rate_b_a_gt"] - agt) < 1e-12
        assert abs(cb["bias"] - (agt - own)) < 1e-12 and cb["shift"] == cb["bias"] > 0
        assert abs(cons["lo"] - (raw["lo"] + cb["shift"])) < 1e-12 and abs(cons["hi"] - (raw["hi"] + cb["shift"])) < 1e-12
        assert abs(r["delta_conservative"] - (raw["delta"] + cb["shift"])) < 1e-12 and cons["delta"] == r["delta_conservative"]
        assert "episode_cluster" in cons["estimator"]
    fd = doc["rows"]["FD"]
    assert abs(fd["summary"]["delta"] + 0.25) < 1e-12 and fd["summary"]["separated"] is True       # raw: refcv9 0.25 vs baseline 0.5
    assert abs(fd["delta_conservative"] - 0.25) < 1e-12 and fd["ci_conservative"]["separated"] is True    # conservative: +0.25, no longer LOWER


def test_bias_negative_is_not_credited(tmp_path):
    # own GT "CCDACD" (cruise 0,1,4: the baseline's decel at 1 is a false decel, FD 1/3); a's GT "CDDACD" (cruise 0,4): the baseline is FLATTERED by the swap (FD 0.0)
    a = write_dump(tmp_path, "a", A_PLAN, "CDDACD", v0_off=V0_SHIFT)
    b = write_dump(tmp_path, "b", B_PLAN, "CCDACD")
    doc = build(W, a, b, b_gt_from_a=True)
    fd = doc["rows"]["FD"]
    assert abs(fd["clock_bias"]["rate_b_own_gt"] - 1 / 3) < 1e-12 and fd["clock_bias"]["rate_b_a_gt"] == 0.0
    assert fd["clock_bias"]["bias"] < 0 and fd["clock_bias"]["shift"] == 0.0
    c, s = fd["ci_conservative"], fd["summary"]
    assert (c["delta"], c["lo"], c["hi"]) == (s["delta"], s["lo"], s["hi"])


# ------------------------------------------------------------------------------------------------------------------ 4. the verdict
def controls(mod, tmp_path) -> dict:
    """True = the control reads as required.  Real producer: all True.  Mutated producer: the targeted one False."""
    a = write_dump(tmp_path, "a", A_PLAN, A_GT, v0_off=V0_SHIFT)
    b = write_dump(tmp_path, "b", B_PLAN, OWN_GT)
    out = {}
    try:
        doc = build(mod, a, b, b_gt_from_a=True)
        plain = copy.deepcopy(doc)
        plain.pop("gt_source")
        out["C-RAW-SEPARATES"] = judge(plain)[0] == "PASS"            # the raw CI separates lower: W1 would PASS without the guard
        out["C-CONS-FAILS-W1"] = judge(doc)[0] == "FAIL"              # ... and the conservative read FAILS it
    except (mod.Refused, V.Refused):
        out["C-RAW-SEPARATES"], out["C-CONS-FAILS-W1"] = True, False
    return out


def test_verdict_conservative_fails_w1_where_raw_passes(tmp_path):
    assert controls(W, tmp_path) == {"C-RAW-SEPARATES": True, "C-CONS-FAILS-W1": True}


def test_verdict_w2_reads_conservative_direction(pos):
    a, b = pos
    doc = build(W, a, b, b_gt_from_a=True)
    md = doc["rows"]["MD"]
    assert md["summary"]["delta"] == 0.0                           # refcv9 MD 1.0 vs baseline 1.0 on a's GT: raw delta 0
    rr = V.w12_row_read(doc, "MD", "lower")
    assert rr["ok"] and abs(rr["delta"] - md["delta_conservative"]) < 1e-12 and rr["separated_worse"] is True     # shifted to +2/3: W2 (not separated worse) FAILS
    assert judge(doc)[1] == "FAIL"


def test_mutation_dropping_the_shift_is_red(tmp_path):
    real = W.clock_conservative

    def _no_shift(summary, rate_a_gt, rate_own_gt, n_own, n_a):
        cb, d, cons = real(summary, rate_a_gt, rate_own_gt, n_own, n_a)
        if summary is None:
            return cb, d, cons
        cb = dict(cb, shift=0.0)
        return cb, summary["delta"], dict(cons, shift=0.0, delta=summary["delta"], lo=summary["lo"], hi=summary["hi"], separated=summary["separated"])

    def _no_shift_no_bias(summary, rate_a_gt, rate_own_gt, n_own, n_a):
        return real(summary, rate_a_gt, rate_a_gt, n_own, n_a)           # bias forced to 0: a self-consistent record with the guard silently absent

    assert controls(W, tmp_path / "real")["C-CONS-FAILS-W1"] is True
    for name, fn in (("shift dropped", _no_shift), ("bias forced to 0", _no_shift_no_bias)):
        W.clock_conservative = fn
        try:
            c = controls(W, tmp_path / name.replace(" ", "_"))
        finally:
            W.clock_conservative = real
        assert c["C-CONS-FAILS-W1"] is False, (name, c)


def test_verdict_refuses_gt_source_a_without_ci_conservative(pos):
    a, b = pos
    doc = build(W, a, b, b_gt_from_a=True)
    bad = copy.deepcopy(doc)
    bad["rows"]["FD"].pop("ci_conservative")
    with pytest.raises(V.Refused, match="ci_conservative"):
        judge(bad)
    bad = copy.deepcopy(doc)
    bad["rows"]["MD"].pop("ci_conservative")
    with pytest.raises(V.Refused, match="ci_conservative"):
        judge(bad)


def test_verdict_refuses_an_inconsistent_ci_conservative(pos):
    a, b = pos
    doc = build(W, a, b, b_gt_from_a=True)
    for edit in (lambda r: r["ci_conservative"].update(lo=r["ci_conservative"]["lo"] - 1.0),
                 lambda r: r["ci_conservative"].update(separated=False),
                 lambda r: r["ci_conservative"].update(shift=0.0)):
        bad = copy.deepcopy(doc)
        edit(bad["rows"]["FD"])
        with pytest.raises(V.Refused):
            judge(bad)


def test_verdict_record_without_the_flag_reads_as_before(tmp_path):
    a, b = write_dump(tmp_path, "a", A_PLAN, OWN_GT), write_dump(tmp_path, "b", B_PLAN, OWN_GT)
    doc = build(W, a, b)
    row = doc["rows"]["FD"]
    assert V.w12_row_read(doc, "FD", "lower") == V.row_read(row, "lower", "w12.rows.FD")
    doc2 = copy.deepcopy(doc)
    doc2["rows"]["FD"]["ci_conservative"] = {"junk": 1}            # ignored without gt_source "a"
    assert V.w12_row_read(doc2, "FD", "lower") == V.row_read(row, "lower", "w12.rows.FD")


# ------------------------------------------------------------------------------------------------------------------ 5. CLI and the resume script
def test_cli_flag(pos, tmp_path):
    a, b = pos
    out = tmp_path / "w.json"
    common = ["--a-dump", str(a), "--b-dump", str(b), "--seed", "0", "--expect-episodes", str(NEP), "--population", "all", "--out", str(out)]
    assert W.main(common) == 2 and not out.exists()
    assert W.main(common + ["--b-gt-from-a"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["gt_source"] == "a"


def test_resume_script_always_passes_the_flag_and_documents_the_inputs():
    t = (HERE.parents[1] / "ops/r9e3_read/r9e3_s6c_resume.sh").read_text(encoding="utf-8")
    cmds = t.replace("\\\n", " ").splitlines()                   # join backslash continuations: the logical command lines
    w12_lines = [ln for ln in cmds if "r9_e3_w12.py" in ln and "--a-dump" in ln]
    assert len(w12_lines) == 1 and "--b-gt-from-a" in w12_lines[0]
    head = "\n".join(t.splitlines()[:40])
    for v in ("R9E3_W12_B_DUMP_ROOT = C:/Users/Admin/refcv8_eval_archive/battery/step48852ema_pf", "R9E3_W12_B_PLAN_DIR", "R9E3_BATTERY_CODE", "H2CN_DEPLOY8"):
        assert v in head, v
