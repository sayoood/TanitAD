"""test_r9e3_read.py -- the refcv9 E3 FINAL-READ harness (`stack/ops/r9e3_read/`) on SYNTHETIC data.  CPU only, no model, no GPU, no Thor.  E3-READ, 2026-11-29.

Everything imports the harness's REAL modules; the only fakes are what a dev box cannot have (a model, a Thor, real rasters).  Each guard has a deliberate-regression arm:

  * all-window filter   RED: a missing clip, an unknown clip, a per-clip / total count mismatch => refuses; the E2 DEV filter on the same list drops HOLD (so the wrapper is not a no-op).
  * readers             all-window, stamped (split "all", T1, infer_seed); RED: a dump missing a HOLD clip => REFUSED ('all' must mean 139 episodes); the stamped documents are read by the judge.
  * compliance          paired r9 - r8 rows read by the judge's `row_read`; RED: different eid vectors => REFUSED.
  * s6c_hold3           the judge shape (HOLD.rate ...); RED: a dev read cannot be a judge file; a captured vector that does not reproduce the scorer's BASE row => REFUSED.
  * kbase               sha match + numeric re-fit comparison; RED: a one-leaf change => not reproduced; a truncated registered sha => REFUSED; no re-fit => null (K-BASE open).
  * map_paired          the drivable-union IoU counts; the paired rows read by the judge.
  * trace check / done-marker helpers
  * roll.sh             a DRY RUN: ONE lock hold; both arms x seeds 0,1; camera-blind x2; dumps x2 (--split hold); MAPSEL x4 (all windows wrapper); the done-marker refusal (exit 6) and the
                        trainer-alive refusal; unset pins (exit 4); --extra-arm stays out of INPUTS.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops" / "r9e3_read"
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests"), str(ROOT / "ops" / "r9e2_read"), str(OPS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_r9_e2_families as TF  # noqa: E402  (the E2 reader's own synthetic dump writer)
import test_r9_e3_verdict as TV  # noqa: E402  (the judge's fixtures)

import r9_e3_verdict as V  # noqa: E402
import r9e3_readers as RDR  # noqa: E402
import r9e3_compliance as COMP  # noqa: E402
import r9e3_kbase as KB  # noqa: E402
import r9e3_tools as TL  # noqa: E402

BASH = shutil.which("bash")


def _bash_ok():
    if not BASH:
        return False
    try:
        r = subprocess.run([BASH, "-c", "echo $BASH_VERSION"], capture_output=True, text=True, encoding="utf-8", timeout=60)
        return r.returncode == 0 and bool(r.stdout.strip())
    except Exception:
        return False


needs_bash = pytest.mark.skipif(not _bash_ok(), reason="no working bash (the roll is a Thor-side bash tool)")
SH = OPS / "r9e3_roll.sh"
SH_RESUME = OPS / "r9e3_s6c_resume.sh"


@pytest.fixture(autouse=True)
def _restore_imports():
    mp, path, mods = list(sys.meta_path), list(sys.path), set(sys.modules)
    yield
    sys.meta_path[:] = mp
    sys.path[:] = path
    for m in set(sys.modules) - mods:                                   # only this repo's modules: re-importing torch / numpy in one process breaks
        f = str(getattr(sys.modules.get(m), "__file__", "") or "")
        if f.startswith(str(ROOT.parent)):
            sys.modules.pop(m, None)


def _split_file(tmp_path, dev_clips=TF.DEV_CLIPS, hold_clips=TF.HOLD_CLIPS, wpe=TF.NW):
    j = {"DEV": {"sha12": [TF.sha12(c) for c in dev_clips], "n_windows_s2": len(dev_clips) * wpe, "windows_per_episode": {TF.sha12(c): [wpe] for c in dev_clips}},
         "HOLD": {"sha12": [TF.sha12(c) for c in hold_clips], "n_windows_s2": len(hold_clips) * wpe, "windows_per_episode": {TF.sha12(c): [wpe] for c in hold_clips}}}
    p = tmp_path / "split.json"
    p.write_text(json.dumps(j), encoding="utf-8")
    return p, j


# ================================================================= the all-window battery filter
def test_all_window_filter_keeps_everything_and_refuses_a_different_set(tmp_path):
    import run_battery_r9_e3 as B3
    import run_battery_r9_e2 as B2
    _, j = _split_file(tmp_path)
    dev, hold = set(j["DEV"]["sha12"]), set(j["HOLD"]["sha12"])
    full = {c: list(range(TF.NW)) for c in TF.DEV_CLIPS + TF.HOLD_CLIPS}
    census = {}
    kept = B3.make_all_window_filter(lambda *_: full, dev, hold, j, census)(None, None)
    assert kept == full and census["n_clips"] == 11 and census["n_windows"] == 11 * TF.NW and "ALL-WINDOWS" in census["mode"]
    assert B2.make_dev_window_filter(lambda *_: full, dev, hold, j, {})(None, None) != full                    # the E2 filter drops HOLD: the wrapper is not a no-op
    for bad, why in (({c: w for c, w in full.items() if c != "clipH0"}, "missing clip"), ({**full, "clipX": [0]}, "unknown clip"),
                     ({**full, "clipD0": [0, 1]}, "per-clip count"), ({c: w[:-1] for c, w in full.items()}, "every clip short")):
        with pytest.raises(SystemExit):
            B3.make_all_window_filter(lambda *_, b=bad: b, dev, hold, j, {})(None, None)


def test_all_window_battery_main_installs_the_all_filter_on_the_e2_driver(monkeypatch):
    import run_battery_r9_e3 as B3
    import run_battery_r9_e2 as B2
    seen = {}
    monkeypatch.setattr(B2, "main", lambda argv=None: seen.setdefault("filter", B2.make_dev_window_filter) and 0)
    assert B3.main(["--tag", "x"]) == 0 and seen["filter"] is B3.make_all_window_filter


# ================================================================= readers
def _dumps(tmp_path, clips_b=None):
    clips = TF.DEV_CLIPS + TF.HOLD_CLIPS
    TF.write_dump(tmp_path / "good", clips, 0.02, 1, sparse=True)
    TF.write_dump(tmp_path / "bad", clips_b or clips, 0.25, 2, sparse=True)
    return tmp_path / "good", tmp_path / "bad"


def test_readers_are_all_window_stamped_and_the_judge_reads_them(tmp_path):
    split, _ = _split_file(tmp_path)
    a, b = _dumps(tmp_path)
    for mode in ("families", "camblind", "egofloor"):
        out = tmp_path / f"{mode}.json"
        assert RDR.main([mode, "--a-dump", str(a), "--b-dump", str(b), "--seed", "1", "--split", str(split), "--out", str(out)]) == 0
        d = json.loads(out.read_text(encoding="utf-8"))
        assert d["split"] == "all" and d["infer_seed"] == 1 and d["tier"].startswith("T1") and d["n_windows_paired"] == 11 * TF.NW and "ALL eval139" in d["windows"]
        if mode == "families":
            rep = V.families_report(d)
            assert all(rep[f]["status"] in ("PASS", "FAIL") and rep[f]["n_rows"] >= 1 for f in V.FAMILIES) and rep["STRATEGIC"]["status"] == "NOT-SUPPLIED"
        else:
            assert set(d["rows"]) == {"ade_m", "LONGITUDINAL", "LATERAL", "TACTICAL"} and all(V.row_read(r, None, k)["ok"] for k, r in d["rows"].items())
    loaded, prov = V.load_doc(out, "egofloor", "all", "T1", seed=1)
    assert loaded["split"] == "all" and prov["tier"].startswith("T1")
    with pytest.raises(V.Refused):
        V.load_doc(out, "egofloor", "all", "T1", seed=0)                                                      # the seed stamp is the slot's


def test_RED_a_dump_missing_a_hold_clip_is_refused_not_narrowed(tmp_path):
    split, _ = _split_file(tmp_path)
    a, b = _dumps(tmp_path, clips_b=TF.DEV_CLIPS + TF.HOLD_CLIPS[:-1])
    assert RDR.main(["families", "--a-dump", str(a), "--b-dump", str(b), "--seed", "0", "--split", str(split), "--out", str(tmp_path / "o.json")]) == 2
    assert not (tmp_path / "o.json").exists()


def test_RED_the_e2_dev_reader_would_have_narrowed_the_same_dumps(tmp_path):
    import r9_e2_families as F
    split, j = _split_file(tmp_path)
    a, b = _dumps(tmp_path)
    doc = F.build(a, b, mode="families", dev={*j["DEV"]["sha12"]}, labels=("A", "B"))
    assert doc["n_windows_paired"] == 8 * TF.NW < 11 * TF.NW                                                  # DEV only: the reason this wrapper exists


def test_strategic_merge_replaces_the_stamp_and_refuses_a_seed_swap(tmp_path):
    split, _ = _split_file(tmp_path)
    a, b = _dumps(tmp_path)
    fam = tmp_path / "f.json"
    assert RDR.main(["families", "--a-dump", str(a), "--b-dump", str(b), "--seed", "0", "--split", str(split), "--out", str(fam)]) == 0
    row = TV.prec(0.1, True, "higher")
    pair = tmp_path / "pair.json"
    pair.write_text(json.dumps({"STRATEGIC": {"status": "REPORT-ONLY", "S-GOAL.plan.nav_true": row, "S-DEC": {"status": "NOT-COMPUTABLE", "reason": "no head", "n": 0, "tier": "T1*"}}}), encoding="utf-8")
    assert RDR.main(["strategic", "--seed", "1", "--pair", str(pair), "--merge-into", str(fam)]) == 2           # a seed-1 merge into a seed-0 file
    assert RDR.main(["strategic", "--seed", "0", "--pair", str(pair), "--merge-into", str(fam)]) == 0
    rep = V.families_report(json.loads(fam.read_text(encoding="utf-8")))
    assert rep["STRATEGIC"]["status"] == "REPORT-ONLY" and "S-GOAL.plan.nav_true" in rep["STRATEGIC"]["rows"] and "S-DEC" in rep["STRATEGIC"]["not_computable"]


# ================================================================= compliance
def _vecs(p, a, eid, clip=None):
    n = len(eid)
    np.savez(p, eid=np.asarray(eid), clip=np.asarray(clip if clip is not None else np.arange(n)),
             **{m: np.asarray(a[m], float) for m in COMP.METRICS})


def test_compliance_rows_are_paired_stamped_and_read_by_the_judge(tmp_path):
    rng = np.random.default_rng(0)
    eid = np.repeat(np.arange(30), 20)
    base = {m: (rng.random(len(eid)) < 0.3).astype(float) for m in COMP.METRICS}
    better = {m: np.where(rng.random(len(eid)) < 0.8, 0.0, base[m]) for m in COMP.METRICS}
    better["lane_cross"][5] = np.nan
    _vecs(tmp_path / "a.npz", better, eid)
    _vecs(tmp_path / "b.npz", base, eid)
    out = tmp_path / "c.json"
    assert COMP.main(["--a", str(tmp_path / "a.npz"), "--b", str(tmp_path / "b.npz"), "--seed", "0", "--out", str(out)]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["split"] == "hold" and d["tier"].startswith("T1") and d["infer_seed"] == 0 and set(d["rows"]) == set(COMP.METRICS)
    for m in COMP.METRICS:
        r = V.row_read(d["rows"][m], "lower", m)
        assert r["ok"] and r["delta"] < 0 and r["separated_better"] and "episode_cluster" in r["estimator"]
    assert d["rows"]["lane_cross"]["n_dropped_nonfinite_either"] >= 1
    V.load_doc(out, "compliance", "hold", "T1", seed=0)


def test_RED_compliance_refuses_different_window_rows(tmp_path):
    eid = np.repeat(np.arange(10), 5)
    v = {m: np.zeros(len(eid)) for m in COMP.METRICS}
    _vecs(tmp_path / "a.npz", v, eid)
    _vecs(tmp_path / "b.npz", v, np.roll(eid, 1))
    with pytest.raises(SystemExit, match="differ"):
        COMP.build(tmp_path / "a.npz", tmp_path / "b.npz", 0)


# ================================================================= s6c_hold3
def test_s6c_hold3_judge_shape_and_the_capture_check(tmp_path):
    import s6c_hold3 as S3
    read = {"subset": "hold", "rate": 0.08, "n": 100, "bootstrap": {"lo": 0.05, "hi": 0.11}, "tier": "T1 self-action open loop on logged eval139 frames (not driving performance)",
            "estimator": "episode-cluster bootstrap", "infer_seed": 1}
    j = S3.judge_doc(read, 1, "/x/split.json")
    p = tmp_path / "s6c.json"
    p.write_text(json.dumps(j), encoding="utf-8")
    doc, prov = V.load_doc(p, "s6c_r9", "hold", "T1", seed=1)                                                 # the judge's own stamp rules accept it
    assert doc["HOLD"]["rate"] == 0.08 and prov["split"] == "hold"
    with pytest.raises(SystemExit):
        S3.judge_doc(dict(read, subset="dev"), 1, "/x")                                                       # a dev / all control read is never a judge file
    eid = np.repeat(np.arange(5), 4)
    rng = np.random.default_rng(1)
    vecs = {m: np.where(rng.random(20) < 0.2, np.nan, (rng.random(20) < 0.3).astype(float)) for m in S3.METRICS}
    calls = [{"metric": m, "base": vecs[m], "eid": eid} for m in S3.METRICS]
    rows = {m: {"rate": float(np.nanmean(v)), "n": int(np.isfinite(v).sum())} for m, v in vecs.items()}
    assert set(S3.check_vectors(calls, rows)) == set(S3.METRICS)
    swapped = [calls[1], calls[0], calls[2]]
    with pytest.raises(SystemExit, match="does not reproduce"):                                              # RED: the scorer's call order changed
        S3.check_vectors([dict(c, metric=m) for c, m in zip(swapped, S3.METRICS)], rows)
    with pytest.raises(SystemExit, match="expected 3"):
        S3.check_vectors(calls[:2], rows)


def test_s6c_hold3_capture_patches_the_wrapper_not_the_scorer(tmp_path):
    import s6c_hold3 as S3
    import s6c_hold as H
    S3.CAP3["calls"].clear()
    census = {}

    class PR:
        @staticmethod
        def paired_cell(x, base, eid, *a, **k):
            return "orig"
    orig, wrapped = S3.make_capture3(PR, census)
    for _ in range(4):
        assert wrapped(np.zeros(3), np.ones(3), [1, 2, 3]) == "orig"
    assert len(S3.CAP3["calls"]) == 3 and [c["metric"] for c in S3.CAP3["calls"]] == list(S3.METRICS) and "base_vec" in census
    assert hasattr(H, "make_paired_capture") and H.make_paired_capture is not S3.make_capture3             # s6c_hold itself is untouched until main() patches it


# ================================================================= kbase
def test_kbase_sha_and_numeric_refit(tmp_path):
    banked = tmp_path / "banked.json"
    banked.write_text(json.dumps({"g": [0.5, 0.25], "n": {"a": 1.0, "s": "x"}}), encoding="utf-8")
    sha = KB.sha256_file(banked)
    reg = tmp_path / "reg.sha256"
    reg.write_text(sha + "\n", encoding="utf-8")
    d0 = KB.build(reg, banked)
    assert d0["sha256_match"] is True and d0["forward_refit_reproduces"] is None                              # re-fit not run: K-BASE OPEN
    same = tmp_path / "same.json"
    same.write_text(json.dumps({"n": {"s": "x", "a": 1.0}, "g": [0.5, 0.25]}), encoding="utf-8")             # byte-different, numerically identical
    d1 = KB.build(reg, banked, same)
    assert d1["forward_refit_reproduces"] is True and d1["sha256_rederived"] != sha and d1["comparison"]["numeric_leaves"] == 3
    off = tmp_path / "off.json"
    off.write_text(json.dumps({"g": [0.5, 0.2500001], "n": {"a": 1.0, "s": "x"}}), encoding="utf-8")
    d2 = KB.build(reg, banked, off)
    assert d2["forward_refit_reproduces"] is False and d2["comparison"]["n_differing_keys"] == 1
    assert KB.build(reg, banked, off, tol=1e-3)["forward_refit_reproduces"] is True                           # a tolerance is the MM's, only by flag
    reg.write_text(sha[:16] + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="64-hex"):
        KB.build(reg, banked)
    reg.write_text("0" * 64 + "\n", encoding="utf-8")
    assert KB.build(reg, banked)["sha256_match"] is False
    out = tmp_path / "k.json"
    reg.write_text(sha + "\n", encoding="utf-8")
    assert KB.main(["--registered-sha", str(reg), "--banked", str(banked), "--rederived", str(same), "--out", str(out)]) == 0
    k = json.loads(out.read_text(encoding="utf-8"))
    assert k["sha256_match"] is True and k["forward_refit_reproduces"] is True                               # exactly what the judge reads


# ================================================================= map_paired (counts + judge)
def test_drv_iou_counts_and_the_paired_rows_are_read_by_the_judge(tmp_path):
    import r9e3_map_paired as MP
    gt = np.full((400, 600), 255, np.uint8)
    gt[:, :300] = 1                                   # drivable
    gt[:, 300:450] = 7                                # sidewalk (not drivable)
    pd = np.zeros((400, 600), np.uint8)
    pd[:, :200] = 200                                 # predicts drivable on 200 of the 300 drivable columns, no false positive
    f = tmp_path / "e000_w0000.npz"
    np.savez(f, gt=gt, pdrv=pd)
    names, c = MP.drv_counts_per_file([f], 128)
    assert names == [f.name] and c.shape == (1, 4, 3)
    assert c[0, 0].tolist() == [50 * 200, 0, 50 * 100]                                                        # band 0-5 m: 50 rows
    iou = MP.iou_keys(c[0])
    assert set(iou) == {"drv_iou_0_5", "drv_iou_5_10", "drv_iou_10_20", "drv_iou_20_40"} and abs(iou["drv_iou_0_5"] - 2 / 3) < 1e-12
    assert set(iou) == set(V.MAP4_ROWS)                                                                       # the judge's names
    from taniteval import ci
    units_a = [np.array([[100.0, 85.0 + 2 * i, 0, 0, 0, 0]] * 4) for i in range(6)]
    units_b = [np.array([[100.0, 55.0 + 2 * i, 0, 0, 0, 0]] * 4) for i in range(6)]
    res = ci.paired_stat_cluster_bootstrap(units_a, units_b, list(range(6)), lambda us: {"x": float(sum(u[0, 1] for u in us) / sum(u[0, 0] for u in us))}, n_boot=200, seed=0)
    r = V.row_read(dict(res["x"], better="higher"), "higher", "x")
    assert r["ok"] and r["delta"] > 0


# ================================================================= trace / done-marker helpers
def test_trace_final_check_wants_dev_plus_hold(tmp_path):
    split, j = _split_file(tmp_path)
    want = (len(TF.DEV_CLIPS) + len(TF.HOLD_CLIPS)) * TF.NW

    def trace(name, n, final=True, meta_n=None):
        p = tmp_path / name
        np.savez(p, ws=np.arange(n), meta_json=np.array(json.dumps({"final": final, "n_windows": n if meta_n is None else meta_n})))
        return str(p)
    assert TL.check_final_all(trace("ok.npz", want), split) == (True, str(want))
    dev_only = len(TF.DEV_CLIPS) * TF.NW
    for name, kw, n in (("dev_only", {}, dev_only), ("partial", dict(final=False), want), ("lying", dict(meta_n=dev_only), want), ("plus", {}, want + 1)):
        assert TL.check_final_all(trace(name + ".npz", n, **kw), split)[0] is False, name                      # RED arms
    assert TL.main(["final", str(tmp_path / "ok.npz"), str(split)]) == 0 and TL.main(["final", str(tmp_path / "dev_only.npz"), str(split)]) == 1


def test_summary_done_wants_done_true_at_73280(tmp_path):
    for body, ok in (({"done": True, "final_step": 73280}, True), ({"done": True, "final_step": 36000}, False), ({"done": False, "final_step": 73280}, False), ({"final_step": 73280}, False)):
        p = tmp_path / "s.json"
        p.write_text(json.dumps(body), encoding="utf-8")
        assert TL.summary_done(p)[0] is ok
    assert TL.summary_done(tmp_path / "nope.json")[0] is False


# ================================================================= roll.sh: structure by a DRY RUN
def _sh_pins(text):
    return re.search(r'^PINS="([^"]+)"', text, re.M).group(1).split()


def _run_sh(tmp_path, args=(), drop=(), env_extra=None, dry=True, script=SH):
    out = tmp_path / "out"
    env = {k: f"/thor/{k.lower()}" for k in _sh_pins(script.read_text(encoding="utf-8"))}
    env.update(R9E3_OUT=out.as_posix(), R9E3_PY="/thor/py", R9E3_TREE="/thor/tree", R9E3_COMMIT="9b71d987e6cb148daf22ab65fb149aeed27d49ec", R9E3_DRY="1" if dry else "0")
    for k in drop:
        env.pop(k, None)
    env.update(env_extra or {})
    e = dict(os.environ, MSYS_NO_PATHCONV="1", PYTHONDONTWRITEBYTECODE="1")
    for k in list(e):
        if k.startswith(("R9E3_", "R9E2_", "L1_", "PF_", "R8_")):
            e.pop(k)
    e.update(env)
    r = subprocess.run([BASH, Path(script).as_posix(), *args], capture_output=True, text=True, encoding="utf-8", env=e, timeout=120, stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout.replace("\r", ""), r.stderr.replace("\r", ""), out


def _structure(out: str, extra=None) -> list:
    bad = []
    out = out.replace("\\,", ",")
    lines = out.splitlines()
    dry = [ln for ln in lines if ln.startswith("[dry] ") and not ln.startswith("[dry] require")]       # the `need` pre-checks name every script; they are not commands

    def cmds(name):
        return [ln for ln in dry if name in ln]
    marks = [m.group(1) for ln in lines for m in [re.match(r"ZZR9E3ROLL-([A-Z0-9-]+)ZZ", ln)] if m]
    want = ["START", "INPUTS-OK", "LOCK-WAIT", "LOCK-TAKEN", "GPU-CHECK", "ROLL-START", "ROLL-DONE", "ROLL-START", "ROLL-DONE", "FLOOR-DUMP-DONE", "FLOOR-DUMP-DONE",
            "CAMBLIND-START", "CAMBLIND-DONE", "CAMBLIND-START", "CAMBLIND-DONE", "DUMP-START", "DUMP-DONE", "DUMP-START", "DUMP-DONE",
            "MAPSEL-START", "MAPSEL-DONE", "MAPSEL-START", "MAPSEL-DONE", "MAPSEL-START", "MAPSEL-DONE", "MAPSEL-START", "MAPSEL-DONE"]
    if extra:
        want += ["ROLL-START", "ROLL-DONE"]
    want += ["LOCK-RELEASED", "FAMILIES-DONE", "DISTKEEP-DONE", "CAMBLIND-READ-DONE", "EGOFLOOR-READ-DONE", "STRATEGIC-DONE",          # STRATEGIC in full (PI 2026-11-16)
             "FAMILIES-DONE", "DISTKEEP-DONE", "CAMBLIND-READ-DONE", "EGOFLOOR-READ-DONE", "STRATEGIC-DONE",
             "EVAL-DONE", "EVAL-DONE", "MAP-PAIRED-DONE"]
    if extra:
        want += ["EXTRA-DONE", "EXTRA-DONE"]
    want += ["OFFTHOR-READY", "INPUTS-WRITTEN", "DRY-DONE"]
    if marks != want:
        bad.append(f"marker-order {marks}")
    locks = [ln for ln in dry if "flock" in ln]
    if len(locks) != 1:
        bad.append(f"one-lock-hold {len(locks)}")
    rolls = cmds("run_battery_r9_e3.py")
    if len(rolls) != 2 + (1 if extra else 0) or ["E3_R9_pf" in rolls[0], "E3_R8_pf" in rolls[1]] != [True, True]:
        bad.append("rolls-R9-then-R8")
    for flag in ("--no-baselines", "--lock-held", "--no-g0", "--infer-seeds 0,1", "--out-root", "model_ema.pt", "config.json"):
        if not all(flag in r for r in rolls):
            bad.append(f"roll-flag {flag}")
    if any("--split dev" in ln for ln in dry):
        bad.append("a DEV split reached a command")
    dumps = cmds("r9_e1_dump.py")
    if len(dumps) != 2 or not all("--split hold" in d and "--require-ema" in d for d in dumps) or "dump_R9" not in dumps[0] or "dump_R8" not in dumps[1]:
        bad.append("dumps-R9-then-R8-on-hold")
    cb = cmds("camblind_roll_r9_e2.py")
    if len(cb) != 2 or not all("--require-seal" in c and "--camera derange" in c and "--os-only" in c and "E3_R9_pf/windows_s" in c for c in cb):
        bad.append("camblind-x2-on-the-all-window-windows-file")
    ms = cmds("mapsel_roll_r9_e3.py")
    if len(ms) != 4 or sorted(("E3_R9_mapsel" in m, "--infer-seed 0" in m) for m in ms) != [(False, False), (False, True), (True, False), (True, True)] or not all("--require-seal" in m for m in ms):
        bad.append("mapsel-R9-R8-x-seeds-through-the-all-window-wrapper")
    if any("mapsel_roll_r9_e2.py" in ln or "run_battery_r9_e2.py" in ln for ln in dry):
        bad.append("the E2 DEV drivers were called directly")
    ev = cmds("r9_e1_eval.py")
    if len(ev) != 2 or not all("--split hold" in e and "--map-beside-d3" in e and "--lift-valid" in e for e in ev) or "--packs-b" not in ev[0] or "--packs-b" in ev[1]:
        bad.append("eval-R9-paired-vs-R8-and-R8-on-hold")
    if not cmds("r9e3_map_paired.py"):
        bad.append("map-paired")
    fam = cmds("r9e3_readers.py")
    if sum(" families " in f for f in fam) != 2 + (2 if extra else 0) or sum(" distkeep " in f for f in fam) != 2 + (2 if extra else 0) or sum(" camblind " in f for f in fam) != 2:
        bad.append("readers")
    ef = [f for f in fam if " egofloor " in f]                                   # the reader pairs refcv9 against the floor dump the roll built, at both seeds
    if len(ef) != 2 or not all("--b-dump" in f and "floor_dump/s" in f and "--a-dump" in f and "E3_R9_pf/dump_s" in f for f in ef):
        bad.append("egofloor-reader-x2-against-the-floor-dump")
    fd = cmds("r9e3_floor.py")                                                   # hold_r9_w5_floorclock: the floor dump is built at READ time from the pinned corrected-clock table and the roll's OWN R8 dump
    if len(fd) != 2 or not all(" dump " in f and "--table" in f and "FLOOR_S2_eval139_corrclock.npz" in f and "--out-root" in f and "floor_dump" in f for f in fd)             or [f"E3_R8_pf/dump_s{s}" in f and f"--seeds {s}" in f for s, f in enumerate(fd)] != [True, True] or any("--clock" in f or " table " in f for f in fd):
        bad.append("floor-dump-x2-from-the-pinned-corrected-table-and-the-rolls-own-R8-dump")
    i_r8 = next((i for i, ln in enumerate(dry) if "run_battery_r9_e3.py" in ln and "E3_R8_pf" in ln), None)
    i_fd = next((i for i, ln in enumerate(dry) if "r9e3_floor.py" in ln), None)
    i_cb = next((i for i, ln in enumerate(dry) if "camblind_roll_r9_e2.py" in ln), None)
    if None in (i_r8, i_fd, i_cb) or not i_r8 < i_fd < i_cb:
        bad.append("the-floor-dump-comes-right-after-the-R8-roll-and-before-the-camera-blind-roll")
    if "REFCV6_REMAP_OVERRIDES=" not in dumps[1] or "remap_r8_dump.json" not in dumps[1] or "REFCV6_REMAP_OVERRIDES=" in dumps[0]:
        bad.append("R8-dump-remap-adds-join-defect-masks-and-R9-keeps-the-stock-remap")
    if len({re.search(r"--gates-json (\S+)", e).group(1) for e in ev}) != 1:
        bad.append("P=R-gate: BOX-1..3 must read BOTH arms at ONE shared gate file (E2 precedent)")
    lock_i = next((i for i, ln in enumerate(dry) if "flock" in ln), None)
    rel_i = next((i for i, ln in enumerate(dry) if "release the GPU lock" in ln), None)
    gpu = [i for i, ln in enumerate(dry) if any(t in ln for t in ("run_battery_r9_e3", "mapsel_roll_r9_e3", "camblind_roll_r9_e2", "r9_e1_dump"))]
    if lock_i is None or rel_i is None or not all(lock_i < i < rel_i for i in gpu):
        bad.append("a GPU step outside the lock hold")
    if any(i < rel_i for i, ln in enumerate(dry) if any(t in ln for t in ("r9e3_readers", "r9_e1_eval", "r9e3_map_paired", "r9e3_inputs", "r9_e3_verdict"))):
        bad.append("a CPU stage inside the lock hold")
    if not cmds("r9_e3_verdict.py") or not cmds("r9e3_inputs.py"):
        bad.append("inputs-then-judge")
    return bad


@needs_bash
def test_dry_run_structure(tmp_path):
    rc, out, err, o = _run_sh(tmp_path)
    assert rc == 0, err
    assert _structure(out) == []
    assert not o.exists(), "a dry run created the output dir"
    assert "ABSENT -- a real run would refuse here, exit 6" in out
    assert "no python" not in err and "Traceback" not in err


@needs_bash
def test_RED_the_new_dry_run_checks_bite(tmp_path):
    """E3-READ2: the structure check must go RED when the R8 dump loses its remap, when the floor reader is absent, or when the two arms read different P=R gate files."""
    rc, out, err, _ = _run_sh(tmp_path)
    assert rc == 0, err
    assert any("R8-dump-remap" in b for b in _structure(re.sub(r"REFCV6_REMAP_OVERRIDES=\S*remap_r8_dump\.json", "", out)))
    assert any("egofloor-reader" in b for b in _structure(out.replace(" egofloor ", " xegofloor ")))
    assert any("floor-dump-x2" in b for b in _structure(out.replace("FLOOR_S2_eval139_corrclock.npz", "FLOOR_S2_eval139.npz")))                  # the OLD (unshifted) table name must not pass the structure check
    assert any("floor-dump-x2" in b for b in _structure(out.replace("--like-dump", "--xlike-dump").replace("E3_R8_pf/dump_s", "E3_R9_pf/dump_s")))   # nor a floor dump built from another arm's dump
    assert any("P=R-gate" in b for b in _structure(re.sub(r"--gates-json (\S+)", r"--gates-json .other", out, count=1)))


@needs_bash
def test_dry_run_with_an_extra_arm_keeps_it_out_of_the_inputs(tmp_path):
    rc, out, err, _ = _run_sh(tmp_path, ["--extra-arm", "NAVG=/thor/navg/model_ema.pt"])
    assert rc == 0, err
    assert _structure(out, extra=True) == []
    assert "E3_X_NAVG_pf" in out and "/extra/NAVG" in out.replace("\\", "/")
    inp = [ln for ln in out.splitlines() if "r9e3_inputs.py" in ln and ln.startswith("[dry] ") and not ln.startswith("[dry] require")]
    assert len(inp) == 1 and "E3_X_" not in inp[0] and "/extra/" not in inp[0].replace("\\", "/")
    assert "NOT an input of the judge" in out
    assert "extra" not in (OPS / "r9e3_inputs.py").read_text(encoding="utf-8")                                # the writer reads named files only: no extra/ path anywhere


@needs_bash
@pytest.mark.parametrize("bad", ["--extra-arm", "--extra-arm NAME", "--extra-arm R9=/x", "--extra-arm a-b=/x", "--extra-arm =/x", "--bogus"])
def test_bad_extra_arm_arguments_are_refused(tmp_path, bad):
    rc, _, err, _ = _run_sh(tmp_path, bad.split())
    assert rc == 4, err


@needs_bash
def test_unset_pin_is_refused_exit_4(tmp_path):
    for pin in _sh_pins(SH.read_text(encoding="utf-8")):
        rc, out, err, _ = _run_sh(tmp_path, drop=[pin])
        assert rc == 4 and pin in err and "ROLL-START" not in out, pin


@needs_bash
def test_strategic_is_a_required_pin_with_its_sha_and_its_output_dir(tmp_path):
    """PI 2026-11-16 ("strategic is not paused anymore"): E3's read reports STRATEGIC in full, so the v7.2 EVAL labels are a REQUIRED pin (the unset-pin
    test above refuses its drop), pinned by sha256 to the banked release, set in the Thor env file, and the roll creates the strategic output dir --
    strategic_paired.py does not create its --out parent, so without the mkdir every table write fails and the block silently stays NOT-SUPPLIED."""
    sh = SH.read_text(encoding="utf-8")
    assert "R9E3_V72_LABELS" in _sh_pins(sh)
    assert 'V72_LABELS_SHA="78d908f0104b1468528bbb4f0b395ded0d3efc6ff6b57883636086abbba4695b"' in sh
    assert re.search(r'ST="\$RD/strategic"; \[ "\$DRY" = 1 \] \|\| mkdir -p "\$ST"', sh), "the strategic output dir is never created"
    env = (OPS / "r9e3_read_env.thor.sh").read_text(encoding="utf-8")
    assert re.search(r"^export R9E3_V72_LABELS=\S+/s2_labels_v7\.2_eval\.jsonl\.gz", env, re.M)
    assert not re.search(r"unset on purpose[^\n]*R9E3_V72_LABELS", env), "the env file still leaves the strategic labels unset"
    rc, out, err, _ = _run_sh(tmp_path)
    assert rc == 0, err
    assert "[dry] require sha256(/thor/r9e3_v72_labels) == 78d908f0104b1468528bbb4f0b395ded0d3efc6ff6b57883636086abbba4695b" in out
    for s in (0, 1):
        assert f"--labels /thor/r9e3_v72_labels --arm E3_R9 --out " in out and f"strategic --seed {s} --pair " in out, s


@needs_bash
def test_pose_sync_env_and_bad_commit_are_refused(tmp_path):
    assert _run_sh(tmp_path, env_extra={"R8_NO_POSE_SYNC": "1"})[0] == 4
    assert _run_sh(tmp_path, env_extra={"R9E3_COMMIT": "XYZ"})[0] == 4
    assert _run_sh(tmp_path, env_extra={"R9E3_COMMIT": "abc123"})[0] == 4


def _run_dir(tmp_path, summary=None, model=True):
    r = tmp_path / "run"
    r.mkdir(exist_ok=True)
    if summary is not None:
        (r / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    if model:
        (r / "model_ema.pt").write_bytes(b"x")
    return r


@needs_bash
@pytest.mark.parametrize("summary,model", [(None, True), ({"done": False, "final_step": 73280}, True), ({"done": True, "final_step": 36000}, True), ({"done": True, "final_step": 73280}, False),
                                           ({"done": "true", "final_step": 73280}, True)])
def test_a_real_run_refuses_while_e3_lacks_the_done_marker(tmp_path, summary, model):
    run = _run_dir(tmp_path, summary, model)
    rc, out, err, o = _run_sh(tmp_path, dry=False, env_extra={"R9E3_R9_RUN": run.as_posix()})
    assert rc == 6 and "not done" in err and not o.exists() and "LOCK" not in out


@needs_bash
def test_a_real_run_refuses_while_a_trainer_is_alive(tmp_path):
    run = _run_dir(tmp_path, {"done": True, "final_step": 73280})
    pidf = run / "train.pid"
    p = subprocess.Popen([BASH, "-c", f"sleep 40 & echo $! > '{pidf.as_posix()}'; wait"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(50):
            if pidf.exists() and pidf.read_text().strip():
                break
            time.sleep(0.1)
        rc, out, err, o = _run_sh(tmp_path, dry=False, env_extra={"R9E3_R9_RUN": run.as_posix()})
        assert rc == 6 and "trainer" in err and not o.exists()
    finally:
        p.kill()
    pidf.write_text("999999\n")                                                                              # a dead pid is NOT a live trainer: the next refusal is something else
    rc, out, err, _ = _run_sh(tmp_path, dry=False, env_extra={"R9E3_R9_RUN": run.as_posix()})
    assert "trainer" not in err


@needs_bash
def test_roll_script_has_one_lock_and_no_forbidden_idioms():
    t = SH.read_text(encoding="utf-8")
    assert t.count("take_lock \"$LOCK_MAX_S\"") == 1 and t.count("release_lock") >= 2
    assert "pgrep" not in t.replace("no `pgrep -f`", "") and "pkill" not in t
    assert "r9e2_dev_filter" not in t and "--split dev" not in t
    assert "rm -rf" not in t.replace('rm -rf "$O"', "").replace('rm -rf "$MD/rast_s$S" "$MD/dump_s$S"', "").replace('rm -rf "$MD/dump_s$S"', "").replace('rm -rf "${FLOOR_ROOT:?}/s$S"', "")   # only its own re-creatable temp (the floor dump is rebuilt from the pinned table)
    assert "HF_TOKEN" in t and "-u HF_TOKEN" in t and "Keys.txt" not in t


@needs_bash
def test_resume_script_refuses_unset_pins_and_dry_runs(tmp_path):
    rc, out, err, _ = _run_sh(tmp_path, drop=["R9E3_RD"], script=SH_RESUME, dry=True)
    assert rc == 4 and "R9E3_RD" in err
    rc, out, err, _ = _run_sh(tmp_path, script=SH_RESUME, dry=True, env_extra={"R9E3_TREE": "/thor/tree"})
    assert rc == 0, err
    dry = [ln for ln in out.splitlines() if ln.startswith("[dry] ")]
    assert sum("s6c_hold3.py" in ln for ln in dry) == 4 and sum("--subset hold" in ln for ln in dry if "s6c_hold3.py" in ln) == 4
    assert sum("--judge-out" in ln for ln in dry) == 2 and sum("r9e3_compliance.py" in ln for ln in dry) == 2 and sum("r9_e3_w12.py" in ln for ln in dry) == 2
    assert sum("r9e3_kbase.py" in ln for ln in dry) == 1 and sum("r9e3_inputs.py" in ln for ln in dry) == 1 and sum("r9_e3_verdict.py" in ln for ln in dry) == 1
    assert sum("--b-gt-from-a" in ln for ln in dry if "r9_e3_w12.py" in ln) == 2        # H-R9-W12-CLOCK-1: E3's pairing is corrected-vs-unshifted by construction
    assert "--split dev" not in out and "--subset dev" not in out and "--subset all" not in out


def test_deliverable_files_exist_and_the_sealed_judge_is_untouched():
    for f in ("run_battery_r9_e3.py", "mapsel_roll_r9_e3.py", "r9e3_readers.py", "r9e3_compliance.py", "r9e3_map_paired.py", "r9e3_kbase.py", "r9e3_inputs.py", "r9e3_tools.py", "s6c_hold3.py",
              "r9e3_roll.sh", "r9e3_s6c_resume.sh", "r9e3_make_read_tree.sh", "r9e3_read_env.thor.sh", "tree_check.py"):
        assert (OPS / f).is_file(), f
    assert V.SCHEMA == "r9e3-verdict-v1" and V.SCORED_EMA_STEP == 73280 and V.INPUT_KEYS == {"refcv9_label", "reference_label", "scored_ema_step", "kbase", "perception", "seeds"}
