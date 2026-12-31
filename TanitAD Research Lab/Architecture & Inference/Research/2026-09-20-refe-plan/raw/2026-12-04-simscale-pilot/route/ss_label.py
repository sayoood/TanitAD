#!/usr/bin/env python3
"""ss_label.py -- tracked PDM sub-scores (nc, dac, ddc, ttc, c, ep, pdms) of given proposals on a SimScale scene, by the OpenScene metadata route (NO nuPlan DB).  NAVSIM venv, CPU.

ROUTE  scene pkl (12 frames) --[SHIM]--> one-scene OpenScene log pkl --NAVSIM cache_scenarios (UNCHANGED)--> metric_cache.pkl --transp_score.score_arms (UNCHANGED)--> 7 sub-scores per proposal
SHIM   (the ONLY difference from the HC40 route; NAVSIM is not edited)
  1. `lidar_path` is None in every SimScale frame.  OUR navsim (3e8291b, navsim/common/dataclasses.py:445-448) does `Path(scene_dict_list[i]["lidar_path"])` BEFORE it looks at the sensor config, so Path(None) raises TypeError.
     SimScale's fork guards it (`if scene_dict_list[i]["lidar_path"]:`).  The shim writes "" (Path("") = ".", and with SensorConfig.build_no_sensors() `Lidar.from_paths` returns an empty Lidar without opening anything).
  2. A synthetic scene has 12 frames = 4 history (incl. current) + 8 future, NOT the 14 of the navtest filter (num_future_frames 10): filter_scenes drops any window shorter than num_frames (dataloader.py:46-47) and the scene would
     silently vanish.  num_future_frames is therefore 8 (4 s at 2 Hz = exactly the PDM scorer's 4 s horizon).  Everything else is the banked navtest cfg (has_route true, frame_interval 1, force_feature_computation false).
  3. `corresponding_original_scene` / `SceneMetadata` extras of the SimScale fork are NOT needed here: they are loader bookkeeping, never read by the metric cache or the PDM scorer.
IDENTITY CONTROL (--identity): the same shim on REAL navtrain tokens -- a 12-frame slice [j-3, j+8] of the real OpenScene log, `lidar_path` blanked -- must reproduce the banked tracked labels (HC40 lab/*.npz) to TOL.
  That control exercises the whole shim (12-frame log, blanked lidar, num_future 8) against labels produced with the full log and num_future 10.

    <navsim python> ss_label.py scenes  --pkl-dir <meta_x> --index <ss_index.csv> --work <dir> --n 20 [--proposals expert,cv]
    <navsim python> ss_label.py identity --hc40-dump F:/vdactrk_hc40_c1/hc40_dump.npz --lab-dir F:/vdactrk_trk_hc40/lab --meta-dir F:/vdactrk_trk_hc40/navsim_logs/trainval --work <dir> --n 20
Needs PYTHONPATH=<navsim>;<PK>/refe;<PK>/eval/instruments, NUPLAN_MAPS_ROOT (see run_ss_label.cmd).  Writes ONLY under --work.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ss_common as S  # noqa: E402

BANKED_CFG = "F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest/metadata/code/hydra/config.yaml"
MAPS_DEFAULT = "F:/Archive/devbox-C/navsim/data/maps"
KEYS = ("nc", "dac", "ddc", "ttc", "c", "ep", "pdms")
NUM_FUTURE = 8
EXTEND = "cv"                                   # 4.0 -> 5.0 s observation: cv (constant velocity) | hold (position held) | none (tracks vanish); set by --extend
TOL = 1e-9                                      # the bar of p5c_prop_score.py / gate_mc.py (d)


# ------------------------------------------------------------------------------------------------ shim
def shim_frames(frames: list) -> list:
    """Deep-enough copy of a 12-frame window with `lidar_path` None -> "" (only that key is touched)."""
    out = []
    for fr in frames:
        f = dict(fr)
        if not f.get("lidar_path"):
            f["lidar_path"] = ""
        out.append(f)
    return out


def write_log(meta_dir: Path, frames: list) -> str:
    """One-scene OpenScene log: <meta_dir>/<log_name of the CURRENT frame>.pkl; -> the log name."""
    log = frames[S.CUR]["log_name"]
    meta_dir.mkdir(parents=True, exist_ok=True)
    with open(meta_dir / f"{log}.pkl", "wb") as f:
        pickle.dump(shim_frames(frames), f, protocol=4)
    return log


def make_cfg(meta_dir, cache_root, log, tokens, num_future=NUM_FUTURE):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(BANKED_CFG)
    sf = cfg.train_test_split.scene_filter
    sf.log_names = [log]
    sf.tokens = list(tokens)
    sf.num_future_frames = int(num_future)
    cfg.navsim_log_path = str(meta_dir)
    cfg.cache.cache_path = str(cache_root)
    cfg.cache.force_feature_computation = False
    return cfg


def build_cache(meta_dir, cache_root, log, token, num_future=NUM_FUTURE):
    from navsim.planning.metric_caching.caching import cache_scenarios      # NAVSIM's own, unchanged
    res = cache_scenarios([{"log_file": log, "tokens": [token], "cfg": make_cfg(meta_dir, cache_root, log, [token], num_future)}])
    ok = (Path(cache_root) / log / "unknown" / token / "metric_cache.pkl").is_file()
    return ok, res[0].failures


def score_props(cache_root, log, token, props8):
    """props8 [K,8,3] -> {key: [K] float}.  Exactly mc_label_hc40.py: parts = TS.load_cache_parts; tracked = float64 [8,3] per proposal; TS.score_arms(parts, tracked, [])."""
    import transp_score as TS
    parts = TS.load_cache_parts(str(cache_root), log, token)
    tracked = [np.asarray(props8[k], np.float64) for k in range(len(props8))]
    res, _ = TS.score_arms(parts, tracked, [])
    assert len(res) == len(props8), (len(res), len(props8))
    return {k: np.array([r[k] for r in res], np.float64) for k in KEYS}


def label_window(work: Path, frames: list, props8: np.ndarray, keep_cache=False):
    """-> (labels dict | None, info).  `work` is this run's own scratch; the scene's log pkl and metric cache are deleted after scoring unless keep_cache."""
    t0 = time.time()
    install_horizon_patch(EXTEND)
    meta = work / "navsim_logs"
    cache = work / "cache"
    log = write_log(meta, frames)
    tok = frames[S.CUR]["token"]
    info = {"token": tok, "log": log}
    try:
        ok, fails = build_cache(meta, cache, log, tok)
        info["t_cache_s"] = time.time() - t0
        if not ok:
            info["error"] = f"metric cache not written (failures={fails})"
            return None, info
        t1 = time.time()
        lab = score_props(cache, log, tok, props8)
        info["t_score_s"] = time.time() - t1
        return lab, info
    except Exception as e:  # noqa: BLE001
        info["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        return None, info
    finally:
        info["t_total_s"] = time.time() - t0
        if not keep_cache:
            import shutil
            (meta / f"{log}.pkl").unlink(missing_ok=True)
            shutil.rmtree(cache / log, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ the horizon patch (NAVSIM source untouched; its function is patched AT RUNTIME, each edit asserted)
def install_horizon_patch(extend: str = "cv", data_horizon_s: float = 4.0):
    """MetricCacheProcessor._interpolate_gt_observation reads 5.0 s of future detections (gt_indices 0..10 at 0.5 s): a 12-frame SimScale scene has only 4.0 s (frames 3..11), so iteration 11 does not exist
    ("Iteration is out of scenario: 12").  The patched function (a) reads detections only up to `data_horizon_s` and (b) with extend='cv' (default), appends two CONSTANT-VELOCITY states per object at t = 4.5 and 5.0 s
    (positions += velocity * dt, heading/velocity held; static objects stay), so the observation keeps the 51 maps PDMObservation asserts (update_detections_tracks, pdm_observation.py:253-255) and the scorer's
    TTC look-ahead (time_idx 40 + 9 = index 49 = 4.9 s, pdm_scorer.py:455-459) reads defined states.  Indices 0..40 (the 4 s the proposals live in) are the REAL detections, untouched.
    Returns the patched function's source sha so a run records which patch ran."""
    import hashlib
    import textwrap
    from navsim.planning.metric_caching import metric_cache_processor as M
    import ast
    full = Path(M.__file__).read_text(encoding="utf-8")                     # inspect.getsource fails on this install; read the file and cut the method out by AST
    fn = next(n for c in ast.parse(full).body if isinstance(c, ast.ClassDef) and c.name == "MetricCacheProcessor" for n in c.body
              if isinstance(n, ast.FunctionDef) and n.name == "_interpolate_gt_observation")
    src = textwrap.dedent(chr(10).join(full.splitlines()[fn.lineno - 1:fn.end_lineno]))
    a = "gt_indices = np.arange(0, int(time_horizon / scenario_step) + 1, int(resolution_step / scenario_step))"
    b = "        # create time interpolators"
    assert src.count(a) == 1 and src.count(b.strip()) == 1, "NAVSIM source changed: the horizon patch no longer applies"
    src = src.replace(a, f"gt_indices = np.arange(0, int({data_horizon_s!r} / scenario_step) + 1, int(resolution_step / scenario_step))")
    ext = "\n".join([
        "    for _tok, _sl in detection_tracks_states.items():",
        "        _last = _sl[-1]",
        f"        if {extend!r} != 'none' and abs(_last[0] - {data_horizon_s!r}) < 1e-9:",
        "            for _dt in (0.5, 1.0):",
        "                _s = _last.copy()",
        "                _s[0] = _last[0] + _dt",
        f"                _s[1] = _last[1] + (_last[4] * _dt if {extend!r} == 'cv' else 0.0)",
        f"                _s[2] = _last[2] + (_last[5] * _dt if {extend!r} == 'cv' else 0.0)",
        "                _sl.append(_s)",
        ""])
    src = src.replace("    # create time interpolators", ext + "    # create time interpolators")
    ns: dict = {}
    mod_globals = M.__dict__
    exec(compile(src, "<ss_label horizon patch>", "exec"), mod_globals, ns)
    M.MetricCacheProcessor._interpolate_gt_observation = ns["_interpolate_gt_observation"]
    return hashlib.sha256(src.encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ proposals for the SimScale smoke
def expert_props8(fut: np.ndarray) -> np.ndarray:
    return np.asarray(fut, np.float64)[None]                       # [1,8,3] the pseudo-expert's own future (frames 4..11 in the current ego frame)


def cv_props8(vx: float, vy: float = 0.0) -> np.ndarray:
    """Constant-velocity rollout in the current ego frame, 8 steps of 0.5 s, heading from the velocity direction (0 when standing)."""
    t = 0.5 * np.arange(1, 9)
    sp = float(np.hypot(vx, vy))
    h = float(np.arctan2(vy, vx)) if sp > 0.5 else 0.0
    return np.stack([vx * t, vy * t, np.full(8, h)], -1)[None]


# ------------------------------------------------------------------------------------------------ modes
def mode_scenes(a):
    rows = list(csv.DictReader(open(a.index, newline="", encoding="utf-8")))
    rows = rows[:: max(1, len(rows) // a.n)][:a.n] if len(rows) > a.n else rows
    gt = np.load(Path(a.index).parent / "ss_gt.npz")
    gtd = {str(t): i for i, t in enumerate(gt["token"])}
    work = Path(a.work)
    out, fails, times = [], [], []
    for r in rows:
        frames = S.load_scene(Path(a.pkl_dir) / r["pkl"])
        fut = gt["fut"][gtd[r["token"]]]
        e = S.ego_status(frames[S.CUR])
        P = np.concatenate([expert_props8(fut), cv_props8(e["vx"], e["vy"])], 0)
        lab, info = label_window(work, frames, P, keep_cache=a.keep_cache)
        times.append(info["t_total_s"])
        if lab is None:
            fails.append(info)
            print("ZZSSLABEL FAIL", info, flush=True)
            continue
        rec = {"token": r["token"], "log": r["log"], "cmd": r["cmd"], "t_total_s": info["t_total_s"], "t_cache_s": info["t_cache_s"], "t_score_s": info["t_score_s"],
               "expert": {k: float(lab[k][0]) for k in KEYS}, "cv": {k: float(lab[k][1]) for k in KEYS}}
        out.append(rec)
        print("ZZSSLABEL", json.dumps({k: rec[k] for k in ("token", "t_total_s")}), "expert pdms", round(rec["expert"]["pdms"], 3), "cv pdms", round(rec["cv"]["pdms"], 3), flush=True)
    summ = {"n_asked": len(rows), "n_labelled": len(out), "n_failed": len(fails), "failures": fails, "cpu_s_per_scene_wall_mean": float(np.mean(times)) if times else None,
            "cpu_s_per_scene_wall_median": float(np.median(times)) if times else None, "rows": out}
    for arm in ("expert", "cv"):
        summ[arm + "_dist"] = {k: {"mean": float(np.mean([o[arm][k] for o in out])), "frac_zero": float(np.mean([o[arm][k] == 0 for o in out])), "frac_one": float(np.mean([o[arm][k] == 1 for o in out]))} for k in KEYS} if out else None
    Path(a.out).write_text(json.dumps(summ, indent=1), encoding="utf-8")
    return 0 if not fails else 2


def mode_props(a):
    """PRODUCTION MODE: label ALL 64 of C1's own executed proposals (props8) of every dumped scene.  One persistent process (the map API / lane graph stays cached across scenes).
    -> <out-dir>/lab_<part>.npz  {token, tr_nc, tr_dac, tr_ddc, tr_ttc, tr_c, tr_ep, tr_pdms [n,64] float32} and lab_<part>.report.json (failures listed, never dropped silently); resumable per part."""
    import glob
    rows = {r["token"]: r for r in csv.DictReader(open(a.index, newline="", encoding="utf-8"))}
    work, out = Path(a.work), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parts = sorted(glob.glob(a.dump_glob))
    si, sn = (int(x) for x in a.shard.split("/"))
    for pf in parts[si::sn]:
        name = Path(pf).stem
        of = out / f"lab_{name}.npz"
        if of.is_file():
            print("skip", of.name, flush=True)
            continue
        z = np.load(pf, allow_pickle=False)
        toks, P8 = [str(t) for t in z["token"]], z["props8"]
        if a.limit:
            toks, P8 = toks[:a.limit], P8[:a.limit]
        keep, labs, fails, times = [], {k: [] for k in KEYS}, [], []
        for i, t in enumerate(toks):
            r = rows[t]
            frames = S.load_scene(Path(a.pkl_dir) / r["pkl"])
            lab, info = label_window(work, frames, P8[i])
            times.append(info["t_total_s"])
            if lab is None:
                fails.append(info)
                print("ZZSSPROPS FAIL", info, flush=True)
                continue
            keep.append(t)
            for k in KEYS:
                labs[k].append(lab[k].astype(np.float32))
            if len(keep) % 25 == 0:
                print(f"  {name}: {len(keep)}/{len(toks)} mean {np.mean(times):.2f} s/scene", flush=True)
        arrs = {"token": np.array(keep)}
        for k in KEYS:
            arrs["tr_" + k] = np.stack(labs[k]) if keep else np.zeros((0, 64), np.float32)
        tmp = of.with_suffix(".tmp.npz")
        np.savez(tmp, **arrs)
        tmp.replace(of)
        (out / f"lab_{name}.report.json").write_text(json.dumps({"part": name, "asked": len(toks), "labelled": len(keep), "failed": len(fails), "failures": fails,
                                                              "s_per_scene_mean": float(np.mean(times)) if times else None, "extend": EXTEND}, indent=1), encoding="utf-8")
        print("ZZSSPROPS", name, "labelled", len(keep), "/", len(toks), "failed", len(fails), flush=True)
    return 0


def real_window(log_frames: list, token: str):
    j = next((i for i, f in enumerate(log_frames) if f["token"] == token), None)
    if j is None or j < S.CUR or j + 8 >= len(log_frames):
        return None
    return log_frames[j - S.CUR:j + 9]


def mode_identity(a):
    z = np.load(a.hc40_dump, allow_pickle=False)
    toks, logs, P8 = [str(t) for t in z["token"]], [str(x) for x in z["log"]], z["props8"]
    work = Path(a.work)
    by_log: dict = {}
    for i, (t, lg) in enumerate(zip(toks, logs)):
        by_log.setdefault(lg, []).append(i)
    picks = []
    for lg in sorted(by_log):                                         # spread over logs: first 2 tokens (sorted) of each log until n
        picks += by_log[lg][:2]
    picks = picks[:a.n] if a.per_log_cap else picks[::max(1, len(picks) // a.n)][:a.n]
    if a.tokens:
        want = set(a.tokens.split(","))
        picks = [i for i in range(len(toks)) if toks[i] in want]
    labs: dict = {}
    for f in sorted(Path(a.lab_dir).glob("*.npz")):
        lz = np.load(f, allow_pickle=False)
        for ti, t in enumerate(lz["token"].astype(str)):
            labs[str(t)] = {k: lz["tr_" + k][ti].astype(np.float64) for k in KEYS}
    res, fails, times, orig_cache = [], [], [], {}
    for i in picks:
        t, lg = toks[i], logs[i]
        if lg not in orig_cache:
            import io
            orig_cache[lg] = S.SafeUnpickler(io.BytesIO(open(Path(a.meta_dir) / f"{lg}.pkl", "rb").read())).load()
        w = real_window(orig_cache[lg], t)
        if w is None or t not in labs:
            fails.append({"token": t, "why": "no 12-frame window or no banked label"})
            continue
        lab, info = label_window(work, w, P8[i])
        times.append(info["t_total_s"])
        if lab is None:
            fails.append(info)
            print("ZZSSID FAIL", info, flush=True)
            continue
        d = {k: float(np.abs(lab[k].astype(np.float32).astype(np.float64) - labs[t][k]).max()) for k in KEYS}      # banked labs are float32: compare after the same cast
        tt_m, tt_b = lab["ttc"].astype(np.float32), labs[t]["ttc"]
        res.append({"token": t, "log": lg, "max_abs_diff": d, "max_all": max(d.values()), "n_props": int(len(P8[i])), "n_ttc_flip": int((tt_m != tt_b).sum()),
                    "n_mine1_banked0": int(((tt_m == 1) & (tt_b == 0)).sum()), "n_mine0_banked1": int(((tt_m == 0) & (tt_b == 1)).sum())})
        print("ZZSSID", t, "max diff", max(d.values()), flush=True)
    worst = max((r["max_all"] for r in res), default=None)
    rep = {"n_asked": len(picks), "n_compared": len(res), "n_failed": len(fails), "failures": fails, "tol": TOL, "worst_max_abs_diff": worst, "pass": bool(res and not fails and worst <= TOL),
           "per_key_worst": {k: max(r["max_abs_diff"][k] for r in res) for k in KEYS} if res else None, "cpu_s_per_token_wall_mean": float(np.mean(times)) if times else None, "rows": res,
           "banked_labels": str(a.lab_dir), "proposals": str(a.hc40_dump)}
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("ZZSSID_TOTAL", "PASS" if rep["pass"] else "FAIL", "compared", len(res), "failed", len(fails), "worst", worst)
    return 0 if rep["pass"] else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("scenes")
    s.add_argument("--pkl-dir", required=True)
    s.add_argument("--index", required=True)
    s.add_argument("--work", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--keep-cache", action="store_true")
    s.add_argument("--extend", default="cv", choices=("cv", "hold", "none"))
    p = sub.add_parser("props")
    p.add_argument("--pkl-dir", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--dump-glob", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--extend", default="cv", choices=("cv", "hold", "none"))
    i = sub.add_parser("identity")
    i.add_argument("--hc40-dump", required=True)
    i.add_argument("--lab-dir", required=True)
    i.add_argument("--meta-dir", required=True)
    i.add_argument("--work", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--n", type=int, default=20)
    i.add_argument("--extend", default="cv", choices=("cv", "hold", "none"))
    i.add_argument("--per-log-cap", action="store_true")
    i.add_argument("--tokens", default=None, help="comma list: only these tokens (re-test)")
    a = ap.parse_args(argv)
    os.environ.setdefault("NUPLAN_MAPS_ROOT", MAPS_DEFAULT)
    global EXTEND
    EXTEND = a.extend
    return {"scenes": mode_scenes, "identity": mode_identity, "props": mode_props}[a.mode](a)


if __name__ == "__main__":
    sys.exit(main())
