#!/usr/bin/env python3
"""G0-MC -- identity gate of the rebuilt metric cache (mc_build_hc40.py) against the BANKED navtest metric cache, on the first 20 sorted navtest tokens (= g0trk_c1's smoke20 set). NAVSIM venv, CPU.

 build   rebuilt cache for the 20 tokens from the LOCAL navtest metadata (F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test) -> <work>/cache_rebuilt
 (a)     every MetricCache field (trajectory, ego_state, observation, centerline, route_lane_ids, drivable_area_map) bit-identical (pickle bytes) or, failing that, structurally equal
         with max |diff| <= TOL = 1e-9 (the bar of p5c_prop_score.py:12-13 'CTRL-T ... to 1e-9').  file_path is excluded (it names the root).
 (b)     trk_dump_c1.py main() UNCHANGED (trk_run_mc.py) on the rebuilt entries == F:/vdactrk_trk_c1/full parts for the same tokens (raw_xyh, trk_xyh, origin, vp, d0, d1: np.array_equal), and d0 == table DAC.
 (d)     extra: mc_label_hc40.py on the rebuilt cache == the banked propscore table (all 7 tracked sub-scores, 64 proposals, |diff| <= 1e-9).
 (c1)    regression: banked entry i vs rebuilt entry i+1 (one token's scene swapped)  -> (a) must FAIL.
 (c2)    informational: cache rebuilt with num_history_frames=3 (first --nwrong tokens): MEASURED identical to banked (history length does not enter the cache), so NOT a gate arm.
 (c3)    regression: the stored ego tire steering angle of a rebuilt entry moved by 1e-6 rad -> (a) must FAIL.
"""
from __future__ import annotations

import argparse
import json
import lzma
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trk_dump_c1 as T  # noqa: E402

NAV = "F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896"
PK = "F:/TanitAD_p5cread_tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
META_TEST = "F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test"
BANKED = T.MC_ROOTS[0]
REF_FULL = "F:/vdactrk_trk_c1/full"
TOL = 1e-9
FIELDS = ("trajectory", "ego_state", "observation", "centerline", "route_lane_ids", "drivable_area_map")


def nenv():
    e = dict(os.environ)
    e.update({"CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": f"{NAV};{PK}/refe;{PK}/eval/instruments", "TANITAD_NAVSIM_ROOT": "F:/Archive/devbox-C/navsim",
              "NUPLAN_MAPS_ROOT": "F:/Archive/devbox-C/navsim/data/maps", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
              "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"})
    return e


def run(cmd, log):
    with open(log, "w", encoding="utf-8") as fo:
        return subprocess.run(cmd, env=nenv(), stdout=fo, stderr=subprocess.STDOUT).returncode


def load_mc(root, log, tok):
    return pickle.loads(lzma.decompress(open(Path(root) / log / "unknown" / tok / "metric_cache.pkl", "rb").read()))


def walk(a, b, path, acc, seen):
    """structural compare; acc = {'maxdiff': float, 'n_leaf_mismatch': int, 'first': [paths]}."""
    import enum
    from pathlib import PurePath
    if (id(a), id(b)) in seen:
        return
    seen.add((id(a), id(b)))

    def bad(why):
        acc["n_leaf_mismatch"] += 1
        if len(acc["first"]) < 5:
            acc["first"].append(f"{path}: {why}")

    if type(a) is not type(b):
        return bad(f"type {type(a).__name__} vs {type(b).__name__}")
    if isinstance(a, np.ndarray):
        if a.shape != b.shape or a.dtype != b.dtype:
            return bad(f"array {a.shape}{a.dtype} vs {b.shape}{b.dtype}")
        if a.dtype.kind in "fc":
            d = float(np.nanmax(np.abs(a - b))) if a.size else 0.0
            acc["maxdiff"] = max(acc["maxdiff"], d)
            if not np.array_equal(a, b, equal_nan=True) and d > TOL:
                bad(f"array maxdiff {d:.3g}")
        elif not np.array_equal(a, b):
            bad("array differs")
        return
    if isinstance(a, (bool, int, str, bytes, type(None), enum.Enum, PurePath)):
        if a != b:
            bad(f"{a!r} vs {b!r}")
        return
    if isinstance(a, float):
        if not (a == b or (a != a and b != b)):
            acc["maxdiff"] = max(acc["maxdiff"], abs(a - b))
            if abs(a - b) > TOL:
                bad(f"float {a} vs {b}")
        return
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return bad(f"len {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", acc, seen)
        return
    if isinstance(a, dict):
        if set(a) != set(b):
            return bad("dict keys differ")
        for k in a:
            walk(a[k], b[k], f"{path}[{k!r}]", acc, seen)
        return
    try:
        from shapely.geometry.base import BaseGeometry
        if isinstance(a, BaseGeometry):
            if a.wkb != b.wkb and not a.equals_exact(b, TOL):
                bad("geometry differs")
            return
    except ImportError:
        pass
    if type(a).__name__ == "STRtree":
        return                                   # index over geometries that are compared separately
    da = getattr(a, "__dict__", None)
    if da is not None:
        for k in da:
            if k == "file_path":
                continue
            walk(da[k], getattr(b, "__dict__", {}).get(k, object()), f"{path}.{k}", acc, seen)
        return
    if pickle.dumps(a, protocol=pickle.HIGHEST_PROTOCOL) != pickle.dumps(b, protocol=pickle.HIGHEST_PROTOCOL):
        bad(f"opaque {type(a).__name__} differs")


def compare_mc(mc_a, mc_b):
    out = {}
    for f in FIELDS:
        xa, xb = getattr(mc_a, f), getattr(mc_b, f)
        bit = pickle.dumps(xa, protocol=pickle.HIGHEST_PROTOCOL) == pickle.dumps(xb, protocol=pickle.HIGHEST_PROTOCOL)
        acc = {"maxdiff": 0.0, "n_leaf_mismatch": 0, "first": []}
        if not bit:
            walk(xa, xb, f, acc, set())
        out[f] = {"bit_identical": bit, "structural_equal_within_tol": bool(bit or acc["n_leaf_mismatch"] == 0), "maxdiff": acc["maxdiff"], "mismatch": acc["first"]}
    out["pass"] = all(out[f]["structural_equal_within_tol"] for f in FIELDS)
    out["all_bit_identical"] = all(out[f]["bit_identical"] for f in FIELDS)
    return out


def load_ref_parts(d, want):
    out = {}
    for p in sorted(Path(d).glob("trk_*of*_part*.npz")):
        z = np.load(p)
        tk = [str(x) for x in z["token"]]
        sel = [j for j, x in enumerate(tk) if x in want]
        if sel:
            arr = {k: z[k] for k in ("origin", "vp", "raw_xyh", "trk_xyh", "d0", "d1")}
            for j in sel:
                out[tk[j]] = {k: v[j] for k, v in arr.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="F:/vdactrk_trk_hc40/g0mc")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--nwrong", type=int, default=3)
    ap.add_argument("--reuse", action="store_true", help="do not rebuild the caches (compare/label/trk only)")
    a = ap.parse_args()
    W = Path(a.work)
    for s in ("run", "verify"):
        (W / s).mkdir(parents=True, exist_ok=True)
    PY = sys.executable
    prp = np.load(T.PROPOSALS, allow_pickle=True)
    tok = [str(t) for t in prp["token"]]
    logs_all, _ = T.load_table(tok)
    order = sorted(range(len(tok)), key=lambda i: tok[i])[: a.n]
    toks, logs = [tok[i] for i in order], [logs_all[i] for i in order]
    np.savez(W / "pairs.npz", token=np.array(toks), log=np.array(logs))
    np.savez(W / "dump.npz", token=np.array(toks), log=np.array(logs), props8=prp["proposals"][order].astype(np.float32))
    np.savez(W / "pairs_wrong.npz", token=np.array(toks[: a.nwrong]), log=np.array(logs[: a.nwrong]))
    res = {"tokens": toks, "tol": TOL, "tol_source": "p5c_prop_score.py:12-13 (CTRL-T to 1e-9); bit-identity reported alongside"}
    B = [PY, str(HERE / "mc_build_hc40.py"), "--meta-dir", META_TEST, "--gate-mode"]
    t0 = time.time()
    if not a.reuse:
        res["rc_build"] = run(B + ["--pairs", str(W / "pairs.npz"), "--cache-root", str(W / "cache_rebuilt")], W / "run" / "build.log")
        res["rc_build_wrong"] = run(B + ["--pairs", str(W / "pairs_wrong.npz"), "--cache-root", str(W / "cache_wrong"), "--num-history", "3"], W / "run" / "build_wrong.log")
    res["wall_build_s"] = round(time.time() - t0)
    # (a)
    rows, n_pass, n_bit = {}, 0, 0
    for t, lg in zip(toks, logs):
        try:
            c = compare_mc(load_mc(BANKED, lg, t), load_mc(W / "cache_rebuilt", lg, t))
        except Exception as e:  # noqa: BLE001
            c = {"pass": False, "error": f"{type(e).__name__}: {e}"}
        rows[t] = c
        n_pass += bool(c["pass"])
        n_bit += bool(c.get("all_bit_identical"))
    res["a_cache_fields"] = {"n_tokens": len(toks), "n_pass": n_pass, "n_all_fields_bit_identical": n_bit, "pass": n_pass == len(toks), "per_token": rows}
    # (c1) swapped scene
    sw = []
    for i in range(len(toks) - 1):
        try:
            sw.append(compare_mc(load_mc(BANKED, logs[i], toks[i]), load_mc(W / "cache_rebuilt", logs[i + 1], toks[i + 1])))
        except Exception as e:  # noqa: BLE001
            sw.append({"pass": False, "error": str(e)})
    res["c1_swapped_scene"] = {"n_pairs": len(sw), "n_pairs_failing_a": sum(not s["pass"] for s in sw), "pass": bool(sw) and all(not s["pass"] for s in sw)}
    # (c2) wrong num_history
    wr = []
    for t, lg in list(zip(toks, logs))[: a.nwrong]:
        try:
            c = compare_mc(load_mc(BANKED, lg, t), load_mc(W / "cache_wrong", lg, t))
            wr.append({"token": t, "a_pass": c["pass"], "fields_failing": [f for f in FIELDS if not c[f]["structural_equal_within_tol"]]})
        except Exception as e:  # noqa: BLE001
            wr.append({"token": t, "a_pass": False, "error": f"{type(e).__name__}: {e}"})
    res["c2_num_history_3_control"] = {"arms": wr, "note": "INFORMATIONAL, not a gate arm: num_history_frames only sets how many HISTORY frames the scene holds; the current frame (hence ego state, PDM-Closed, GT tracks) is the same, so the cache is unchanged -- the arm is insensitive by construction", "all_bit_identical_to_banked": all(w["a_pass"] for w in wr)}
    # (c3) tamper arm: the stored ego tire steering angle of a rebuilt entry moved by 1e-6 rad -> (a) must FAIL
    c3 = []
    for t, lg in list(zip(toks, logs))[: a.nwrong]:
        m = load_mc(W / "cache_rebuilt", lg, t)
        m.ego_state._tire_steering_angle = m.ego_state._tire_steering_angle + 1e-6
        c3.append(compare_mc(load_mc(BANKED, lg, t), m))
    res["c3_tamper_1e-6"] = {"n_arms": len(c3), "n_failing_a": sum(not c["pass"] for c in c3), "fields_failing": [[f for f in FIELDS if not c[f]["structural_equal_within_tol"]] for c in c3], "pass": bool(c3) and all(not c["pass"] for c in c3)}
    # (d) labels on the rebuilt cache vs the banked table
    jl = W / "labels_rebuilt.jsonl"
    res["rc_label"] = run([PY, str(HERE / "mc_label_hc40.py"), "--cache-root", str(W / "cache_rebuilt"), "--dump", str(W / "dump.npz"), "--out-jsonl", str(jl)], W / "run" / "label.log")
    tab, want = {}, set(toks)
    for f in T.TABLE_GLOB:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r["token"] in want:
                tab[r["token"]] = r["tr"]
    mine = {}
    if jl.exists():
        for line in open(jl, encoding="utf-8"):
            r = json.loads(line)
            mine[r["token"]] = r
    md, ne = 0.0, 0
    for t in toks:
        if t not in mine or "tr" not in mine[t]:
            ne += 1
            continue
        for k in ("nc", "dac", "ddc", "ttc", "c", "ep", "pdms"):
            md = max(md, float(np.abs(np.array(mine[t]["tr"][k]) - np.array(tab[t][k])).max()))
    res["d_labels_vs_banked_table"] = {"n_tokens": len(toks), "n_label_errors": ne, "max_abs_diff": md, "pass": bool(ne == 0 and md <= TOL)}
    # (b) trk_dump_c1 unchanged on the rebuilt cache
    res["rc_trk"] = run([PY, str(HERE / "trk_run_mc.py"), "--dump", str(W / "dump.npz"), "--label-jsonl", str(jl), "--cache-root", str(W / "cache_rebuilt"), "--out", str(W / "trk_rebuilt")], W / "run" / "trk.log")
    ref = load_ref_parts(REF_FULL, want)
    mine_t = load_ref_parts(W / "trk_rebuilt", want)
    eq = {t: all(np.array_equal(ref[t][k], mine_t[t][k]) for k in ref[t]) for t in toks if t in ref and t in mine_t}
    dm = W / "trk_rebuilt" / "DONE_0of1"
    done = dm.read_text().strip() if dm.exists() else "MISSING"
    res["b_trk_dump_c1_unchanged"] = {"n_tokens_ref": len(ref), "n_tokens_mine": len(mine_t), "n_bit_identical": sum(eq.values()), "done_marker": done,
                                      "pass": bool(len(eq) == len(toks) and all(eq.values()) and "d0_table_mismatch=0" in done)}
    res["verdict"] = "PASS" if all(res[k]["pass"] for k in ("a_cache_fields", "b_trk_dump_c1_unchanged", "c1_swapped_scene", "c3_tamper_1e-6", "d_labels_vs_banked_table")) else "FAIL"
    (W / "verify" / "g0mc.json").write_text(json.dumps(res, indent=1))
    g = res
    md_txt = f"""# G0-MC (rebuilt metric cache vs banked navtest cache)
verdict: **{g['verdict']}**
- (a) cache fields: {g['a_cache_fields']['n_pass']}/{g['a_cache_fields']['n_tokens']} tokens pass (tol {TOL}); all fields bit-identical on {g['a_cache_fields']['n_all_fields_bit_identical']}/{g['a_cache_fields']['n_tokens']}
- (b) trk_dump_c1 UNCHANGED on rebuilt entries vs F:/vdactrk_trk_c1: bit-identical {g['b_trk_dump_c1_unchanged']['n_bit_identical']}/{len(toks)}; marker `{g['b_trk_dump_c1_unchanged']['done_marker']}`; pass={g['b_trk_dump_c1_unchanged']['pass']}
- (d) tracked sub-scores on rebuilt cache vs banked table: max |diff| {g['d_labels_vs_banked_table']['max_abs_diff']}, label errors {g['d_labels_vs_banked_table']['n_label_errors']}; pass={g['d_labels_vs_banked_table']['pass']}
- (c1) swapped scene: {g['c1_swapped_scene']['n_pairs_failing_a']}/{g['c1_swapped_scene']['n_pairs']} pairs fail (a) as required: {g['c1_swapped_scene']['pass']}
- (c3) tamper arm (ego tire steering angle +1e-6 rad on a rebuilt entry): {g['c3_tamper_1e-6']['n_failing_a']}/{g['c3_tamper_1e-6']['n_arms']} fail (a) as required: {g['c3_tamper_1e-6']['pass']}; fields {g['c3_tamper_1e-6']['fields_failing']}
- (c2, informational) num_history 3 vs 4 cache == banked on {sum(w['a_pass'] for w in g['c2_num_history_3_control']['arms'])}/{len(g['c2_num_history_3_control']['arms'])} tokens: an INSENSITIVE arm (history length does not enter the cache), not a gate arm
"""
    (W / "verify" / "g0mc.md").write_text(md_txt, encoding="utf-8")
    print(md_txt)
    (W / "DONE_gate").write_text(f"verdict={res['verdict']}\n")


if __name__ == "__main__":
    main()
