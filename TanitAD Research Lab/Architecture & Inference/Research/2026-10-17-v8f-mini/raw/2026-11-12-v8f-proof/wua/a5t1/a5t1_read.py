"""a5t1_read.py -- card ADD160 part A: the read of the 9 pulled T1-kin runs (dev box, CPU).

  python -I a5t1_read.py --pull F:/TanitAD-scratch/v8proof/wua/a5t1/pull --read-dir F:/TanitAD-scratch/v8proof/wua/a5t1/read --out .../RESULT_A5T1.json

Controls first (kA1 seam identity against the banked H_R0K dumps, kA2 untouched windows, kA4 the seam's counts); names only if all pass.
Primary: m_i = mean_t |v_ML - v_M0| - mean_t |v_MC - v_M0| on touched windows (executed speed from the dumped own-executed path `cl`),
episode-cluster bootstrap over clips (wua_a5.boot_weights / boot_mean, B 2,000, rng 0), per seed.
Families: read_rhacc10k.py (imported, unedited): headway_read_r2.py and q3_read_r3.py --same-sign as subprocesses with spread arm A5T_M0, the family
rule `pair_block`, and STRATEGIC from strat_roll_read.py through the same steps as `strategic_engine`. Its control s5 (first-tick cells equal across
the runs of one model) does not hold by design here (ML and MC change the first tick's camera input on touched windows): `strategic_engine` is run
unchanged and its s5 is reported as it reads, and the pairs are computed with s5 restricted to the UNTOUCHED windows (must read exactly 0.0).
"""
import argparse, glob, io, json, os, subprocess, sys
import numpy as np

V8 = "F:/TanitAD-scratch/v8proof"
sys.path.insert(0, V8 + "/rhacc10k/read")
sys.path.insert(0, V8 + "/wua/a5")
import read_rhacc10k as R  # noqa: E402
import wua_a5 as A  # noqa: E402

ARMS = ("A5T_M0", "A5T_ML", "A5T_MC")
SEEDS = (0, 1, 2)
BANK = V8 + "/rhacc10k/pull"
PAIRS = {"LEAD_minus_CONTROL": ("A5T_ML", "A5T_MC"), "LEAD_minus_NONE": ("A5T_ML", "A5T_M0"), "CONTROL_minus_NONE": ("A5T_MC", "A5T_M0")}
TOL = 1e-6
DT = 0.2


def dumps(root, arm, k):
    d = {}
    for f in sorted(glob.glob(os.path.join(root, "%s_s%d" % (arm, k), "dump_%s_s%d_m10_causal_heads" % (arm, k), "ep*.npz"))):
        with np.load(f) as z:
            for i, (c, w) in enumerate(zip(z["clip_index"], z["ws"])):
                d[(int(c), int(w))] = {x: np.asarray(z[x][i], np.float64) for x in ("cl", "ol", "fl")}
    return d


def speed(cl):
    p = np.vstack([np.zeros((1, 2)), cl])                      # the T1 readers prepend the origin (step 1 from (0, 0))
    return np.linalg.norm(np.diff(p, axis=0), axis=1) / DT


def sub_read(a, script_dir, script, out_dir, pairs, log_name, extra=()):
    os.makedirs(out_dir, exist_ok=True)
    env = dict(os.environ)
    env.update(HEADWAY_Q3DIR=a.q3_dir, HIERREP_STAGEB=a.stageb_dir, TANITEVAL_ROOT=a.tev_dir, HEADWAY_JOIN=a.join, HEADWAY_BANK=a.bank,
               CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    s = ",".join(str(x) for x in SEEDS)
    cmd = [sys.executable, script, "read", "--t1-root", a.pull, "--pairs", pairs, "--seeds", s, "--spread-arm", "A5T_M0", "--spread-seeds", s, "--out-dir", out_dir] + list(extra)
    with open(os.path.join(os.path.dirname(out_dir), log_name), "wb") as lf:
        p = subprocess.run(cmd, cwd=script_dir, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return p.returncode, cmd


def strategic(a, untouched, log=print):
    ref = R.strategic_engine(a, list(ARMS), dict(PAIRS), "A5T_M0", {}, None, log)       # unchanged: its controls, as they read
    sys.path.insert(0, R.INTEG)
    import strat_roll_read as S
    S.SEEDS = SEEDS
    S.tick_path = lambda W, run, k: os.path.join(a.pull, R.key_of(run, k), "ticks", "ticks_%s_m10_causal_heads.npz" % R.key_of(run, k))
    import argparse as ap_
    ctx = S.Ctx(ap_.Namespace(w=a.pull, tracks=a.tracks, join=a.join, tree=a.tree_ov))
    ctx.load_static()
    out = {"strategic_engine_unchanged": {"controls": ref.get("controls"), "stage_A_pass": ref.get("stage_A_pass"), "stage_B_pass": ref.get("stage_B_pass")}}
    if not ref.get("stage_A_pass"):
        out["ALL_PASS"] = False
        return out
    cells, order = {}, None
    for run in ARMS:
        for k in SEEDS:
            T = S.load_ticks(S.tick_path(a.pull, run, k))
            c, _s, _d = S.compute_cells(ctx, T)
            cells[(run, k)] = c
            if order is None:
                rbt = S.window_order(T)
                order = [(int(T["ci"][r]), int(T["t0"][r])) for r in rbt[0]]
            log("cells %s done" % R.key_of(run, k))
    un = np.array([w not in untouched for w in order])
    d5, n5 = 0.0, 0
    for run in ARMS[1:]:
        for k in SEEDS:
            for cell in S.CELLS:
                x, y = cells[(run, k)][cell][0][un], cells[("A5T_M0", k)][cell][0][un]
                n5 += 1
                if not (np.isnan(x) == np.isnan(y)).all():
                    d5 = float("inf")
                else:
                    ok = np.isfinite(x)
                    d5 = max(d5, float(np.abs(x[ok] - y[ok]).max()) if ok.any() else 0.0)
    eid, _n = R.episode_map_for(S, a.pull, "A5T_M0", 0, S.load_ticks(S.tick_path(a.pull, "A5T_M0", 0)))
    out["s5_untouched"] = {"pass": bool(d5 == 0.0), "largest_difference": d5, "n_comparisons": n5, "n_untouched_windows": int(un.sum())}
    out["episode_map"] = {"all_windows_mapped": bool((eid >= 0).all()), "n_episodes": int(len(np.unique(eid)))}
    out["ALL_PASS"] = bool(out["s5_untouched"]["pass"] and out["episode_map"]["all_windows_mapped"] and out["episode_map"]["n_episodes"] == S.N_EP)
    out["pairs"] = {nm: R.strat_cells_pair(S, cells, A_, B_, eid) for nm, (A_, B_) in PAIRS.items()} if out["ALL_PASS"] else {}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", required=True)
    ap.add_argument("--read-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tracks", default="E:/Projects/TanitAD-artifacts/sfresh_inputs/inputs/native_tracks.pt")
    ap.add_argument("--skip-engines", action="store_true")
    me = ap.parse_args(argv)
    a = R.parse(["--pull", me.pull, "--read-dir", me.read_dir, "--out", me.out, "--tracks", me.tracks])
    os.makedirs(me.read_dir, exist_ok=True)
    res = {"card": "ADD160 part A (A5-T1)", "tier": R.TIER_LINE, "reader_sha256": R.sha(os.path.abspath(__file__)),
           "read_rhacc10k_sha256": R.sha(R.__file__), "controls": {}}
    # ---- kA4: the seam's logs
    logs = {(arm, k): json.load(open(os.path.join(me.pull, "%s_s%d" % (arm, k), "ticks", "mask_log_%s_s%d.json" % (arm, k)))) for arm in ARMS for k in SEEDS}
    tou = {k: {tuple(x) for x in logs[("A5T_ML", k)]["touched"]} for k in SEEDS}
    kA4 = {"per_run": {"%s_s%d" % key: {c: v[c] for c in ("items", "items_masked", "frames_masked", "cells_masked", "n_touched")} for key, v in logs.items()}}
    kA4["pass"] = bool(all(logs[("A5T_M0", k)]["cells_masked"] == 0 for k in SEEDS)
                       and all({tuple(x) for x in logs[(arm, k)]["touched"]} == tou[k] for arm in ARMS for k in SEEDS)
                       and all(logs[("A5T_ML", k)]["frames_masked"] == logs[("A5T_MC", k)]["frames_masked"] for k in SEEDS)
                       and all(logs[("A5T_ML", k)]["cells_masked"] == logs[("A5T_MC", k)]["cells_masked"] for k in SEEDS))
    res["controls"]["kA4"] = kA4
    # ---- kA1, kA2 and the primary
    kA1, kA2, prim, beside = {}, {}, {}, {}
    for k in SEEDS:
        D = {arm: dumps(me.pull, arm, k) for arm in ARMS}
        Bk = dumps(BANK, "H_R0K", k)
        keys = sorted(D["A5T_M0"])
        kA1["s%d" % k] = max(float(np.abs(D["A5T_M0"][w][x] - Bk[w][x]).max()) for w in keys for x in ("cl", "ol", "fl")) if set(keys) == set(Bk) else float("inf")
        un = [w for w in keys if w not in tou[k]]
        kA2["s%d" % k] = max(float(np.abs(D[arm][w][x] - D["A5T_M0"][w][x]).max()) for arm in ARMS[1:] for w in un for x in ("cl", "ol", "fl"))
        tw = [w for w in keys if w in tou[k]]
        v = {arm: np.array([speed(D[arm][w]["cl"]) for w in tw]) for arm in ARMS}
        eL = np.abs(v["A5T_ML"] - v["A5T_M0"]).mean(1)
        eC = np.abs(v["A5T_MC"] - v["A5T_M0"]).mean(1)
        cl_names = sorted({w[0] for w in tw})
        cmap = {c: i for i, c in enumerate(cl_names)}
        cid = np.array([cmap[w[0]] for w in tw])
        Wb = A.boot_weights(len(cl_names))
        prim["s%d" % k] = A.boot_mean(eL - eC, cid, Wb)
        bs = {"abs_dv_lead": A.boot_mean(eL, cid, Wb), "abs_dv_control": A.boot_mean(eC, cid, Wb)}
        for sec, i in (("2s", 9), ("4s", 19), ("6s", 29)):
            bs["signed_v_ML_minus_M0_%s" % sec] = A.boot_mean(v["A5T_ML"][:, i] - v["A5T_M0"][:, i], cid, Wb)
            bs["signed_v_MC_minus_M0_%s" % sec] = A.boot_mean(v["A5T_MC"][:, i] - v["A5T_M0"][:, i], cid, Wb)
        bs["n_touched"], bs["n_windows"] = len(tw), len(keys)
        beside["s%d" % k] = bs
    res["controls"]["kA1_seam_identity_vs_H_R0K"] = {"max_abs_m": kA1, "pass": bool(all(x <= TOL for x in kA1.values()))}
    res["controls"]["kA2_untouched_windows"] = {"max_abs_m": kA2, "pass": bool(all(x <= TOL for x in kA2.values()))}
    ok = all(c["pass"] for c in res["controls"].values())
    res["primary"] = prim
    res["beside"] = beside
    if ok:
        lo = [prim["s%d" % k]["lo"] for k in SEEDS]
        hi = [prim["s%d" % k]["hi"] for k in SEEDS]
        if all(x > 0 for x in lo):
            res["name"] = "A5T1-USED"
        elif any(l <= 0 <= h for l, h in zip(lo, hi)):
            res["name"] = "A5T1-NOT-USED"
        else:
            res["name"] = "UNNAMED-BY-CARD (separated negative at seed %s)" % [k for k in SEEDS if hi[k] < 0]
    else:
        res["name"] = None
        res["why_no_name"] = "a control failed: part A INVALID"
    # ---- four families
    if not me.skip_engines:
        pairs = ",".join("%s:%s" % ab for ab in PAIRS.values())
        res["engines"] = {"headway": sub_read(a, a.headway_dir, "headway_read_r2.py", os.path.join(me.read_dir, "hw"), pairs, "hw.log")[0],
                          "q3": sub_read(a, a.q3_dir, "q3_read_r3.py", os.path.join(me.read_dir, "q3"), pairs, "q3.log", extra=("--same-sign",))[0]}
        st = strategic(a, tou[0] | tou[1] | tou[2], log=lambda s: print(s, flush=True))
        json.dump(R.conv(st), io.open(os.path.join(me.read_dir, "STRAT_A5T1.json"), "w", encoding="utf-8"), indent=1)
    hw = R.jl(glob.glob(os.path.join(me.read_dir, "hw", "*.json"))[0]) if glob.glob(os.path.join(me.read_dir, "hw", "*.json")) else None
    q3 = R.jl(glob.glob(os.path.join(me.read_dir, "q3", "*.json"))[0]) if glob.glob(os.path.join(me.read_dir, "q3", "*.json")) else None
    st = R.jl(os.path.join(me.read_dir, "STRAT_A5T1.json"))
    res["families"] = {}
    for nm, (A_, B_) in PAIRS.items():
        try:
            blk = R.pair_block(hw, q3, {"pairs": st["pairs"]}, A_, B_, nm)
            res["families"][nm] = blk
        except Exception as ex:                                                             # noqa: BLE001
            res["families"][nm] = {"error": "%s: %s" % (type(ex).__name__, str(ex)[:300])}
    res["strategic_controls"] = {k: st.get(k) for k in ("s5_untouched", "episode_map", "ALL_PASS", "strategic_engine_unchanged")} if st else None
    rd = {"q3": bool(q3 and q3.get("controls", {}).get("ALL_PASS")), "headway": bool(hw and hw.get("controls", {}).get("ALL_PASS")),
          "strategic": bool(st and st.get("ALL_PASS") and st.get("strategic_engine_unchanged", {}).get("stage_A_pass"))}
    res["controls"]["readers"] = {"per_reader": rd, "pass": all(rd.values())}
    if not res["controls"]["readers"]["pass"] and res.get("name"):
        res["name_if_readers_passed"], res["name"] = res["name"], None
        res["why_no_name"] = "a reader's own control failed: part A INVALID"
        ok = False
    lon = res["families"].get("LEAD_minus_CONTROL", {}).get("families", {}).get("LONGITUDINAL")
    res["beside_name"] = {"BETTER": "A5T1-LON-MOVES", "WORSE": "A5T1-LON-MOVES", "NOT-SEPARATED": "A5T1-LON-INERT", "MIXED": "A5T1-LON-MIXED"}.get(lon) if ok else None
    json.dump(R.conv(res), io.open(me.out, "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(R.conv({k: res[k] for k in ("name", "beside_name", "primary", "controls")}), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
