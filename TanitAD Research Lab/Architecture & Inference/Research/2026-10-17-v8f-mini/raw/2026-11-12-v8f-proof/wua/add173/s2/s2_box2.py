"""ADD173 stage 2 on box 2 (card section 8): pull tokens + EGO of the selected train clips from box 2's own cache_full/train (md5 vs manifest, nothing leaves
box 2), build the stage-2 row tables, run the stage-1 controls' reproduction on ADD171's rows, then train173.run (ADD171's read + section 6) on MID-DEP-8x20 and
FAR-DEP-8x20 re-pointed at the stage-2 data (names are assigned by assemble173_s2.py on the dev box). No learning curve (stated choice 7 in HANDOFF).
Only paths are re-pointed; train171 / train173 / wua_a1 / probe169 are imported unedited.
  python -I s2_box2.py
Gate: two consecutive reads of available memory >= NEED MiB 60 s apart, NEED = 8,482 MiB (stage-1 measured peak at 4,179 rows) x rows / 4,179 + 2,048 (ESTIMATED scaling).
"""
import ctypes, hashlib, json, math, os, sys, time
import numpy as np
sys.dont_write_bytecode = True
ROOT = "D:/tanitad/add173s2"
sys.path[:0] = [f"{ROOT}/code", f"{ROOT}/pyt"]
W = f"{ROOT}/work"
CLIPS = "D:/tanitad/cache_full/train"
H_EGO = 10


class _MS(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def free_mib():
    m = _MS(); m.dwLength = ctypes.sizeof(_MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return int(m.ullAvailPhys / 2 ** 20)


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def gate(step, need):
    n = 0
    while True:
        f = free_mib(); n = n + 1 if f >= need else 0
        print(f"{stamp()} gate read {f} MiB (need {need}, open reads {n}): {step}", flush=True)
        if n >= 2:
            return
        time.sleep(60)


def egoh_of(v, a, yr, t):
    sl = slice(t - H_EGO, t + 1)
    return np.concatenate([v[sl], a[sl], yr[sl]])


def build():
    """-> PULL2.json (kM2, kE2); writes ROWS2_{MID,FAR}.npz, LAB2_{MID,FAR}.npz, DEP2_{MID,FAR}.f16, DEP_REPRO.f16."""
    import torch
    S = np.load(f"{W}/S2_SEL.npz", allow_pickle=True)
    man = {json.loads(l)["clip"]: json.loads(l) for l in open(f"{W}/manifest.jsonl")}
    R0 = np.load(f"{W}/ROWS_POOL.npz", allow_pickle=True)                       # ADD171's rows (the reproduction set)
    jobs = {}                                                                  # consumer -> {clip: [(row position, t)]}
    N = {}
    for arm in ("MID", "FAR"):
        cl = [str(c) for c in S[f"{arm}_clips"]]; ci = S[f"{arm}_clip_idx"]; t = S[f"{arm}_t"].astype(int); N[arm] = len(t)
        d = {}
        for k in range(len(t)):
            d.setdefault(cl[ci[k]], []).append((k, int(t[k])))
        jobs[arm] = (cl, ci, t, d)
    rr = R0["rows"]; c0 = [str(c) for c in R0["clips"]]; ci0 = R0["clip_idx"][rr]; t0 = R0["t"][rr].astype(int); N["REPRO"] = len(rr)
    d = {}
    for k in range(len(rr)):
        d.setdefault(c0[ci0[k]], []).append((k, int(t0[k])))
    jobs["REPRO"] = (c0, ci0, t0, d)
    DEP = {a: np.lib.format.open_memmap(f"{W}/{f}", mode="w+", dtype=np.float16, shape=(N[a], 160, 1024))
           for a, f in (("MID", "DEP2_MID.f16"), ("FAR", "DEP2_FAR.f16"), ("REPRO", "DEP_REPRO.f16"))}
    EGO = {a: np.full((N[a], 3 * (H_EGO + 1)), np.nan) for a in N}
    uniq = sorted(set().union(*[set(jobs[a][3]) for a in jobs]))
    km = {"n": 0, "md5_equal": 0, "bytes": 0}; t_0 = time.time()
    for n, c in enumerate(uniq):
        f = f"{CLIPS}/{man[c]['file']}"; km["n"] += 1; km["bytes"] += os.path.getsize(f)
        h = hashlib.md5(open(f, "rb").read()).hexdigest()
        if h != man[c]["md5"]:
            raise SystemExit(f"kM2 FAIL: {c} md5 {h} != manifest {man[c]['md5']}")
        km["md5_equal"] += 1
        dd = torch.load(f, weights_only=False, map_location="cpu")
        v, a, yr = dd["v"].float().numpy(), dd["a"].float().numpy(), dd["yaw_rate"].float().numpy()
        for arm in jobs:
            if c in jobs[arm][3]:
                kk = [x[0] for x in jobs[arm][3][c]]; gs = [x[1] for x in jobs[arm][3][c]]
                DEP[arm][kk] = dd["pool8x20"][gs].float().numpy().astype(np.float16)
                for k, g in zip(kk, gs):
                    EGO[arm][k] = egoh_of(v, a, yr, g)
        del dd
        if n % 25 == 0:
            print(f"{stamp()} pulled {n + 1}/{len(uniq)} {time.time() - t_0:.0f}s", flush=True)
    for a in DEP:
        DEP[a].flush()
    ke = {"all_finite": {a: bool(np.isfinite(EGO[a]).all()) for a in EGO},
          "repro_egoh_equals_ADD171_rows_exactly": bool((EGO["REPRO"] == R0["egoh"][rr]).all())}
    ke["PASS"] = bool(all(ke["all_finite"].values()) and ke["repro_egoh_equals_ADD171_rows_exactly"])
    for arm in ("MID", "FAR"):
        cl, ci, t, _ = jobs[arm]
        np.savez(f"{W}/ROWS2_{arm}.npz", clips=np.array(cl), clip_idx=ci, t=t, egoh=EGO[arm], rows=np.arange(N[arm]))
        np.savez(f"{W}/LAB2_{arm}.npz", Y=S[f"{arm}_gap"].astype(np.float64)[:, None], names=np.array(["lead_gap"]), clip_idx=ci, t=t, clips=np.array(cl))
    km.update({"n_unique_clips": len(uniq), "rows": N, "PASS": km["md5_equal"] == km["n"], "kE2": ke, "manifest_md5_checked_each": True})
    json.dump(km, open(f"{W}/PULL2.json", "w"), indent=1); print(json.dumps(km, indent=1), flush=True)
    return km


if __name__ == "__main__":
    sel = json.load(open(f"{W}/S2_SEL.json"))
    NEED = int(math.ceil(8482.4 * max(sel["MID"]["n_rows"], 4179) / 4179 + 2048))
    print(f"{stamp()} NEED {NEED} MiB (MID rows {sel['MID']['n_rows']}, FAR rows {sel['FAR']['n_rows']})", flush=True)
    gate("build", 9955); print(f"{stamp()} build start", flush=True)
    km = build()
    print(f"{stamp()} build done PASS {km['PASS']} kE2 {km['kE2']['PASS']}", flush=True)
    if not (km["PASS"] and km["kE2"]["PASS"]):
        print(f"ZZS2-STOP build {stamp()}", flush=True); sys.exit(5)
    import train171 as T  # noqa: E402  (unedited)
    import train173 as M  # noqa: E402  (unedited)
    assert M.T is T
    A1, P9 = T.A1, T.P9
    T.SRC = W
    T.ROWSF = dict(T.ROWSF); T.ROWSF["POOL-MID"] = "ROWS2_MID.npz"; T.ROWSF["EVAL-FAR"] = "ROWS2_FAR.npz"; T.ROWSF["POOL-REPRO"] = "ROWS_POOL.npz"
    T.LAB = {"POOL-MID": f"{W}/LAB2_MID.npz", "EVAL-FAR": f"{W}/LAB2_FAR.npz", "POOL-REPRO": f"{W}/WUA_LABELS.npz"}
    T.ARMS = dict(T.ARMS)
    T.ARMS["MID-DEP-8x20"] = ("POOL-MID", "DEP2_MID.f16", 160); T.ARMS["FAR-DEP-8x20"] = ("EVAL-FAR", "DEP2_FAR.f16", 160)
    T.ARMS["REPRO-DEP-8x20"] = ("POOL-REPRO", "DEP_REPRO.f16", 160)
    T.B164 = f"{ROOT}/refs/add164"
    T.LIN_REF = dict(T.LIN_REF)
    T.LIN_REF["MID-DEP-8x20"] = (f"{ROOT}/refs/RESULT_ADD170.json", "POOL-MID|DEP-8x20")
    T.LIN_REF["FAR-DEP-8x20"] = (f"{ROOT}/refs/RESULT_ADD169.json", "EVAL-FAR|DEP-8x20")
    M.OUT173 = f"{ROOT}/out"; M.REF171 = f"{ROOT}/refs/add171"; os.makedirs(M.OUT173, exist_ok=True)
    # ---- controls kR2 / kX2: ADD171's own rows and tokens, through this build's pull code (the stage-1 values must reproduce)
    gate("repro", 9955); t1 = time.time()
    D = T.load_arm("REPRO-DEP-8x20"); X, EG, y, ci, fo = D["X"], D["EG"], D["y"], D["ci"], D["fo"]; Wb = A1.boot_w(len(D["clips"]))
    pe = A1.oof_ridge(EG, y, ci, fo)
    r2e = A1.r2_stats(y, pe, pe, ci, Wb)["r2_full"]
    kr = abs(r2e - json.load(open(f"{T.B164}/POOL-MID/a1/RESULT_A1_s0.json"))["cells"]["L1|lead_gap"]["r2_ego"])
    PF = P9.pca_folds(X.reshape(len(y), -1), fo); st = A1.r2_stats(y, P9.oof_feat(PF, EG, y, ci, fo), pe, ci, Wb); del PF, X
    ref = json.load(open(f"{ROOT}/refs/RESULT_ADD170.json"))["cells"]["POOL-MID|DEP-8x20"]["obs"]["delta"]
    rep = {"n": int(len(y)), "kR2_abs_diff": float(kr), "kR2_PASS": bool(kr < 1e-6), "kX2_this_delta": float(st["delta"]), "kX2_ref": float(ref),
           "kX2_abs_diff": float(abs(st["delta"] - ref)), "kX2_PASS": bool(abs(st["delta"] - ref) <= T.KX_TOL), "seconds": round(time.time() - t1, 1), "peak_wset_MB": P9.peak_mb()}
    json.dump(rep, open(f"{M.OUT173}/REPRO173_S2.json", "w"), indent=1); print(json.dumps(rep), flush=True)
    del D
    if not (rep["kR2_PASS"] and rep["kX2_PASS"]):
        print(f"ZZS2-STOP repro {stamp()}", flush=True); sys.exit(6)
    for arm in ("FAR-DEP-8x20", "MID-DEP-8x20"):
        gate(f"arm_{arm}", NEED if arm.startswith("MID") else 9955); print(f"{stamp()} arm_{arm} start", flush=True)
        M.main(["--arm", arm])
    print(f"ZZS2-DONE {stamp()}", flush=True)
