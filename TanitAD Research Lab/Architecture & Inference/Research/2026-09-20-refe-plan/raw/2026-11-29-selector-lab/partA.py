"""PART A: where does C1 lose points, by scene type. T1 navtest (harness-exact table) and T0 navtrain (rebuilt cache, approximate labels). DESCRIPTIVE."""
import sys, json, gzip
sys.argv = [sys.argv[0]]
import numpy as np
import lab_common as C
A, OUT = C.A, C.OUT
# ---- T1 load via vetodiag head (controls: argmax match + 92.5548)
src = open(A + "vetodiag/vetodiag.py", encoding="utf-8").read()
exec(compile(src[:src.index("if ok1 != N")], "vetodiag_head", "exec"))   # rows, tok, kship, S, T, ar, a, pd_ship, logs, Boot, ok1, mean_ship
assert ok1 == N and abs(mean_ship - 92.5548) <= 5e-5
inp = json.load(gzip.open("F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/inputs/navtest_inputs.json.gz", "rt"))["tokens"]
assert all(t in inp for t in tok)
cmd1 = np.array([inp[t]["ego_statuses"][-1]["driving_command"] for t in tok], np.float32)
v1 = np.array([np.hypot(*inp[t]["ego_statuses"][-1]["ego_velocity"]) for t in tok])
z = np.load(A + "trkscore/work/trk_c1/trk_c1.npz", allow_pickle=True)
assert np.abs(np.hypot(z["s0"][:, 3], z["s0"][:, 4]) - v1).max() < 1e-3, "inputs speed != s0 speed"
hf = np.array([inp[t]["human_future_poses"] for t in tok], np.float32)
L1, E1 = C.path_len_end(z["trk20"])
Tt = dict(T)
bt1 = Boot(logs)
c = C.load_navtrain()
T0 = {m: c["tr_" + m].astype(np.float64) for m in ("nc", "dac", "ttc", "ep", "c", "ddc", "pdms")}
k0 = c["pick"].astype(int)
v0 = c["ego"][:, 6].astype(float)
bt0 = C.Boot(list(c["log"]))
print("T0 mean pdms C1 x100", T0["pdms"][np.arange(len(k0)), k0].mean() * 100, flush=True)

def block(name, T, kship, labels, bt, Lg, Eg, extra_note=""):
    N = len(kship); ar = np.arange(N)
    d = C.decompose(T, kship)
    pick, best = T["pdms"][ar, kship], T["pdms"][ar, d["kb"]]
    res = {"n": int(N), "c1_pdms_x100": float(pick.mean() * 100), "oracle_best64_pdms_x100": float(best.mean() * 100),
           "total_regret_x100": float(d["regret"].mean() * 100),
           "buckets_x100": {k: float(d[k].mean() * 100) for k in ("zeros", "ep", "ttc_c", "mult")}, "types": {}}
    # EP shortfall speed vs path (safe-pick tokens whose best-of-64 proposal has EP higher by > 0.05)
    safe = ~d["unsafe"]; kb = d["kb"]
    epd = T["ep"][ar, kb] - T["ep"][ar, kship]
    sh = safe & (epd > 0.05) & (best > 0)
    Lp, Lb = Lg[ar, kship], Lg[ar, kb]; r = Lp / np.maximum(Lb, 1e-6)
    dist = np.linalg.norm(Eg[ar, kship] - Eg[ar, kb], axis=-1)
    cls = np.where(r < 0.85, "SPEED(pick covers <85% of best's arc)", np.where(dist > 2.0, "PATH(similar speed, end >2 m from best)", "OTHER(similar speed, end within 2 m)"))
    res["ep_shortfall"] = {"n_tokens": int(sh.sum()), "ep_part_x100_of_total": float(d["ep"][sh].sum() / N * 100)}
    for cl in sorted(set(cls[sh])):
        m = sh & (cls == cl)
        res["ep_shortfall"][cl] = {"n": int(m.sum()), "ep_part_x100": float(d["ep"][m].sum() / N * 100), "mean_ep_gap": float(epd[m].mean())}
    for fam, lab in labels.items():
        fr = {}
        for g in sorted(set(lab)):
            m = lab == g; n = int(m.sum())
            e = {"n": n, "share_tokens": n / N, "c1_pdms_x100": float(pick[m].mean() * 100), "oracle_pdms_x100": float(best[m].mean() * 100),
                 "regret_mean_x100": float(d["regret"][m].mean() * 100),
                 "points_lost_x100_of_aggregate": bt.ci(np.where(m, d["regret"], 0.0) * 100),
                 "share_of_total_regret": float(d["regret"][m].sum() / d["regret"].sum()),
                 "buckets_points_x100": {k: float(d[k][m].sum() / N * 100) for k in ("zeros", "ep", "ttc_c", "mult")},
                 "n_pick_unsafe": int(d["unsafe"][m].sum()), "n_ep_shortfall": int((sh & m).sum()),
                 "ep_shortfall_split_n": {cl: int((sh & m & (cls == cl)).sum()) for cl in sorted(set(cls[sh]))}}
            fr[g] = e
        res["types"][fam] = fr
    return res

lab1 = {"cmd_x_speed": C.scene_cmdspeed(cmd1, v1), "future(T1 only)": C.scene_future(hf, v1), "crowd(label-derived)": C.scene_crowd(T["nc"])}
lab0 = {"cmd_x_speed": C.scene_cmdspeed(c["cmd"], v0), "crowd(label-derived)": C.scene_crowd(T0["nc"])}
R = {"T1_navtest": block("T1", Tt, kship, lab1, bt1, L1, E1), "T0_navtrain": block("T0", T0, k0, lab0, bt0, c["L"], c["endxy"]),
     "caveat": "T1: arc length from trk20 (TRACKED execution of each proposal); T0: from props (PLANNED proposal) - geometry columns are not like-for-like across tiers. T0 labels are the rebuilt metric cache (approximate). Crowd type is derived from tracked NC labels (privileged, circular with the NC regret bucket); cmd x speed is label-free."}
json.dump(R, open(C.OUT + "PART_A.json", "w"), indent=1)
for t in ("T1_navtest", "T0_navtrain"):
    r = R[t]; print(t, r["n"], "c1", round(r["c1_pdms_x100"], 3), "oracle", round(r["oracle_best64_pdms_x100"], 3), "buckets", {k: round(v, 3) for k, v in r["buckets_x100"].items()}, r["ep_shortfall"])
    fam = r["types"]["cmd_x_speed"]
    for g, e in sorted(fam.items(), key=lambda kv: -kv[1]["points_lost_x100_of_aggregate"]["point"]):
        print("  ", g, e["n"], round(e["c1_pdms_x100"], 2), round(e["oracle_pdms_x100"], 2), "lost", round(e["points_lost_x100_of_aggregate"]["point"], 3), "share", round(e["share_of_total_regret"], 3))
