"""video3: everything the renderer needs, in one place -> vd.pkl, imgs.npy. Official scores of Tp0 alone are taken when they are there (work_nt/official_free/Tp0P_nts0.csv); until then they are empty."""
import csv, json, os, pickle, sys, numpy as np, torch
R = "/home/nvidia/hact/"; sys.path[:0] = [R + "tree_8f1e751356fe/stack"]; O = R + "video3/"; W = R + "work_nt/"; B = "/home/nvidia/r8ns/navtest/frame_bank/"
from tanitad.models import hact as H1
z = np.load(W + "pack_nts0.npz"); tok = z["token"].astype(str); world = pickle.load(open(O + "world.pkl", "rb")); clips = json.load(open(R + "video/clips8.json")); ix = json.load(open(B + "index.json"))["tokens"]; rigs = json.load(open(W + "RIGS_NT.json"))
b = np.load(O + "beliefs.npz"); b = {k: b[k] for k in b.files}; at = {int(r): i for i, r in enumerate(b["rows"])}; L = dict(np.load(O + "levels.npz")) if os.path.exists(O + "levels.npz") else None; P = np.load(O + "pack.npz"); assert np.array_equal(P["rows"], b["rows"])
rd = lambda p: {r["token"]: r for r in csv.DictReader(open(p)) if len(r.get("token", "")) == 16}; f = O + "Tp0P_film.csv"; S = rd(f) if os.path.exists(f) else None; NM = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "comfort", "ego_progress")
sm = lambda x: torch.softmax(torch.as_tensor(x).float(), -1).numpy(); pl = P["key"].argmax(1); assert (pl == z["pick"][b["rows"]]).mean() > .98, (pl == z["pick"][b["rows"]]).mean(); path = H1.resample_knots(torch.from_numpy(P["fan"].astype(np.float32))).numpy()
imgs, out = [], []
for c, w in zip(clips, world):
    assert c["log"] == w["log"]; M = []
    for n, r in enumerate(c["rows"]):
        i = at[r]; e = ix[tok[r]]; g = np.load(B + e["file"], mmap_mode="r"); imgs.append(np.array(g[e["rows"][3]])); rg = rigs[e["rig_key"]]; k = int(z["pick"][r]); pt = z["terms"][r].astype(float); pd = 100 * pt[:, 0] * pt[:, 1] * (5 * pt[:, 4] + 5 * pt[:, 2] + 2 * pt[:, 3]) / 12
        m = {"img": len(imgs) - 1, "token": tok[r], "frame": w["first"] + n, "R": np.array(rg["virtual_R_cam_to_lidar"]), "t": np.array(rg["f0_sensor2lidar_translation"]), "cmd": int(z["cmd"][r]), "v0": float(z["v0"][r]), "log_xy": z["log_xy"][r], "log_ok": z["log_ok"][r], "pl": path[i, k], "s_plan": float(pd[k]), "t_plan": pt[k].tolist()}
        m.update({x: b[x][i] for x in ("score", "ok", "ep", "prog", "p_ref", "haz_O", "haz_T", "goal", "cand", "occ_now", "occ_O", "occ_T")}); m["pick"] = int(b["pick"][i]); assert w["frames"][m["frame"]]["token"] == tok[r]
        if S: h = S[tok[r]]; m.update(s_hact=float(h["score"]) * 100, t_hact=[float(h[x]) for x in NM], dir_hact=float(h["driving_direction_compliance"]))
        else: m.update(s_hact=float("nan"), t_hact=[1.0] * 5, dir_hact=1.0)
        m["lev"] = {**{q: L[q][i] for q in ("far_xy", "far_s", "far_v", "next_t")}, "next_m": float(np.expm1(L["next_m"][i])), "light_m": float(np.expm1(L["light_m"][i])), **{q: sm(L[q][i]) for q in ("next", "light", "lat", "lon")}} if L else None
        M.append(m)
    out.append({**{k: v for k, v in w.items() if k != "rows"}, "m": M}); print(c["log"], w["city"], len(M), "HAct 2 alone %.1f, planner %.1f" % tuple(np.mean([[m["s_hact"], m["s_plan"]] for m in M], 0)), "zeros", [int(sum(m[k] < 1 for m in M)) for k in ("s_hact", "s_plan")])
a = np.array([[m["s_hact"], m["s_plan"]] for c in out for m in c["m"]]); print("all", len(a), a.mean(0).round(2), "zeros", (a < 1).sum(0), "| official scores", bool(S), "| levels", bool(L)); np.save(O + "imgs.npy", np.stack(imgs)); pickle.dump({"clips": out, "cells": b["cells"], "official": bool(S)}, open(O + "vd.pkl.tmp", "wb")); os.replace(O + "vd.pkl.tmp", O + "vd.pkl"); print("ZZV3DATA")
