"""Everything the renderer needs, in one place: vd.pkl (per clip and moment) and imgs.npy (the pictures the model saw)."""
import csv, json, pickle, sys
import numpy as np
O = "/home/nvidia/hact/video/"; W = "/home/nvidia/hact/work_nt/"; B = "/home/nvidia/r8ns/navtest/frame_bank/"; z = np.load(W + "pack_nts0.npz"); tok = z["token"].astype(str); world = pickle.load(open(O + "world.pkl", "rb")); clips = json.load(open(O + "clips8.json")); ix = json.load(open(B + "index.json"))["tokens"]
rd = lambda p: {r["token"]: r for r in csv.DictReader(open(p)) if len(r.get("token", "")) == 16}; S = {"hact": rd(W + "official2/Tf0_nts0.csv"), "pl": rd(W + "official/PL0_nts0.csv")}; NM = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "comfort", "ego_progress")
b = [np.load(O + p + "beliefs.npz") for p in ("", "b/")]; at = {int(r): (q, i) for q, f in enumerate(b) for i, r in enumerate(f["rows"])}; b = [{k: f[k] for k in f.files} for f in b]; rigs = json.load(open(W + "RIGS_NT.json")); inp = np.load(W + "in2_nts0.npz")
imgs, out = [], []
for c, w in zip(clips, world):
    assert c["log"] == w["log"]; M = []
    for n, r in enumerate(c["rows"]):
        q, i = at[r]; f = b[q]; e = ix[tok[r]]; g = np.load(B + e["file"], mmap_mode="r"); imgs += [np.array(g[e["rows"][2]]), np.array(g[e["rows"][3]])]; rg = rigs[e["rig_key"]]; pt = z["terms"][r].astype(float); pd = 100 * pt[:, 0] * pt[:, 1] * (5 * pt[:, 4] + 5 * pt[:, 2] + 2 * pt[:, 3]) / 12; k = int(z["pick"][r]); h = S["hact"][tok[r]]; l = S["pl"][tok[r]]
        m = {"img": len(imgs) - 1, "token": tok[r], "frame": w["first"] + n, "R": np.array(rg["virtual_R_cam_to_lidar"]), "t": np.array(rg["f0_sensor2lidar_translation"]), "cmd": int(z["cmd"][r]), "v0": float(z["v0"][r]), "log_xy": z["log_xy"][r], "log_ok": z["log_ok"][r], "planner": k, "all": pd, "terms": pt,
             "s_hact": float(h["score"]) * 100, "s_pl": float(l["score"]) * 100, "s_plan": float(pd[k]), "t_hact": [float(h[x]) for x in NM], "dir_hact": float(h["driving_direction_compliance"]), "t_plan": pt[k].tolist()}
        m.update({x: f[x][i] for x in ("pick", "score", "ok", "ep", "prog", "p_ref", "haz_O", "haz_T", "goal", "cand", "occ_now", "occ_O", "occ_T", "no_O", "no_T", "no_S")}); m["pick"] = int(m["pick"]); assert abs(pd[m["pick"]] - m["s_hact"]) < .01, (pd[m["pick"]], m["s_hact"]); assert w["frames"][m["frame"]]["token"] == tok[r]; M.append(m)
    out.append({**{k: v for k, v in w.items() if k != "rows"}, "m": M}); print(c["log"], w["city"], len(M), "HAct 2 %.1f PL %.1f planner %.1f" % tuple(np.mean([[m["s_hact"], m["s_pl"], m["s_plan"]] for m in M], 0)), "zeros", [int(sum(m[k] < 1 for m in M)) for k in ("s_hact", "s_pl", "s_plan")])
a = np.array([[m["s_hact"], m["s_pl"], m["s_plan"]] for c in out for m in c["m"]]); print("all", len(a), a.mean(0).round(2), "zeros", (a < 1).sum(0)); np.save(O + "imgs.npy", np.stack(imgs)); pickle.dump({"clips": out, "cells": b[0]["cells"]}, open(O + "vd.pkl", "wb"))
