"""Trial of the gate's lever checks and of a short live run for one profile on real scenes, before the real gate (no pass file comes out). trial_r.py PROFILE TREE dvb|live"""
import sys, time, argparse, os, shutil
H0 = "/home/nvidia/hact"; T0 = f"{H0}/{sys.argv[2]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]; import hact2_gate as G, hact2_train as TR
t = time.time(); prof = G.PROFILES[sys.argv[1]]; W = H0 + "/work2/"; pk, ce = W + "pack2_tr4k_o.npz", W + "p1/cells.npy"
e = {**{p: "x" for p in TR.PATHS}, **prof["expect"], "tap": "14", "packs": pk, "cells": ce}; a = TR.parser().parse_args([q for k, v in e.items() for q in ("--" + k, v)]); c = TR.fit_config(a); print(c)
if sys.argv[3] == "dvb":
    ev, f = G.check_dvb(c, pk, ce, "cuda"); print("G-DVB", ev["status"], ev["reasons"], "\nplanted caught", f["caught"], f["missed"], "\n", {k: v for k, v in ev["details"]["built"].items()})
else:
    out = W + "trial_r"; os.makedirs(out, exist_ok=True); q = argparse.Namespace(out=out, args=a, prof={"max_hours": 9, "scenes": (4000, 4100)}); a.out = out + "/o"
    ev, p = G.live(q, c, 60); print("G-LIVE", ev["status"], ev["reasons"][:4], {k: ev["details"][k] for k in ("trained_tensors", "frozen_tensors", "smallest_gradient_sum", "s_per_step")}, ev["details"]["terms_first_last"])
    for mu, n in (("term", 6), ("dead", 10)): print("  planted", mu, G.live(q, c, n, mu)[0]["reasons"][:2])
    assert out == "/home/nvidia/hact/work2/trial_r"; shutil.rmtree(out)
print("ZZTRIAL", sys.argv[1:], round(time.time() - t), "s")
