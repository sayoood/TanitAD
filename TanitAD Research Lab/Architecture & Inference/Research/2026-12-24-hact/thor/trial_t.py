"""trial_t.py PROFILE TREE dvb|live|rest : the gate's checks for an arm whose encoder learns (or its twin) on 4,011 real scenes, before the real gate; no pass file comes out."""
import sys, time, argparse, os, shutil, json
H0 = "/home/nvidia/hact"; T0 = f"{H0}/{sys.argv[2]}/stack"; sys.path[:0] = [T0, T0 + "/scripts"]; import hact2_gate as G, hact2_train as TR, hact_data as D, torch
t = time.time(); prof = G.PROFILES[sys.argv[1]]; W = H0 + "/work2/"; pk, ce, SF, EN = W + "pack2_tr4k.npz", W + "p1/cells.npy", H0 + "/runs2/young_Mf0_7779.pt", "/home/nvidia/tanit-astra-research/models/dinov3_l"
src = (SF, EN if prof["expect"]["eye-rank"] != "0" else "none")
e = {**{p: "x" for p in TR.PATHS}, **prof["expect"], "tap": "14", "packs": pk, "cells": ce, "start-file": src[0], "weights": src[1]}; a = TR.parser().parse_args([q for k, v in e.items() for q in ("--" + k, v)]); c = TR.fit_config(a); print(c, flush=True)
if sys.argv[3] == "dvb":
    ev, f = G.check_dvb(c, pk, ce, "cuda", src); print("G-DVB", ev["status"], ev["reasons"], "\nplanted caught", f["caught"], f["missed"], "\n", {k: v for k, v in ev["details"]["built"].items()})
else:
    out = W + "trial_t"; os.makedirs(out, exist_ok=True); q = argparse.Namespace(out=out, args=a, prof={"max_hours": 9, "scenes": (4000, 4100)}, weights=EN); a.out = out + "/o"
    ev, p = G.live(q, c, 24 if c.eye_rank else 60); print("G-LIVE", ev["status"], ev["reasons"][:4], {k: ev["details"][k] for k in ("trained_tensors", "frozen_tensors", "smallest_gradient_sum", "s_per_step")}, ev["details"]["terms_first_last"], round(time.time() - t), "s", flush=True)
    for mu, n in (("term", 6), ("dead", 6)) + ((("blind", 4),) if c.eye_rank else ()): print("  planted", mu, G.live(q, c, n, mu)[0]["reasons"][:3], flush=True)
    if c.eye_rank: ix = D.token_index(); print("pictures", G.check_pictures(c, a, ix), "| slipped", G.check_pictures(c, a, ix, True), round(time.time() - t), "s", flush=True)
    print("G-EVAL", G.check_eval(p, q)["reasons"], "| planted", G.check_eval(p, q, True)["reasons"], round(time.time() - t), "s", flush=True)
    r = G.check_ckpt(c, pk, ce, src=src); print("G-CKPT", r["status"], r["reasons"], r["details"], round(time.time() - t), "s", flush=True); print("  planted", G.check_ckpt(c, pk, ce, True, src)["reasons"], round(time.time() - t), "s")
    assert out == "/home/nvidia/hact/work2/trial_t"; shutil.rmtree(out)
print("ZZTRIAL", sys.argv[1:], round(time.time() - t), "s")
