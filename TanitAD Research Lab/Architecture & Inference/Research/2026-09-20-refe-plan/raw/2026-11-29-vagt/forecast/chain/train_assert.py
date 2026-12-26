#!/usr/bin/env python3
"""Chain-side assertion on a finished forecast training (<train_dir>/built.json + done.json): the BUILT history levers equal the arm's, the schedule is the epoch cap of ERRATUM_2 (3,892
updates = 1,946 x 2), the run completed every update, the trunk is bit-unchanged.  rc 0 + ZZFCST_TRAIN_OK, else rc 1 + ZZFCST_TRAIN_FAIL <reasons>.
usage: python train_assert.py <train_dir> <hist_mode true|repeat>"""
import json
import sys

d, mode = sys.argv[1].rstrip("/\\"), sys.argv[2]
b = json.load(open(d + "/built.json", encoding="utf-8"))
r = json.load(open(d + "/done.json", encoding="utf-8"))
bad = []
for k, want in (("hist_frames", 3), ("hist_mode", mode), ("hist_ego", 1), ("hist_keys_n", 15571), ("total_updates", 3892), ("fut_steps", 8), ("e_time_built", True), ("w_ego_built", True),
                ("trunk_params_in_optimiser", 0), ("trunk_params_requiring_grad", 0), ("head_params", 2398757)):
    if b.get(k) != want:
        bad.append("built.%s is %r, want %r" % (k, b.get(k), want))
if b.get("hist_keys_sha256") != "91903bac9ab48c0c8095ae0e8f236f798bf035ad362b092daf3bc1395f80c1f9":
    bad.append("built.hist_keys_sha256 is %r" % (b.get("hist_keys_sha256"),))
if r.get("updates") != b.get("total_updates"):
    bad.append("done.updates %r != built.total_updates %r" % (r.get("updates"), b.get("total_updates")))
if r.get("trunk_unchanged") is not True:
    bad.append("done.trunk_unchanged is %r" % (r.get("trunk_unchanged"),))
if bad:
    print("ZZFCST_TRAIN_FAIL " + " | ".join(bad))
    sys.exit(1)
print("ZZFCST_TRAIN_OK updates %s epochs_completed %s seconds %.0f hist_mode %s head_params %s" % (r["updates"], r.get("epochs_completed"), r.get("seconds", 0), b["hist_mode"], b["head_params"]))
