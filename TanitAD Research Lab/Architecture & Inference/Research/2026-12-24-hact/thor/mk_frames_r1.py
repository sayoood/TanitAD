"""The list of R1's pictures beside its rows (work2/p_r1/frames.json), which a run that looks at pictures itself (Jf0) reads. Made by hact2_data's own rule; refused unless its fingerprint is the one the rows were made from.
usage: CODE=tree mk_frames_r1.py"""
import argparse, hashlib, json, os, sys
import numpy as np
T = os.environ["CODE"] + "/stack"; sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]
import hact2_data as D2
P = "/home/nvidia/hact/work2/p_r1/"; it, _ = D2.items_of(argparse.Namespace(site=None, r1=True, back=2, work=None, out=P))
sha = hashlib.sha256(json.dumps([[*k] for k, _ in it]).encode()).hexdigest(); st = json.load(open(P + "state.json"))
assert sha == st["sha"] and len(it) == st["n"], ("ZZFRAMES_REFUSED", sha, st)
assert [[*k] for k, _ in it] == json.load(open(P + "keys.json"))["keys"]
rig = D2.rig_rows(it); d = float(np.abs(rig - np.load(P + "rig.npy")).max()); assert d == 0, ("rig", d)
f = D2.frames(it); i, x, _ = f[7]; assert i == 7 and x.shape[-1] == 3
json.dump({"items": [[list(k), list(v)] for k, v in it]}, open(P + "frames.tmp", "w", encoding="utf-8")); os.replace(P + "frames.tmp", P + "frames.json")
print("ZZFRAMES_R1", len(it), sha[:16], "cameras equal", d == 0, "picture", tuple(x.shape), it[7])
