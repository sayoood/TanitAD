"""dvb_real.py PROFILE TREE : G-DVB of the launch gate alone, on the real packs and this machine's GPU (the chain's lock is taken by dvb_real.sh). If0 reads made-up beliefs in a folder of its own."""
import argparse, json, os, sys, time
import numpy as np
n, T = sys.argv[1:3]; sys.path[:0] = [T + "/stack/scripts", T + "/stack"]; H0 = "/home/nvidia/hact/"
import hact2_gate as G
v = json.load(open(H0 + f"gate/argv_h2-{n}.json")); g = lambda k: v[v.index(k) + 1]; a = G.TR.parser().parse_args(v); c = G.TR.fit_config(a); t = time.time()
ev, bad = G.check_dvb(c, a.packs, a.cells, a.device, (a.start_file, a.weights, a.soft_file))
print("ZZDVB", n, ev["status"], ev.get("reasons"), json.dumps(bad), "built", {k: ev["details"]["built"][k] for k in ("truth", "soft", "start")}, "%.0f s" % (time.time() - t))
