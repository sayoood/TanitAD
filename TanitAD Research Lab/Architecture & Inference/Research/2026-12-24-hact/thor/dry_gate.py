"""One-off, CPU, toy data: the gate's own checks end to end for arms P and PL, with their planted faults, before the real gate."""
import argparse, os, pathlib, sys, tempfile
S = "/home/nvidia/hact/tree_dev/stack"; sys.path[:0] = [S, S + "/scripts", S + "/tests", "/home/nvidia/gate_fix_2224/pytest_pkgs"]
import torch; torch.set_num_threads(4)
import test_hact_train as X, hact_gate as G, hact_train as T
d = pathlib.Path(tempfile.mkdtemp(prefix="dry_", dir="/home/nvidia/hact/work")); p = X.make_pack(d, N=48, M=54, path=True)
for w in (1.0, 0.0013):
    c = X.fit(future="copy", path="26x64", w_reg=w, precision="bf16", passes=2, batch=8); ev, f = G.check_dvb(c, p.p, p.f, "cpu", p.pf); print("G-DVB", w, ev["status"], ev["reasons"], "| caught", f["caught"], f["missed"], "| built", ev["details"]["built"], flush=True)
    a = argparse.Namespace(out=str(d), args=X.argparse_ns(p, str(d / "o"), c), prof={"max_hours": 9}); ev, q = G.live(a, c, 10); print("G-LIVE", ev["status"], ev["reasons"][:3], {k: ev["details"][k] for k in ("trained_tensors", "frozen_tensors", "smallest_gradient_sum")}, flush=True)
    for mu, n in (("term", 6), ("dead", 10)): print("  planted", mu, G.live(a, c, n, mu)[0]["reasons"][:2], flush=True)
c = X.fit(future="copy", precision="bf16", passes=2, batch=8); ev, f = G.check_dvb(c, p.p, p.f, "cpu"); print("G-DVB arm B", ev["status"], ev["reasons"], "| caught", f["caught"], f["missed"])
import shutil; assert str(d).startswith("/home/nvidia/hact/work/dry_"); shutil.rmtree(d); print("ZZDRY_DONE")
