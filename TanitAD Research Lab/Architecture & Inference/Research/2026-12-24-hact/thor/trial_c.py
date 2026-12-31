"""trial_c.py : the restart check alone, for the arm whose encoder learns, as the gate runs it (nothing built beforehand)."""
import sys, time; sys.argv = ["x", "h2-Tf0", "tree_dev7", "none"]
s = open("/home/nvidia/hact/trial_t.py").read().split('if sys.argv[3] == "dvb":')[0]; exec(s)
r = G.check_ckpt(c, pk, ce, src=src); print("G-CKPT", r["status"], r["reasons"], r["details"], round(time.time() - t), "s", flush=True); print("  planted", G.check_ckpt(c, pk, ce, True, src)["reasons"], round(time.time() - t), "s")
