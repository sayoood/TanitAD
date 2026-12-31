"""mk_stand.py : a stand-in for a finished run whose encoder learned (small made-up corrections on the start), to rehearse everything that comes after training. Deleted afterwards."""
import sys, os, torch; sys.argv = ["x", "h2-Tf0", "tree_dev7", "none"]
s = open("/home/nvidia/hact/trial_t.py").read().split('if sys.argv[3] == "dvb":')[0]; exec(s)
d = TR.Scenes(pk, ce, "cpu", limit=4); m, opt, ema = TR.build(c, "cpu", SF, d.basis); g = torch.Generator().manual_seed(1); ema["eyes.b"] = torch.randn(ema["eyes.b"].shape, generator=g) * 2e-3
os.makedirs(H0 + "/runs2/Tz0", exist_ok=True); TR.save(H0 + "/runs2/Tz0/final.pt", m, None, ema, c, 1, d.rec); print("made", TR.sha16(H0 + "/runs2/Tz0/final.pt"))
