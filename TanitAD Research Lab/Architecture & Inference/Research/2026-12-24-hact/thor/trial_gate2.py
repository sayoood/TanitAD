"""Trial of the gate's checks on development data, part by part (no pass file comes out). trial_gate2.py hyg|dvb|ckpt|clock [future]"""
import sys, json, time, argparse, numpy as np, torch
sys.path[:0] = ["/home/nvidia/hact/tree_dev/stack", "/home/nvidia/hact/tree_dev/stack/scripts"]; import hact2_gate as G, hact2_train as TR
W = "/home/nvidia/hact/work2/"; what, fut = sys.argv[1], (sys.argv[2:] + ["imagined"])[0]; t = time.time()
c = TR.FitConfig(future=fut, d=160, wm_depth=2, enc_depth=4, p_cmd=.05, p_dir=.05, p_hum=.01, base_drop=.5, w_haz=.2, w_occ=.5, w_jepa=.1, w_goal=.1, w_ref=.05, w_sig=5e-4, w_idm=1., tap="end", seed=0, passes=10, batch=32, k_top=16, k_rand=32, lr=3e-4, wd=.02, warmup=300, clip=1., ema=.999, precision="bf16")
pk, ce = W + "pack2_r2.npz", W + "p_old/cells.npy"
if what == "hyg": print(G.check_hyg(), "planted", G.check_hyg(G.G.LaxFit)["status"])
if what == "dvb": ev, f = G.check_dvb(c, pk, ce, "cuda"); print(ev["status"], ev["reasons"], "\nplanted", f, "\n", ev["details"])
if what == "dvb1": m = G.measure(c, pk, ce, "cuda"); print(G.compare(c, m)); print({k: v for k, v in m.items()})
if what == "ckpt": print(G.check_ckpt(c, pk, ce), "planted", G.check_ckpt(c, pk, ce, True)["reasons"])
if what == "clock":
    import hact_data as D
    P = dict(np.load(W + "pack2_r2.npz")); keys = [k for k, _ in json.load(open(W + "p/frames.json"))["items"]]; ix = D.token_index(); rl = G.relabeller()
    print(G.check_clock(P, rl, keys, ix)); print({k: G.check_clock(q, rl, keys, ix)["reasons"] for k, q in G.clock_faults(P).items()})
print("ZZTRIAL", what, fut, round(time.time() - t), "s")
