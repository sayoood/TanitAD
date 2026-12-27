"""dryj.py: every check of the launch gate for the joint arm Jf0 ahead of time, on the processor, small batches, every 25th scene. Expected to fail only in the count of scenes, the batch, the hours and the suite record. It writes FAIL into p/dry and can start nothing."""
import argparse, json, os, sys, torch
import numpy as np
torch.set_num_threads(5); T = "/home/nvidia/hact/q/tree"; BASE = os.environ.get("BASE", "J"); PROF = {"J": "h2-Fj0", "T": "h2-Ft0"}[BASE]; H0 = "/home/nvidia/hact/"; W = H0 + "work2/"; Q = H0 + "q/dry" + BASE + (os.environ.get("PREC", "") + "_".join(sys.argv[1:])).replace(",", "_") + "/"; sys.path[:0] = [T + "/stack/scripts", T + "/stack"]; os.makedirs(Q + "own", exist_ok=True)
import hact2_gate as G, launch_gate as L
def sub(src, dst, step):
    z = np.load(src); n = len(z["token"]); i = np.arange(0, n, step); np.savez(dst, **{k: z[k][i] if np.ndim(z[k]) and len(z[k]) == n else z[k] for k in z.files})
for s in ("train", "x"): sub(W + f"pack2_{s}.npz", Q + f"{s}.npz", 25); sub(W + f"lev/lev_{s}.npz", Q + f"lev_{s}.npz", 25)
sub(W + "own/train/own_train.npz", Q + "own/own_train.npz", 10)
for f in ("rig.npy", "frames.json"): os.path.lexists(Q + "own/" + f) or os.symlink(W + "own/train/" + f, Q + "own/" + f)
v = json.load(open(H0 + "runs2/Tf0/config.json"))["argv"]; opt = lambda k, x: v.__setitem__(v.index(k) + 1, x) if k in v else v.extend([k, x])
for k, x in (("--packs", Q + "train.npz," + Q + "x.npz"), ("--out", Q + "run"), ("--device", "cpu"), ("--batch", "4"), ("--precision", os.environ.get("PREC", "fp32")), ("--soft", "0.0"), ("--soft-file", "none"), ("--truth", "0"), ("--w-spread", G.SPREAD), ("--p-goal", "0.0"), *((("--cams", "0.5"), ("--w-far", "0.05"), ("--w-man", "0.05"), ("--own", "2"), ("--levels", Q + "lev_train.npz," + Q + "lev_x.npz"), ("--own-pack", Q + "own/own_train.npz")) if BASE == "J" else (("--cams", "0.0"), ("--w-far", "0.0"), ("--w-man", "0.0"), ("--own", "0"), ("--levels", "none"), ("--own-pack", "none")))): opt(k, x)
json.dump(v, open(Q + "argv.json", "w")); ask = G.argv_refusals; G.argv_refusals = lambda p, a, tap: [w for w in ask(p, a, tap) if not any(k in w for k in ("device", "batch", "own", "precision"))]; print("argv:", ask(G.PROFILES[PROF], v, "14"), flush=True)
sys.path[:0] = [T + "/stack/tests", "/home/nvidia/gate_fix_2224/pytest_pkgs"]; import test_hact2                 # a light stand-in with the encoder's 14 blocks and widths: the encoder itself is unchanged since the adopted run's pass
class Block(torch.nn.Module):                                                      # its blocks are called as blocks, so that a hook on one sees its output
    def __init__(s, k): super().__init__(); s.attn = k.attn
    def forward(s, t): q, key, v = s.attn.qkv(t).chunk(3, -1); return t + torch.tanh(q * key) * v
class Vit(test_hact2.Patches):
    def __init__(s, n): super().__init__(n); s.blocks = torch.nn.ModuleList(Block(k) for k in s.blocks)
    def forward_features(s, x):
        t = torch.nn.functional.avg_pool2d(x, 16).flatten(2).transpose(1, 2) @ s.first; t = torch.cat([t[:, :5] * 0, t], 1)
        for k in s.blocks: t = k(t)
        return t
VIT = Vit(14); G.TR.encoder = lambda *q, **k: VIT
part = sys.argv[1]; out_ = lambda *q, **k: (_ for _ in ()).throw(SystemExit("left out of this part")); torch.set_num_threads(3); old = G.live
G.live = (lambda a, c, steps=60, mutate=None: old(a, c, 6 if mutate is None else 2, mutate)) if part in ("live", "ckpt") else out_
if part != "dvb": G.check_dvb = out_
if part != "ckpt": G.check_ckpt = out_
if part != "clock": G.relabeller = out_
G.check_cells = lambda cells, weights, items, rows, shift=0: ["shifted"] if shift else []      # needs the graphics unit; unchanged since the adopted run's pass
if part == "new":                                                            # the build check for this run's own five levers and the refusals beside them
    import dataclasses, time
    ar = G.TR.parser().parse_args(v); c = G.TR.fit_config(ar); src = (ar.start_file, "/home/nvidia/tanit-astra-research/models/dinov3_l", "none", ar.levels, ar.own_pack); t = time.time(); which = sys.argv[2].split(","); got = G.measure(c, ar.packs, ar.cells, "cpu", 200, src) if "declared" in which else None; got and print("as declared:", G.compare(c, got), {k: got[k] for k in ("cams", "w_far", "w_man", "p_goal", "own", "batch", "eye_lr", "start", "seed")}, round(time.time() - t), "s", flush=True)
    for k in [q for q in ("w_spread", "w_occ", "cams", "w_far", "w_man", "p_goal", "own") if q in which]:
        w = G.compare(c, G.measure(dataclasses.replace(c, **{k: G.ALT[k] if k != "own" else 1}, **({"start": "none"} if k in G.TR.MODEL else {})), ar.packs, ar.cells, "cpu", 200, src)); print("planted", k, "seen" if any(x.startswith(k + ":") for x in w) else "NOT SEEN", w[:4], round(time.time() - t), "s", flush=True)
    for k, x in (("future", "copy"), ("mirror", 0.5), ("truth", 1)) if "refuse" in which else ():
        try: G.measure(dataclasses.replace(c, **{k: x}, start="none"), ar.packs, ar.cells, "cpu", 200, src); print("planted", k, "NOT REFUSED")
        except ValueError as e: print("planted", k, "refused:", e, any(w in str(e) for w in ("teacher", "imagination")))
    print("ZZNEW_END"); sys.exit(0)
d = L.tree_digest(L.tree_manifest(T)); C = "0" * 40
sys.exit(G.cmd_run(argparse.Namespace(profile=PROF, argv_file=Q + "argv.json", tree=T, commit=C, want_tree=d, suite=H0 + "gate/G-SUITE_8d02b48e6efa.json", out=Q, tap="14", weights="/home/nvidia/tanit-astra-research/models/dinov3_l")))
