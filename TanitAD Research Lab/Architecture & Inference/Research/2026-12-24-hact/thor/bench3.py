"""Speed of a training step, alone on the GPU: seconds per part, and per block of the model. bench3.py [future]"""
import sys, time, torch, glob
sys.path[:0] = ["/home/nvidia/hact/tree_dev/stack", "/home/nvidia/hact/tree_dev/stack/scripts"]; import hact2_train as TR
from tanitad.models import hact2 as H
fut = sys.argv[1] if len(sys.argv) > 1 else "imagined"
c = TR.FitConfig(future=fut, d=160, wm_depth=2, enc_depth=4, p_cmd=.05, p_dir=.05, p_hum=.01, base_drop=.5, w_haz=.2, w_occ=.5, w_jepa=.1, w_goal=.1, w_ref=.05, w_sig=1e-4, w_idm=.02, tap="end", seed=0, passes=10, batch=32, k_top=16, k_rand=32, lr=3e-4, wd=.02, warmup=300, clip=1., ema=.999, precision="bf16")
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
d = TR.Scenes("/home/nvidia/hact/work2/pack2_r2.npz", "/home/nvidia/hact/work2/p_old/cells.npy", "cuda", limit=128); m, opt, ema = TR.build(c, "cuda"); print("loaded", flush=True); open("/home/nvidia/hact/bench3.ready", "w").close()
import os
while not os.path.exists("/home/nvidia/hact/bench3.go"): time.sleep(.2)
S = torch.cuda.synchronize; T = {}
def tick(k, t): S(); T.setdefault(k, []).append(time.time() - t)
for s in range(14):
    S(); t = time.time(); TR.train_step(m, opt, ema, d, c, s); tick("whole step", t)
r = torch.arange(32, device="cuda")
for s in range(5):
    S(); t = time.time(); b = d.batch(r, d.choose(r, 16, 32, torch.Generator(device="cuda").manual_seed(s)), 2 if fut == "copy" else 6); tick("batch", t)
    with torch.autocast("cuda", torch.bfloat16):
        t = time.time(); o = m.score(**TR.score_inputs(b)); tick("score alone", t); t = time.time(); lo = m.loss(b); tick("loss forward", t)
    t = time.time(); lo["total"].backward(); tick("backward", t)
for k, v in T.items(): print(f"{k:14s} {sorted(v)[len(v) // 2]:.3f} s   all {[round(x, 2) for x in v]}")
hk = {}
def pre(n): return lambda *_: (S(), hk.setdefault(n, []).append(-time.time()))[0]
def post(n): return lambda *_: (S(), hk[n].__setitem__(-1, hk[n][-1] + time.time()))[0]
for n, q in m.named_modules():
    if n.count(".") <= 1 and n: q.register_forward_pre_hook(pre(n)); q.register_forward_hook(post(n))
with torch.autocast("cuda", torch.bfloat16): m.loss(b)
print({n: (round(sum(v), 3), len(v)) for n, v in sorted(hk.items(), key=lambda z: -sum(z[1]))[:16]}); print("GPU peak GB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
