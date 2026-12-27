"""lab_reads.py J|T: the readers of the new arm from end to end on the processor, with an untrained stand-in for the encoder and real scenes: finished-looking runs are written, then read by the very scripts the chain calls. Numbers mean nothing here; what is checked is that every file is made, fits the next step, and that the two spaces are told apart."""
import json, os, subprocess, sys
H = "/home/nvidia/hact"; T = H + "/q/tree"; B = sys.argv[1]; O = f"{H}/q/reads_{B}"; os.makedirs(O + "/infer", exist_ok=True)
sys.path[:0] = [T + "/stack/scripts", T + "/stack", T + "/stack/tests", "/home/nvidia/gate_fix_2224/pytest_pkgs", H + "/q"]
os.environ["CODE"] = T
import numpy as np, torch
torch.set_num_threads(3)
import hact2_train as TR, hact2_read as RD, test_hact2
from tanitad.models import hact2 as M

class Block(torch.nn.Module):
    def __init__(s, k): super().__init__(); s.attn = k.attn
    def forward(s, t): q, key, v = s.attn.qkv(t).chunk(3, -1); return t + torch.tanh(q * key) * v
class Vit(test_hact2.Patches):
    def __init__(s, n): super().__init__(n); s.blocks = torch.nn.ModuleList(Block(k) for k in s.blocks)
    def forward_features(s, x):
        t = torch.nn.functional.avg_pool2d(x, 16).flatten(2).transpose(1, 2) @ s.first; t = torch.cat([t[:, :5] * 0, t], 1)
        for k in s.blocks: t = k(t)
        return t
VIT = Vit(14); TR.encoder = lambda *q, **k: VIT
k = torch.load(H + "/runs2/Tf0/final.pt", map_location="cpu", weights_only=False)
more = dict(cams=0.5, w_far=0.05, w_man=0.05) if B == "J" else {}
names = {}
for n, w in (("arm", 0.0005), ("twin", 0.0)):
    torch.manual_seed(1); cfg = {**k["hact2"], **more, "w_spread": w}
    m = M.HAct2(M.HAct2Config(**cfg)); m.load_state_dict(k["ema"], strict=False); m.eval()
    os.makedirs(f"{O}/{n}", exist_ok=True)
    torch.save({**k, "ema": m.state_dict(), "model": m.state_dict(), "hact2": cfg}, f"{O}/{n}/final.pt")
    d = dict(run=f"{O}/{n}", pack=H + "/work2/pack2_d.npz", cells=H + "/work2/p1/cells.npy", weights="x", every=1, cameras="one", exchange=False, batch=8, limit=16, device="cpu", silent=True, out=f"{O}/infer/{n}.npz")
    RD.cmd_look(type("A", (), d)())
    z = np.load(d["out"]); s = z["one_score"]; fin = np.isfinite(s)
    print("ZZLOOK", n, s.shape, "a silent level changes the scores:", {q: round(float(np.abs(z["one_off" + q] - s)[fin].max()), 3) for q in "OTS"}, "dropped plans stay dropped:", all(np.array_equal(np.isfinite(z["one_off" + q]), fin) for q in "OTS"), flush=True)
import space_read as SR
SR.H = H
for n in ("arm", "twin"): SR.make(f"{O}/{n}", f"{O}/space_{n}.npz", 250, 32, "cpu")
SR.judge(f"{O}/space_arm.npz", f"{O}/space_twin.npz", f"{O}/space.json")
a, t = (np.load(f"{O}/space_{n}.npz") for n in ("arm", "twin"))
print("ZZREADS", B, "own spaces told apart", bool(a["own_space"]), bool(t["own_space"]), a["width"], t["width"], "known pairs", [int(np.isfinite(a["err"][:, lv, :, 0]).sum()) for lv in range(3)], [int(np.isfinite(t["err"][:, lv, :, 0]).sum()) for lv in range(3)])
