import sys, time, os, torch, torch.nn as nn, json
sys.path[:0] = ["/home/nvidia/hact/tree_a99f0a33c00d/stack", "/home/nvidia/hact/tree_a99f0a33c00d/stack/scripts"]; import hact2_data as D2, hact_data as D
if sys.argv[1] == "cpu":
    it = [((k[0], k[1]), tuple(v)) for k, v in json.load(open("/home/nvidia/hact/work2/px/frames.json"))["items"]]; r = torch.randperm(len(it))[:700].tolist()
    for w in (6, 9):
        dl = torch.utils.data.DataLoader(torch.utils.data.Subset(D.Frames(it, D.NTR + "frame_bank"), r), batch_size=16, num_workers=w, prefetch_factor=4); a = time.time(); n = 0
        for i, im, t in dl: n += len(i)
        print("load", w, "workers: %.1f pictures/s" % (n / (time.time() - a)), tuple(im.shape), im.dtype, flush=True)
    sys.exit()
class L(nn.Module):
    def __init__(s, q, r=32): super().__init__(); s.q, s.a, s.b = q, nn.Parameter(torch.randn(q.in_features, r) * .02), nn.Parameter(torch.zeros(r, 2 * q.in_features))
    def forward(s, x): y = s.q(x); u = (x @ s.a.to(x.dtype)) @ s.b.to(x.dtype); q, v = u.chunk(2, -1); return y + torch.cat([q, torch.zeros_like(q), v], -1)
x = torch.randn(16, 3, 416, 1024, device="cuda", dtype=torch.bfloat16)
def t(f, n=5):
    f(); f(); torch.cuda.synchronize(); a = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return n * 16 / (time.time() - a)
for k in (14, 8, 5):
    m = D2.encoder("/home/nvidia/tanit-astra-research/models/dinov3_l", "14").cuda().to(torch.bfloat16).requires_grad_(False)
    for bl in m.blocks[14 - k:]: bl.attn.qkv = L(bl.attn.qkv).cuda()
    def look():
        with torch.no_grad(): m.forward_features(x)
    def g(): m.forward_features(x)[:, -1664:].float().square().mean().backward()
    print("adapters in the last", k, "blocks: look %.1f, teach %.1f pictures/s" % (t(look), t(g)), flush=True); del m
