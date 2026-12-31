import sys, time, torch
sys.path.insert(0, sys.argv[1] + "/stack")
from tanitad.models import hact2 as M
g = torch.Generator("cuda").manual_seed(0); r = lambda *s: torch.rand(*s, generator=g, device="cuda")
P, B, O = r(32, 48, 8, 4) * 30, r(32, 96, 11, 5) * 30 + 0.5, r(32, 96, 11) > .4
for _ in range(3): x = M.room(P, B, O); torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats(); t = time.time()
for _ in range(10): x = M.room(P, B, O); torch.cuda.synchronize()
print("room: %.4f s a batch beside the training, peak %.2f GB" % ((time.time() - t) / 10, torch.cuda.max_memory_allocated() / 1e9), float(x.mean()))
a, b = torch.rand(400, 400, device="cuda"), None; t = time.time()
for _ in range(200): b = a @ a; torch.cuda.synchronize()
print("a fixed small job: %.4f s" % (time.time() - t))
