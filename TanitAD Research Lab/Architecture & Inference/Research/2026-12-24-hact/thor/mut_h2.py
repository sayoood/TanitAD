"""Faults planted in hact2.py, one at a time: does the test file notice? CPU, several at once. mut_h2.py WORKERS"""
import concurrent.futures as cf, os, shutil, subprocess, sys
B = "/home/nvidia/hact/tree_dev"; M = "/home/nvidia/hact/tree_mh"; F = "stack/tanitad/models/hact2.py"; src = open(f"{B}/{F}", encoding="utf-8").read()
X = [("the earlier picture is laid over with the wrong sign", "return torch.stack([-s * torch.cos(h / 2)", "return torch.stack([s * torch.cos(h / 2)"),
     ("inference takes the past place from the log", "pose[:, 0] = past_pose(b[\"ego\"])", "pose[:, 0] = pose[:, 0]"),
     ("plans read the present map instead of the imagined one", "al = torch.cat([z0[:, None], maps], 1)", "al = torch.cat([z0[:, None], maps * 0 + z0[:, None]], 1)"),
     ("the tactical level reads one second late", "f = t / clock - i", "f = min(t / clock - i + 1.0, 1.0)"),
     ("removing a level removes nothing", "if LEVELS[lv] not in off:", "if True:"),
     ("progress is always perfect", "return (torch.where(m > 5.0, q / m, torch.ones_like(m)) * p_ref[:, None]).sum(-1)", "return (torch.ones_like(m) * p_ref[:, None]).sum(-1)"),
     ("steps after a failure still count", "(t > end - 5), (t > end - 5).float() * m[:, :, None, None]", "(t > end - 5), torch.ones_like((t > end - 5).float()) * m[:, :, None, None]"),
     ("a lower level rewrites the goal above", "up = torch.cat([g[lv].detach(), cond], -1)", "up = torch.cat([g[lv], cond], -1)"),
     ("the goal sees no picture", "look(q[:, 1], self.ki(picture) + self.at, self.vi(picture))", "look(q[:, 1], self.ki(picture * 0) + self.at, self.vi(picture * 0))"),
     ("boxes turned the wrong way", "lon, lat = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]", "lon, lat = c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1]"),
     ("map rows upside down", "g = torch.stack([w / (ny / 2), u / nx * 2 - 1], -1)", "g = torch.stack([w / (ny / 2), 1 - u / nx * 2], -1)"),
     ("the control still imagines", "if self.cfg.future == \"imagined\" else z[lv][:, None].expand", "if True else z[lv][:, None].expand"),
     ("a missing earlier picture is not marked", "torch.where(has_prev[:, None, None, None].bool(), e[:, 0], self.no_prev[None, :, None, None].to(e))", "e[:, 0] + 0 * self.no_prev[None, :, None, None].to(e)"),
     ("height above the road ignored", "(z + ROAD_Z).expand(b, n)", "(z * 0 + ROAD_Z).expand(b, n)"),
     ("an ended recording teaches an empty road", "return (l.sum((-1, -2)).mean(2) * v).sum()", "v = v * 0 + 1; return (l.sum((-1, -2)).mean(2) * v).sum()"),
     ("later frames teach the maps directly", "with torch.set_grad_enabled(torch.is_grad_enabled() and bool(len(f)) and int(f[0]) % nf < 2):", "with torch.set_grad_enabled(torch.is_grad_enabled()):"),
     ("the spread term sees later frames", "tok = e[:, :2].permute(0, 1, 3, 4, 2)[seen]", "seen = has & (vis.flatten(2).sum(-1) > 0); tok = e.permute(0, 1, 3, 4, 2)[seen]"),
     ("the planner's ranking is never hidden", ">= c.base_drop)", ">= -1)")]
def one(i):
    n, a, b = X[i]; assert src.count(a) == 1, (n, src.count(a)); d = f"{M}{i}"; os.system(f"cp -al {B} {d}"); os.remove(f"{d}/{F}"); open(f"{d}/{F}", "w", encoding="utf-8").write(src.replace(a, b))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_hact2.py", "-k", "not restart and not options"], cwd=d + "/stack", capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH="/home/nvidia/gate_fix_2224/pytest_pkgs"))
    shutil.rmtree(d); return n, r.returncode, [l[:110] for l in r.stdout.splitlines() if l.startswith("FAILED")][:1]
pick = [i for i in range(len(X)) if len(sys.argv) < 3 or any(w in X[i][0] for w in sys.argv[2:])]
with cf.ThreadPoolExecutor(int(sys.argv[1])) as ex: R = list(ex.map(one, pick))
for n, rc, f in R: print("caught" if rc == 1 else "MISSED", "|", n, "|", f)
print("ZZMUT", sum(r[1] == 1 for r in R), "of", len(R))
