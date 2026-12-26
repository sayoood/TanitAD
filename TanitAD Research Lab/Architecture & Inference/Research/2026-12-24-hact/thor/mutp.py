"""Plants one fault at a time in the path-reading code and requires a red test. Works on its own copy of the tree."""
import os, subprocess, sys, concurrent.futures as cf, shutil
B = "/home/nvidia/hact/"; MO, TR, GA, RE, DA = "tanitad/models/hact.py", "scripts/hact_train.py", "scripts/hact_gate.py", "scripts/hact_read.py", "scripts/hact_data.py"
M = [(MO, "ROAD_Z = -0.31 ", "ROAD_Z = 0.31 ", "road above the axle"), (MO, "F_REF * torch.atan2(c[..., 0], c[..., 2])", "F_REF * c[..., 0] / c[..., 2]", "flat camera in place of the cylindrical one"),
     (MO, "c = q @ rig[:, :9].reshape(b, 3, 3) ", "c = q @ rig[:, :9].reshape(b, 3, 3).mT ", "camera rotation the wrong way round"), (MO, "tuple(range(8, 12)))", "tuple(range(4)))", "strategic level reads the first two seconds"),
     (MO, "g = torch.stack([(u + 0.5) / IMG_W * 2 - 1, (v + 0.5) / IMG_H * 2 - 1], -1)", "g = torch.stack([(v + 0.5) / IMG_H * 2 - 1, (u + 0.5) / IMG_W * 2 - 1], -1)", "row and column swapped"),
     (MO, "h = torch.cat([f * vis,", "h = torch.cat([f * 0,", "the reading is blind"), (MO, "FRONT * s + w * c], -1) for w", "FRONT * s - w * c], -1) for w", "left and right corner swapped"),
     (MO, "self.path[lv](cells, rig, cand, ego) if", "self.path[lv](cells, rig, cand.flip(1), ego) if", "a plan reads another plan's path"),
     (TR, 'z["frames"][:n, 1]              #', 'z["frames"][:n, 2]              #', "the frame half a second later"), (TR, "gamma=(100.0 * c.w_reg,) * 3", "gamma=(100.0,) * 3", "weight of inverse dynamics not scaled"),
     (TR, "    if path_grid(a.pfeats) != c.path:\n", "    if False:\n", "a run does not check the patch file"), (TR, ".transpose(1, 2).reshape(len(rows), -1, *grid_of(self.pgrid))", ".reshape(len(rows), -1, *grid_of(self.pgrid))", "numbers and places mixed up"),
     (GA, "    if e > 0.02:\n", "    if e > 1e9:\n", "the gate does not compare patches with cells"), (GA, 'v["path"] = built_path(m, d)', 'v["path"] = c.path', "the gate repeats the declared path"),
     (GA, 'v["w_reg"] = round((total - c.w_lead * s("lead") - c.w_fut * fut) / reg, 6)', 'v["w_reg"] = c.w_reg', "the gate repeats the declared weight"),
     (GA, 'r["total"] * 1e4', 'r["total"]', "the clip is looked for on a gradient below it"),
     (RE, 'torch.nn.functional.adaptive_avg_pool2d(b["cells"], (8, 20))', 'b["cells"]', "the detail control removes nothing"), (RE, "        bad = np.flatnonzero(log[p] == log)\n", "        bad = np.flatnonzero(log[p] != log)[:0]\n", "another drive may be the same drive"),
     (RE, '    seen = controls["detail"] and controls["place"]\n', '    seen = controls["detail"] or controls["place"]\n', "one of the two controls is enough")]
K = "patch or cells or own_path or places or drive or decision or path or road or bumper or stretch or levers or part or pass_file"
def one(j):
    f, a, b, what = M[j]; R = f"{B}tree_mut{j % 4}/"; p = R + "stack/" + f; s = open(B + "tree_dev/stack/" + f, encoding="utf-8").read()
    if s.count(a) != 1: return f"BAD PATTERN {s.count(a)} | {what}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=R + "stack:/home/nvidia/gate_fix_2224/pytest_pkgs")
    os.remove(p); open(p, "w", encoding="utf-8").write(s.replace(a, b))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_hact_train.py", "-k", K], cwd=R + "stack", env=env, capture_output=True, text=True)
    os.remove(p); open(p, "w", encoding="utf-8").write(s)
    L = [x for x in r.stdout.splitlines() if x.startswith("FAILED")]
    return ("CAUGHT" if r.returncode == 1 else "MISSED") + f" | {what} | " + (L[0][:130] if L else r.stdout.strip().splitlines()[-1][:120])
W = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(len(M)))
def lane(k):
    for j in [w for w in W if w % 4 == k]: print(one(j), flush=True)
with cf.ThreadPoolExecutor(4) as ex: list(ex.map(lane, range(4)))
print("ZZMUTP_DONE", len(W))
