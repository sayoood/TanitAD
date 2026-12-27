"""lab_mut.py: faults planted in the new part of the model, each in a copy of its own; the tests named beside it must turn red, and the unchanged copy must stay green. Processor only, four at a time."""
import os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
T, Q = "/home/nvidia/hact/q/tree/stack", "/home/nvidia/hact/q/mut"; PY = "/home/nvidia/venvs/tanitad-train/bin/python"; F = "tanitad/models/hact2.py"
MUT = {
    "none": (None, None, None, "learns or own_time or collapsed or nothing_else or add_up"),
    "target takes no gradient": (F, "tgt, w = self.space[lv](late[lv][i]).float(), down(vis[si, ji].float())", "tgt, w = self.space[lv](late[lv][i]).float().detach(), down(vis[si, ji].float())", "sides"),
    "the target knows the motion": (F, "alone = lambda x: self.states(torch.stack([x, x], 1), x.new_zeros(len(x)), x.new_zeros(len(x), c.n_ego + c.n_nav))", "alone = lambda x: self.states(torch.stack([x, x], 1), x.new_zeros(len(x)), torch.cat([b['ego'], b['nav']], -1)[s if len(x) == len(s) else slice(None)])", "nothing_else"),
    "one step late": (F, "pr = self.space[lv](fut[lv][si, step[ji]]).float()", "pr = self.space[lv](fut[lv][si, (step[ji] + 1).clamp_max(fut[lv].shape[1] - 1)]).float()", "own_time"),
    "road users of another time": (F, "tb = torch.tensor(IN_BOX, device=s.device)[ji]", "tb = torch.tensor(IN_BOX, device=s.device)[ji] - 3", "own_time"),
    "what a place always shows counts": (F, "tok = ((tgt - mid) * (k / (k - 1).clamp_min(1)).sqrt())", "tok = ((tgt - tgt.mean((0, 2, 3), keepdim=True)) * (k / (k - 1).clamp_min(1)).sqrt())", "collapsed"),
    "the other set at full weight": (F, '(("own_", len(b["own"]["ego"]) / n),)', '(("own_", 1.0),)', "add_up"),
    "the common space still learns": ("scripts/hact2_train.py", 'or (c.w_spread > 0 and name.startswith("see."))', "", "learns or parent"),
    "the road users are left out": (F, 'c.w_spread * lo[f"{p}spread_{q}"] + c.w_occ * lo[f"{p}keep_{q}"]', 'c.w_spread * lo[f"{p}spread_{q}"]', "learns or add_up"),
}


def one(kv):
    (name, (f, a, b, k)), i = kv
    d = f"{Q}/{i}"
    if not os.path.exists(d):
        shutil.copytree(T, d, ignore=shutil.ignore_patterns("__pycache__"))
    for g in (F, "scripts/hact2_train.py", "tests/test_hact2s.py", "tests/test_hact2.py"):
        os.remove(f"{d}/{g}")
        shutil.copy(f"{T}/{g}", f"{d}/{g}")
    if f:
        s = open(f"{d}/{f}", encoding="utf-8").read()
        assert s.count(a) == 1, (name, s.count(a))
        open(f"{d}/{f}", "w", encoding="utf-8").write(s.replace(a, b))
    e = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": f"/home/nvidia/gate_fix_2224/pytest_pkgs:{d}"}
    r = subprocess.run(["nice", "-n", "9", PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={Q}/tmp{i}", "tests/test_hact2s.py", "-k", k], cwd=d, env=e, capture_output=True, text=True, timeout=900)
    red = r.returncode == 1 and "failed" in r.stdout
    ok = (r.returncode == 0) if f is None else red
    return f"{'ZZMUT ok  ' if ok else 'ZZMUT MISS'} {name}: {r.stdout.strip().splitlines()[-1]}"


if __name__ == "__main__":
    os.makedirs(Q, exist_ok=True)
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        for x in ex.map(one, zip(MUT.items(), range(len(MUT)))):
            print(x, flush=True)
    print("ZZMUT_DONE")
