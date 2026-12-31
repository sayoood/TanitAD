"""Planted faults in the room label and its reading points: every one must turn the new tests red. CPU, on a copy."""
import os, shutil, subprocess, sys
S, D = "/home/nvidia/hact/mut_src/stack", "/home/nvidia/hact/mut_room"
shutil.rmtree(D, ignore_errors=True); [shutil.copytree(f"{S}/{x}", f"{D}/{x}") for x in ("tanitad", "tests", "scripts")]
P = D + "/tanitad/models/hact2.py"; T = open(P).read()
M = [("speed not carried on", "+ pose[..., 3] * q)[..., None]", "+ 0 * q)[..., None]"), ("others stand still while the car is carried on", "        t = st + q\n", "        t = st + 0 * q\n"), ("length and width swapped", "near[:, None, ..., 3:5] / 2", "near[:, None, ..., [4, 3]] / 2"),
     ("full instead of half size", "near[:, None, ..., 3:5] / 2", "near[:, None, ..., 3:5]"), ("rear axle taken for the middle", "e * ((FRONT + REAR) / 2 + pose", "e * (0.0 + pose"), ("heading of others ignored", "size, xy[:, None], near[:, None, ..., 2]", "size, xy[:, None], 0 * near[:, None, ..., 2]"),
     ("users not recorded count", "d.masked_fill(~(oa | ob)[:, None], ROOM_M)", "d"), ("only the car's corners", "return torch.minimum(one(ca, ha, sa, cb, hb, sb), one(cb, hb, sb, ca, ha, sa))", "return one(ca, ha, sa, cb, hb, sb)"),
     ("term left out of the loss", "+ c.w_gap * lo.get(\"gap\", 0.0)", ""), ("head on the summary instead of the step", "self.room(y[:, :, 1:]).float()", "self.room(y[:, :, :1].expand(-1, -1, s, -1).detach()).float()"),
     ("sides read on the middle line", "FRONT + pose[..., 3:4] * sec, left.expand", "FRONT + pose[..., 3:4] * sec, 0 * left.expand")]
env = dict(os.environ, PYTHONPATH=D + ":/home/nvidia/gate_fix_2224/pytest_pkgs", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
run = lambda: subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_hact2.py", "-k", "room or looks_where"], cwd=D, env=env, capture_output=True, text=True)
print("clean", run().stdout.splitlines()[-1])
for n, a, b in M:
    assert T.count(a) == 1, (n, T.count(a)); open(P, "w").write(T.replace(a, b)); r = run(); print("CAUGHT" if r.returncode == 1 else "MISSED", n)
open(P, "w").write(T); shutil.rmtree(D)
