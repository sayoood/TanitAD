"""cut2_test.py: open_cut2.py against open_cut.py on a stand-in archive served on this machine: same front pictures bit for bit, the right pictures around, right sizes, a broken picture counted, a wrong checksum refused, no files left from it."""
import glob, hashlib, io, json, os, shutil, subprocess, sys, tarfile, time
O = "/home/nvidia/hact/open/"; K = O + "cut2t/"; shutil.rmtree(K, ignore_errors=True); os.makedirs(K + "src"); g = "2099.01.01.00.00.00_veh-01_00000_00001"
f = sorted(glob.glob(O + "front/*.tar*"), key=os.path.getsize)[-1]; J = []
with tarfile.open(f) as t:
    for m in t:
        J.append(t.extractfile(m).read())
        if len(J) == 40: break
want, around = [], []; C = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_L1", "CAM_R1", "CAM_L2", "CAM_R2", "CAM_B0")
with tarfile.open(K + "src/a.tgz", "w:gz", compresslevel=1) as o:
    for i, d in enumerate(J):
        r = f"{g}/{C[i % 8]}/{i:04d}.jpg"; x = d[:-2] if i == 11 else d; q = tarfile.TarInfo("openscene-v1.1/sensor_blobs/trainval/" + r); q.size = len(x); o.addfile(q, io.BytesIO(x))
        if i % 8 < 3 and i < 24: want.append(r)
        if i % 8 in (1, 2, 3, 4, 7) and i >= 8: around.append(r)
b = open(K + "src/a.tgz", "rb").read(); sha = hashlib.sha256(b).hexdigest(); json.dump({g: want}, open(K + "want.json", "w")); json.dump({g: around}, open(K + "around.json", "w"))
s = subprocess.Popen([sys.executable, O + "rng_serve.py", K + "src", "18977"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); time.sleep(1.5); u = "http://127.0.0.1:18977/a.tgz"
def go(prog, out, h, *more): return subprocess.run([sys.executable, prog, u, h, str(len(b)), K + out, "cam_t", K + "want.json", "--jobs", "2", *more], capture_output=True, text=True)
try:
    A = go(O + "open_cut.py", "one", sha); B = go(O + "open_cut2.py", "two", sha, "--around", K + "around.json", "--around-dir", K + "ar"); N = go(O + "open_cut2.py", "three", sha); X = go(O + "open_cut2.py", "bad", sha[::-1], "--around", K + "around.json", "--around-dir", K + "arbad")
finally: s.terminate()
from PIL import Image
rd = lambda p: {m.name: t.extractfile(m).read() for t in [tarfile.open(p)] for m in t}
one, two, three, ar = rd(K + "one/cam_t.tar"), rd(K + "two/cam_t.tar"), rd(K + "three/cam_t.tar"), rd(K + "ar/cam_t.tar"); j1, j2 = (json.load(open(K + q + "/cam_t.json")) for q in ("one", "two")); ja = json.load(open(K + "ar/cam_t.json")); [j.pop("wall_s") for j in (j1, j2)]
size = {n.split("/")[2]: Image.open(io.BytesIO(d)).size for n, d in ar.items()}; good = [r for r in around if "0011.jpg" not in r]
T = {"front the same bit for bit": one == two == three and len(one) == len(want), "record the same": j1 == j2, "around: the wanted ones, without the broken one": sorted(ar) == sorted("cam_t/" + r for r in good) and ja["broken"] == 1 and ja["wanted_but_missing"] == {g: 1},
     "sizes": size == {"CAM_L0": (283, 306), "CAM_R0": (283, 306), "CAM_L1": (544, 306), "CAM_R1": (544, 306), "CAM_B0": (544, 306)}, "wrong checksum refused, nothing left": X.returncode == 1 and not os.listdir(K + "bad") and not os.listdir(K + "arbad"), "ends well": A.returncode == B.returncode == N.returncode == 0}
for k, v in T.items(): print("PASS" if v else "FAIL", k)
print(B.stdout[-300:], B.stderr[-300:], {k: len(v) for k, v in list(ar.items())[:5]}); print("ZZCUT2TEST", "OK" if all(T.values()) else "NOT OK")
