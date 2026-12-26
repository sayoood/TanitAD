"""Known answers for sim_cut.py: a small archive behind a local server with ranges."""
import hashlib, http.server, io, json, os, sys, tarfile, tempfile, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import sim_cut as S
d = tempfile.mkdtemp(prefix="simcut_"); raw = io.BytesIO(); jpg = {}
with tarfile.open(fileobj=raw, mode="w:gz") as t:
    for s in range(6):
        for c in ("CAM_B0", "CAM_F0", "CAM_L0", "CAM_L1", "CAM_L2", "CAM_R0", "CAM_R1", "CAM_R2"):
            for k in range(3 if (s == 4 and c == "CAM_L0") else 4):
                b = b"\xff\xd8" + os.urandom(3000 + 37 * s) + b"\xff\xd9"; n = f"SimScale/r/sensor_blobs_hist/sc{s}-000/{c}/{k}{s}-000.jpg"; jpg[n] = b; i = tarfile.TarInfo(n); i.size = len(b); t.addfile(i, io.BytesIO(b))
raw = raw.getvalue(); drop = {"n": 3}
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(s):
        a, b = map(int, s.headers["Range"][6:].split("-")); q = raw[a:b + 1]
        if drop["n"]: drop["n"] -= 1; q = q[:len(q) // 2]                        # three short answers: must be asked for again
        s.send_response(206); s.send_header("Content-Length", str(len(q))); s.end_headers(); s.wfile.write(q)
    def log_message(s, *a): pass
v = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=v.serve_forever, daemon=True).start(); U = f"http://127.0.0.1:{v.server_port}/x"; sha = hashlib.sha256(raw).hexdigest()
assert S.cut(U, sha, len(raw), d, "ok", 4, 9000) == 0
r = json.load(open(f"{d}/ok.json")); assert (r["scenes"], r["pictures"], r["pictures_in_source"], r["scenes_without_all_12"], r["broken_pictures"]) == (6, 71, 191, ["sc4-000"], 0), r
with tarfile.open(f"{d}/ok.tar") as t:
    g = {m.name: t.extractfile(m).read() for m in t}
w = {"ok/" + "/".join(k.split("/")[-3:]): b for k, b in jpg.items() if k.split("/")[-2] in S.CAMS}; assert g == w                             # every kept picture byte for byte, nothing else
assert S.cut(U, "0" * 64, len(raw), d, "bad", 4, 9000) == 1 and not os.path.exists(f"{d}/bad.json") and not os.path.exists(f"{d}/bad.tar")   # planted: another checksum
v.shutdown(); import shutil; shutil.rmtree(d); print("ZZSIM_TEST_PASS")
