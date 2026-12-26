"""The notebook's copy loop on a stand-in: two small archives behind a local server, one with a wrong checksum first; then a second run that must only fetch what is missing."""
import contextlib, hashlib, http.server, io, json, os, shutil, sys, tarfile, tempfile, threading
nb = json.load(open(sys.argv[1])); src = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]; d = tempfile.mkdtemp(prefix="simnb_"); raw = {}
for a in "ab":
    f = io.BytesIO()
    with tarfile.open(fileobj=f, mode="w:gz") as t:
        for c in ("CAM_B0", "CAM_F0", "CAM_L0", "CAM_R0"):
            for k in range(4): b = b"\xff\xd8" + os.urandom(500) + b"\xff\xd9"; i = tarfile.TarInfo(f"S/r/h/sc{a}/{c}/{k}.jpg"); i.size = len(b); t.addfile(i, io.BytesIO(b))
    raw["/" + a] = f.getvalue()
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(s): x, y = map(int, s.headers["Range"][6:].split("-")); q = raw[s.path][x:y + 1]; hits.append(s.path); s.send_response(206); s.send_header("Content-Length", str(len(q))); s.end_headers(); s.wfile.write(q)
    def log_message(s, *a): pass
hits = []; v = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=v.serve_forever, daemon=True).start()
assert src[1].startswith("%%writefile /content/sim_cut.py\n"); open(f"{d}/sim_cut.py", "w").write(src[1].split("\n", 1)[1]); OUT = f"{d}/drive"; os.makedirs(OUT)
g = {}; exec(src[2], g); N = [x[0] for x in g["LIST"]]; assert N == [f"pdm0_{i:03d}" for i in range(65, 23, -1)] + [f"pdm1_{i:03d}" for i in range(56)] and len(N) == 122 - 24, N
class drive:
    @staticmethod
    def flush_and_unmount(): print("flushed")
L = lambda bad: [["a", "a", hashlib.sha256(raw["/a"]).hexdigest(), len(raw["/a"])], ["b", "b", "0" * 64 if bad else hashlib.sha256(raw["/b"]).hexdigest(), len(raw["/b"])]]
code = src[3].replace("https://huggingface.co/datasets/OpenDriveLab/SimScale/resolve/main/", f"http://127.0.0.1:{v.server_port}/").replace("'/content/w'", f"'{d}/w'").replace("'/content/sim_cut.py'", f"'{d}/sim_cut.py'").replace("disk_usage('/content')", f"disk_usage('{d}')").replace("free < 20e9", "free < 1e9")
def run(bad):
    hits.clear(); o = io.StringIO()
    with contextlib.redirect_stdout(o): exec(code, {"os": os, "shutil": shutil, "drive": drive, "OUT": OUT, "LIST": L(bad)})
    return o.getvalue(), sorted(set(hits)), sorted(os.listdir(OUT))
o, h, f = run(True); assert "run this cell again for: b" in o and f == ["a.json", "a.tar"] and h == ["/a", "/b"], (o, h, f)
o, h, f = run(False); assert "ZZSIM_ALL_DONE" in o and f == ["a.json", "a.tar", "b.json", "b.tar"] and h == ["/b"], (o, h, f)
o, h, f = run(False); assert h == [] and "ZZSIM_ALL_DONE" in o
assert json.load(open(f"{OUT}/b.json"))["sha256"] == hashlib.sha256(open(f"{OUT}/b.tar", "rb").read()).hexdigest(); assert not os.listdir(f"{d}/w") or all(x.endswith(".json") for x in os.listdir(f"{d}/w"))
v.shutdown(); shutil.rmtree(d); print("ZZSIM_NB_TEST_PASS")
