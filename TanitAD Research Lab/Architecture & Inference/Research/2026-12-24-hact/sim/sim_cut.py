"""One SimScale picture archive, streamed from Hugging Face in parallel pieces, cut to the three front cameras on the way (12 of 32 pictures per scene); the full archive never touches the disk.
sim_cut.py URL SHA256 SIZE OUT_DIR NAME [--jobs 8] [--piece-mb 16]
Writes OUT_DIR/NAME.tar (members NAME/<scene>/<CAM>/<file>.jpg) and, last, OUT_DIR/NAME.json (its sha256, counts, incomplete scenes). Fails without NAME.json if the full stream's sha256 is not the published one."""
import argparse, collections, concurrent.futures as cf, hashlib, io, json, os, sys, tarfile, time, urllib.request
CAMS = ("CAM_L0", "CAM_F0", "CAM_R0")


class Ordered(io.RawIOBase):
    """The pieces of a file fetched JOBS at a time and handed out in order; every byte goes through the checksum."""
    def __init__(s, url, size, jobs, piece):
        s.url, s.size, s.piece = url, size, piece; s.ex = cf.ThreadPoolExecutor(jobs); s.q = collections.deque(); s.next = 0; s.buf = memoryview(b""); s.sha = hashlib.sha256(); s.n = 0; s.jobs = jobs; s.fill()
    def fill(s):
        while len(s.q) < s.jobs + 2 and s.next < s.size:
            a = s.next; b = min(a + s.piece, s.size); s.q.append(s.ex.submit(s.get, a, b)); s.next = b
    def get(s, a, b):
        for k in range(8):
            try:
                with urllib.request.urlopen(urllib.request.Request(s.url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "python"}), timeout=60) as r:
                    d = r.read()
                if len(d) == b - a: return d
            except Exception as e:                                               # a dropped piece is asked for again
                err = e
            time.sleep(min(2 ** k, 30))
        raise IOError(f"piece {a}-{b} did not arrive")
    def readable(s): return True
    def readinto(s, out):
        if not len(s.buf):
            if not s.q: return 0
            d = s.q.popleft().result(); s.fill(); s.sha.update(d); s.n += len(d); s.buf = memoryview(d)
        k = min(len(out), len(s.buf)); out[:k] = s.buf[:k]; s.buf = s.buf[k:]; return k


def cut(url, sha, size, out, name, jobs=8, piece=16 << 20):
    t0 = time.time(); os.makedirs(out, exist_ok=True); p = f"{out}/{name}.tar"; src = Ordered(url, size, jobs, piece); have = collections.defaultdict(collections.Counter); seen = kept = bad = 0; last = t0
    with tarfile.open(fileobj=io.BufferedReader(src, 1 << 20), mode="r|gz") as tf, tarfile.open(p + ".part", "w") as o:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".jpg"): continue
            seen += 1; scene, cam, f = m.name.split("/")[-3:]
            if cam not in CAMS: continue
            d = tf.extractfile(m).read()
            if d[:2] != b"\xff\xd8" or d.rstrip(b"\0")[-2:] != b"\xff\xd9": bad += 1
            i = tarfile.TarInfo(f"{name}/{scene}/{cam}/{f}"); i.size = len(d); o.addfile(i, io.BytesIO(d)); have[scene][cam] += 1; kept += 1
            if time.time() - last > 60: last = time.time(); print(f"ZZSIM_AT {name} {src.n / 1e9:.2f}/{size / 1e9:.2f} GB {src.n / 1e6 / (last - t0):.1f} MB/s scenes {len(have)}", flush=True)
    while src.read(1 << 20): pass                                                # what follows the last member belongs to the checksum too
    if src.sha.hexdigest() != sha or src.n != size: os.remove(p + ".part"); print(f"ZZSIM_FAIL {name} checksum or size", flush=True); return 1
    part = sorted(k for k, c in have.items() if any(c[x] != 4 for x in CAMS)); h = hashlib.sha256()
    with open(p + ".part", "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""): h.update(b)
    os.replace(p + ".part", p); r = {"name": name, "url": url, "source_sha256": sha, "source_bytes": size, "bytes": os.path.getsize(p), "sha256": h.hexdigest(), "scenes": len(have), "pictures": kept, "pictures_in_source": seen, "broken_pictures": bad, "scenes_without_all_12": part, "wall_s": round(time.time() - t0, 1)}
    json.dump(r, open(f"{out}/{name}.json.part", "w"), indent=1); os.replace(f"{out}/{name}.json.part", f"{out}/{name}.json")
    print(f"ZZSIM_CUT {name} scenes {len(have)} pictures {kept}/{seen} incomplete {len(part)} broken {bad} {r['bytes'] / 1e9:.2f} GB in {r['wall_s']:.0f} s", flush=True); return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser(); [a.add_argument(x) for x in ("url", "sha")]; a.add_argument("size", type=int); a.add_argument("out"); a.add_argument("name"); a.add_argument("--jobs", type=int, default=8); a.add_argument("--piece-mb", type=float, default=16); a = a.parse_args()
    sys.exit(cut(a.url, a.sha, a.size, a.out, a.name, a.jobs, int(a.piece_mb * (1 << 20))))
