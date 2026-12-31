"""open_cut2.py URL SHA256 SIZE OUT_DIR NAME WANT.json [--jobs 8] [--around AROUND.json --around-dir DIR]: open_cut.py, and in the same pass the pictures of the cameras beside and behind that HAct 2's scenes need (open_around.py), made small.
The front pictures are kept as before, bit for bit. Around: 544 x 306, JPEG 85; of front left and front right only the outer half (columns 0..283 and 261..544), the part the 120 degree picture leaves out.
Writes DIR/NAME.tar and, last, DIR/NAME.json. Without the published checksum of the full stream nothing gets its final name."""
import argparse, collections, concurrent.futures as cf, io, json, os, sys, tarfile, time
sys.path.insert(0, "/home/nvidia/hact/sim"); from sim_cut import Ordered
W, H, OUTER = 544, 306, {"CAM_L0": (0, 283), "CAM_R0": (261, 544)}


def small(d, cam):
    from PIL import Image
    im = Image.open(io.BytesIO(d)); im.draft("RGB", (W * 2, H * 2)); im = im.convert("RGB").resize((W, H), Image.LANCZOS)
    if cam in OUTER: a, b = OUTER[cam]; im = im.crop((a, 0, b, H))
    o = io.BytesIO(); im.save(o, "JPEG", quality=85); return o.getvalue()


def cut(url, sha, size, out, name, want, jobs, piece, around=None, adir=None):
    t0 = last = time.time(); os.makedirs(out, exist_ok=True); full = {g: set(v) for g, v in json.load(open(want)).items()}; A = {g: set(v) for g, v in json.load(open(around)).items()} if around else {}; p = f"{out}/{name}.tar"; q = f"{adir}/{name}.tar"; src = Ordered(url, size, jobs, piece)
    logs = collections.Counter(); seen = bad = twice = abad = 0; have, got, wait = set(), set(), collections.deque(); ex = cf.ThreadPoolExecutor(4)
    if around: os.makedirs(adir, exist_ok=True)
    ao = tarfile.open(q + ".part", "w") if around else None

    def put(n):
        nonlocal abad
        while len(wait) > n:
            r, f = wait.popleft()
            try: d = f.result()
            except Exception: abad += 1; got.discard(r); continue
            i = tarfile.TarInfo(f"{name}/{r}"); i.size = len(d); ao.addfile(i, io.BytesIO(d))
    with tarfile.open(fileobj=io.BufferedReader(src, 1 << 20), mode="r|gz") as tf, tarfile.open(p + ".part", "w") as o:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".jpg"): continue
            r = "/".join(m.name.split("/")[-3:]); g, cam = r.split("/")[:2]; seen += 1; logs[g] += 1
            if time.time() - last > 60: last = time.time(); print(f"ZZOPEN_AT {name} {src.n / 1e9:.2f}/{size / 1e9:.2f} GB {src.n / 1e6 / (last - t0):.1f} MB/s recordings {len(logs)} kept {len(have)} around {len(got)}", flush=True)
            front, side = r in full.get(g, ()), r in A.get(g, ()) and r not in got
            if not front and not side: continue
            if front and r in have: twice += 1; front = False
            d = tf.extractfile(m).read(); whole = d[:2] == b"\xff\xd8" and d.rstrip(b"\0")[-2:] == b"\xff\xd9"
            if front:
                if whole: i = tarfile.TarInfo(f"{name}/{r}"); i.size = len(d); o.addfile(i, io.BytesIO(d)); have.add(r)
                else: bad += 1
            if side:
                if whole: got.add(r); wait.append((r, ex.submit(small, d, cam))); put(64)
                else: abad += 1
        if ao: put(0)
    ex.shutdown()
    if ao: ao.close()
    while src.read(1 << 20): pass
    if src.sha.hexdigest() != sha or src.n != size: [os.remove(x + ".part") for x in ([p, q] if ao else [p])]; print(f"ZZOPEN_FAIL {name} checksum or size", flush=True); return 1
    if ao:
        os.replace(q + ".part", q); am = {g: len(A[g] - got) for g in logs if g in A and A[g] - got}; json.dump({"name": name, "source_sha256": sha, "bytes": os.path.getsize(q), "pictures": len(got), "broken": abad, "recordings": sorted(g for g in logs if g in A), "wanted_but_missing": am}, open(f"{adir}/{name}.json.part", "w"), indent=0); os.replace(f"{adir}/{name}.json.part", f"{adir}/{name}.json")
        print(f"ZZOPEN_AROUND {name} pictures {len(got)} broken {abad} missing {sum(am.values())}, {os.path.getsize(q) / 1e9:.3f} GB", flush=True)
    os.replace(p + ".part", p); miss = {g: len(full[g] - have) for g in logs if g in full and full[g] - have}
    json.dump({"name": name, "source_sha256": sha, "source_bytes": size, "bytes": os.path.getsize(p), "pictures": len(have), "pictures_in_source": seen, "broken": bad, "twice": twice, "recordings": dict(logs), "wanted_but_missing": miss, "wall_s": round(time.time() - t0)}, open(f"{out}/{name}.json.part", "w"), indent=0); os.replace(f"{out}/{name}.json.part", f"{out}/{name}.json")
    print(f"ZZOPEN_CUT {name} recordings {len(logs)} pictures {len(have)}/{seen} missing {sum(miss.values())} in {len(miss)} recordings, broken {bad}, {os.path.getsize(p) / 1e9:.2f} GB kept of {size / 1e9:.2f} in {time.time() - t0:.0f} s", flush=True); return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser(); [a.add_argument(x) for x in ("url", "sha")]; a.add_argument("size", type=int); [a.add_argument(x) for x in ("out", "name", "want")]; a.add_argument("--jobs", type=int, default=8); a.add_argument("--piece-mb", type=float, default=16); a.add_argument("--around"); a.add_argument("--around-dir"); a = a.parse_args()
    sys.exit(cut(a.url, a.sha, a.size, a.out, a.name, a.want, a.jobs, int(a.piece_mb * (1 << 20)), a.around, a.around_dir))
