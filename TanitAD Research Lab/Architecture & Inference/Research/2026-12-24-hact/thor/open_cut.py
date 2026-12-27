"""open_cut.py URL SHA256 SIZE OUT_DIR NAME WANT.json [--jobs 8]: one OpenScene camera archive, streamed from Hugging Face in parallel pieces; only the wanted pictures (recording/CAM/file) are kept, the archive itself never touches the disk.
Writes OUT_DIR/NAME.tar (members NAME/<recording>/<CAM>/<file>.jpg) and, last, OUT_DIR/NAME.json. Without the published checksum of the full stream there is no NAME.json."""
import argparse, collections, hashlib, io, json, os, sys, tarfile, time
sys.path.insert(0, "/home/nvidia/hact/sim"); from sim_cut import Ordered


def cut(url, sha, size, out, name, want, jobs, piece):
    t0 = last = time.time(); os.makedirs(out, exist_ok=True); W = {g: set(v) for g, v in json.load(open(want)).items()}; p = f"{out}/{name}.tar"; src = Ordered(url, size, jobs, piece); logs = collections.Counter(); seen = bad = twice = 0; have = set()
    with tarfile.open(fileobj=io.BufferedReader(src, 1 << 20), mode="r|gz") as tf, tarfile.open(p + ".part", "w") as o:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".jpg"): continue
            r = "/".join(m.name.split("/")[-3:]); g = r.split("/")[0]; seen += 1; logs[g] += 1
            if time.time() - last > 60: last = time.time(); print(f"ZZOPEN_AT {name} {src.n / 1e9:.2f}/{size / 1e9:.2f} GB {src.n / 1e6 / (last - t0):.1f} MB/s recordings {len(logs)} kept {len(have)}", flush=True)
            if r not in W.get(g, ()): continue
            if r in have: twice += 1; continue
            d = tf.extractfile(m).read()
            if d[:2] != b"\xff\xd8" or d.rstrip(b"\0")[-2:] != b"\xff\xd9": bad += 1; continue
            i = tarfile.TarInfo(f"{name}/{r}"); i.size = len(d); o.addfile(i, io.BytesIO(d)); have.add(r)
    while src.read(1 << 20): pass
    if src.sha.hexdigest() != sha or src.n != size: os.remove(p + ".part"); print(f"ZZOPEN_FAIL {name} checksum or size", flush=True); return 1
    os.replace(p + ".part", p); miss = {g: len(W[g] - have) for g in logs if g in W and W[g] - have}
    json.dump({"name": name, "source_sha256": sha, "source_bytes": size, "bytes": os.path.getsize(p), "pictures": len(have), "pictures_in_source": seen, "broken": bad, "twice": twice, "recordings": dict(logs), "wanted_but_missing": miss, "wall_s": round(time.time() - t0)}, open(f"{out}/{name}.json.part", "w"), indent=0); os.replace(f"{out}/{name}.json.part", f"{out}/{name}.json")
    print(f"ZZOPEN_CUT {name} recordings {len(logs)} pictures {len(have)}/{seen} missing {sum(miss.values())} in {len(miss)} recordings, broken {bad}, {os.path.getsize(p) / 1e9:.2f} GB kept of {size / 1e9:.2f} in {time.time() - t0:.0f} s", flush=True); return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser(); [a.add_argument(x) for x in ("url", "sha")]; a.add_argument("size", type=int); [a.add_argument(x) for x in ("out", "name", "want")]; a.add_argument("--jobs", type=int, default=8); a.add_argument("--piece-mb", type=float, default=16); a = a.parse_args()
    sys.exit(cut(a.url, a.sha, a.size, a.out, a.name, a.want, a.jobs, int(a.piece_mb * (1 << 20))))
