#!/usr/bin/env python3
"""add176_predecode.py -- card ADD176 AM3 (PREREG_V8F_PROOF_ADD176_AM3.md, sha256 7cd92d11...): decode each clip's v2ep frames ONCE, on CPU, outside the GPU lock.

Per clip it runs exactly what add176_encode2.py's load() ran: ``torch.load`` of <v2ep>/<clip>.v2ep.pt, ``E.n_cache_frames(o)`` checked against the manifest ``n_frames``,
``E.decode_cache_frames(o, all frames)``; the decoded tensor is saved unchanged (same dtype and shape) to <outdir>/<clip>.fr.pt (temp name, then os.replace).
Resumable: a clip whose file exists and loads with the manifest frame count is skipped. --workers threads (default 3), niced (--nice, default 10). No GPU, no lock.
Disk check before any decoding: free space on the outdir disk must be >= the ESTIMATED size of the todo clips + --margin-gb (default 50), else rc 3 and nothing is written.
The estimate is frames x bytes-per-frame; --bytes-per-frame (measured by the c1r3 control) or, when absent, measured on the first todo clip.
Outputs: --ledger (one JSON line per clip), --summary (JSON: n, frames, bytes, bytes_per_frame, dtype, frame shape). rc 0 all clips fine, 2 a clip failed, 3 disk check refused.
No address, port or pod id in this file."""
import argparse, json, os, shutil, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
for p in (_H, os.environ.get("ADD176_ENCDIST", _H + "/encdist")):
    if p not in sys.path:
        sys.path.insert(0, p)
import torch

MARGIN_GB = 50.0


def free_bytes(path):
    p = path
    while not os.path.isdir(p):
        p = os.path.dirname(p) or "."
    return shutil.disk_usage(p).free


def disk_check(free, est_bytes, margin_gb=MARGIN_GB):
    """-> (ok, message). Refuses when free < estimated block size + margin."""
    need = est_bytes + margin_gb * 1e9
    ok = free >= need
    return ok, ("" if ok else f"free {free / 1e9:.1f} GB < estimated predecoded size {est_bytes / 1e9:.1f} GB + margin {margin_gb:g} GB")


def out_path(outdir, clip):
    return f"{outdir}/{clip}.fr.pt"


def valid_existing(path, n):
    """The file exists, loads, and has n frames (n = the manifest n_frames)."""
    if not os.path.isfile(path):
        return False
    try:
        t = torch.load(path, map_location="cpu", weights_only=True)
        return torch.is_tensor(t) and int(t.shape[0]) == int(n)
    except Exception:                                                  # noqa: BLE001
        return False


def decode_clip(E, v2ep_dir, clip, n_manifest):
    """The same three steps as add176_encode2.load() (before its drop-frame hook): load, frame-count check, decode all frames. -> tensor."""
    o = torch.load(f"{v2ep_dir}/{clip}.v2ep.pt", map_location="cpu", weights_only=False)
    n = E.n_cache_frames(o)
    if n != int(n_manifest):
        raise RuntimeError(f"v2ep has {n} cache frames, manifest {n_manifest}")
    fr = E.decode_cache_frames(o, list(range(n)))
    del o
    return fr


def save_atomic(t, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    torch.save(t, tmp)
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True); ap.add_argument("--v2ep", required=True); ap.add_argument("--manifest", required=True); ap.add_argument("--outdir", required=True)
    ap.add_argument("--ledger", required=True); ap.add_argument("--summary", required=True)
    ap.add_argument("--workers", type=int, default=3); ap.add_argument("--nice", type=int, default=10)
    ap.add_argument("--margin-gb", type=float, default=MARGIN_GB); ap.add_argument("--bytes-per-frame", type=float, default=None)
    a = ap.parse_args(argv)
    if a.nice and hasattr(os, "nice"):
        try:
            os.nice(a.nice)
        except OSError:
            pass
    import add176_core as K
    import encdist_core as C
    E = C.E
    rows = {r["clip"]: r for r in K.read_manifest(a.manifest)}
    clips = [x.strip() for x in open(a.clips) if x.strip()]
    os.makedirs(a.outdir, exist_ok=True)
    todo = [c for c in clips if not valid_existing(out_path(a.outdir, c), rows[c]["n_frames"])]
    t0 = time.time()
    bpf = a.bytes_per_frame
    first = {}
    if todo and bpf is None:
        t = decode_clip(E, a.v2ep, todo[0], rows[todo[0]]["n_frames"])
        bpf = t.element_size() * t.numel() / max(int(t.shape[0]), 1)
        first[todo[0]] = t
    est = sum(int(rows[c]["n_frames"]) for c in todo) * (bpf or 0.0)
    ok, msg = disk_check(free_bytes(a.outdir), est, a.margin_gb)
    if not ok:
        print(f"PREDECODE REFUSED: {msg}", file=sys.stderr, flush=True)
        json.dump({"rc": 3, "refused": msg, "estimated_bytes": est, "bytes_per_frame": bpf}, open(a.summary, "w"), indent=1)
        return 3
    lock, stats = threading.Lock(), {"frames": 0, "bytes": 0, "fail": 0, "dtype": None, "shape": None}
    lf = open(a.ledger, "a", encoding="utf-8")

    def work(c):
        rec = {"clip": c}
        ts = time.time()
        try:
            t = first.pop(c, None)
            if t is None:
                t = decode_clip(E, a.v2ep, c, rows[c]["n_frames"])
            p = out_path(a.outdir, c)
            save_atomic(t, p)
            rec.update(status="OK", frames=int(t.shape[0]), bytes=os.path.getsize(p), s=round(time.time() - ts, 2))
            with lock:
                stats["frames"] += rec["frames"]; stats["bytes"] += rec["bytes"]
                stats["dtype"], stats["shape"] = str(t.dtype), list(t.shape[1:])
        except Exception as e:                                         # noqa: BLE001
            rec.update(status="FAIL", err=f"{type(e).__name__}: {str(e)[:300]}")
            with lock:
                stats["fail"] += 1
        rec["t"] = time.strftime("%F %T")
        with lock:
            lf.write(json.dumps(rec) + "\n"); lf.flush()

    with ThreadPoolExecutor(max_workers=max(a.workers, 1)) as ex:
        list(ex.map(work, todo))
    lf.close()
    on_disk = sum(os.path.getsize(out_path(a.outdir, c)) for c in clips if os.path.isfile(out_path(a.outdir, c)))
    n_ok = sum(1 for c in clips if valid_existing(out_path(a.outdir, c), rows[c]["n_frames"]))
    rc = 0 if (stats["fail"] == 0 and n_ok == len(clips)) else 2
    res = {"rc": rc, "n_clips": len(clips), "n_ok_on_disk": n_ok, "n_decoded_this_run": len(todo), "frames_this_run": stats["frames"], "bytes_this_run": stats["bytes"],
           "total_bytes_on_disk": on_disk, "bytes_per_frame": bpf, "dtype": stats["dtype"], "frame_shape": stats["shape"], "estimated_bytes": est, "workers": a.workers,
           "wall_s": round(time.time() - t0, 2), "finished": time.strftime("%FT%TZ", time.gmtime())}
    json.dump(res, open(a.summary, "w"), indent=1)
    print(json.dumps(res), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
