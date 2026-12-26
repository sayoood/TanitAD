"""encdist_s0_frames.py -- card ADD175, box-2 step s0_frames: the slim frame files for every clip the card trains on or reads, built ON BOX 2.

  python -I encdist_s0_frames.py --kind train --rows work/TRAIN_ROWS.npz --out frames/train      (training rows)
  python -I encdist_s0_frames.py --kind read  --sel  work/S2_SEL.npz     --out frames/read       (MID + FAR read rows)

Per clip, RESUMABLE (done file <root>/done/frames/<kind>/<clip>.done, written only after the slim file decodes to the SAME pixels as its v2ep):
  * clip in D:/tanitad/data/train600-256 (or eval141-256rb): pack slim straight from that v2ep (read-only, no download, nothing deleted).
  * otherwise: the clip's mp4 + timestamps parquet were shipped by the home layer to <root>/stage_in; this step (a) checks the mp4 sha256 against the corpus ledger
    (trainall_stage/camera_sha256.json, written by the uploader), (b) renames the batch into the staged root trainall_stage/r0/camera_front_wide, (c) builds the v2ep with the
    PRODUCTION builder stack/scripts/pod_build_b1_epcache.py UNEDITED (the box-2 repo's copy, sha256 recorded in logs/s0_builder_sha.json), same flags/env as ra1_full_box2.py
    (CPU only, 4 workers, 1 thread each) -- the route that produced trainrest-256, (d) packs slim and verifies slim == v2ep pixels at every packed step,
    (e) deletes the batch's mp4, timestamps and v2ep by LITERAL path (only files this job created) and logs path + size to logs/s0_deleted.log.
D: free space is checked before every batch: below MIN_FREE_GB the step stops (STOP.txt) and nothing is deleted that this job did not create.
"""
import argparse, hashlib, json, os, subprocess, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import shutil
import numpy as np

TAN = os.environ.get("ADD175_TAN", "D:/tanitad")
R = os.environ.get("ADD175_ROOT", f"{TAN}/encdist")
STAGE_IN = f"{R}/stage_in"
STAGE = f"{TAN}/data/trainall_stage"
CAM = f"{STAGE}/r0/camera_front_wide"
LEDGER = f"{STAGE}/camera_sha256.json"
HAVE = (f"{TAN}/data/train600-256", f"{TAN}/data/eval141-256rb")
REPO = f"{TAN}/repo"
TMP_V2EP = f"{R}/tmp_v2ep"
MIN_FREE_GB = float(os.environ.get("ADD175_MIN_FREE_GB", "20"))
BATCH = int(os.environ.get("ADD175_BATCH", "12"))


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg):
    print(f"[s0 {stamp()}] {msg}", flush=True)


def fail(msg):
    os.makedirs(R, exist_ok=True)
    open(f"{R}/STOP.txt", "a").write(f"{stamp()} s0_frames {msg}\n"); print(f"ZZENCDIST-STOP s0_frames {msg}", flush=True); sys.exit(9)


def free_gb(p=None):
    return shutil.disk_usage(p or TAN).free / 2 ** 30


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def needed(rows=None, sel=None):
    need = {}
    if rows:
        z = np.load(rows, allow_pickle=True)
        for j, g in zip(z["clip_idx"], z["t"]):
            need.setdefault(str(z["clips"][j]), set()).add(int(g))
    if sel:
        z = np.load(sel, allow_pickle=True)
        for b in ("MID", "FAR"):
            for j, g in zip(z[f"{b}_clip_idx"], z[f"{b}_t"]):
                need.setdefault(str(z[f"{b}_clips"][j]), set()).add(int(g))
    return need


def delete_own(path, why):
    """Delete one file this job created, by literal path, and log (path, size)."""
    if not os.path.exists(path):
        return
    sz = os.path.getsize(path)
    os.remove(path)
    open(f"{R}/logs/s0_deleted.log", "a").write(f"{stamp()} {path} {sz} B ({why})\n")


def pack_and_verify(C, o, steps, dst):
    """slim file for ``steps`` of the v2ep dict ``o``; the decoded pixels must equal the v2ep's at every step. Raises AssertionError otherwise."""
    import torch
    slim = C.pack_slim(o, steps)
    tmp = dst + ".part"
    torch.save(slim, tmp)
    back = torch.load(tmp, map_location="cpu", weights_only=False)
    st = sorted(int(g) for g in steps)
    a, b = C.E.decode_cache_frames(o, st), C.decode_slim(back, st)
    assert a.shape == b.shape and torch.equal(a, b), "slim pixels differ from the v2ep"
    os.replace(tmp, dst)
    return os.path.getsize(dst)


def builder_cmd(clips_file):
    return [sys.executable, "-u", f"{REPO}/stack/scripts/pod_build_b1_epcache.py", "--out", TMP_V2EP, "--root", STAGE, "--workers", "4", "--clips", clips_file]


def builder_env():
    e = dict(os.environ)
    e.update({"CUDA_VISIBLE_DEVICES": "-1", "TANITAD_STACK": f"{REPO}/stack", "PYTHONPATH": f"{REPO}/stack", "PYTHONIOENCODING": "utf-8",
              "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "V2_TORCH_THREADS": "1", "PAI_DECODE_THREADS": "1"})
    return e


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=("train", "read")); ap.add_argument("--rows"); ap.add_argument("--sel"); ap.add_argument("--out", required=True)
    ap.add_argument("--only", help="comma list of clip ids (test): restrict to these")
    a = ap.parse_args(argv)
    import torch
    import encdist_core as C
    os.makedirs(f"{R}/logs", exist_ok=True); os.makedirs(a.out, exist_ok=True); os.makedirs(f"{R}/done/frames/{a.kind}", exist_ok=True)
    dn = lambda c: f"{R}/done/frames/{a.kind}/{c}.done"
    need = needed(a.rows, a.sel)
    if a.only:
        need = {c: need[c] for c in a.only.split(",")}
    todo = [c for c in sorted(need) if not (os.path.exists(dn(c)) and os.path.exists(f"{a.out}/{c}.slim.pt"))]
    src_of = {c: next((d for d in HAVE if os.path.exists(f"{d}/{c}.v2ep.pt")), None) for c in todo}
    inplace = [c for c in todo if src_of[c]]
    tobuild = [c for c in todo if not src_of[c]]
    log(f"kind {a.kind}: {len(need)} clips needed, {len(todo)} to do ({len(inplace)} in place from train600/eval141, {len(tobuild)} to build); free {free_gb():.1f} GB")
    bp = f"{REPO}/stack/scripts/pod_build_b1_epcache.py"
    json.dump({"builder": bp, "sha256": sha256(bp)}, open(f"{R}/logs/s0_builder_sha.json", "w"))
    # (1) in place: pack from the existing v2ep, read-only
    t0, tot_in, tot_out = time.time(), 0, 0
    for i, c in enumerate(inplace):
        if free_gb() < MIN_FREE_GB:
            fail(f"free {free_gb():.1f} GB < {MIN_FREE_GB}")
        src = f"{src_of[c]}/{c}.v2ep.pt"
        o = torch.load(src, map_location="cpu", weights_only=False)
        try:
            tot_out += pack_and_verify(C, o, need[c], f"{a.out}/{c}.slim.pt")
        except AssertionError as e:
            fail(f"{c}: {e}")
        tot_in += os.path.getsize(src)
        open(dn(c), "w").write(f"{stamp()} inplace {src_of[c]}\n")
        if (i + 1) % 50 == 0:
            log(f"in place {i + 1}/{len(inplace)} {time.time() - t0:.0f}s")
    if inplace:
        log(f"in place done: {len(inplace)} clips {tot_in / 2 ** 30:.2f} GiB v2ep -> {tot_out / 2 ** 30:.2f} GiB slim")
    # (2) build the rest in batches
    ledger = json.load(open(LEDGER, encoding="utf-8")) if tobuild else {}
    for k in range(0, len(tobuild), BATCH):
        batch = tobuild[k:k + BATCH]
        if free_gb() < MIN_FREE_GB:
            fail(f"free {free_gb():.1f} GB < {MIN_FREE_GB} before batch {k // BATCH}")
        ok_ship = lambda c: os.path.exists(f"{STAGE_IN}/{c}.timestamps.parquet") and os.path.exists(f"{STAGE_IN}/{c}.mp4") and c in ledger             and os.path.getsize(f"{STAGE_IN}/{c}.mp4") == int(ledger[c]["bytes"])        # the home layer ships the parquet first, the mp4 last: a full-size mp4 means the pair is complete
        last, t_prog = -1, time.time()
        while True:
            miss = [c for c in batch if not ok_ship(c)]
            if not miss:
                break
            if os.path.exists(f"{STAGE_IN}/SHIP_DONE"):
                fail(f"{len(miss)} clips not shipped to {STAGE_IN} though SHIP_DONE is set (first {miss[:3]})")
            n_now = len(batch) - len(miss)
            if n_now != last:
                last, t_prog = n_now, time.time()
            elif time.time() - t_prog > 1200:
                fail(f"no shipping progress for 20 min, {len(miss)} clips missing (first {miss[:3]}): the home layer ships them")
            time.sleep(20)
        for c in batch:
            if c not in ledger or sha256(f"{STAGE_IN}/{c}.mp4") != ledger[c]["sha256"]:
                fail(f"{c} mp4 sha256 differs from the corpus ledger (or is absent from it)")
        os.makedirs(CAM, exist_ok=True); os.makedirs(TMP_V2EP, exist_ok=True)
        mine = []                                              # the files this job places in the staged root (deleted again below)
        for c in batch:
            for ext in (".mp4", ".timestamps.parquet"):
                if os.path.exists(f"{CAM}/{c}{ext}"):
                    fail(f"{CAM}/{c}{ext} already exists: not this job's file, never overwritten")
                os.replace(f"{STAGE_IN}/{c}{ext}", f"{CAM}/{c}{ext}"); mine.append(f"{CAM}/{c}{ext}")
        cf = f"{R}/logs/s0_batch_{a.kind}_{k // BATCH:03d}.txt"
        open(cf, "w").write("\n".join(batch) + "\n")
        t1 = time.time()
        with open(f"{R}/logs/s0_builder.log", "ab") as lg:
            rc = subprocess.call(builder_cmd(cf), stdout=lg, stderr=subprocess.STDOUT, env=builder_env(), cwd=f"{REPO}/stack/scripts")
        v2 = [f"{TMP_V2EP}/{c}.v2ep.pt" for c in batch]
        if rc != 0 or not all(os.path.exists(p) for p in v2):
            fail(f"builder rc={rc}, v2ep missing {[os.path.basename(p) for p in v2 if not os.path.exists(p)][:3]} (logs/s0_builder.log)")
        for c, p in zip(batch, v2):
            o = torch.load(p, map_location="cpu", weights_only=False)
            try:
                tot_out += pack_and_verify(C, o, need[c], f"{a.out}/{c}.slim.pt")
            except AssertionError as e:
                fail(f"{c}: {e}")
            open(dn(c), "w").write(f"{stamp()} built {os.path.getsize(p)} B v2ep\n")
        for p in v2 + mine:
            delete_own(p, "own temp: raw/v2ep of a verified slim file; source is the home mirror / the builder")
        log(f"batch {k // BATCH + 1}/{-(-len(tobuild) // BATCH)}: {len(batch)} clips built+packed in {time.time() - t1:.0f}s, free {free_gb():.1f} GB")
    log(f"ZZS0-OK kind {a.kind} clips {len(need)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
