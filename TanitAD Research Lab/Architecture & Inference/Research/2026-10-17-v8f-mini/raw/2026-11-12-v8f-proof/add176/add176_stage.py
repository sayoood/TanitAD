"""add176_stage.py -- card ADD176: pod-side STAGE of one block of NVIDIA PhysicalAI-AV clips by RANGE READS of single zip members (the DSCALE route, ds_stage.py of the
2026-11-15 datascale pilot, with the obstacle part dropped: the cache clip already holds every label field, only the camera is needed).

Layout written under <root> (what the production builder pod_build_b1_epcache.build_one reads):
  <root>/r0/camera_front_wide/<clip>.mp4 , <clip>.timestamps.parquet
  <root>/labels/egomotion/egomotion_all.zip      (STORED, members <clip>.egomotion.parquet)
  <root>/calibration/physicalai_front_wide_intrinsics.csv
The remote is injected (``open_remote(path) -> binary file-like``) so the tests run on local zips. On the pod it is HfFileSystem with the token read IN PLACE from
/root/.hf_token (never printed). No address, port or pod id in this file.
"""
import io, json, os, sys, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.dont_write_bytecode = True

R = "nvidia/PhysicalAI-Autonomous-Vehicles"
CAMP = "camera/camera_front_wide_120fov/camera_front_wide_120fov.chunk_{c:04d}.zip"
EGOP = "labels/egomotion/egomotion.chunk_{c:04d}.zip"
INTP = "calibration/camera_intrinsics/camera_intrinsics.chunk_{c:04d}.parquet"
ICOLS = ["cx", "cy", "width", "height"] + [f"fw_poly_{k}" for k in range(5)]
_LOCK = threading.Lock()


def hf_opener():
    """-> open_remote(path): HfFileSystem read-only file of the dataset repo. The token is read in place here."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem(token=open("/root/.hf_token").read().strip())
    return lambda p: fs.open(f"datasets/{R}/{p}", "rb")


def _member(z, suffix):
    names = [n for n in z.namelist() if n.endswith(suffix)]
    if len(names) != 1:
        raise RuntimeError(f"{len(names)} members end with {suffix}")
    return z.read(names[0])


def do_chunk(chunk, clips, root, open_remote, intrinsics_reader=None):
    """Stage every clip of one NVIDIA chunk. Returns ledger rows (one per clip). Never raises; 3 attempts."""
    last = None
    for attempt in range(3):
        try:
            t0 = time.time()
            out = {c: {"clip": c, "chunk": int(chunk)} for c in clips}
            cam = f"{root}/r0/camera_front_wide"
            os.makedirs(cam, exist_ok=True)
            with open_remote(CAMP.format(c=chunk)) as f:
                z = zipfile.ZipFile(f)
                nm = set(z.namelist())
                for c in clips:
                    mp4, tsn = f"{c}.camera_front_wide_120fov.mp4", f"{c}.camera_front_wide_120fov.timestamps.parquet"
                    if mp4 not in nm or tsn not in nm:
                        out[c]["err"] = "camera member missing"; continue
                    t1 = time.time()
                    b, ts = z.read(mp4), z.read(tsn)
                    for suf, data in ((".mp4", b), (".timestamps.parquet", ts)):
                        p = f"{cam}/{c}{suf}"
                        with open(p + ".part", "wb") as fh:
                            fh.write(data)
                        os.replace(p + ".part", p)
                    out[c].update(mp4_bytes=len(b), cam_s=round(time.time() - t1, 2))
            os.makedirs(f"{root}/ego_members", exist_ok=True)
            with open_remote(EGOP.format(c=chunk)) as f:
                z = zipfile.ZipFile(f)
                for c in clips:
                    if "err" in out[c]:
                        continue
                    b = _member(z, f"{c}.egomotion.parquet")
                    open(f"{root}/ego_members/{c}.egomotion.parquet", "wb").write(b)
                    out[c]["ego_bytes"] = len(b)
            import pandas as pd
            with open_remote(INTP.format(c=chunk)) as f:
                ci = pd.read_parquet(io.BytesIO(f.read())).reset_index()
            ci = ci[ci["camera_name"].astype(str) == "camera_front_wide_120fov"].drop_duplicates("clip_id").set_index("clip_id")
            for c in clips:
                if "err" in out[c]:
                    continue
                if c not in ci.index:
                    out[c]["err"] = "intrinsics row missing"; continue
                out[c]["intr"] = {k: float(ci.loc[c, k]) for k in ICOLS}
            for c in clips:
                out[c]["chunk_secs"] = round(time.time() - t0, 2); out[c]["n_in_chunk"] = len(clips)
                out[c]["status"] = "FAIL" if "err" in out[c] else "OK"
            return [out[c] for c in clips]
        except Exception as e:                                          # noqa: BLE001
            last = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(3 * (attempt + 1))
    return [{"clip": c, "chunk": int(chunk), "status": "FAIL", "err": "chunk: " + str(last)} for c in clips]


def finish(root, rows):
    """egomotion_all.zip (STORED) + the intrinsics csv for the OK rows. Returns the number of clips written."""
    import pandas as pd
    ok = {r["clip"]: r for r in rows if r.get("status") == "OK"}
    os.makedirs(f"{root}/labels/egomotion", exist_ok=True)
    z = f"{root}/labels/egomotion/egomotion_all.zip"
    with zipfile.ZipFile(z + ".tmp", "w", zipfile.ZIP_STORED) as zf:
        for c in sorted(ok):
            zf.write(f"{root}/ego_members/{c}.egomotion.parquet", f"{c}.egomotion.parquet")
    os.replace(z + ".tmp", z)
    os.makedirs(f"{root}/calibration", exist_ok=True)
    pd.DataFrame([dict(clip_id=c, **ok[c]["intr"]) for c in sorted(ok)])[["clip_id"] + ICOLS].to_csv(f"{root}/calibration/physicalai_front_wide_intrinsics.csv", index=False)
    return len(ok)


def stage_block(clips, chunk_of, root, open_remote, threads=4, ledger=None, intrinsics_reader=None):
    """Stage ``clips`` (grouped by chunk, ``threads`` chunks at a time -- one process, threads only). Returns (rows, wall_s, bytes). Appends rows to ``ledger`` (jsonl)."""
    byc = {}
    for c in clips:
        byc.setdefault(int(chunk_of[c]), []).append(c)
    t0 = time.time()
    rows = []
    with ThreadPoolExecutor(threads) as ex:
        futs = [ex.submit(do_chunk, ch, cs, root, open_remote) for ch, cs in byc.items()]
        for fu in as_completed(futs):
            rows += fu.result()
    wall = time.time() - t0
    nok = finish(root, rows)
    nbytes = sum(r.get("mp4_bytes", 0) + r.get("ego_bytes", 0) for r in rows)
    if ledger:
        with _LOCK, open(ledger, "a", encoding="utf-8") as lf:
            for r in rows:
                lf.write(json.dumps(dict(r, t=time.strftime("%F %T"))) + "\n")
    return rows, wall, nbytes, nok
