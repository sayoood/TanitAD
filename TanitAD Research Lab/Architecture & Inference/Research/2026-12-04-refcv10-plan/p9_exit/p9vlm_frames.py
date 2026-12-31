"""P9 L-VLM stage 1 (CPU): extract the 4 front-wide frames of each event to JPEG (512x288), nearest-timestamp, clamped to the video span.
Frames are TEMP data (re-creatable from the held mp4): <frames_dir>/e<ev_id:05d>_f<k>.jpg.  One decode pass per clip, resumable (skips events whose 4 files exist).
usage: python p9vlm_frames.py <events_npz> <frames_dir> [--ids 0,5,9 | --all] [--workers N]"""
import argparse, os, sys, time
import numpy as np
W, H = 512, 288


def _clip_job(a):
    mp4, items, fdir = a            # items: [(ev_id, frame_t[4])]
    import av, pandas as pd
    from PIL import Image
    ts = pd.read_parquet(mp4.replace(".mp4", ".timestamps.parquet"))
    col = next(c for c in ts.columns if "time" in c.lower())
    tsec = ts[col].to_numpy(np.float64) / 1e6
    want = {}
    for ev_id, ft in items:
        for k, t in enumerate(ft):
            want.setdefault(int(np.abs(tsec - min(max(t, tsec[0]), tsec[-1])).argmin()), []).append((ev_id, k))
    c = av.open(mp4); c.streams.video[0].thread_type = "AUTO"
    n = 0
    for i, fr in enumerate(c.decode(video=0)):
        if i in want:
            im = fr.to_image().resize((W, H), Image.BILINEAR)
            for ev_id, k in want[i]:
                im.save(os.path.join(fdir, f"e{ev_id:05d}_f{k}.jpg"), quality=90); n += 1
        if i >= max(want):
            break
    c.close()
    return n


def run(ev_npz, fdir, ids, workers):
    from multiprocessing import Pool
    z = np.load(ev_npz, allow_pickle=False); os.makedirs(fdir, exist_ok=True)
    ids = range(len(z["t0"])) if ids is None else ids
    byclip = {}
    for i in ids:
        if all(os.path.exists(os.path.join(fdir, f"e{i:05d}_f{k}.jpg")) for k in range(4)):
            continue
        byclip.setdefault(str(z["mp4"][i]), []).append((int(i), z["frame_t"][i]))
    jobs = [(m, it, fdir) for m, it in byclip.items()]
    t0 = time.time()
    with Pool(workers) as p:
        n = sum(p.imap_unordered(_clip_job, jobs))
    print(f"clips {len(jobs)} frames {n} s {time.time() - t0:.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("events"); ap.add_argument("frames"); ap.add_argument("--ids"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    run(a.events, a.frames, None if a.all else [int(x) for x in a.ids.split(",")], a.workers)
