"""P9 L-VLM stage 0: the candidate event table (2,112 events) with frame times and held-video paths.
Inputs are the EXIT-GEOM local tables (events_train4572_LOCAL_ONLY.npz, features_LOCAL_ONLY.npz), the v9 release (row__now_s)
and exit_eval_outside_v2.npz (t).  No VLM, no label read beyond the reference label already in the GEOM table.
Output: <out>/events_vlm_LOCAL_ONLY.npz (holds clip ids and mp4 paths: LOCAL ONLY, never git) and <out>/events_vlm_counts.json (counts only).
Frame plan (as PREREG_P9_EXIT_GEOM.md section 5 named it): the run start t0, t0+2 s, the run end t1, t1+4 s, each clamped to the video span."""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for d in (HERE, os.path.join(os.path.dirname(HERE), "ref"), "C:/Users/Admin/p9geom_work/ref"):
    if os.path.exists(os.path.join(d, "build_exit_nav_labels_v2.py")):
        sys.path.insert(0, d); break
import build_exit_nav_labels_v2 as V   # noqa: E402

ROOT = "C:/Users/Admin/tanitad-data/physicalai/"
GEOM = "C:/Users/Admin/p9geom_work/out/"
OUTSIDE_NPZ = "C:/Users/Admin/p9v2_work/out/exit_eval_outside_v2.npz"
FRAME_OFFSETS = (("t0", 0.0), ("t0", 2.0), ("t1", 0.0), ("t1", 4.0))


def video_index():
    idx = {}
    for p in glob.glob(ROOT + "camera/camera_front_wide_120fov/*.mp4"):
        idx[os.path.basename(p)[:-4]] = p.replace("\\", "/")
    for p in glob.glob(ROOT + "r0/camera_front_wide/*.mp4"):
        idx.setdefault(os.path.basename(p).split(".")[0], p.replace("\\", "/"))
    return idx


def frame_times(t0, t1):
    return np.array([(t0 if b == "t0" else t1) + o for b, o in FRAME_OFFSETS], np.float64)


def build(out):
    ev_z = np.load(GEOM + "events_train4572_LOCAL_ONLY.npz"); ev, sha = ev_z["ev"], [str(s) for s in ev_z["sha12"]]
    fz = np.load(GEOM + "features_LOCAL_ONLY.npz"); oev, osha = fz["oev"], [str(s) for s in fz["osha"]]
    z = np.load(V.REL["train4572"], allow_pickle=False)
    r0c, t = z["clip__row0"].astype(int), z["row__now_s"].astype(float)
    oz = np.load(OUTSIDE_NPZ); on = oz["n_rows"].astype(int); off = np.concatenate([[0], np.cumsum(on)])
    assert V.file_md5(OUTSIDE_NPZ) == "d4f4cdc7157389fca631675c710fbf18"
    src = V._ego_sources(); by = {V.sha12(c): c for c in src}
    vid = video_index()
    rows = []
    for ci, s, a, b, lab, sc in ev:
        g = r0c[ci]; rows.append(("T", int(ci), sha[ci], int(s), float(t[g + a]), float(t[g + b]), int(lab), int(sc)))
    for j, s, a, b in oev:
        tt = oz["t"][off[j]:off[j + 1]]; rows.append(("O", int(j), osha[j], int(s), float(tt[a]), float(tt[b]), -2, -1))
    n = len(rows)
    pop = np.array([r[0] for r in rows]); cidx = np.array([r[1] for r in rows]); shas = np.array([r[2] for r in rows])
    side = np.array([r[3] for r in rows]); T0 = np.array([r[4] for r in rows]); T1 = np.array([r[5] for r in rows])
    label = np.array([r[6] for r in rows]); split = np.array([r[7] for r in rows])
    cid = np.array([by[s] for s in shas]); mp4 = np.array([vid.get(c, "") for c in cid])
    ft = np.stack([frame_times(a, b) for a, b in zip(T0, T1)])
    np.savez(out + "events_vlm_LOCAL_ONLY.npz", pop=pop, clip_idx=cidx, sha12=shas, side=side, t0=T0, t1=T1, ref_label=label,
             geom_split=split, clip_id=cid, mp4=mp4, frame_t=ft)
    c = {"n_events": n, "train4572": int((pop == "T").sum()), "outside": int((pop == "O").sum()),
         "train_clips": int(len(set(shas[pop == "T"]))), "outside_clips": int(len(set(shas[pop == "O"]))),
         "ref_POS": int((label == 1).sum()), "ref_NEG": int((label == 0).sum()), "ref_UNLABELED": int((label == -1).sum()),
         "ref_POS_clips": int(len(set(shas[label == 1]))), "no_video": int((mp4 == "").sum()),
         "run_len_s_median": float(np.median(T1 - T0)), "run_len_s_max": float(np.max(T1 - T0))}
    json.dump(c, open(out + "events_vlm_counts.json", "w"), indent=1); print(json.dumps(c, indent=1))


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "C:/Users/Admin/p9vlm_work/out/")
