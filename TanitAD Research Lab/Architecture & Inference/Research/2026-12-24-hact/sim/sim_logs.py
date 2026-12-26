"""SimScale records in the form our tools read.
sim_logs.py split META_TAR LISTS.json OUT_DIR ROUND      one pass: OUT_DIR/pdm<ROUND>_NNN.zip per picture archive, only scenes whose DRIVE (date + vehicle) is not in a held-out set (D, R1)
sim_logs.py logs ZIP FRONT_TAR OUT [LIMIT]               OUT/navsim_logs/trainval/<log>.pkl + OUT/sample.json for the scenes whose 12 pictures are all in FRONT_TAR
A record has 4 past and 8 future frames (2 Hz). The scorer looks 1 s past the 4 s it scores (time to collision), so two frames are added: every road user goes on at the speed of its last half second, headings kept (fifth())."""
import collections, copy, hashlib, io, json, os, pickle, sys, tarfile, zipfile
import numpy as np
sys.path.insert(0, "/home/nvidia/r8ns/code/navtrain"); import navtrain_common as N
CAMS = ("CAM_L0", "CAM_F0", "CAM_R0"); W2 = "/home/nvidia/hact/work2/"
drive = lambda log: "_".join(log.split("_")[:2])


def held():
    return set().union(*({drive(str(x)) for x in np.load(W2 + f"pack2_{s}.npz")["log"].tolist()} for s in ("d", "r1s0")))


def load(b):
    u = N.TolerantUnpickler(io.BytesIO(b)); f = u.load(); assert not u.stubbed, u.stubbed; return f


def split(tar, lists, out, rnd):
    L = json.load(open(lists)); where = {t: int(k.rsplit("_", 1)[1]) for k, v in L.items() for t in v}; H = held(); os.makedirs(out, exist_ok=True); Z = {}; c = collections.Counter()
    with tarfile.open(tar, "r|gz") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".pkl"): continue
            n = m.name.rsplit("/", 1)[1][:-4]; log, tok, k = n.rsplit("-", 2); s = where.get(f"{tok}-{k}"); c["all"] += 1
            if s is None: c["no_pictures"] += 1; continue
            if drive(log) in H: c["held_out_drive"] += 1; continue
            if s not in Z: Z[s] = zipfile.ZipFile(f"{out}/pdm{rnd}_{s:03d}.zip.part", "w", zipfile.ZIP_DEFLATED, compresslevel=1)
            Z[s].writestr(n + ".pkl", tf.extractfile(m).read()); c["kept"] += 1
    for s, z in Z.items(): z.close(); os.replace(f"{out}/pdm{rnd}_{s:03d}.zip.part", f"{out}/pdm{rnd}_{s:03d}.zip")
    json.dump({"counts": c, "per_archive": {s: len(zipfile.ZipFile(f"{out}/pdm{rnd}_{s:03d}.zip").namelist()) for s in sorted(Z)}, "held_out_drives": len(H)}, open(f"{out}/split_pdm{rnd}.json", "w"), indent=1); print("ZZSIM_SPLIT", dict(c), len(Z), "archives", flush=True)


def world(f):
    b = np.asarray(f["anns"]["gt_boxes"], float).reshape(-1, 7); M = np.asarray(f["ego2global"], float); h = np.arctan2(M[1, 0], M[0, 0]); R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]]); return b[:, :2] @ R.T + M[:2, 3], R


def fifth(fr):
    """The two added frames of a 12-frame record, in the coordinates of its last frame."""
    a, b = fr[-2], fr[-1]; pa, _ = world(a); pb, R = world(b); ia = {t: i for i, t in enumerate(a["anns"]["track_tokens"])}; out = []
    v = np.array([(pb[j] - pa[ia[t]]) / 0.5 if t in ia else (0.0, 0.0) for j, t in enumerate(b["anns"]["track_tokens"])]).reshape(-1, 2)
    for k in (1, 2):
        f = copy.deepcopy(b); f["token"] = hashlib.sha1(f"{b['token']}+{k}".encode()).hexdigest()[:16]; f["timestamp"] = b["timestamp"] + 500000 * k; f["frame_idx"] = b["frame_idx"] + k
        g = np.array(f["anns"]["gt_boxes"], float).reshape(-1, 7); g[:, :2] += (v * 0.5 * k) @ R; f["anns"]["gt_boxes"] = g; out.append(f)
    return out


def logs(zp, front, out, limit=0):
    have = collections.defaultdict(set)
    try:
        with tarfile.open(front, "r|") as t:
            for m in t: p = m.name.split("/"); have[p[1]].add("/".join(p[1:]))
    except tarfile.ReadError: print("the picture file is not finished; what is complete is used", flush=True)
    d = f"{out}/navsim_logs/trainval"; os.makedirs(d, exist_ok=True); z = zipfile.ZipFile(zp); T, why, src = {}, collections.Counter(), {}
    for n in sorted(z.namelist(), key=lambda n: n.split("-")[-2]):
        sc = "-".join(n[:-4].rsplit("-", 2)[1:]);
        if sc not in have: why["no_pictures"] += 1; continue
        fr = load(z.read(n)); need = {str(f["cams"][c]["data_path"]) for f in fr[:4] for c in CAMS}
        if len(fr) != 12: why["length"] += 1; continue
        if not need <= have[sc]: why["pictures_missing"] += 1; continue
        if len(fr[3]["roadblock_ids"]) == 0: why["no_route"] += 1; continue
        if any(abs(fr[i + 1]["timestamp"] - fr[i]["timestamp"] - 500000) > 60000 for i in range(11)): why["time_gap"] += 1; continue
        for f in fr: f["token"] = f["token"].rsplit("-", 1)[0]; f["lidar_path"] = f.get("lidar_path") or "none"
        fr += fifth(fr); t = fr[3]["token"]; assert len(t) == 16 and t not in T, t
        pickle.dump(fr, open(f"{d}/{n}", "wb"), protocol=4); T[t] = n[:-4]; src[t] = sc
        if limit and len(T) >= limit: break
    k = sorted(T); json.dump({"status": "FIXED", "tokens": k, "count": len(k), "token_log": T, "sha256_sorted_tokens": N.sha256_tokens(k), "real_scene": src, "dropped": why}, open(f"{out}/sample.json", "w")); print("ZZSIM_LOGS", len(k), "scenes; dropped", dict(why), flush=True)


if __name__ == "__main__":
    a = sys.argv[2:]
    split(a[0], a[1], a[2], a[3]) if sys.argv[1] == "split" else logs(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 0)
