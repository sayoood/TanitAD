"""encdist_clips.py -- card ADD175 section 3: the training clips and rows, and control d1 (disjointness). Dev-box CPU, labels only (no frame, no token is read).

  python -I encdist_clips.py --out OUT_DIR [--sel S2_SEL.npz] [--eval-manifest M] [--manifest M] [--lead L] [--n-clips 1200]
      -> OUT_DIR/TRAIN_ROWS.npz  (clips, clip_idx, t, pres, gap)   OUT_DIR/TRAIN_CLIPS.json (counts, shas, d1)   OUT_DIR/FRAMES_NEEDED.txt (train clips)
         OUT_DIR/READ_CLIPS.txt (the 292 MID + 50 FAR clips whose frames the re-encode needs)

Rule (card section 3): the 4,512 train clips of cache_full/train that hold at least one lead row (leadspeed.token_labels, sha 3466cd81, UNEDITED, gap <= 60 m),
in sha256(clip id) hex-ascending order (ADD161's rule), EXCLUDING ADD173 stage 2's MID (292) and FAR (50) clips and every eval-141 clip, taken until 1,200.
Rows: per clip, the t >= 10 frames (the read's rows start at t = 10) with a defined label -- a lead in range (presence 1, gap) or none (presence 0, gap NaN) --
capped at 29 per clip, evenly in t (ADD173's cap: indices round(linspace(0, n-1, 29)) of the t-sorted eligible rows).
"""
import argparse, hashlib, json, os, sys
sys.dont_write_bytecode = True
import numpy as np

sys.path.insert(0, "F:/TanitAD-scratch/v8proof/rulefc/leadspeed")

WK = "C:/Users/Admin/wua_work"
TW = f"{WK}/train/inputs"
DEF_SEL = "F:/TanitAD-scratch/v8proof/encdist/ref/S2_SEL.npz"
DEF_EVAL_MAN = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval/manifest.jsonl"
CAP, N_CLIPS, H_MIN_T = 29, 1200, 10
LEADSPEED_SHA = "3466cd8164d325f384c32e4517aba5742a16f4c99caa90225deec0d6e77932df"


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sha_id(c):
    return hashlib.sha256(str(c).encode()).hexdigest()


def cap_rows(ix, cap=CAP):
    if len(ix) <= cap:
        return ix
    return ix[np.unique(np.round(np.linspace(0, len(ix) - 1, cap)).astype(int))]


def d1_check(train_clips, mid_clips, far_clips, eval_clips):
    """Control d1 (card section 5): the intersection of the training clip ids with the read clips (MID, FAR) and eval-141 is empty, by id AND by sha256(clip id).
    PASS False on any shared clip. -> dict with both intersections."""
    tr = [str(c) for c in train_clips]
    by_id, by_sha = {}, {}
    trs = {sha_id(c) for c in tr}
    for name, group in (("MID", mid_clips), ("FAR", far_clips), ("EVAL141", eval_clips)):
        g = [str(c) for c in group]
        by_id[name] = sorted(set(tr) & set(g))
        by_sha[name] = sorted(trs & {sha_id(c) for c in g})
    n = sum(len(v) for v in by_id.values()) + sum(len(v) for v in by_sha.values())
    return {"n_train": len(tr), "n_mid": len(set(map(str, mid_clips))), "n_far": len(set(map(str, far_clips))), "n_eval": len(set(map(str, eval_clips))),
            "intersect_by_id": by_id, "intersect_by_sha256": by_sha, "n_shared": n, "PASS": bool(n == 0 and len(set(tr)) == len(tr))}


def select(manifest_rows, lead, sel, eval_clips, label_fn, n_clips=N_CLIPS, cap=CAP):
    """-> (clips, clip_idx, t, pres, gap, info). ``label_fn(k, has, lead, gap, T) -> (pres, gap, _)`` is leadspeed.token_labels (passed in so tests can wrap it)."""
    rows_of = {}
    for i, s in enumerate(lead["sha12"]):
        rows_of.setdefault(str(s), []).append(i)
    rows_of = {k: np.array(v) for k, v in rows_of.items()}
    excl = set(map(str, sel["MID_clips"])) | set(map(str, sel["FAR_clips"])) | set(map(str, eval_clips))
    cand = sorted((r for r in manifest_rows if r["sha12"] in rows_of), key=lambda r: sha_id(r["clip"]))
    clips, ci, tt, pp, gg = [], [], [], [], []
    n_scanned = n_excl = n_nolead = 0
    for r in cand:
        n_scanned += 1
        if r["clip"] in excl:
            n_excl += 1
            continue
        T = int(r["n_frames"]); ix = rows_of[r["sha12"]]
        pres, gap, _ = label_fn(lead["k"][ix], lead["has"][ix], lead["lead"][ix], lead["gap"][ix], T)
        t = np.arange(T)
        if not (pres & (t >= H_MIN_T)).any():
            n_nolead += 1
            continue
        keep = cap_rows(np.where(t >= H_MIN_T)[0], cap)
        j = len(clips); clips.append(r["clip"])
        ci.append(np.full(len(keep), j, np.int32)); tt.append(keep.astype(np.int16)); pp.append(pres[keep].astype(np.float32))
        gg.append(np.where(pres[keep], gap[keep], np.nan).astype(np.float32))
        if len(clips) >= n_clips:
            break
    info = {"n_candidates_with_lead_table_rows": len(cand), "scanned_to_position": n_scanned, "n_skipped_excluded": n_excl, "n_skipped_no_lead_row": n_nolead,
            "n_clips": len(clips), "cap_per_clip": cap, "min_t": H_MIN_T}
    return clips, np.concatenate(ci), np.concatenate(tt), np.concatenate(pp), np.concatenate(gg), info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sel", default=DEF_SEL)
    ap.add_argument("--eval-manifest", default=DEF_EVAL_MAN)
    ap.add_argument("--manifest", default=f"{TW}/manifest.jsonl")
    ap.add_argument("--lead", default=f"{TW}/lead_train4572.npz")
    ap.add_argument("--n-clips", type=int, default=N_CLIPS)
    a = ap.parse_args(argv)
    import leadspeed as LS  # noqa: E402  (UNEDITED)
    if _sha(LS.__file__) != LEADSPEED_SHA:
        raise SystemExit(f"leadspeed.py sha256 is not the card's {LEADSPEED_SHA[:8]}")
    os.makedirs(a.out, exist_ok=True)
    man = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    ev = [json.loads(l)["clip"] for l in open(a.eval_manifest, encoding="utf-8")]
    sel = np.load(a.sel, allow_pickle=True)
    lead = np.load(a.lead, allow_pickle=True)
    clips, ci, t, pres, gap, info = select(man, lead, sel, ev, LS.token_labels, a.n_clips)
    d1 = d1_check(clips, sel["MID_clips"], sel["FAR_clips"], ev)
    if not d1["PASS"]:
        raise SystemExit(f"d1 FAIL: {d1}")
    np.savez(f"{a.out}/TRAIN_ROWS.npz", clips=np.array(clips), clip_idx=ci, t=t, pres=pres, gap=gap)
    open(f"{a.out}/FRAMES_NEEDED.txt", "w").write("\n".join(clips) + "\n")
    open(f"{a.out}/READ_CLIPS.txt", "w").write("\n".join(sorted(set(map(str, sel["MID_clips"])) | set(map(str, sel["FAR_clips"])))) + "\n")
    info.update({"n_rows": int(len(t)), "n_positive_rows": int((pres > 0.5).sum()), "gap_min_max_m": [float(np.nanmin(gap)), float(np.nanmax(gap))],
                 "clips_sha256": hashlib.sha256("\n".join(clips).encode()).hexdigest(), "d1": d1,
                 "sel_sha256": _sha(a.sel), "manifest_sha256": _sha(a.manifest), "lead_sha256": _sha(a.lead), "leadspeed_sha256": LEADSPEED_SHA,
                 "eval_manifest_sha256": _sha(a.eval_manifest), "tool_sha256": _sha(os.path.abspath(__file__)),
                 "TRAIN_ROWS_sha256": _sha(f"{a.out}/TRAIN_ROWS.npz")})
    json.dump(info, open(f"{a.out}/TRAIN_CLIPS.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "d1"}, indent=1)); print("d1 PASS", d1["PASS"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
