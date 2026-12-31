"""P9-EXIT nav-label patch builder (rule R-EXIT-1 of PREREG_P9_EXIT.md).

Reads the v9 label release READ-ONLY and emits a SEPARATE patch store (npz) + md5 + counts JSON.  No existing
label file is opened for writing, ever.  The rule is a pure function of per-row columns (:func:`derive`).

Usage:
    python build_exit_nav_labels.py --split train4572|eval139 [--out-dir DIR] [--counts-json PATH]

The module-level switches below are the rule's levers.  The mutation tests flip them and require the checks to go
RED; they are never changed in a real build (the build prints and records their values).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

# ---- the rule (PREREG_P9_EXIT.md section 1); values are SEALED ---------------------------------------------------
ANGLE_MIN_DEG = 15.0          # |theta| >= this, inclusive, theta = row__rc_A50_psi (deg, left +)
REQUIRE_COT = True            # the CoT WHAT (goal_y & goal_w bit) is required
EXIT_WINS_OVER_TURN = True    # on an agree row the token becomes EXIT whatever the old token was
VERIFY_MD5 = True             # base npz md5 must equal its manifest's npz_md5
VERIFY_SEAL = True            # the prereg's sha256 seal must verify

NAV_FOLLOW, NAV_TURN_L, NAV_TURN_R, NAV_EXIT_L, NAV_EXIT_R = 0, 1, 2, 3, 4
ST_NONE, ST_AGREE, ST_DISAGREE, ST_UNDET, ST_CONFLICT = 0, 1, 2, 3, 4
THETA_COL = "row__rc_A50_psi"

HERE = os.path.dirname(os.path.abspath(__file__))
PREREG = os.path.join(HERE, "PREREG_P9_EXIT.md")
REL = {"train4572": "E:/refcv8_eval_kit/data/refcv8_v9labels/release_train4572/v9_labels_train.npz",
       "eval139": "E:/refcv8_eval_kit/data/refcv8_v9labels/release/v9_labels_eval139.npz"}

# ---- section 2 expectations: (lo, hi) inclusive ---------------------------------------------------------------
EXPECT = {
    "train4572": {"cot_rows_R": (5072, 5072), "cot_rows_L": (796, 796),
                  "agree_rows_R": (2536, 4565), "agree_rows_L": (318, 716),
                  "agree_clips_R": (90, 128), "agree_clips_L": (12, 20),
                  "undetermined_share": (0.0, 0.05), "conflict_rows": (0, 0),
                  "agree_old_follow_share": (0.50, 0.80), "outside_changed_rows": (0, 0)},
    "eval139": {"cot_rows_R": (237, 237), "cot_rows_L": (0, 0),
                "agree_rows_R": (119, 213), "agree_rows_L": (0, 0),
                "agree_clips_R": (4, 6), "agree_clips_L": (0, 0),
                "undetermined_share": (0.0, 0.05), "conflict_rows": (0, 0),
                "agree_old_follow_share": (0.50, 0.80), "outside_changed_rows": (0, 0)},
}


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verify_seal(path: str = PREREG) -> str:
    """Recompute the prereg digest (all bytes above the final 'sha256:' line) and compare with the footer."""
    raw = open(path, "rb").read()
    i = raw.rstrip(b"\n").rfind(b"\nsha256: ")
    if i < 0:
        raise RuntimeError("prereg has no sha256 footer")
    body, foot = raw[: i + 1], raw[i + 1:].decode().strip()
    want = foot.split("sha256:")[1].strip()
    got = hashlib.sha256(body).hexdigest()
    if got != want:
        raise RuntimeError(f"prereg seal broken: footer {want} != recomputed {got}")
    return got


def derive(goal_y, goal_w, nav_token, nav_token_ttime, theta, bit_l: int, bit_r: int) -> dict:
    """The rule R-EXIT-1, vectorised.  Inputs are per-row arrays; returns the patch arrays."""
    gy = np.asarray(goal_y, dtype=np.int64)
    gw = np.asarray(goal_w, dtype=np.int64)
    th = np.asarray(theta, dtype=np.float64)
    fin = np.isfinite(th)
    e_l = ((gy & bit_l) > 0) & ((gw & bit_l) > 0)
    e_r = ((gy & bit_r) > 0) & ((gw & bit_r) > 0)
    if not REQUIRE_COT:                       # (mutation arm only) the path alone decides
        with np.errstate(invalid="ignore"):
            e_l = fin & (th > 0)
            e_r = fin & (th < 0)
    conflict = e_l & e_r
    has = (e_l | e_r) & ~conflict
    undet = has & ~fin
    with np.errstate(invalid="ignore"):
        ok_l = e_l & fin & (th >= ANGLE_MIN_DEG)
        ok_r = e_r & fin & (th <= -ANGLE_MIN_DEG)
    agree = (ok_l | ok_r) & has
    disagree = has & fin & ~agree
    state = np.zeros(len(gy), np.int8)
    state[agree] = ST_AGREE
    state[disagree] = ST_DISAGREE
    state[undet] = ST_UNDET
    state[conflict] = ST_CONFLICT
    new_id = np.where(ok_l, NAV_EXIT_L, NAV_EXIT_R)

    def apply(tok):
        t0 = np.asarray(tok).astype(np.int8) if np.isfinite(np.asarray(tok, dtype=np.float64)).all() else None
        if t0 is None:
            raise ValueError("nav token column contains NaN; the base release is not expected to")
        out = t0.copy()
        sel = agree if EXIT_WINS_OVER_TURN else (agree & (t0 == NAV_FOLLOW))
        out[sel] = new_id[sel].astype(np.int8)
        return out

    side = np.zeros(len(gy), np.int8)
    side[e_l & ~conflict] = 1
    side[e_r & ~conflict] = -1
    return {"nav_exit_token": apply(nav_token), "nav_exit_token_ttime": apply(nav_token_ttime),
            "nav_exit_loss_w": np.where(has & ~agree | conflict, 0, 1).astype(np.int8),
            "exit_state": state, "exit_side": side}


def _counts(split: str, z, patch: dict, bit_l: int, bit_r: int) -> dict:
    n = len(patch["exit_state"])
    row_clip = np.repeat(np.arange(len(z["clip__n_rows"])), z["clip__n_rows"].astype(int))
    assert len(row_clip) == n
    st, side = patch["exit_state"], patch["exit_side"]
    tok0 = z["row__nav_token"].astype(np.int8)
    ttk0 = z["row__nav_token_ttime"].astype(np.int8)
    cot_L, cot_R = int((side == 1).sum()), int((side == -1).sum())
    cot = max(cot_L + cot_R, 1)
    agree = st == ST_AGREE
    agL, agR = agree & (side == 1), agree & (side == -1)
    changed = (patch["nav_exit_token"] != tok0) | (patch["nav_exit_token_ttime"] != ttk0) | (patch["nav_exit_loss_w"] != 1)
    outside = changed & ~(np.isin(st, (ST_AGREE, ST_DISAGREE, ST_UNDET, ST_CONFLICT)))
    c = {"n_rows": n, "n_clips": int(len(z["clip__n_rows"])),
         "cot_rows_L": cot_L, "cot_rows_R": cot_R,
         "agree_rows_L": int(agL.sum()), "agree_rows_R": int(agR.sum()),
         "agree_clips_L": int(len(np.unique(row_clip[agL]))), "agree_clips_R": int(len(np.unique(row_clip[agR]))),
         "disagree_rows": int((st == ST_DISAGREE).sum()), "undetermined_rows": int((st == ST_UNDET).sum()),
         "conflict_rows": int((st == ST_CONFLICT).sum()),
         "undetermined_share": round(float((st == ST_UNDET).sum()) / cot, 5),
         "agree_share_of_cot_L": round(float(agL.sum()) / max(cot_L, 1), 4) if cot_L else None,
         "agree_share_of_cot_R": round(float(agR.sum()) / max(cot_R, 1), 4) if cot_R else None,
         "outside_changed_rows": int(outside.sum()),
         "rows_token_differs_from_base": int((patch["nav_exit_token"] != tok0).sum()),
         "rows_loss_w_zero": int((patch["nav_exit_loss_w"] == 0).sum())}
    ag = max(int(agree.sum()), 1)
    c["agree_old_token"] = {k: int((agree & (tok0 == i)).sum()) for i, k in enumerate(("FOLLOW_ROAD", "TURN_L", "TURN_R"))}
    c["agree_old_follow_share"] = round(c["agree_old_token"]["FOLLOW_ROAD"] / ag, 4)
    c["agree_old_token_opposite_turn"] = int((agL & (tok0 == NAV_TURN_R)).sum() + (agR & (tok0 == NAV_TURN_L)).sum())
    # B4 / B5: EXIT token without an E bit, or on a wrong-side / sub-threshold theta
    th = z[THETA_COL].astype(np.float64)
    is_exit = np.isin(patch["nav_exit_token"], (NAV_EXIT_L, NAV_EXIT_R))
    c["B4_exit_token_without_cot_rows"] = int((is_exit & (side == 0)).sum())
    wrong = is_exit & (((patch["nav_exit_token"] == NAV_EXIT_L) & ~(th >= ANGLE_MIN_DEG)) |
                       ((patch["nav_exit_token"] == NAV_EXIT_R) & ~(th <= -ANGLE_MIN_DEG)))
    c["B5_exit_token_wrong_side_or_subthreshold_rows"] = int(wrong.sum())
    c["B1_nonexit_rows_identical"] = bool(c["outside_changed_rows"] == 0)
    valid = z["row__rc_A50_valid"][agree] if agree.any() else np.array([])
    c["diag_agree_rows_rc_A50_valid_share"] = round(float((valid > 0.5).mean()), 4) if valid.size else None
    c["diag_agree_theta_abs_deg_median"] = round(float(np.median(np.abs(th[agree]))), 2) if agree.any() else None
    c["diag_agree_v_now_ms_median"] = round(float(np.median(z["row__v_now_ms"][agree])), 2) if agree.any() else None
    ex = EXPECT[split]
    chk = {}
    for k, (lo, hi) in ex.items():
        v = c[k]
        chk[k] = {"value": v, "expected": [lo, hi], "in_range": bool(lo <= v <= hi)}
    c["B3_vs_expected"] = chk
    c["B3_all_in_range"] = all(v["in_range"] for v in chk.values())
    return c


def build(split: str, out_dir: str, counts_path: str | None = None, base_path: str | None = None,
          expected_md5: str | None = None) -> dict:
    seal = verify_seal() if VERIFY_SEAL else None
    p = base_path or REL[split]
    man = json.load(open(p.replace(".npz", ".manifest.json"), encoding="utf-8"))
    want = expected_md5 or man["npz_md5"]
    got = file_md5(p) if VERIFY_MD5 else want
    if got != want:
        raise RuntimeError(f"base npz md5 {got} != manifest {want}")
    z = np.load(p, allow_pickle=False)
    vocab = next(v for v in man["vocab"].values() if isinstance(v, list) and "TAKE_EXIT_R" in v)
    bit_l, bit_r = 1 << vocab.index("TAKE_EXIT_L"), 1 << vocab.index("TAKE_EXIT_R")
    cols = {k: z[k] for k in ("row__goal_y", "row__goal_w", "row__nav_token", "row__nav_token_ttime", THETA_COL,
                              "row__rc_A50_valid", "row__v_now_ms", "row__k", "clip__n_rows")}
    patch = derive(cols["row__goal_y"], cols["row__goal_w"], cols["row__nav_token"], cols["row__nav_token_ttime"],
                   cols[THETA_COL], bit_l, bit_r)
    counts = _counts(split, cols, patch, bit_l, bit_r)
    os.makedirs(out_dir, exist_ok=True)
    store = os.path.join(out_dir, f"exit_nav_patch_{split}.npz")
    ident = {"schema": np.array("tanitad.p9_exit_nav_patch/1"), "n_rows": np.array(len(patch["exit_state"])),
             "base_npz_md5": np.array(want), "prereg_sha256": np.array(seal or ""),
             "row_k_sha256": np.array(hashlib.sha256(np.ascontiguousarray(cols["row__k"]).tobytes()).hexdigest()),
             "clip_n_rows_sha256": np.array(hashlib.sha256(np.ascontiguousarray(cols["clip__n_rows"]).tobytes()).hexdigest()),
             "angle_min_deg": np.array(ANGLE_MIN_DEG), "new_ids": np.array([NAV_EXIT_L, NAV_EXIT_R], np.int8)}
    np.savez(store, **patch, **ident)
    md5 = file_md5(store)
    open(store + ".md5", "w").write(f"{md5}  {os.path.basename(store)}\n")
    res = {"split": split, "patch_store": os.path.basename(store), "patch_md5": md5, "base_npz_md5": want,
           "prereg_sha256": seal, "switches": {"ANGLE_MIN_DEG": ANGLE_MIN_DEG, "REQUIRE_COT": REQUIRE_COT,
                                               "EXIT_WINS_OVER_TURN": EXIT_WINS_OVER_TURN, "VERIFY_MD5": VERIFY_MD5},
           "counts": counts}
    if counts_path:
        allc = json.load(open(counts_path, encoding="utf-8")) if os.path.exists(counts_path) else {}
        allc[split] = res
        json.dump(allc, open(counts_path, "w", encoding="utf-8"), indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=sorted(REL), required=True)
    ap.add_argument("--out-dir", default="F:/p9exit_work/out")
    ap.add_argument("--counts-json", default=os.path.join(HERE, "exit_label_counts.json"))
    a = ap.parse_args(argv)
    r = build(a.split, a.out_dir, a.counts_json)
    print(json.dumps({k: v for k, v in r["counts"].items() if k != "B3_vs_expected"}, indent=1))
    print("B3_all_in_range:", r["counts"]["B3_all_in_range"], "patch_md5:", r["patch_md5"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
