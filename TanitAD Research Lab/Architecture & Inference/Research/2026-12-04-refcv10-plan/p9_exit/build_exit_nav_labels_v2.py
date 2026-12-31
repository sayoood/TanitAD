"""P9-EXIT-V2 label builder (rule R-EXIT-2 and R-EXIT-2P of PREREG_P9_EXIT_V2.md).

Reads the v9 label release READ-ONLY, writes SEPARATE patch stores (npz, new names, v1 files are never touched), md5 files and a counts JSON.
Refuses to run if the sha256 of the prereg differs from its footer.  No PhysicalAI clip id is written to any file meant for git
(the npz stores carry per-clip sha12 digests and are NOT for git; the counts JSON carries only counts and list digests).

    python build_exit_nav_labels_v2.py --split train4572|eval139 [--out-dir DIR] [--counts-json PATH]
    python build_exit_nav_labels_v2.py --eval-outside [--out-dir DIR] [--counts-json PATH]

The module-level switches are the rule's levers; the mutation tests flip them and require the checks to go RED.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys

import numpy as np

# ---- the rule (PREREG_P9_EXIT_V2.md sections 1 and 7); values are SEALED -------------------------------------------
ANGLE_MIN_DEG = 15.0
MIN_RUN_ROWS = 10
W_MATCH_S = 6.0
PRE_S = 2.0
PATH_FIRST = True             # False (mutation arm): the CoT rows alone decide the event
EXIT_WINS_OVER_TURN = True
VERIFY_MD5 = True
VERIFY_SEAL = True
EVAL_TURN_EXCLUSION = True    # R-EXIT-2P: a run inside a builder TURN is not exit-like
ARC_LOOKAHEAD_M = 50.0

NAV_FOLLOW, NAV_TURN_L, NAV_TURN_R, NAV_EXIT_L, NAV_EXIT_R = 0, 1, 2, 3, 4
ST_NONE, ST_RUN, ST_PRE, ST_DISAGREE, ST_UNDET, ST_CONFLICT = 0, 1, 2, 3, 4, 5
THETA_COL = "row__rc_A50_psi"
EPS = 1e-9

HERE = os.path.dirname(os.path.abspath(__file__))
PREREG = os.path.join(HERE, "PREREG_P9_EXIT_V2.md")
V1_PATCH_DIR = "F:/p9exit_work/out"
BUILDER_DIRS = ["E:/refcv8_eval_kit/tree_de4e15b/stack/scripts", "E:/Projects/TanitAD/stack/scripts"]
REL = {"train4572": "E:/refcv8_eval_kit/data/refcv8_v9labels/release_train4572/v9_labels_train.npz",
       "eval139": "E:/refcv8_eval_kit/data/refcv8_v9labels/release/v9_labels_eval139.npz"}
EGO_FLAT = "C:/Users/Admin/tanitad-data/physicalai/labels/egomotion_alpamayo/{}.parquet"
EGO_ZIPS = "C:/Users/Admin/tanitad-data/physicalai/labels/egomotion/*.zip"
CAM_FW = "C:/Users/Admin/tanitad-data/physicalai/camera/camera_front_wide_120fov/*.mp4"
R0_FW = "C:/Users/Admin/tanitad-data/physicalai/r0/camera_front_wide/*.mp4"
ALPAMAYO_RECORDS_SRC = "E:/Projects/TanitAD/stack"
GRID_T0_S, GRID_DT_S, GRID_N = 0.24, 0.1, 199         # outside-clip row grid (prereg section 5)

EXPECT = {
    "train4572": {"cot_rows_R": (5072, 5072), "cot_rows_L": (796, 796),
                  "event_clips_R": (50, 110), "event_clips_L": (9, 20),
                  "event_clip_rate_R": (0.40, 0.85), "event_clip_rate_L": (0.45, 1.0),
                  "rows_token_changed": (3000, 15000), "conflict_rows": (0, 0),
                  "undetermined_share": (0.0, 0.05), "outside_changed_rows": (0, 0),
                  "changed_old_follow_share": (0.55, 0.85)},
    "eval139": {"cot_rows_R": (237, 237), "cot_rows_L": (0, 0),
                "event_clips_R": (2, 6), "event_clips_L": (0, 0),
                "rows_token_changed": (100, 1200), "conflict_rows": (0, 0),
                "undetermined_share": (0.0, 0.05), "outside_changed_rows": (0, 0),
                "changed_old_follow_share": (0.55, 0.85)},
}


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verify_seal(path: str = PREREG) -> str:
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


# ---- the rule ------------------------------------------------------------------------------------------------------
def _runs(mask: np.ndarray):
    """Maximal blocks of consecutive True rows as (first, last) inclusive index pairs."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def clip_events(t, theta, e_l, e_r, turn_blocked=None, path_only=False):
    """Events of ONE clip.  Returns (list of (side, r0, r1), cot_conflict).  ``turn_blocked[k]`` is True where row k's
    50 m point lies inside a builder TURN (R-EXIT-2P only)."""
    th = np.asarray(theta, np.float64)
    fin = np.isfinite(th)
    ev = []
    conflict = False
    if path_only:
        sides = (1, -1)
        cot_span = None
    else:
        if e_l.any() and e_r.any():
            return [], True
        if not (e_l.any() or e_r.any()):
            return [], False
        sides = (1,) if e_l.any() else (-1,)
        E = e_l if e_l.any() else e_r
        idx = np.flatnonzero(E)
        cot_span = (float(t[idx[0]]), float(t[idx[-1]]))
    for s in sides:
        if PATH_FIRST or path_only:
            with np.errstate(invalid="ignore"):
                D = fin & (s * th >= ANGLE_MIN_DEG)
        else:                                   # mutation arm: the CoT rows alone decide
            D = e_l if s == 1 else e_r
        for r0, r1 in _runs(D):
            if r1 - r0 + 1 < MIN_RUN_ROWS:
                continue
            if path_only:
                if EVAL_TURN_EXCLUSION and turn_blocked is not None and turn_blocked[r0:r1 + 1].any():
                    continue
            else:
                if not (t[r1] >= cot_span[0] - W_MATCH_S and t[r0] <= cot_span[1] + W_MATCH_S):
                    continue
            ev.append((s, int(r0), int(r1)))
    return ev, conflict


def derive_clip(t, theta, gy, gw, tok, tok_tt, bit_l, bit_r, turn_blocked=None, path_only=False):
    """The rule for ONE clip, vectorised over its rows."""
    t = np.asarray(t, np.float64)
    gy, gw = np.asarray(gy, np.int64), np.asarray(gw, np.int64)
    n = len(t)
    e_l = ((gy & bit_l) > 0) & ((gw & bit_l) > 0)
    e_r = ((gy & bit_r) > 0) & ((gw & bit_r) > 0)
    if path_only:
        e_l = e_r = np.zeros(n, bool)
    ev, conf = clip_events(t, theta, e_l, e_r, turn_blocked, path_only)
    state = np.zeros(n, np.int8)
    side = np.zeros(n, np.int8)
    cover = {1: np.zeros(n, bool), -1: np.zeros(n, bool)}
    for s, r0, r1 in ev:
        inside = (t >= t[r0] - PRE_S - EPS) & (t <= t[r1] + EPS)
        cover[s] |= inside
        run = np.zeros(n, bool)
        run[r0:r1 + 1] = True
        st = np.where(run, ST_RUN, np.where(inside, ST_PRE, ST_NONE)).astype(np.int8)
        state = np.where(st > 0, np.where(state == ST_RUN, ST_RUN, st), state).astype(np.int8)
    both = cover[1] & cover[-1]
    cov = cover[1] | cover[-1]
    side[cover[1]] = 1
    side[cover[-1]] = -1
    side[both] = 0
    th = np.asarray(theta, np.float64)
    cot = e_l | e_r
    if conf:
        state[cot] = ST_CONFLICT
    else:
        dis = cot & ~((e_l & cover[1]) | (e_r & cover[-1]))
        state[dis] = np.where(np.isfinite(th[dis]), ST_DISAGREE, ST_UNDET)
    state[both] = ST_CONFLICT
    cot_side = np.zeros(n, np.int8)
    cot_side[e_l] = 1
    cot_side[e_r] = -1

    def apply(tk):
        a = np.asarray(tk, np.float64)
        if not np.isfinite(a).all():
            raise ValueError("nav token column contains NaN; the base release is not expected to")
        out = a.astype(np.int8)
        sel = (cov & ~both) if EXIT_WINS_OVER_TURN else (cov & ~both & (out == NAV_FOLLOW))
        out[sel] = np.where(side[sel] == 1, NAV_EXIT_L, NAV_EXIT_R).astype(np.int8)
        return out
    w = np.where(np.isin(state, (ST_DISAGREE, ST_UNDET, ST_CONFLICT)), 0, 1).astype(np.int8)
    return {"nav_exit_token": apply(tok), "nav_exit_token_ttime": apply(tok_tt), "nav_exit_loss_w": w,
            "exit_state": state, "exit_side": np.where(cot_side != 0, cot_side, side).astype(np.int8), "events": ev}


def derive(split_cols: dict, bit_l: int, bit_r: int) -> dict:
    """The rule over a whole release: clips are the blocks given by ``clip__n_rows``."""
    n_rows = split_cols["clip__n_rows"].astype(int)
    r0s = np.concatenate([[0], np.cumsum(n_rows)[:-1]])
    keys = ("nav_exit_token", "nav_exit_token_ttime", "nav_exit_loss_w", "exit_state", "exit_side")
    out = {k: [] for k in keys}
    events = []
    for ci, (a, n) in enumerate(zip(r0s, n_rows)):
        sl = slice(int(a), int(a + n))
        r = derive_clip(split_cols["row__now_s"][sl], split_cols[THETA_COL][sl], split_cols["row__goal_y"][sl],
                        split_cols["row__goal_w"][sl], split_cols["row__nav_token"][sl],
                        split_cols["row__nav_token_ttime"][sl], bit_l, bit_r)
        for k in keys:
            out[k].append(r[k])
        events.append(r["events"])
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["_events"] = events
    return res


# ---- counts --------------------------------------------------------------------------------------------------------
def _counts(split, z, patch, bit_l, bit_r, v1_patch=None) -> dict:
    n = len(patch["exit_state"])
    n_rows = z["clip__n_rows"].astype(int)
    r0s = np.concatenate([[0], np.cumsum(n_rows)[:-1]])
    row_clip = np.repeat(np.arange(len(n_rows)), n_rows)
    st, side, ev = patch["exit_state"], patch["exit_side"], patch["_events"]
    tok0 = z["row__nav_token"].astype(np.int8)
    ttk0 = z["row__nav_token_ttime"].astype(np.int8)
    gy, gw = z["row__goal_y"].astype(np.int64), z["row__goal_w"].astype(np.int64)
    e_l = ((gy & bit_l) > 0) & ((gw & bit_l) > 0)
    e_r = ((gy & bit_r) > 0) & ((gw & bit_r) > 0)
    cot = e_l | e_r
    th = z[THETA_COL].astype(np.float64)
    t = z["row__now_s"].astype(np.float64)
    tokn = patch["nav_exit_token"]
    is_exit = np.isin(tokn, (NAV_EXIT_L, NAV_EXIT_R))
    changed_tok = (tokn != tok0) | (patch["nav_exit_token_ttime"] != ttk0)
    changed_any = changed_tok | (patch["nav_exit_loss_w"] != 1)
    covered_union = cot | np.isin(st, (ST_RUN, ST_PRE))
    ev_clips = {1: [], -1: []}
    n_events = 0
    pre_inside = 0
    for ci, evs in enumerate(ev):
        seen = set()
        for s, a, b in evs:
            n_events += 1
            seen.add(s)
            first_t = t[r0s[ci]]
            pre_inside += int(t[r0s[ci] + a] - PRE_S >= first_t - EPS)
        for s in seen:
            ev_clips[s].append(ci)
    cot_clips_L = np.unique(row_clip[e_l]) if e_l.any() else np.array([], int)
    cot_clips_R = np.unique(row_clip[e_r]) if e_r.any() else np.array([], int)
    # clip-mode diagnostic: CoT clips that have a side-correct run (>= MIN_RUN_ROWS) ANYWHERE in the clip
    def clip_mode(clips, s):
        k = 0
        for ci in clips:
            sl = slice(int(r0s[ci]), int(r0s[ci] + n_rows[ci]))
            with np.errstate(invalid="ignore"):
                D = np.isfinite(th[sl]) & (s * th[sl] >= ANGLE_MIN_DEG)
            k += int(any(b - a + 1 >= MIN_RUN_ROWS for a, b in _runs(D)))
        return k
    c = {"n_rows": n, "n_clips": int(len(n_rows)), "cot_rows_L": int(e_l.sum()), "cot_rows_R": int(e_r.sum()),
         "cot_clips_L": int(len(cot_clips_L)), "cot_clips_R": int(len(cot_clips_R)),
         "n_events": n_events, "event_clips_L": len(set(ev_clips[1])), "event_clips_R": len(set(ev_clips[-1])),
         "rows_run": int((st == ST_RUN).sum()), "rows_preroll": int((st == ST_PRE).sum()),
         "rows_disagree": int((st == ST_DISAGREE).sum()), "rows_undetermined": int((st == ST_UNDET).sum()),
         "conflict_rows": int((st == ST_CONFLICT).sum()),
         "undetermined_share": round(float((st == ST_UNDET).sum()) / max(int(cot.sum()), 1), 5),
         "rows_token_changed": int((tokn != tok0).sum()),
         "rows_token_changed_L": int((tokn == NAV_EXIT_L).sum()), "rows_token_changed_R": int((tokn == NAV_EXIT_R).sum()),
         "rows_loss_w_zero": int((patch["nav_exit_loss_w"] == 0).sum()),
         "cot_rows_covered_by_event": int((cot & np.isin(st, (ST_RUN, ST_PRE))).sum()),
         "n_clips_with_cot_clipmode_run_L": clip_mode(cot_clips_L, 1), "n_clips_with_cot_clipmode_run_R": clip_mode(cot_clips_R, -1),
         "preroll_inside_clip_share": round(pre_inside / max(n_events, 1), 4)}
    c["event_clip_rate_L"] = round(c["event_clips_L"] / max(c["cot_clips_L"], 1), 4) if c["cot_clips_L"] else None
    c["event_clip_rate_R"] = round(c["event_clips_R"] / max(c["cot_clips_R"], 1), 4) if c["cot_clips_R"] else None
    c["cot_row_agree_share_R"] = round(float((e_r & np.isin(st, (ST_RUN, ST_PRE))).sum()) / max(int(e_r.sum()), 1), 4)
    c["cot_row_agree_share_L"] = round(float((e_l & np.isin(st, (ST_RUN, ST_PRE))).sum()) / max(int(e_l.sum()), 1), 4)
    ch = changed_tok & is_exit
    c["changed_old_token"] = {k: int((ch & (tok0 == i)).sum()) for i, k in enumerate(("FOLLOW_ROAD", "TURN_L", "TURN_R"))}
    c["changed_old_follow_share"] = round(c["changed_old_token"]["FOLLOW_ROAD"] / max(int(ch.sum()), 1), 4)
    c["changed_old_token_opposite_turn"] = int(((tokn == NAV_EXIT_L) & (tok0 == NAV_TURN_R)).sum() + ((tokn == NAV_EXIT_R) & (tok0 == NAV_TURN_L)).sum())
    c["outside_changed_rows"] = int((changed_any & ~covered_union).sum())
    c["V1_outside_identical"] = bool(c["outside_changed_rows"] == 0)
    # V4: EXIT token on a row outside every event interval; EXIT token in a clip with no event
    c["V4_exit_token_outside_interval_rows"] = int((is_exit & ~np.isin(st, (ST_RUN, ST_PRE))).sum())
    clip_has_ev = np.array([len(e) > 0 for e in ev])
    c["V4_exit_token_in_clip_without_event_rows"] = int((is_exit & ~clip_has_ev[row_clip]).sum())
    if v1_patch is not None:
        v1tok = v1_patch["nav_exit_token"]
        v1ag = np.isin(v1tok, (NAV_EXIT_L, NAV_EXIT_R)) & (v1tok != tok0)
        c["v1_agree_rows"] = int(v1ag.sum())
        c["V6_superset_share"] = round(float((v1ag & (tokn == v1tok)).sum()) / max(int(v1ag.sum()), 1), 5) if v1ag.any() else None
        c["V6_pass"] = bool(c["V6_superset_share"] is None or c["V6_superset_share"] >= 0.95)
    ex = EXPECT[split]
    chk = {}
    for k, (lo, hi) in ex.items():
        v = c[k]
        chk[k] = {"value": v, "expected": [lo, hi], "in_range": bool(v is not None and lo <= v <= hi)}
    chk["preroll_rows_bound"] = {"value": c["rows_preroll"], "expected": [1 if c["n_events"] else 0, 21 * c["n_events"]],
                                 "in_range": bool((c["rows_preroll"] > 0 or c["n_events"] == 0) and c["rows_preroll"] <= 21 * c["n_events"])}
    c["B3_vs_expected"] = chk
    c["V3_all_in_range"] = all(v["in_range"] for v in chk.values())
    if split == "train4572":
        c["X1_pass"] = bool((c["event_clip_rate_R"] or 0) >= 0.60 and c["event_clips_R"] >= 70)
        c["X2_pass"] = bool(c["preroll_inside_clip_share"] >= 0.90)
    return c


def build(split: str, out_dir: str, counts_path: str | None = None, base_path: str | None = None,
          expected_md5: str | None = None, v1_dir: str | None = V1_PATCH_DIR) -> dict:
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
                              "row__now_s", "row__k", "clip__n_rows")}
    patch = derive(cols, bit_l, bit_r)
    v1 = None
    v1p = os.path.join(v1_dir, f"exit_nav_patch_{split}.npz") if v1_dir else None
    if v1p and os.path.exists(v1p):
        v1 = dict(np.load(v1p))
    counts = _counts(split, cols, patch, bit_l, bit_r, v1)
    os.makedirs(out_dir, exist_ok=True)
    store = os.path.join(out_dir, f"exit_nav_patch_v2_{split}.npz")
    ident = {"schema": np.array("tanitad.p9_exit_nav_patch/2"), "n_rows": np.array(len(patch["exit_state"])),
             "base_npz_md5": np.array(want), "prereg_sha256": np.array(seal or ""),
             "row_k_sha256": np.array(hashlib.sha256(np.ascontiguousarray(cols["row__k"]).tobytes()).hexdigest()),
             "clip_n_rows_sha256": np.array(hashlib.sha256(np.ascontiguousarray(cols["clip__n_rows"]).tobytes()).hexdigest()),
             "angle_min_deg": np.array(ANGLE_MIN_DEG), "min_run_rows": np.array(MIN_RUN_ROWS),
             "w_match_s": np.array(W_MATCH_S), "pre_s": np.array(PRE_S), "new_ids": np.array([NAV_EXIT_L, NAV_EXIT_R], np.int8)}
    np.savez(store, **{k: v for k, v in patch.items() if not k.startswith("_")}, **ident)
    md5 = file_md5(store)
    open(store + ".md5", "w").write(f"{md5}  {os.path.basename(store)}\n")
    res = {"split": split, "patch_store": os.path.basename(store), "patch_md5": md5, "base_npz_md5": want,
           "prereg_sha256": seal, "builder_md5": file_md5(os.path.abspath(__file__)),
           "switches": {"ANGLE_MIN_DEG": ANGLE_MIN_DEG, "MIN_RUN_ROWS": MIN_RUN_ROWS, "W_MATCH_S": W_MATCH_S, "PRE_S": PRE_S,
                        "PATH_FIRST": PATH_FIRST, "EXIT_WINS_OVER_TURN": EXIT_WINS_OVER_TURN, "VERIFY_MD5": VERIFY_MD5},
           "counts": counts}
    _write_counts(counts_path, split, res)
    return res


def _write_counts(path, key, res):
    if path:
        allc = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
        allc[key] = res
        json.dump(allc, open(path, "w", encoding="utf-8"), indent=1)


# ---- outside clips (eval set) --------------------------------------------------------------------------------------
def sha12(c: str) -> str:
    return hashlib.sha256(c.encode()).hexdigest()[:12]


def _builder_module():
    for d in BUILDER_DIRS:
        if os.path.exists(os.path.join(d, "build_v9_labels.py")):
            if d not in sys.path:
                sys.path.insert(0, d)
            import build_v9_labels as B
            return B, d
    raise RuntimeError("build_v9_labels.py not found")


def _ego_sources():
    import glob
    import zipfile
    src = {}
    for z in glob.glob(EGO_ZIPS):
        zf = zipfile.ZipFile(z)
        for nm in zf.namelist():
            if nm.endswith(".parquet"):
                src[nm.split(".")[0]] = ("zip", z, nm)
    import pandas as pd  # noqa: F401
    for p in glob.glob(EGO_FLAT.format("*")):
        src[os.path.basename(p)[:-8]] = ("flat", p, None)          # flat wins (it is what the release used)
    return src


def _load_log(B, src):
    import zipfile
    kind, p, nm = src
    if kind == "flat":
        return B.load_log(p)
    with zipfile.ZipFile(p) as zf:
        return B.load_log(io.BytesIO(zf.read(nm)))


def theta_rows(B, G, now_k):
    """row__rc_A50_psi exactly as rc_fields computes it (same rc_point on the sigma = 8 m path)."""
    th = np.empty(len(now_k))
    sn = np.empty(len(now_k))
    sg = B.LITERALS["rc_sigma_m"]
    for i, now in enumerate(now_k):
        x0, y0, psi0, _ = (float(a) for a in B.sample(G.log, now))
        s_now = float(B.s_at(G.tr, now))
        sn[i] = s_now
        th[i] = B.rc_point(G.paths[sg], s_now + ARC_LOOKAHEAD_M, x0, y0, psi0)[2]
    return th, sn


def turn_blocked_rows(G, s_now):
    pt = s_now + ARC_LOOKAHEAD_M
    blk = np.zeros(len(s_now), bool)
    for tu in G.turns:
        if tu.is_turn:
            blk |= (pt >= tu.s_start) & (pt <= tu.s_end)
    return blk


def build_eval_outside(out_dir: str, counts_path: str | None, clip_ids: list, with_cot: set, n_control: int = 20) -> dict:
    """The exit eval set census: R-EXIT-2P (path-only) on the given outside clips; CoT-confirmed R-EXIT-2 on ``with_cot`` ones."""
    seal = verify_seal() if VERIFY_SEAL else None
    B, bdir = _builder_module()
    src = _ego_sources()
    now_k = GRID_T0_S + GRID_DT_S * np.arange(GRID_N)
    # control: the same code reproduces the release theta on train4572 clips
    z = np.load(REL["train4572"], allow_pickle=False)
    row0, nrw, sha = z["clip__row0"], z["clip__n_rows"], [str(s) for s in z["clip__sha12"]]
    by12 = {sha12(c): c for c in src}
    ctl = {"n_clips": 0, "max_abs_deg": 0.0, "nan_pattern_equal": True, "n_rows": 0}
    for ci in range(0, len(sha), max(len(sha) // n_control, 1)):
        c = by12.get(sha[ci])
        if c is None or src[c][0] != "flat":
            continue
        a, n = int(row0[ci]), int(nrw[ci])
        G = B.clip_geo(_load_log(B, src[c]))
        th, _ = theta_rows(B, G, z["row__now_s"][a:a + n])
        rel = z[THETA_COL][a:a + n]
        ctl["nan_pattern_equal"] &= bool(np.array_equal(np.isnan(th), np.isnan(rel)))
        ok = ~np.isnan(rel)
        ctl["max_abs_deg"] = max(ctl["max_abs_deg"], float(np.max(np.abs(th[ok] - rel[ok]))) if ok.any() else 0.0)
        ctl["n_clips"] += 1
        ctl["n_rows"] += n
        if ctl["n_clips"] >= n_control:
            break
    ctl["pass"] = bool(ctl["n_clips"] >= 10 and ctl["nan_pattern_equal"] and ctl["max_abs_deg"] <= 1e-6)
    if not ctl["pass"]:
        raise RuntimeError(f"theta reproduction control FAILED: {ctl}")
    stores = {"sha12": [], "n_rows": [], "t": [], "theta": [], "state": [], "side": [], "token": [], "turn_blocked": []}
    n_events, ev_clips, turn_excl = 0, 0, 0
    per_clip = []
    for c in clip_ids:
        G = B.clip_geo(_load_log(B, src[c]))
        th, sn = theta_rows(B, G, now_k)
        blk = turn_blocked_rows(G, sn)
        r = derive_clip(now_k, th, np.zeros(GRID_N, np.int64), np.zeros(GRID_N, np.int64), np.zeros(GRID_N), np.zeros(GRID_N),
                        1 << 14, 1 << 15, blk, path_only=True)
        # how many runs would have been events but for the turn exclusion (census)
        if EVAL_TURN_EXCLUSION:
            r2 = clip_events(now_k, th, np.zeros(GRID_N, bool), np.zeros(GRID_N, bool), None, path_only=True)[0]
            turn_excl += int(len(r2) > len(r["events"]))
        n_events += len(r["events"])
        ev_clips += int(len(r["events"]) > 0)
        per_clip.append(len(r["events"]))
        stores["sha12"].append(sha12(c)); stores["n_rows"].append(GRID_N)
        stores["t"].append(now_k); stores["theta"].append(th); stores["state"].append(r["exit_state"])
        stores["side"].append(r["exit_side"]); stores["token"].append(r["nav_exit_token"]); stores["turn_blocked"].append(blk)
    os.makedirs(out_dir, exist_ok=True)
    store = os.path.join(out_dir, "exit_eval_outside_v2.npz")
    np.savez(store, sha12=np.array(stores["sha12"]), n_rows=np.array(stores["n_rows"]),
             t=np.concatenate(stores["t"]), theta=np.concatenate(stores["theta"]), exit_state=np.concatenate(stores["state"]),
             exit_side=np.concatenate(stores["side"]), exit_token=np.concatenate(stores["token"]),
             turn_blocked=np.concatenate(stores["turn_blocked"]), prereg_sha256=np.array(seal or ""))
    md5 = file_md5(store)
    open(store + ".md5", "w").write(f"{md5}  {os.path.basename(store)}\n")
    pc = np.array(per_clip)
    res = {"prereg_sha256": seal, "builder_md5": file_md5(os.path.abspath(__file__)),
           "build_v9_labels_dir": bdir, "build_v9_labels_md5": file_md5(os.path.join(bdir, "build_v9_labels.py")),
           "theta_reproduction_control": ctl, "grid": {"t0_s": GRID_T0_S, "dt_s": GRID_DT_S, "n": GRID_N},
           "n_clips_scanned": len(clip_ids), "clip_list_sha256": hashlib.sha256("\n".join(sorted(stores["sha12"])).encode()).hexdigest(),
           "event_clips_path_only_2P": int(ev_clips), "events_2P": int(n_events),
           "clips_with_runs_dropped_by_turn_exclusion": int(turn_excl),
           "clips_with_2plus_events": int((pc >= 2).sum()),
           "yield_rate_clips": round(ev_clips / max(len(clip_ids), 1), 4),
           "patch_store": os.path.basename(store), "patch_md5": md5}
    _write_counts(counts_path, "eval_outside_2P", res)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=sorted(REL))
    ap.add_argument("--eval-outside", action="store_true")
    ap.add_argument("--clip-list", help="json with {'ids': [...], 'cot_ids': [...]} (LOCAL ONLY, never staged)")
    ap.add_argument("--out-dir", default="C:/Users/Admin/p9v2_work/out")
    ap.add_argument("--counts-json", default=os.path.join(HERE, "exit_v2_label_counts.json"))
    a = ap.parse_args(argv)
    if a.eval_outside:
        d = json.load(open(a.clip_list, encoding="utf-8"))
        r = build_eval_outside(a.out_dir, a.counts_json, d["ids"], set(d.get("cot_ids", [])))
        print(json.dumps(r, indent=1))
        return 0
    r = build(a.split, a.out_dir, a.counts_json)
    print(json.dumps({k: v for k, v in r["counts"].items() if k != "B3_vs_expected"}, indent=1))
    print("V3_all_in_range:", r["counts"]["V3_all_in_range"], "patch_md5:", r["patch_md5"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
