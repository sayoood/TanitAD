#!/usr/bin/env python3
"""r9_pr_v1.py -- rung V1 of the SEALED PREREG_R9_PROGRESS_RESIDUAL (lever PR): the CPU half.  NEW file (V1 kit, 2026-12-05).  No GPU, no model.

V1 = a forward-only roll of E3-final (Thor; r9_pr_v1_thor.sh) + CPU fits of the progress residual, whose outcome (V1-G / V1-M / V1-N, r9_pr_v1_rule.py) decides the V2 form.
This file EXTENDS r9e3_h2cn9.py without editing it: H2cn9's recipe (refcv8's `l1_fit_score.h2n_fit`, imported through ``H.R8``) is reused UNCHANGED, with the 8-knot single
surface (``--target 8knot``) and the train300 row source (``--rows train300``).  NO METRIC IS RE-IMPLEMENTED: FD / MD come from ``r9_e3_w12.build`` (-> ``window_indicators``),
W5 / families from ``r9e3_readers`` / ``r9_e3_verdict`` (the sealed readers), the progress scalars from ``refcv9_progress.admissible_scalars``, the re-timer from
``refcv9_progress.retime``-family functions, the prior from ``kinematic_prior.prior_path``.

SUBCOMMANDS
  select   ids file (one clip id per line; READ AT RUN TIME, never written to a landed file) -> the train300 selection (first 300 by sha256(id)), its sha12 list + list digest,
           the windows json {clip: [ws..]} for the roll (t % 5 == 0).  Disjointness from eval139 is checked when --eval-ids is given.
  rows     roll dumps (battery layout + decisions/, + the identity-camera z_tac bank) of train300 and eval139 -> v1_rows.npz (X, Z, H = arc(GT8) - arc(P8), prior8, plan8 per seed, ...)
  fit      v1_rows.npz -> TS-D / TS-S / CF-D / K-DER fits (h2n_fit unchanged, seed 0), the O2-signature R^2 table -> v1_fit.npz + V1_FIT_INFO.json
  apply    v1_fit.npz + v1_rows.npz + E3's S2/S6 dumps -> arm cell dumps (battery layout, `os` replaced) per arm and seed: s = monotone(arc(P8) + ds) re-times E3's own plan path
  score    cell dumps -> the SEALED readers (W1 FD vs E3 raw; ade_m of TS-D vs TS-S ...) -> V1_EVIDENCE.json, which `r9_pr_v1_rule.py` turns into V1-G / V1-M / V1-N

    CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 python -I -X utf8 r9_pr_v1.py <cmd> ...    (python -I ignores PYTHONPATH: this file puts <tree>/stack etc. first itself)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

HERE = Path(__file__).resolve().parent
STACK = HERE.parents[1]                                 # <root>/stack/ops/r9e3_read -> <root>/stack
ROOT = HERE.parents[2]
for _p in (HERE, STACK / "scripts", ROOT / "taniteval", STACK):         # last inserted ends FIRST: <root>/stack, then taniteval, scripts, this dir
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import r9e3_h2cn9 as H  # noqa: E402

SCHEMA_ROWS = "r9-pr-v1-rows-v1"
SCHEMA_FIT = "r9-pr-v1-fit-v1"
HZ8 = (5, 10, 15, 20, 30, 40, 50, 60)
S2_KNOTS = (0, 1, 2, 3)
S6_KNOTS = (1, 3, 4, 5, 6, 7)
SURF_KNOTS = {"S2": S2_KNOTS, "S6": S6_KNOTS}
N_TRAIN = 300
WINDOW_STRIDE = 5
ARMS = ("TS-D", "TS-S", "K-DER", "CF-D")
D_X, D_Z = H.D_X, H.D_Z
O2_SIGNATURE_BAR = 0.20                                 # prereg section 5 V1: committed; the rule evaluator re-states it, never reads it from an input


def _fail(msg: str, rc: int = 4):
    print(f"[r9-pr-v1] REFUSING: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(rc)


def sha12_of(x) -> str:
    return hashlib.sha256(str(x).encode()).hexdigest()[:12]


# ====================================================================================================================== select
def select_train300(ids, n: int = N_TRAIN) -> dict:
    """The first ``n`` clip ids of ``ids`` ordered by sha256(id) (ties impossible for distinct ids).  Returns ids (in that order), their sha12, and the list digest.
    DEFINITION (MM 2026-12-05, from the script that produced ``aed6d0dc28d8``): sha256 over the newline-joined RAW clip ids in sha256(id) order, first 12 hex.
    The pool is train4572 = the keys of refcv8_train4572_eval139_extrinsics.json whose sha256(id)[:12] is NOT in v9_labels_eval139 clip__sha12.
    The two sha12-list digests are reported beside only; they never decide the check (AMBIGUITIES AM-V1-1, resolved)."""
    ids = sorted({str(i).strip() for i in ids if str(i).strip()})
    if len(ids) < n:
        _fail(f"only {len(ids)} ids, need {n}")
    order = sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
    pick = order[:n]
    s12 = [sha12_of(i) for i in pick]
    return {"ids": pick, "sha12": s12, "list_digest12": hashlib.sha256("\n".join(pick).encode()).hexdigest()[:12],
            "sha12_list_digest12": hashlib.sha256("\n".join(s12).encode()).hexdigest()[:12],
            "list_digest12_sorted": hashlib.sha256("\n".join(sorted(s12)).encode()).hexdigest()[:12], "n_pool": len(ids)}


def make_windows(ids, n_frames_by_id: dict | None = None, stride: int = WINDOW_STRIDE) -> dict:
    """Placeholder window list is NOT built here: the roll takes its windows from the train dataset index (t % stride == 0, the roll_seed_r8_train.py rule); this only records the rule."""
    return {"rule": f"dataset index restricted to t % {stride} == 0 (ws = t + W - 1), clips = the train300 list", "stride": stride, "n_clips": len(list(ids))}


def cmd_select(a) -> int:
    ids = [ln.strip() for ln in Path(a.ids).read_text(encoding="utf-8").splitlines() if ln.strip()]
    sel = select_train300(ids, a.n)
    if a.eval_ids:
        ev = {ln.strip() for ln in Path(a.eval_ids).read_text(encoding="utf-8").splitlines() if ln.strip()}
        both = ev & set(sel["ids"])
        if both:
            _fail(f"{len(both)} selected train clips are eval139 clips")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train300_ids.txt").write_text("\n".join(sel["ids"]) + "\n", encoding="utf-8")      # RAW ids: stays on the run machine, never lands
    pub = {"n": a.n, "n_pool": sel["n_pool"], "sha12": sel["sha12"], "list_digest12": sel["list_digest12"], "list_digest12_sorted": sel["list_digest12_sorted"],
           "rule": "first n of the pool ordered by sha256(clip_id)", "eval_disjoint_checked": bool(a.eval_ids)}
    (out / "train300_sha12.json").write_text(json.dumps(pub, indent=1) + "\n", encoding="utf-8")
    print(f"[r9-pr-v1] select: {a.n} of {sel['n_pool']}; list digest12 {sel['list_digest12']} (sorted-list digest {sel['list_digest12_sorted']}); expected by the prereg: {a.expect or 'n/a'}", flush=True)
    if a.expect and a.expect != sel["list_digest12"]:
        _fail(f"list digest {sel['list_digest12']} != the expected {a.expect}: the pool is not the prereg's train4572 (see AMBIGUITIES AM-V1-1)", rc=3)
    return 0


# ====================================================================================================================== geometry / features (the tip's own functions)
def _tools():
    import torch
    from tanitad.models import kinematic_prior as KP
    from tanitad.refs import refcv9_progress as R9P
    return torch, KP, R9P


def tip_guard():
    """tanitad must come from THIS tree (the venv's editable install points at a dead tree)."""
    import tanitad
    f = Path(tanitad.__file__).resolve()
    if STACK.resolve() not in f.parents:
        _fail(f"tanitad imported from {f}, not from {STACK}: put <tree>/stack first on sys.path")
    return str(f)


def arc8(O: np.ndarray) -> np.ndarray:
    torch, _, R9P = _tools()
    return R9P.arc_at_slots(torch.from_numpy(np.asarray(O, np.float64))).numpy()


def prior8_from_ego(ego_t0: np.ndarray) -> np.ndarray:
    """P = ha0_ext_pose at the 8 knots from the model's own t0 block (v0, a0, omega0): the tip's `prior_path` with the prior's own kappa0 (v floor 2 m/s, cap 0.3)."""
    torch, KP, _ = _tools()
    e = torch.from_numpy(np.asarray(ego_t0, np.float32))
    k0 = KP._pose_kappa0(e[:, 2], e[:, 0])
    return KP.prior_path(e[:, 1], k0, e[:, 0], HZ8).numpy().astype(np.float64)


def gt8_from(pose_last: np.ndarray, gt_future_ext: np.ndarray) -> np.ndarray:
    """GT at the 8 knots in the ego frame of pose_last (V0's gt8)."""
    idx = np.asarray(HZ8) - 1
    P = gt_future_ext[:, idx, :2].astype(np.float64)
    pl = pose_last.astype(np.float64)
    c, s = np.cos(pl[:, 2]), np.sin(pl[:, 2])
    dx, dy = P[..., 0] - pl[:, None, 0], P[..., 1] - pl[:, None, 1]
    return np.stack([c[:, None] * dx + s[:, None] * dy, -s[:, None] * dx + c[:, None] * dy], -1)


def valid8_from(gt_valid: np.ndarray) -> np.ndarray:
    """[N, 8] bool: GT valid at knot k AND at every earlier knot (the chord arc through knot k needs them all)."""
    idx = np.asarray(HZ8) - 1
    return np.logical_and.accumulate(np.asarray(gt_valid)[:, idx] > 0.5, axis=1)


def features(ego_t0: np.ndarray, v_max=None, v_max_valid=None) -> np.ndarray:
    """X [N, 10] = [1, the 9 admissible scalars] (``refcv9_progress.admissible_scalars``; the fed ceiling is the roll's own v_max_ms / v_max_valid, absent -> 40 m/s, valid 0)."""
    torch, _, R9P = _tools()
    e = np.asarray(ego_t0, np.float32)
    f = lambda a: None if a is None else torch.from_numpy(np.asarray(a, np.float32))      # noqa: E731
    sc = R9P.admissible_scalars(torch.from_numpy(e[:, 0]), torch.from_numpy(e[:, 1]), torch.from_numpy(e[:, 2]), f(v_max), f(v_max_valid)).numpy().astype(np.float64)
    return np.concatenate([np.ones((len(sc), 1)), sc], 1)


def retime_plan(plan8: np.ndarray, s_knots: np.ndarray, knots) -> np.ndarray:
    """E3's own 8-knot plan path re-timed to progress ``s_knots`` [N, len(knots)] (already monotone): the tip's polyline_geometry / eval_polyline (V0's `emulate`)."""
    torch, _, R9P = _tools()
    geo = R9P.polyline_geometry(torch.from_numpy(np.asarray(plan8, np.float64)))
    return R9P.eval_polyline(geo, torch.from_numpy(np.asarray(s_knots, np.float64))).numpy()


def monotone(s: np.ndarray) -> np.ndarray:
    torch, _, R9P = _tools()
    return R9P.monotone_progress(torch.from_numpy(np.asarray(s, np.float64))).numpy()


# ====================================================================================================================== roll loading
def load_bank(path) -> dict:
    """The identity-camera z_tac bank (camblind_roll_r9.py --ztac-out): keys (episode index, ws = t + W - 1)."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    W = int(meta["window_W"])
    ws = z["t"].astype(np.int64) + W - 1
    idx = {(int(c), int(w)): j for j, (c, w) in enumerate(zip(z["e_i"], ws))}
    if len(idx) != len(ws):
        _fail(f"{path}: duplicate (e_i, ws) keys in the bank")
    return {"z": z["z_tac"].astype(np.float64), "traj": z["traj_own"].astype(np.float64), "idx": idx, "meta": meta}


def load_roll(dump_dir, bank=None, need_decisions: bool = True) -> dict:
    """Per-window arrays of a battery-layout dump in manifest order: needs ep###.npz (ws) and decisions/ep###.npz (plan_full_nav_true, ego_t0, pose_last, gt_future_ext,
    gt_future_valid_ext).  Extras (v_max_ms / v_max_valid by (clip_index, ws)) and the z_tac bank are joined when present (a missing key is REFUSED, never zero-filled)."""
    d = Path(dump_dir)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    cols = {k: [] for k in ("ws", "plan", "ego_t0", "pose_last", "gt", "gtv", "ci")}
    clip, ci_rows = [], []
    for e in man["episodes"]:
        f = f"ep{int(e['file_index']):03d}.npz"
        z, dz = np.load(d / f), np.load(d / "decisions" / f)
        if not np.array_equal(z["ws"], dz["ws"]):
            _fail(f"{d}/{f}: ws differs between the arm file and decisions")
        n = len(z["ws"])
        ci = int(np.asarray(z["clip_index"]).reshape(-1)[0]) if "clip_index" in z.files else int(e["file_index"])
        cols["ws"].append(z["ws"].astype(np.int64).reshape(-1))
        cols["plan"].append(dz["plan_full_nav_true"].astype(np.float64)[..., :2])
        cols["ego_t0"].append(dz["ego_t0"].astype(np.float64))
        cols["pose_last"].append(dz["pose_last"].astype(np.float64))
        cols["gt"].append(dz["gt_future_ext"].astype(np.float64))
        cols["gtv"].append(dz["gt_future_valid_ext"].astype(np.float64))
        clip += [str(e["clip_id"])] * n
        ci_rows += [ci] * n
    out = {k: np.concatenate(v) for k, v in cols.items() if k != "ci"}
    out["clip"] = np.asarray(clip)
    out["clip_index"] = np.asarray(ci_rows, np.int64)
    out["man"], out["dir"] = man, str(d)
    out["v_max"] = out["v_max_valid"] = None
    ex = d / "refcv6_extras.npz"
    if ex.is_file():
        z = np.load(ex, allow_pickle=True)
        if all(k in z.files for k in ("clip_index", "ws", "v_max_ms", "v_max_valid")):
            kx = {(int(c), int(w)): j for j, (c, w) in enumerate(zip(z["clip_index"], z["ws"]))}
            miss = [i for i in range(len(out["ws"])) if (int(out["clip_index"][i]), int(out["ws"][i])) not in kx]
            if miss:
                _fail(f"{ex}: no extras row for {len(miss)} windows of {d}")
            j = np.asarray([kx[(int(c), int(w))] for c, w in zip(out["clip_index"], out["ws"])])
            out["v_max"], out["v_max_valid"] = z["v_max_ms"][j].astype(np.float64), z["v_max_valid"][j].astype(np.float64)
    if bank is not None:
        b = bank if isinstance(bank, dict) else load_bank(bank)
        miss = [i for i in range(len(out["ws"])) if (int(out["clip_index"][i]), int(out["ws"][i])) not in b["idx"]]
        if miss:
            _fail(f"the z_tac bank does not hold {len(miss)} of the {len(out['ws'])} windows of {d} (it must cover every window)")
        j = np.asarray([b["idx"][(int(c), int(w))] for c, w in zip(out["clip_index"], out["ws"])])
        out["Z"] = b["z"][j]
        out["bank_traj"] = b["traj"][j]
    return out


def _rows_of_roll(R: dict) -> dict:
    X = features(R["ego_t0"], R["v_max"], R["v_max_valid"])
    P8 = prior8_from_ego(R["ego_t0"])
    G8 = gt8_from(R["pose_last"], R["gt"])
    V8 = valid8_from(R["gtv"])
    H8 = np.where(V8, arc8(G8) - arc8(P8), 0.0)
    return {"X": X, "P8": P8, "G8": G8, "V8": V8, "H8": H8}


# ====================================================================================================================== rows
def build_rows(tr: dict, ev: dict, expect_train_clips: int | None = N_TRAIN, train_sha12: list | None = None, eval_n_clips: int | None = 139) -> dict:
    """train300 + eval139 -> the V1 rows.  ``tr`` / ``ev`` = {seed: load_roll(...)} for eval (one per inference seed; Z from the identity bank), ``tr`` = load_roll(train dump + bank).
    GUARDS: train clips disjoint from eval clips; train clip count / sha12 set; eval windows identical across seeds; the fit rows are the windows with GT valid at all 8 knots."""
    tr_s12 = {sha12_of(c) for c in tr["clip"]}
    ev_seeds = sorted(ev)
    e0 = ev[ev_seeds[0]]
    ev_s12 = {sha12_of(c) for c in e0["clip"]}
    if tr_s12 & ev_s12:
        _fail(f"{len(tr_s12 & ev_s12)} train300 clips are eval139 clips")
    if expect_train_clips is not None and len(tr_s12) != expect_train_clips:
        _fail(f"train dump holds {len(tr_s12)} clips, expected {expect_train_clips}")
    if train_sha12 is not None and tr_s12 != set(train_sha12):
        _fail(f"train dump clips != the selected train300 list ({len(tr_s12 ^ set(train_sha12))} differ)")
    if eval_n_clips is not None and len(ev_s12) != eval_n_clips:
        _fail(f"eval dump holds {len(ev_s12)} clips, expected {eval_n_clips}")
    key0 = list(zip(e0["clip"].tolist(), e0["ws"].tolist()))
    for s in ev_seeds[1:]:
        if list(zip(ev[s]["clip"].tolist(), ev[s]["ws"].tolist())) != key0:
            _fail(f"eval windows of inference seed {s} differ from seed {ev_seeds[0]}")
        for k in ("ego_t0", "pose_last", "gt"):
            if not np.array_equal(ev[s][k], e0[k]):
                _fail(f"eval t0 / GT arrays (model-free) differ between inference seeds ({k})")
    for nm, R in (("train", tr), ("eval", e0)):
        if "Z" not in R:
            _fail(f"{nm} roll has no z_tac bank joined")
    rt, re_ = _rows_of_roll(tr), _rows_of_roll(e0)
    k_id = float(np.abs(e0["bank_traj"] - e0["plan"]).max())          # recorded, not a refusal: the bank's own plan vs the dump's (same roll, same windows)
    out = {"tr_X": rt["X"], "tr_Z": tr["Z"], "tr_P8": rt["P8"], "tr_G8": rt["G8"], "tr_V8": rt["V8"], "tr_H8": rt["H8"], "tr_eid": tr["clip"].astype(str), "tr_sha12": np.asarray([sha12_of(c) for c in tr["clip"]]),
           "tr_ws": tr["ws"], "ev_X": re_["X"], "ev_Z": e0["Z"], "ev_P8": re_["P8"], "ev_G8": re_["G8"], "ev_V8": re_["V8"], "ev_H8": re_["H8"], "ev_eid": e0["clip"].astype(str),
           "ev_sha12": np.asarray([sha12_of(c) for c in e0["clip"]]), "ev_ws": e0["ws"], "ev_clip_index": e0["clip_index"]}
    for s in ev_seeds:
        out[f"ev_plan8_s{s}"] = ev[s]["plan"]
        z_diff = float(np.abs(ev[s]["Z"] - e0["Z"]).max())
        if z_diff != 0.0 and s != ev_seeds[0]:
            _fail(f"the eval z_tac bank rows differ across seeds by {z_diff} (L-5: z_tac is seed-independent; pass ONE bank)")
    ceil_present = tr["v_max"] is not None and e0["v_max"] is not None
    meta = {"schema": SCHEMA_ROWS, "target": "8knot", "rows": "train300", "hz8": list(HZ8), "prior": "model t0 block (ego_t0) through kinematic_prior.prior_path",
            "n_train": int(len(rt["H8"])), "n_train_fit": int(rt["V8"].all(1).sum()), "n_train_clips": len(tr_s12), "n_eval": int(len(re_["H8"])), "n_eval_valid8": int(re_["V8"].all(1).sum()),
            "n_eval_clips": len(ev_s12), "eval_seeds": ev_seeds, "ceiling": "fed v_max_ms / v_max_valid" if ceil_present else "ABSENT (40 m/s, valid 0): a constant column",
            "k_id_bank_traj_vs_plan8_max_abs_m": k_id, "train_dump": tr["dir"], "eval_dumps": {str(s): ev[s]["dir"] for s in ev_seeds}, "train_sha12_list_digest12": hashlib.sha256("\n".join(sorted(tr_s12)).encode()).hexdigest()[:12]}
    out["meta_json"] = np.asarray(json.dumps(meta, default=str))
    return out


def load_rows_v1(path) -> dict:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    if meta.get("schema") != SCHEMA_ROWS:
        _fail(f"{path}: schema {meta.get('schema')!r} != {SCHEMA_ROWS}")
    d = {k: z[k] for k in z.files if k != "meta_json"}
    d["meta"] = meta
    for p in ("tr", "ev"):
        n = len(d[f"{p}_H8"])
        if d[f"{p}_X"].shape != (n, D_X) or d[f"{p}_Z"].shape != (n, D_Z) or d[f"{p}_H8"].shape != (n, 8) or d[f"{p}_V8"].shape != (n, 8):
            _fail(f"{path}: {p} shapes inconsistent")
        if not (np.isfinite(d[f"{p}_X"]).all() and np.isfinite(d[f"{p}_Z"]).all() and np.isfinite(d[f"{p}_H8"]).all()):
            _fail(f"{path}: {p} has non-finite rows")
    return d


def cmd_rows(a) -> int:
    tip_guard()
    tr = load_roll(a.train_dump, a.train_bank)
    bank = load_bank(a.eval_bank)
    ev = {}
    for s, dpath in ((0, a.eval_dump_s0), (1, a.eval_dump_s1)):
        if dpath:
            ev[s] = load_roll(dpath, bank)
    if not ev:
        _fail("no eval dump given")
    sel = None
    if a.train_sha12:
        sel = json.loads(Path(a.train_sha12).read_text(encoding="utf-8"))["sha12"]
    out = build_rows(tr, ev, a.expect_train_clips, sel, a.expect_eval_clips)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    m = json.loads(str(out["meta_json"]))
    print(f"[r9-pr-v1] rows -> {a.out}: train {m['n_train']} windows ({m['n_train_fit']} fit rows, {m['n_train_clips']} clips), eval {m['n_eval']} windows ({m['n_eval_valid8']} with GT at all 8 knots); ceiling: {m['ceiling']}", flush=True)
    return 0


# ====================================================================================================================== fits
def r2_cols(P: np.ndarray, Hm: np.ndarray) -> list:
    """Per-column R^2 (refcv8's own `l1_fit_score.r2` definition)."""
    return [float(1 - ((P[:, k] - Hm[:, k]) ** 2).sum() / ((Hm[:, k] - Hm[:, k].mean()) ** 2).sum()) for k in range(Hm.shape[1])]


def o2_signature(r2_cv_train: list, r2_eval: list, knots=S2_KNOTS) -> dict:
    """prereg section 5 V1: the mean over the 4 S2 knots of (R^2 5-fold episode-held-out inside train300 - R^2 on eval139) >= 0.20.  The bar is the sealed constant."""
    drops = [float(r2_cv_train[k] - r2_eval[k]) for k in knots]
    m = float(np.mean(drops))
    return {"per_knot_drop": drops, "mean_drop": m, "bar": O2_SIGNATURE_BAR, "signature": bool(m >= O2_SIGNATURE_BAR), "knots": list(knots)}


def _fit(F, X, Z, Hm, eid):
    pred, info = F.h2n_fit(X, Z, Hm, eid, 0)
    return pred, info


def fit_all(rows: dict, F, do_train_cv: bool = True, progress=None) -> dict:
    """The V1 fits.  H2cn's recipe UNCHANGED (``F.h2n_fit``: MLP(. -> 128 GELU -> 8), wd in (1e-4, 1e-2, 1e-1) x epochs <= 200 by 5-fold EPISODE CV, L1, seed 0, refit on all rows), on the
    8-knot target.  Rows: train fit rows = windows with GT valid at all 8 knots.
      TS-D  X + z_tac, train300     TS-S  X only (zero-width z), train300     K-DER  TS-D with z_tac deranged across windows (train AND eval; F.derange)
      CF-D  X + z_tac cross-fitted on eval139 (outer folds F.folds_of(eid, 0)): out-of-fold predictions, diagnostic only."""
    say = progress or (lambda *_: None)
    fm = rows["tr_V8"].all(1)
    X, Z, Hm, eid = rows["tr_X"][fm], rows["tr_Z"][fm], rows["tr_H8"][fm], rows["tr_eid"][fm]
    Xe, Ze, He, ee, Ve = rows["ev_X"], rows["ev_Z"], rows["ev_H8"], rows["ev_eid"], rows["ev_V8"]
    em = Ve.all(1)
    Z0, Ze0 = np.zeros((len(X), 0)), np.zeros((len(Xe), 0))
    out, info = {}, {}
    t0 = time.time()
    pd, info["TS-D"] = _fit(F, X, Z, Hm, eid)
    say("TS-D", time.time() - t0)
    ps, info["TS-S"] = _fit(F, X, Z0, Hm, eid)
    say("TS-S", time.time() - t0)
    der_tr = F.derange(eid)
    pk, info["K-DER"] = _fit(F, X, Z[der_tr], Hm, eid)
    der_ev = F.derange(ee)
    say("K-DER", time.time() - t0)
    out["TS-D"], out["TS-S"], out["K-DER"] = pd(Xe, Ze), ps(Xe, Ze0), pk(Xe, Ze[der_ev])
    out["TS-D_train"], out["TS-S_train"] = pd(X, Z), ps(X, Z0)
    # CF-D: cross-fit on eval139 rows with GT at all 8 knots; the other eval rows are predicted by the fold-model of their own episode's fold (no window scored by a head that saw its episode)
    f = F.folds_of(ee, 0)
    cf = np.zeros_like(He)
    cfinfo = []
    for j in range(F.NFOLD):
        trn, tst = (f != j) & em, f == j
        if trn.sum() == 0:
            _fail("CF-D: an outer fold has no training rows")
        pf, inf = _fit(F, Xe[trn], Ze[trn], He[trn], ee[trn])
        cf[tst] = pf(Xe[tst], Ze[tst])
        cfinfo.append({"fold": j, "n_train": int(trn.sum()), "n_test": int(tst.sum()), **inf})
        assert not (set(ee[trn]) & set(ee[tst]))
        say(f"CF-D fold {j}", time.time() - t0)
    out["CF-D"], info["CF-D"] = cf, {"folds": cfinfo}
    # R^2 tables ------------------------------------------------------------------------------------------------
    r2 = {}
    for arm in ("TS-D", "TS-S", "K-DER", "CF-D"):
        r2[arm] = {"eval": r2_cols(out[arm][em], He[em]), "n_eval": int(em.sum())}
    r2["TS-D"]["train_fit"], r2["TS-S"]["train_fit"] = r2_cols(out["TS-D_train"], Hm), r2_cols(out["TS-S_train"], Hm)
    if do_train_cv:
        for arm, zz in (("TS-D", Z), ("TS-S", Z0)):
            ft = F.folds_of(eid, 0)
            cvp = np.zeros_like(Hm)
            for j in range(F.NFOLD):
                trn, tst = ft != j, ft == j
                assert not (set(eid[trn]) & set(eid[tst]))
                pf, _ = _fit(F, X[trn], zz[trn], Hm[trn], eid[trn])
                cvp[tst] = pf(X[tst], zz[tst])
                say(f"{arm} train-CV fold {j}", time.time() - t0)
            r2[arm]["train_cv_heldout"] = r2_cols(cvp, Hm)
            out[f"{arm}_train_cv"] = cvp
        for arm in ("TS-D", "TS-S"):
            r2[arm]["O2"] = o2_signature(r2[arm]["train_cv_heldout"], r2[arm]["eval"])
    return {"pred": out, "info": info, "r2": r2, "n_train_fit": int(fm.sum()), "n_eval_valid8": int(em.sum()), "wall_s": round(time.time() - t0, 1)}


def cmd_fit(a) -> int:
    tip_guard()
    rows = load_rows_v1(a.rows)
    r8 = H.R8.get()
    rec = H.recipe_of(r8)
    if rec != H.RECIPE_REFCV8:
        _fail(f"the recipe constants in refcv8's code are not refcv8's: {rec}")
    res = fit_all(rows, r8.F, do_train_cv=not a.no_train_cv, progress=lambda m, t: print(f"[r9-pr-v1] {m} done at {t:.0f} s", flush=True))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "v1_fit.npz", meta_json=np.asarray(json.dumps({"schema": SCHEMA_FIT, "rows_sha256": H.sha256_file(a.rows)})), **{f"pred_{k}": v for k, v in res["pred"].items()})
    doc = {"tool": "r9_pr_v1.py fit", "schema": SCHEMA_FIT, "rows_sha256": H.sha256_file(a.rows), "rows_meta": rows["meta"], "recipe": rec, "fits": res["info"], "r2": res["r2"],
           "n_train_fit": res["n_train_fit"], "n_eval_valid8": res["n_eval_valid8"], "wall_s": res["wall_s"], "code_sha256": H.code_sha(r8)}
    (out / "V1_FIT_INFO.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8")
    o2 = {k: res["r2"][k].get("O2") for k in ("TS-D", "TS-S")}
    print(f"[r9-pr-v1] fit done in {res['wall_s']} s; O2: {o2}", flush=True)
    return 0


# ====================================================================================================================== apply
def arm_progress(P8: np.ndarray, ds: np.ndarray, knots) -> np.ndarray:
    """s at the surface's knots = monotone(arc(P8)[knots] + ds[knots]) (V0 A3: clip + running max over the EVALUATED knots only)."""
    kn = list(knots)
    return monotone((arc8(P8) + ds)[:, kn])


def arm_plan(plan8: np.ndarray, P8: np.ndarray, ds: np.ndarray, knots) -> np.ndarray:
    return retime_plan(plan8, arm_progress(P8, ds, knots), knots)


def write_cell_dump(like_dump, dst_dir, keys_new: dict, surf_knots) -> str:
    """Battery-layout copy of ``like_dump`` (manifest + ep###.npz) with `os` replaced by ``keys_new[(clip_id, ws)]`` [len(knots), 2].  Every like-dump window must have a row."""
    import shutil
    src, dst = Path(like_dump), Path(dst_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.copy2(src / "manifest.json", dst / "manifest.json")
    man = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    for e in man["episodes"]:
        f = f"ep{int(e['file_index']):03d}.npz"
        z = np.load(src / f)
        arr = {k: z[k] for k in z.files}
        new = []
        for w in z["ws"]:
            k = (str(e["clip_id"]), int(w))
            if k not in keys_new:
                _fail(f"no arm row for a like-dump window {k[0][:0]}/{k[1]}")
            new.append(keys_new[k])
        arr["os"] = np.asarray(new, np.float32)
        if arr["os"].shape != z["os"].shape:
            _fail(f"{f}: new os {arr['os'].shape} vs {z['os'].shape}")
        np.savez(dst / f, **arr)
    return str(dst)


def cmd_apply(a) -> int:
    tip_guard()
    rows = load_rows_v1(a.rows)
    fit = np.load(a.fit, allow_pickle=False)
    seeds = [s for s in (0, 1) if getattr(a, f"s2_dump_s{s}")]
    out = Path(a.out_root)
    keys = list(zip(rows["ev_eid"].tolist(), rows["ev_ws"].tolist()))
    index = {k: i for i, k in enumerate(keys)}
    done = []
    for arm in a.arms:
        ds = np.asarray(fit[f"pred_{arm}"], np.float64)
        for s in seeds:
            plan8 = rows[f"ev_plan8_s{s}"]
            for surf, dump in (("S2", getattr(a, f"s2_dump_s{s}")), ("S6", getattr(a, f"s6_dump_s{s}"))):
                if not dump:
                    continue
                kn = SURF_KNOTS[surf]
                new = arm_plan(plan8, rows["ev_P8"], ds, kn)
                man = json.loads((Path(dump) / "manifest.json").read_text(encoding="utf-8"))
                want = [(str(e["clip_id"]), int(w)) for e in man["episodes"] for w in np.load(Path(dump) / f"ep{int(e['file_index']):03d}.npz")["ws"]]
                miss = [k for k in want if k not in index]
                if miss:
                    _fail(f"{surf} like-dump holds {len(miss)} windows the V1 eval rows do not")
                kn_new = {k: new[index[k]] for k in want}
                d = write_cell_dump(dump, out / arm / f"{surf}_s{s}", kn_new, kn)
                done.append(d)
    print(f"[r9-pr-v1] apply: {len(done)} cell dumps under {out}", flush=True)
    return 0


# ====================================================================================================================== score (the SEALED readers, as V0 used them)
def leaves_equal(a, b, path="", bad=None, rel_tol=1e-6, floats_exact=("delta", "lo", "hi")):
    """IC3 comparator per AMENDMENT 1: bit-equal on every verdict-bearing leaf (keys in ``floats_exact``, ints, bools, strings), relative ``rel_tol`` on reported-beside means."""
    bad = [] if bad is None else bad
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                bad.append((path + "/" + k, "key on one side only"))
            else:
                leaves_equal(a[k], b[k], path + "/" + k, bad, rel_tol, floats_exact)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            bad.append((path, f"len {len(a)} vs {len(b)}"))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                leaves_equal(x, y, f"{path}[{i}]", bad, rel_tol, floats_exact)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if a == b or (a != a and b != b):
            return bad
        verdict_bearing = isinstance(a, int) and isinstance(b, int) or path.rsplit("/", 1)[-1] in floats_exact
        if verdict_bearing or abs(a - b) > rel_tol * max(abs(a), abs(b), 1e-300):
            bad.append((path, f"{a!r} vs {b!r}"))
    elif a != b:
        bad.append((path, f"{str(a)[:60]!r} vs {str(b)[:60]!r}"))
    return bad


def _score_modules():
    import r9_e3_w12 as W12
    import r9_e3_verdict as VD
    import r9e3_readers as RD
    return W12, VD, RD


def w1_fd_vs(a_s6, b_s6, seed, compliant_npz, code_dir=None, expect_episodes=139) -> dict:
    """FD / MD of dump A vs dump B (both arm `os`, S6 dumps), through r9_e3_w12.build + the judge's own w12_row_read (conservative clock CI), direction 'lower'.
    Population = the S6 CEILING-COMPLIANT windows (sealed PREREG_R9_PROGRESS_RESIDUAL sec 3: "`r9_e3_w12.py` (W1/W2, S6 compliant)"), the mask read from ``compliant_npz`` (the
    DEPLOY8_POS npz E3's sealed read used; model-independent) WITHOUT replacing either side's plan: each side keeps its own dump's `os`.  ``compliant_npz`` is required, never defaulted."""
    if not compliant_npz:
        _fail("w1_fd_vs: no compliant_npz: the sealed W1 population is the S6 ceiling-compliant windows and needs the mask (never silently all windows)")
    W12, VD, _ = _score_modules()
    doc = W12.build(a_s6, b_s6, seed=seed, split="all", arm_a="os", arm_b="os", population="compliant", code_dir=code_dir, labels=("A", "B"), compliant_npz=compliant_npz, expect_episodes=expect_episodes)
    out = {}
    for key in ("FD", "MD"):
        rr = VD.w12_row_read(doc, key, "lower")
        out[key] = {k: rr.get(k) for k in ("ok", "delta", "lo", "hi", "separated", "separated_better", "separated_worse", "n", "n_episodes", "why")}
        out[key]["rate_a"], out[key]["rate_b"] = doc["lon_indicators"][key]["rate_a"], doc["lon_indicators"][key]["rate_b"]
        out[key]["population"] = doc["population"]
    out["_doc"] = {k: doc.get(k) for k in ("population", "n_compliant", "compliant_mask_sha256", "n_windows_paired", "n_episodes", "window_set_sha256")}
    out["_doc"]["compliant_npz_sha256"] = doc["inputs"]["b"].get("compliant_npz_sha256")
    return out


def w5_rows_vs(a_s2, b_s2, seed, split) -> dict:
    """ade_m + the three family primaries of A vs B on S2 (the egofloor reader generic in B), read with the judge's row_read."""
    _, VD, RD = _score_modules()
    doc = RD.run("egofloor", str(a_s2), str(b_s2), seed, str(split))
    rows = VD._rows_of(doc)
    out = {}
    for rk in VD.FLOOR_ROWS:
        rr = VD.row_read(rows.get(rk), None, f"egofloor.rows.{rk}")
        out[rk] = {k: rr.get(k) for k in ("ok", "delta", "lo", "hi", "separated", "separated_better", "separated_worse", "n", "n_episodes", "why", "better")}
    return out


def cmd_score(a) -> int:
    tip_guard()
    fit_info = json.loads(Path(a.fit_info).read_text(encoding="utf-8"))
    ev = {"schema": "r9-pr-v1-evidence-v1", "seeds": {}, "o2": {k: fit_info["r2"][k].get("O2") for k in ("TS-D", "TS-S")}, "v0": {"go_w1": a.v0_go_w1 == "PASS", "go_w5": a.v0_go_w5 == "PASS"},
          "r2": fit_info["r2"], "fit_info_sha256": H.sha256_file(a.fit_info)}
    popdoc = {}          # the W1 population record (mask sha, n) goes to a SIDECAR: the rule's evidence schema is a closed key set and is not touched
    for s in (0, 1):
        cells = Path(a.cells)
        e3_s6 = getattr(a, f"e3_s6_dump_s{s}")
        cnpz = getattr(a, f"compliant_npz_s{s}")
        sd = {"fd_vs_e3": {}, "ade_vs_tss": {}, "fd_vs_tss": {}}
        for arm in ("TS-D", "TS-S", "K-DER"):
            r = w1_fd_vs(str(cells / arm / f"S6_s{s}"), e3_s6, s, cnpz, a.code_dir)
            sd["fd_vs_e3"][arm] = r["FD"]
            popdoc.setdefault(str(s), {})[f"{arm}_vs_E3"] = r["_doc"]
        for arm in ("TS-D", "K-DER"):
            sd["ade_vs_tss"][arm] = w5_rows_vs(cells / arm / f"S2_s{s}", cells / "TS-S" / f"S2_s{s}", s, a.split)["ade_m"]
        r = w1_fd_vs(str(cells / "K-DER" / f"S6_s{s}"), str(cells / "TS-S" / f"S6_s{s}"), s, cnpz, a.code_dir)
        sd["fd_vs_tss"]["K-DER"] = r["FD"]
        popdoc[str(s)]["K-DER_vs_TS-S"] = r["_doc"]
        ev["seeds"][str(s)] = sd
    Path(a.out).write_text(json.dumps(ev, indent=1, default=float) + "\n", encoding="utf-8")
    Path(str(a.out) + ".w1_population.json").write_text(json.dumps(popdoc, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"[r9-pr-v1] evidence -> {a.out}", flush=True)
    return 0


# ====================================================================================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("select")
    p.add_argument("--ids", required=True), p.add_argument("--out-dir", required=True), p.add_argument("--n", type=int, default=N_TRAIN)
    p.add_argument("--eval-ids"), p.add_argument("--expect", help="the prereg's list sha12 (aed6d0dc28d8)")
    p = sp.add_parser("rows")
    p.add_argument("--target", choices=("8knot",), required=True), p.add_argument("--rows", choices=("train300",), required=True)
    p.add_argument("--train-dump", required=True), p.add_argument("--train-bank", required=True), p.add_argument("--eval-bank", required=True)
    p.add_argument("--eval-dump-s0"), p.add_argument("--eval-dump-s1"), p.add_argument("--train-sha12"), p.add_argument("--expect-train-clips", type=int, default=N_TRAIN)
    p.add_argument("--expect-eval-clips", type=int, default=139)
    p.add_argument("--out", required=True)
    p = sp.add_parser("fit")
    p.add_argument("--rows", required=True), p.add_argument("--out-dir", required=True), p.add_argument("--no-train-cv", action="store_true")
    p = sp.add_parser("apply")
    p.add_argument("--rows", required=True), p.add_argument("--fit", required=True), p.add_argument("--out-root", required=True), p.add_argument("--arms", nargs="+", default=["TS-D", "TS-S", "K-DER"])
    for s in (0, 1):
        p.add_argument(f"--s2-dump-s{s}"), p.add_argument(f"--s6-dump-s{s}")
    p = sp.add_parser("score")
    p.add_argument("--cells", required=True), p.add_argument("--fit-info", required=True), p.add_argument("--split", required=True), p.add_argument("--out", required=True)
    p.add_argument("--e3-s6-dump-s0", required=True), p.add_argument("--e3-s6-dump-s1", required=True),
    p.add_argument("--compliant-npz-s0", required=True), p.add_argument("--compliant-npz-s1", required=True), p.add_argument("--code-dir"), p.add_argument("--v0-go-w1", choices=("PASS", "FAIL"), required=True), p.add_argument("--v0-go-w5", choices=("PASS", "FAIL"), required=True)
    a = ap.parse_args(argv)
    return {"select": cmd_select, "rows": cmd_rows, "fit": cmd_fit, "apply": cmd_apply, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
