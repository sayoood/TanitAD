#!/usr/bin/env python3
"""R10-RL stage 0: the three inputs the probe needs and did not have.  numpy + torch (+ torchvision for the frame bank) only; no scipy, no pytest.

    human         the human plan per token: {token: [[x, y] x 8]} at the labeller's knot times 0.5, 1, 1.5, 2, 3, 4, 5, 6 s
    pool          the pool token list (nested prefixes 5,000 / 10,000 / 20,000) and the pool's log-name list for r10rl_hold.py
    subset-inputs a small copy of the pool inputs file holding only the asked tokens (probe RAM)
    bank-check    read-only check of the frame source (v2ep files) the probe reads with --bank1-kind v2ep
    check-pick    known-value control: the probe's own score of the deployed pick against the banked NAVSIM v1.1 score of the same checkpoint and seed
    check-human   card control 10 on a finished sample dump: the human plan's NC = 1 and DAC = 1 on at least 95 % of clips

SOURCES (file:line in INPUTS_REPORT.md).  Human plan: the OpenScene LOG pickle, frames at 2 Hz, SE(2) relative to the token's frame; a knot at 0.5 k s is
log frame pos + k exactly (no interpolation).  It is the same quantity as the trainer's own target (`refb_labels.waypoint_targets` over the v2ep poses, NOW =
raw row 9) and as the devkit's `Scene.get_future_trajectory` (the inputs file's `human_future_poses`); the latter is asserted equal to 1e-3 m at the six knot
times 0.5..4 s on EVERY token, so a wrong frame, a shifted knot or a wrong reference point refuses the whole file.
Frames: A1's own `navtrain-<token>.v2ep.pt` t0 PNG (the bank row bit for bit, INTERFACE.md E1-K1a); read in place, no second frame bank.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import gzip
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KNOT_T = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)        # the labeller's knot times (refcv10_labeller docstring; bridge.KNOT_T_S)
KNOT_K = (1, 2, 3, 4, 6, 8, 10, 12)                      # the same knots in 2 Hz log frames after the token's frame
DEVKIT_IDX = (0, 1, 2, 3, 5, 7)                          # the knots 0.5..4 s inside the devkit's 8 poses at 0.5, 1, ..., 4 s
XCHECK_M = 1e-3                                          # E1's own K2 bound against the devkit
GAP_S = 0.05                                             # a log gap |dt - 0.5| above this ends the usable future (nt_e1)
SIZES = (5000, 10000, 20000)
H, W = 416, 1024


class Refused(SystemExit):
    pass


def refuse(code: str, msg: str):
    raise Refused(f"ZZREFUSE_{code}: {msg}")


# ------------------------------------------------------------------------------------------------ human plan from the log
def quat_yaw(q) -> float:
    """yaw of a (w, x, y, z) `ego2global_rotation` EXACTLY as the NavSim v1.1 devkit reads it (`Quaternion(*q).yaw_pitch_roll[0]`, navsim/common/dataclasses.py):
    atan2(2(wz - xy), 1 - 2(y^2 + z^2)) on the normalised quaternion.  NOT the textbook `+ xy` form: that one is 1e-4 rad away and puts a 30 m knot 3 mm to
    10 cm off the devkit's own human pose (MEASURED here on real tokens; E1 hit the same in nt_e1.quat_yaw)."""
    w, x, y, z = (float(v) for v in q)                    # OpenScene / nuPlan: (w, x, y, z)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n > 0 and abs(n - 1.0) > 1e-14:
        w, x, y, z = w / n, x / n, y / n, z / n
    return math.atan2(2.0 * (w * z - x * y), 1.0 - 2.0 * (y * y + z * z))


def frame_pose(f: dict) -> tuple:
    t = f["ego2global_translation"]
    return float(t[0]), float(t[1]), quat_yaw(f["ego2global_rotation"])


def rel_xy(p0: tuple, p: tuple) -> tuple:
    """Position of `p` in the ego frame of `p0` (x forward, y left, yaw counter-clockwise), at the pose's own reference point (nuPlan: rear axle)."""
    dx, dy = p[0] - p0[0], p[1] - p0[1]
    c, s = math.cos(p0[2]), math.sin(p0[2])
    return c * dx + s * dy, -s * dx + c * dy


def human_knots_from_frames(frames: list, pos: int) -> tuple:
    """-> (knots [8, 2] float64 with NaN where the log has no usable frame, valid [8] bool)."""
    knots = np.full((len(KNOT_K), 2), np.nan)
    valid = np.zeros(len(KNOT_K), bool)
    p0 = frame_pose(frames[pos])
    usable = 0                                            # last log step k whose chain of frame gaps is all within 0.5 s +- GAP_S
    while pos + usable + 1 < len(frames):
        dt = (int(frames[pos + usable + 1]["timestamp"]) - int(frames[pos + usable]["timestamp"])) / 1e6
        if abs(dt - 0.5) > GAP_S:
            break
        usable += 1
    for j, k in enumerate(KNOT_K):
        if k <= usable:
            knots[j] = rel_xy(p0, frame_pose(frames[pos + k]))
            valid[j] = True
    return knots, valid


def fill_tail(knots: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Knots the log does not have (a log that ends, or a gap) continue at the constant velocity of the last two real knots.  Declared, counted, never silent."""
    out = knots.copy()
    n = int(valid.sum())
    if n == len(valid):
        return out
    if n < 2 or not valid[:n].all():
        refuse("human_too_short", f"only {n} usable knots, cannot extend")
    v = (knots[n - 1] - knots[n - 2]) / (KNOT_T[n - 1] - KNOT_T[n - 2])
    for j in range(n, len(valid)):
        out[j] = knots[n - 1] + v * (KNOT_T[j] - KNOT_T[n - 1])
    return out


def crosscheck_devkit(knots: np.ndarray, valid: np.ndarray, human_future_poses) -> float:
    """Max |knot - devkit human pose| over the six shared knots (m).  `human_future_poses` is the inputs file's [8, 3] at 0.5 .. 4 s."""
    hp = np.asarray(human_future_poses, np.float64)
    if hp.shape != (8, 3):
        refuse("devkit_shape", f"human_future_poses {hp.shape}")
    if not valid[:6].all():
        refuse("devkit_xcheck", "the first six knots are not all usable")
    return float(np.abs(knots[:6] - hp[list(DEVKIT_IDX), :2]).max())


def load_pickle(navtrain_code: str, path: str) -> list:
    sys.path.insert(0, navtrain_code)
    import navtrain_common as N
    frames, _stub = N.load_log_pickle(path)
    return frames


def build_human(tokens: list, recs: dict, load_frames, report_only_counts: bool = True) -> tuple:
    """-> ({token: [[x, y] x 8]}, report).  `recs[token]` is the inputs-file record (log_name, frame_tokens, human_future_poses)."""
    by_log: dict = {}
    for t in tokens:
        if t not in recs:
            refuse("tokens_not_in_inputs", f"token {t} is not in the inputs file")
        by_log.setdefault(recs[t]["log_name"], []).append(t)
    out, n_real = {}, np.zeros(len(KNOT_K), np.int64)
    worst, n_fill, fill_by_n, n_gap = 0.0, 0, {}, 0
    for ln, tl in sorted(by_log.items()):
        frames = load_frames(ln)
        idx = {f["token"]: i for i, f in enumerate(frames)}
        for t in tl:
            ft = recs[t]["frame_tokens"][-1]
            if ft not in idx:
                refuse("frame_not_in_log", f"token {t}: its frame is not in log {ln}")
            knots, valid = human_knots_from_frames(frames, idx[ft])
            hp = np.asarray(recs[t]["human_future_poses"], np.float64)
            if valid[:6].all():
                worst = max(worst, crosscheck_devkit(knots, valid, hp))
                if worst > XCHECK_M:
                    refuse("devkit_xcheck", f"token {t}: the log knots differ from the devkit's human poses by {worst:.4f} m (> {XCHECK_M}): frame, knot time or reference point is wrong")
            else:                       # a dropped log frame inside 4 s: the devkit's index-based human pose (what the scorer's HumanAgent returns) is the plan up to 4 s
                n_gap += 1
                knots[:6], valid[:6] = hp[list(DEVKIT_IDX), :2], True
                valid[6:] = False
            n_real += valid
            if not valid.all():
                n_fill += 1
                fill_by_n[int(valid.sum())] = fill_by_n.get(int(valid.sum()), 0) + 1
            out[t] = fill_tail(knots, valid).tolist()
    rep = {"n": len(out), "knot_times_s": list(KNOT_T), "n_real_knot": {str(k): int(v) for k, v in zip(KNOT_T, n_real)},
           "n_tokens_with_filled_tail": n_fill, "n_tokens_gap_before_4s_devkit_knots_used": n_gap, "filled_by_n_real_knots": {str(k): v for k, v in sorted(fill_by_n.items())},
           "max_dev_vs_devkit_m_at_six_knots": worst, "xcheck_bound_m": XCHECK_M, "tail_rule": "constant velocity of the last two real knots"}
    return out, rep


# ------------------------------------------------------------------------------------------------ the pool
def order_key(token: str) -> str:
    return hashlib.sha256(str(token).encode()).hexdigest()      # == r10rl_probe_read.pool_order's key


def read_manifest(path: str, want: set | None = None) -> dict:
    """MANIFEST_A1.jsonl -> {token: row}."""
    rows = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if want is None or r["token"] in want:
                rows[r["token"]] = r
    return rows


def excluded_logs(sample_logs: set, hold_logs: set) -> set:
    return set(sample_logs) | set(hold_logs)


def pool_select(manifest: dict, cache: dict, sample_logs: set, hold_logs: set, sizes=SIZES) -> tuple:
    """-> (lists {size: [tokens]}, report).  `cache` is {token: log_name} of the metric cache.  Eligible = manifest token WITH a cache whose log is the
    manifest's, of no sample log and no hold log; ordered by sha256 of the token, so each size is a prefix of the next."""
    bad = excluded_logs(sample_logs, hold_logs)
    no_cache = sorted(t for t in manifest if t not in cache)
    log_disagree = sorted(t for t in manifest if t in cache and cache[t] != manifest[t]["log_name"])
    elig = [t for t in manifest if t in cache and cache[t] == manifest[t]["log_name"] and manifest[t]["log_name"] not in bad]
    elig.sort(key=order_key)
    lists = {n: elig[:n] for n in sizes}
    rep = {"n_manifest": len(manifest), "n_manifest_logs": len({r["log_name"] for r in manifest.values()}),
           "n_no_metric_cache": len(no_cache), "n_logs_with_no_cache_token": len({manifest[t]["log_name"] for t in no_cache}),
           "n_cache_log_disagrees": len(log_disagree), "n_in_sample_logs": sum(1 for r in manifest.values() if r["log_name"] in sample_logs),
           "n_in_hold_logs": sum(1 for r in manifest.values() if r["log_name"] in hold_logs), "n_eligible": len(elig),
           "n_eligible_logs": len({manifest[t]["log_name"] for t in elig}), "sizes": {str(n): len(v) for n, v in lists.items()},
           "short": [n for n, v in lists.items() if len(v) < n]}
    return lists, rep


def pool_logs(manifest: dict, cache: dict, sample_logs: set) -> list:
    """The pool the RL-HOLD draw is made from: logs of manifest tokens that have a cache and are not sample logs."""
    return sorted({r["log_name"] for t, r in manifest.items() if t in cache and cache[t] == r["log_name"] and r["log_name"] not in sample_logs})


def token_doc(tokens: list, **kw) -> dict:
    return {"tokens": list(tokens), "count": len(tokens), "sha256_sorted_tokens": hashlib.sha256("\n".join(sorted(tokens)).encode()).hexdigest(),
            "order": "sha256(token) ascending (the reader's pool_order)", **kw}


def subset_inputs(doc: dict, tokens: list) -> dict:
    toks = doc["tokens"]
    miss = [t for t in tokens if t not in toks]
    if miss:
        refuse("tokens_not_in_inputs", f"{len(miss)} asked tokens are not in the inputs file")
    out = {k: v for k, v in doc.items() if k not in ("tokens", "tokens_per_log", "fingerprint_collisions")}
    out["tokens"] = {t: toks[t] for t in sorted(tokens)}
    out["n_tokens"] = len(tokens)
    out["subset_of"] = {"n_tokens": len(toks)}
    return out


# ------------------------------------------------------------------------------------------------ the frame source: v2ep files read in place
def sha16(a: np.ndarray) -> str:
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def check_sha(got: str, nt_sha: str, man_sha: str, tok: str) -> None:
    if got != nt_sha or got != man_sha:
        raise RuntimeError(f"ZZREFUSE_frame_sha: {tok}: decoded {got}, v2ep record {nt_sha}, manifest {man_sha}")


class V2epBank:
    """Drop-in for `refcv6_bridge.BankNavtest416` as `BridgeSource` uses it: `.prov` (token -> row), `.load(token) -> (frames [4,416,1024,3] u8, rig_key, sha)`,
    `.mean_px`, and `.rigs` only if a rig table was given.  The 4 rows are the t0 stitch four times: exact for ST arms (R8_LEGAL), and the probe refuses any other.
    Every load re-derives the frame's sha256[:16] and requires it to equal both the v2ep file's own record and the manifest's."""

    def __init__(self, v2ep_dir: str, manifest: str, rigs: str = "", tokens=None, lookahead: int = 8, threads: int = 3):
        self.dir = v2ep_dir
        rows = read_manifest(manifest)
        self.mean_px = float(np.mean([r["mean_px"] for r in rows.values()]))
        if tokens is not None:
            miss = [t for t in tokens if t not in rows]
            if miss:
                refuse("tokens_not_in_manifest", f"{len(miss)} asked tokens are not in {manifest}")
            rows = {t: rows[t] for t in tokens}
        self.prov = rows
        if rigs:
            self.rigs = json.load(open(rigs, encoding="utf-8"))
            for rk in {r["rig_key"] for r in rows.values()}:
                if rk not in self.rigs or self.rigs[rk].get("rig_key") != rk:
                    refuse("rig_missing", f"rig {rk} is not in {rigs}")
        self.lookahead, self.order, self.pos, self.futs = int(lookahead), [], {}, {}
        self.pool = cf.ThreadPoolExecutor(max_workers=int(threads)) if threads else None

    def set_order(self, tokens) -> None:
        self.order = list(tokens)
        self.pos = {t: i for i, t in enumerate(self.order)}

    def path(self, tok: str) -> str:
        return os.path.join(self.dir, f"navtrain-{tok}.v2ep.pt")

    def _decode(self, tok: str) -> np.ndarray:
        import torch
        from torchvision.io import decode_png
        r = self.prov.get(tok)
        if r is None:
            refuse("token_not_in_bank", tok)
        d = torch.load(self.path(tok), map_location="cpu", weights_only=True)
        nt = d.get("nt") or {}
        if d.get("clip_id") != f"navtrain-{tok}" or nt.get("token") != tok or nt.get("log_name") != r["log_name"] or nt.get("rig_key") != r["rig_key"]:
            refuse("v2ep_identity", f"{tok}: clip_id / token / log / rig of the file do not match the manifest")
        if d.get("codec") != "png" or (d.get("image_h"), d.get("image_w")) != (H, W):
            refuse("v2ep_format", f"{tok}: codec {d.get('codec')} size {d.get('image_h')}x{d.get('image_w')}")
        n0 = int(d["jpeg_len"][0])
        a = np.ascontiguousarray(decode_png(d["jpeg_buf"][:n0].contiguous()).permute(1, 2, 0).numpy())
        if a.shape != (H, W, 3) or a.dtype != np.uint8 or float(a.mean()) < 1.0:
            refuse("v2ep_frame", f"{tok}: {a.dtype}{a.shape} mean {float(a.mean()):.2f}")
        check_sha(sha16(a), nt.get("t0_frame_sha16"), r["t0_frame_sha16"], tok)
        return a

    def _ahead(self, tok: str) -> None:
        i = self.pos.get(tok)
        if i is None or self.pool is None:
            return
        for t in [t for t in self.futs if self.pos.get(t, -1) < i]:      # decoded ahead but never asked for (a token a resumed run skips): free it
            self.futs.pop(t).cancel()
        for t in self.order[i:i + self.lookahead + 1]:
            if t not in self.futs and t in self.prov:
                self.futs[t] = self.pool.submit(self._decode, t)

    def load(self, tok: str) -> tuple:
        self._ahead(tok)
        fut = self.futs.pop(tok, None)
        a = fut.result() if fut is not None else self._decode(tok)
        st = np.repeat(a[None], 4, axis=0)
        return st, self.prov[tok]["rig_key"], sha16(st)


# ------------------------------------------------------------------------------------------------ control 10
PICK_MEAN_BAR = 0.446                                    # points: the R10 / S3 Thor read kits' bar for A1X-C, Thor against pod


def read_scores(path: str) -> dict:
    """NAVSIM v1.1 per-token csv -> {token: PDMS in points}; the `average` row and invalid rows are left out."""
    import csv
    with open(path, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["token"] != "average"]
    out = {r["token"]: 100.0 * float(r["score"]) for r in rows if r["valid"] == "True"}
    if len(out) != len(rows):
        refuse("banked_invalid", f"{len(rows) - len(out)} banked rows are invalid or repeated in {path}")
    return out


def pick_control(rows: dict, banked: dict, banked_other_seed: dict, mean_bar: float = PICK_MEAN_BAR) -> dict:
    """The probe's bridge + sampler + labeller against numbers we already hold.  PASS needs the same tokens, |difference of the means| <= `mean_bar`
    points, and a mean absolute per-token difference no larger than the one between the two banked inference seeds (another GPU is at most another noise draw).
    The second bar is what a swapped token, a wrong seed or a wrong pick index cannot meet."""
    from tanitad.rl import ddv2_refcv10 as V
    if rows is None:
        return {"verdict": "NO VERDICT", "why": "no dump"}
    tok = [str(t) for t in rows["token"]]
    if set(tok) != set(banked) or set(tok) != set(banked_other_seed) or len(tok) != len(banked):
        return {"verdict": "NO VERDICT", "why": f"tokens differ: dump {len(tok)}, banked {len(banked)} and {len(banked_other_seed)}"}
    at = np.asarray(rows["cand_idx"]) == np.asarray(rows["pick"])[:, None]
    if not (at.sum(1) == 1).all():
        return {"verdict": "NO VERDICT", "why": "a pick is not exactly once among its candidates"}
    got = 100.0 * V.pdms_from_terms(np.asarray(rows["lab_cand"], np.float64)[at])
    two = float(np.abs(got - 100.0 * V.pdms_from_terms(np.asarray(rows["lab_moves"], np.float64)[:, 0])).max())      # move 0 = stay = the pick again
    b, o = np.array([banked[t] for t in tok]), np.array([banked_other_seed[t] for t in tok])
    d_mean, d_abs, floor = float(got.mean() - b.mean()), float(np.abs(got - b).mean()), float(np.abs(o - b).mean())
    return {"verdict": "PASS" if abs(d_mean) <= mean_bar and d_abs <= floor and two <= 1e-3 else "FAIL", "n": len(tok), "pick_scored_twice_max_diff": two, "mean_probe": float(got.mean()), "mean_banked": float(b.mean()),
            "diff_of_means": d_mean, "bar_mean": mean_bar, "mean_abs_per_token": d_abs, "bar_mean_abs_is_seed_floor": floor,
            "share_within_0.05": float((np.abs(got - b) <= 0.05).mean())}


def human_control(rows: dict, min_share: float = 0.95) -> dict:
    """Card control 10 on a probe dump with the human plan: NC = 1 and DAC = 1 on at least 95 % of clips (distinct tokens, rows with the plan present)."""
    if rows is None:
        return {"verdict": "NO VERDICT", "why": "no dump"}
    hp = np.asarray(rows["human_present"], bool)
    if not hp.any():
        return {"verdict": "NO VERDICT", "why": "no row carries the human plan"}
    lab = np.asarray(rows["lab_human"], np.float64)[hp]
    tok = np.asarray(rows["token"])[hp]
    _, first = np.unique(tok, return_index=True)
    lab = lab[first]
    nc, dac = lab[:, 0] >= 1.0 - 1e-6, lab[:, 1] >= 1.0 - 1e-6
    both = nc & dac
    n = int(len(lab))
    return {"verdict": "PASS" if both.mean() >= min_share else "FAIL", "n_clips": n, "n_rows_without_plan": int((~hp).sum()),
            "share_nc1": float(nc.mean()), "share_dac1": float(dac.mean()), "share_both": float(both.mean()), "bar": min_share}


# ------------------------------------------------------------------------------------------------ CLI
def _load_inputs(path: str) -> dict:
    op = gzip.open if path.endswith(".gz") else open
    return json.load(op(path, "rt", encoding="utf-8"))


def _write_json(path: str, obj, force: bool = False) -> None:
    if os.path.exists(path) and not force:
        refuse("exists", f"{path} exists; never overwritten")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh)


def cmd_human(a) -> int:
    doc = _load_inputs(a.inputs)
    toks = json.load(open(a.tokens_file, encoding="utf-8"))["tokens"]
    out, rep = build_human(toks, doc["tokens"], lambda ln: load_pickle(a.navtrain_code, os.path.join(a.logs_root, f"{ln}.pkl")))
    _write_json(a.out, out)
    _write_json(a.out + ".report.json", {**rep, "out_sha256": hashlib.sha256(open(a.out, "rb").read()).hexdigest()})
    print(f"ZZR10RL_HUMAN n={rep['n']} filled={rep['n_tokens_with_filled_tail']} max_dev_m={rep['max_dev_vs_devkit_m_at_six_knots']:.6f}")
    return 0


def _cache_log_map(a) -> dict:
    if a.cache_index and os.path.isfile(a.cache_index):
        return json.load(open(a.cache_index, encoding="utf-8"))
    sys.path.insert(0, HERE)
    import r10rl_probe as P
    m = {t: lg for t, (lg, _p) in P.index_metric_cache(a.metric_cache).items()}
    if a.cache_index:
        _write_json(a.cache_index, m)
    return m


def cmd_pool(a) -> int:
    manifest = read_manifest(a.manifest)
    cache = _cache_log_map(a)
    s = json.load(open(a.sample_tokens, encoding="utf-8"))
    sample_logs = set(s["token_log"].values())
    os.makedirs(a.out_dir, exist_ok=True)
    if not a.hold_file:
        logs = pool_logs(manifest, cache, sample_logs)
        p = os.path.join(a.out_dir, "POOL_LOGS.txt")
        if os.path.exists(p):
            refuse("exists", f"{p} exists; never overwritten")
        open(p, "w", encoding="utf-8", newline="\n").write("\n".join(logs) + "\n")
        print(f"ZZR10RL_POOL_LOGS n={len(logs)} sample_logs_excluded={len(sample_logs)}  next: r10rl_hold.py --pool-logs {p}")
        return 0
    hold = {x.strip() for x in open(a.hold_file, encoding="utf-8") if x.strip()}
    if len(hold) != a.expect_hold:
        refuse("hold_count", f"{len(hold)} hold logs, expected {a.expect_hold}")
    sizes = tuple(int(x) for x in a.sizes.split(","))
    lists, rep = pool_select(manifest, cache, sample_logs, hold, sizes)
    if rep["short"] or rep["n_eligible"] < max(sizes):
        print(f"ZZR10RL_POOL_SHORT eligible={rep['n_eligible']} short={rep['short']}")
    for n, toks in lists.items():
        if toks:
            _write_json(os.path.join(a.out_dir, f"POOL_TOKENS_{n}.json"), token_doc(toks, hold_sha256=hashlib.sha256(open(a.hold_file, "rb").read()).hexdigest(),
                                                                                     sample_logs=len(sample_logs)))
    _write_json(os.path.join(a.out_dir, "POOL_REPORT.json"), rep)
    print("ZZR10RL_POOL " + json.dumps(rep))
    return 0


def cmd_subset(a) -> int:
    doc = _load_inputs(a.inputs)
    toks = json.load(open(a.tokens_file, encoding="utf-8"))["tokens"]
    out = subset_inputs(doc, toks)
    if os.path.exists(a.out):
        refuse("exists", f"{a.out} exists; never overwritten")
    with gzip.open(a.out, "wb", compresslevel=6) as fh:
        fh.write(json.dumps(out).encode("utf-8"))
    print(f"ZZR10RL_SUBSET n={len(toks)} bytes={os.path.getsize(a.out)} sha256={hashlib.sha256(open(a.out, 'rb').read()).hexdigest()}")
    return 0


def cmd_bank_check(a) -> int:
    toks = json.load(open(a.tokens_file, encoding="utf-8"))["tokens"][: a.n]
    bank = V2epBank(a.v2ep_dir, a.manifest, a.rigs, tokens=toks, threads=0)
    t0 = time.time()
    for t in toks:
        fr, rk, _ = bank.load(t)
        assert fr.shape == (4, H, W, 3)
    dt = (time.time() - t0) / max(1, len(toks))
    print(f"ZZR10RL_BANKCHECK n={len(toks)} s_per_token={dt:.3f} rigs={'yes' if hasattr(bank, 'rigs') else 'no'}")
    return 0


def cmd_check_pick(a) -> int:
    sys.path[:0] = [HERE, os.path.dirname(HERE)]
    import r10rl_probe_read as R
    rep = pick_control(R.load_dir(a.dump), read_scores(a.banked), read_scores(a.banked_other_seed))
    print("ZZR10RL_PICK_CONTROL " + json.dumps(rep))
    return 0 if rep["verdict"] == "PASS" else 1


def cmd_check_human(a) -> int:
    sys.path.insert(0, HERE)
    import r10rl_probe_read as R
    rows = R.load_dir(a.dump)
    rep = human_control(rows)
    print("ZZR10RL_HUMAN_CONTROL " + json.dumps(rep))
    return 0 if rep["verdict"] == "PASS" else 1


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    h = sp.add_parser("human")
    h.add_argument("--inputs", required=True)
    h.add_argument("--tokens-file", required=True)
    h.add_argument("--logs-root", required=True, help="dir of <log>.pkl (OpenScene navsim_logs/trainval)")
    h.add_argument("--navtrain-code", required=True, help="dir holding navtrain_common.py (Thor: /home/nvidia/r8ns/code/navtrain)")
    h.add_argument("--out", required=True)
    p = sp.add_parser("pool")
    p.add_argument("--manifest", required=True)
    p.add_argument("--metric-cache", default="")
    p.add_argument("--cache-index", default="", help="token -> log json: written on the first run, reused after")
    p.add_argument("--sample-tokens", required=True)
    p.add_argument("--hold-file", default="")
    p.add_argument("--expect-hold", type=int, default=100)
    p.add_argument("--sizes", default=",".join(str(n) for n in SIZES), help="nested prefix sizes (the card's curve: 5000,10000,20000)")
    p.add_argument("--out-dir", required=True)
    s = sp.add_parser("subset-inputs")
    s.add_argument("--inputs", required=True)
    s.add_argument("--tokens-file", required=True)
    s.add_argument("--out", required=True)
    b = sp.add_parser("bank-check")
    b.add_argument("--v2ep-dir", required=True)
    b.add_argument("--manifest", required=True)
    b.add_argument("--rigs", default="")
    b.add_argument("--tokens-file", required=True)
    b.add_argument("--n", type=int, default=200)
    k = sp.add_parser("check-pick")
    k.add_argument("--dump", required=True, help="a sample dump dir (part_*.npz)")
    k.add_argument("--banked", required=True, help="banked per-token csv of the SAME checkpoint, arm and inference seed")
    k.add_argument("--banked-other-seed", required=True, help="the same at the other inference seed: gives the per-token noise floor")
    c = sp.add_parser("check-human")
    c.add_argument("--dump", required=True, help="a sample dump dir (part_*.npz)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    if a.cmd == "pool" and not a.cache_index and not a.metric_cache:
        refuse("need_cache", "pool needs --metric-cache (or a --cache-index from an earlier run)")
    return {"human": cmd_human, "pool": cmd_pool, "subset-inputs": cmd_subset, "bank-check": cmd_bank_check, "check-human": cmd_check_human, "check-pick": cmd_check_pick}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
