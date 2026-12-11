#!/usr/bin/env python3
"""build_xtac_gt -- the X-TACK / X-TACO ground truth (SPEC_REFCV10_S3 sec. 3.3) from the sample's exported NavSim agent inputs.  CPU, no model, no network.

    python build_xtac_gt.py --inputs navtrain_sample_inputs.json.gz --tokens-file NAVTRAIN_SAMPLE_TOKENS.json --out-dir OUT [--tree <repo root>]

Writes ``OUT/xtac_gt.npz`` (+ ``tokens_sample.json``, ``tokens_self.json``, ``GT_RECORD.json``):

  * ``goal2``  (N, 2)  ``human_future_poses[3, :2]`` -- 0.5 s spacing => index 3 = 2.0 s, ego frame (x fwd, y left).  The families code reads the same field
                       (``paired_families_navsim.py:79-80`` at the wiseft kit).  Fully available; E8's label semantics at tau = 2 s.
  * ``lat3 / lon6``    the bridge TACTICAL family's OWN trajectory tagger on the 4 s human future: ``four_families.maneuver_kinematics`` then
                       ``refc_tactical.factor_from_kinematics`` (exactly ``refav1_arm._components``, ``taniteval/tools/refav1_arm.py:2057-2093``), mapped from the
                       kin3 vocabulary to the refcv8 hypothesis indices ``LAT3 = (LANE_KEEP, TURN_L, TURN_R)`` and ``LON6 = (FOLLOW, CRUISE, BRAKE_TO, CREEP,
                       HOLD, ACCELERATE)``:  lat 1:1;  lon BRAKE_STOP -> BRAKE_TO, STEADY -> CRUISE, ACCELERATE -> ACCELERATE (FOLLOW / CREEP / HOLD are never
                       emitted by this tagger).  -1 = untagged (no / non-finite future).
                       ⚠ DECLARED DEFINITION SHIFT, stamped ``O-HYP4``: A1's hypotheses were trained on 6 s tags (``refcv8_conditioning.tag_paths`` over
                       ``V3_HORIZONS``); this is the 4 s family tagger, the definition every A1 TACTICAL number uses.
  * ``donor``  (N,)    the K-SHUF derangement pi (seed 0): ``log(pi(i)) != log(i)``, no fixed point (C5, re-checked here and again by ``tac_probe.GT``).
  * ``six_s_available`` False and ``cons4`` all NaN: ``human_future_poses`` carries 8 rows (4 s).  A 6 s GT needs >= 12 future frames from the pod's OpenScene logs
                       (UNVERIFIED); until a probe says so, O-ALL is class + goal only.  Never silent: ``GT_RECORD.json`` states it.
  * ``tokens_self.json``  every 10th log's tokens (sorted logs, ``[::10]``): the ~10 % subset the SELF arm runs on (``run_bridge8 --tokens-file``).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tac_probe as TP  # noqa: E402

LAT3 = ("LANE_KEEP", "TURN_L", "TURN_R")
LON6 = ("FOLLOW", "CRUISE", "BRAKE_TO", "CREEP", "HOLD", "ACCELERATE")
#: kin3 (refc_tactical.py:137,144) -> hypothesis indices.  lat: LANE_KEEP 0, LEFT 1, RIGHT 2 == LAT3.  lon: BRAKE_STOP 0, STEADY 1, ACCELERATE 2.
KIN3_LAT_TO_LAT3 = {0: 0, 1: 1, 2: 2}
KIN3_LON_TO_LON6 = {0: LON6.index("BRAKE_TO"), 1: LON6.index("CRUISE"), 2: LON6.index("ACCELERATE")}
DEFINITION = "O-HYP4: bridge TACTICAL family trajectory tagger on the 4 s human future (kin3 -> LAT3/LON6); A1 trained on 6 s tag_paths tags; LON unforced on STEADY when the 4 s path < 1.0 m (MM Q3)"
GOAL_ROW = 3                      # 0.5 s spacing: row 3 = 2.0 s
GOAL4_ROW = 7                     # S3 (opt-in --goal4, R10S3-MECH): row 7 = 4.0 s, the TGP's t_g (PREREG_R10S3 Q7)
#: MM 2026-12-10 (PREREG_XTAC Q3): kin3 has no HOLD, so a STEADY tag on a STANDING ego would force CRUISE on a stopped car. A token whose 4 s
#: human path (from the origin) is shorter than STILL_M has its LON left UNFORCED (lat is still forced). Fixed before data, not tuned.
STILL_M = 1.0
KIN3_STEADY = 1


def path_len(xy: np.ndarray) -> np.ndarray:
    """[N, 8, 2] ego-frame future (origin excluded) -> [N] path length in metres, the origin prepended."""
    xy = np.asarray(xy, np.float64)
    full = np.concatenate([np.zeros((xy.shape[0], 1, 2)), xy], 1)
    return np.linalg.norm(np.diff(full, axis=1), axis=-1).sum(1)


def _add_tree(tree: str) -> None:
    for p in (f"{tree}/stack", f"{tree}/taniteval"):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def tag_futures(human: np.ndarray, v0: np.ndarray | None = None) -> tuple:
    """(kin_lat [N], kin_lon [N]) on ``human`` [N, 8, 2] with ``refav1_arm._components``' own calls (dt 0.5 s, ego frame, origin excluded)."""
    import torch
    from taniteval import four_families as ff
    from tanitad.refs.refc_tactical import factor_from_kinematics
    pt = torch.as_tensor(np.asarray(human, np.float64)).float()
    dy, dv, v0g, v1g, _ = ff.maneuver_kinematics(pt, 0.5)
    lat, lon = factor_from_kinematics(dy, dv, v0g, v1g)
    return lat.numpy().astype(np.int64), lon.numpy().astype(np.int64)


def build(doc_tokens: dict, sample_tokens: list, *, seed: int = 0, goal4: bool = False) -> dict:
    toks = sorted(str(t) for t in sample_tokens)
    missing = [t for t in toks if t not in doc_tokens]
    if missing:
        raise SystemExit(f"[build_xtac_gt] {len(missing)} sample tokens are not in --inputs (e.g. {missing[:3]})")
    logs = [str(doc_tokens[t]["log_name"]) for t in toks]
    n = len(toks)
    goal2 = np.full((n, 2), np.nan)
    g4 = np.full((n, 2), np.nan)
    human = np.full((n, 8, 2), np.nan)
    ok = np.zeros(n, bool)
    n_rows = set()
    for i, t in enumerate(toks):
        h = doc_tokens[t].get("human_future_poses")
        if h is None:
            continue
        h = np.asarray(h, np.float64)
        n_rows.add(int(h.shape[0]))
        if h.ndim != 2 or h.shape[0] != 8 or h.shape[1] < 2 or not np.isfinite(h[:, :2]).all():
            continue
        human[i] = h[:, :2]
        goal2[i] = h[GOAL_ROW, :2]
        g4[i] = h[GOAL4_ROW, :2]
        ok[i] = True
    lat3 = np.full(n, -1, np.int8)
    lon6 = np.full(n, -1, np.int8)
    klat = np.full(n, -1, np.int8)
    klon = np.full(n, -1, np.int8)
    if ok.any():
        kl, ko = tag_futures(human[ok])
        klat[ok], klon[ok] = kl, ko
        lat3[ok] = [KIN3_LAT_TO_LAT3[int(x)] for x in kl]
        lon6[ok] = [KIN3_LON_TO_LON6[int(x)] for x in ko]
    still = np.zeros(n, bool)
    if ok.any():
        still[ok] = path_len(human[ok]) < STILL_M
    lon6[still & (klon == KIN3_STEADY)] = -1          # MM Q3: HOLD has no kin3 image; never force CRUISE on a standing ego
    donor = TP.derangement(toks, logs, seed)
    c5 = TP.check_derangement(toks, logs, donor)
    ulogs = sorted(set(logs))
    self_logs = set(ulogs[::10])
    self_mask = np.asarray([lg in self_logs for lg in logs])
    out = {"token": np.asarray(toks), "log": np.asarray(logs), "goal2": goal2, "lat3": lat3, "lon6": lon6, "kin3_lat": klat, "kin3_lon": klon,
            "tagged": ok, "still": still, "donor": np.asarray(donor), "self_mask": self_mask, "cons4": np.full((n, 4), np.nan), "six_s_available": np.asarray(False),
            "definition": np.asarray(DEFINITION), "_c5": c5, "_future_rows": sorted(n_rows)}
    if goal4:      # opt-in: without --goal4 the npz has exactly the keys it always had
        out["goal4"] = g4
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="navtest/navtrain sample inputs json(.gz) (doc['tokens'][tok]['human_future_poses'], ['log_name'])")
    ap.add_argument("--tokens-file", required=True, help="the sample token list: {'tokens': [...]} or nt_heldout.json (selection_sample_tokens)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tree", default="", help="repo root holding stack/ and taniteval/ (default: the tree above this kit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--goal4", action="store_true", help="S3 (R10S3-MECH): also write goal4 = human_future_poses[7, :2] (4.0 s) for the O-TGP4 arm")
    a = ap.parse_args(argv)
    tree = a.tree or os.path.abspath(os.path.join(HERE, *([".."] * 5)))
    _add_tree(tree)
    doc = json.load((gzip.open if a.inputs.endswith(".gz") else open)(a.inputs, "rt", encoding="utf-8"))["tokens"]
    tf = json.load(open(a.tokens_file, encoding="utf-8"))
    sample = tf["tokens"] if "tokens" in tf else tf["selection_sample_tokens"]
    g = build(doc, sample, seed=a.seed, goal4=a.goal4)
    os.makedirs(a.out_dir, exist_ok=True)
    npz = os.path.join(a.out_dir, "xtac_gt.npz")
    np.savez(npz, **{k: v for k, v in g.items() if not k.startswith("_")})
    toks = [str(t) for t in g["token"]]
    json.dump({"tokens": toks}, open(os.path.join(a.out_dir, "tokens_sample.json"), "w", encoding="utf-8"))
    st = [t for t, m in zip(toks, g["self_mask"]) if m]
    json.dump({"tokens": st}, open(os.path.join(a.out_dir, "tokens_self.json"), "w", encoding="utf-8"))
    rec = {"n_tokens": len(toks), "n_logs": len(set(map(str, g["log"]))), "n_tagged": int(g["tagged"].sum()), "n_untagged": int((~g["tagged"]).sum()),
           "lat3_hist": {LAT3[k]: int((g["lat3"] == k).sum()) for k in range(3)}, "lon6_hist": {LON6[k]: int((g["lon6"] == k).sum()) for k in range(6)},
           "n_self_tokens": len(st), "self_logs": int(len(set(l for l, m in zip(map(str, g["log"]), g["self_mask"]) if m))),
           "future_rows_seen": g["_future_rows"], "six_s_available": False,
           "six_s_note": "human_future_poses carries 8 rows (4 s); a 6 s GT needs >= 12 future frames from the pod's OpenScene logs (UNVERIFIED). O-ALL = class + goal only.",
           "definition": DEFINITION, "goal_row": GOAL_ROW, "still_m": STILL_M, "n_lon_unforced_still": int((g["still"] & (g["kin3_lon"] == KIN3_STEADY)).sum()), "C5_derangement": g["_c5"], "sha256": hashlib.sha256(open(npz, "rb").read()).hexdigest(),
           "md5": TP.md5_file(npz), "inputs": os.path.abspath(a.inputs), "tokens_file": os.path.abspath(a.tokens_file)}
    if a.goal4:
        rec["goal4_row"] = GOAL4_ROW
        rec["n_goal4_finite"] = int(np.isfinite(g["goal4"]).all(1).sum())
    json.dump(rec, open(os.path.join(a.out_dir, "GT_RECORD.json"), "w", encoding="utf-8"), indent=1)
    print("ZZXTACGT " + json.dumps({k: rec[k] for k in ("n_tokens", "n_logs", "n_tagged", "n_self_tokens", "md5")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
