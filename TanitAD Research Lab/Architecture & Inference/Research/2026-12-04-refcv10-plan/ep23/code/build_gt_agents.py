#!/usr/bin/env python3
"""build_gt_agents -- E-P2 step 1 (CPU): OpenScene ``anns`` at t0 -> the oracle-agent slot arrays for every navtest token.

    python build_gt_agents.py --inputs navtest_inputs.json.gz --logs-root <navsim_logs/test> --out gt_agents.npz [--tokens-file f.json]

FUTURE-FREE: boxes of the token's own frame (t0) only.  Rates (v_rel_x, v_rel_y, yaw_rate_rel) use the BACKWARD difference to the frame
0.5 s earlier (A1 trained on a central difference, which needs t0+0.5 s; that future frame is NOT read here).
Same label conventions as A1's training join (nt_joins.agents_of_frame, E3 of H-NT-DECIDE-1): class map vehicle->automobile,
pedestrian->person, bicycle->rider (others dropped), ego-footprint boxes dropped, non-finite dropped, ego frame of the frame itself.
VISIBILITY (the oracle stands in for a detector that sees the front stitch only): kept iff |bearing| <= 60 deg (occ==0) and
0 < cx <= 60 m and |cy| <= 16 m (agent_slots.SlotDecodeRanges); nearest first; padded to NPAD with valid=False.
"""
import argparse, gzip, json, math, os, sys
from collections import Counter
from pathlib import Path
import numpy as np

CLASS_MAP = {"vehicle": "automobile", "pedestrian": "person", "bicycle": "rider"}   # == nt_common.CLASS_MAP (asserted below)
NPAD = 64
FOV = math.radians(60.0)


def frame_agents(fr, is_ego, census):
    an = fr.get("anns") or {}
    boxes = np.asarray(an.get("gt_boxes", np.zeros((0, 7))), dtype=np.float64).reshape(-1, 7)
    names = [str(x) for x in an.get("gt_names", [])]
    toks = [str(x) for x in an.get("track_tokens", [])]
    assert len(boxes) == len(names) == len(toks)
    out = []
    for b, nm, tk in zip(boxes, names, toks):
        cls = CLASS_MAP.get(nm)
        if cls is None:
            census["dropped_class"] += 1; continue
        cx, cy, cz, l, w, h, yaw = (float(v) for v in b)
        if not all(math.isfinite(v) for v in (cx, cy, cz, l, w, h, yaw)):
            census["dropped_nonfinite"] += 1; continue
        if is_ego(cx, cy):
            census["dropped_ego_footprint"] += 1; continue
        out.append({"cx": cx, "cy": cy, "yaw": yaw, "l": l, "w": w, "cls": cls, "tk": tk})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True); ap.add_argument("--logs-root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--tokens-file", default="")
    a = ap.parse_args(argv)
    import nt_common as C
    assert C.CLASS_MAP == CLASS_MAP, C.CLASS_MAP
    from tanitad.data.join_label_hygiene import is_ego_footprint
    from tanitad.models.agent_slots import AGENT_CLASSES, SlotDecodeRanges
    R = SlotDecodeRanges()
    assert (R.x_fwd_m, R.y_half_m) == (60.0, 16.0), R
    cidx = {c: i for i, c in enumerate(AGENT_CLASSES)}
    doc = json.load(gzip.open(a.inputs, "rt", encoding="utf-8"))
    toks = doc["tokens"]
    order = sorted(toks)
    if a.tokens_file:
        keep = set(json.load(open(a.tokens_file, encoding="utf-8"))["tokens"]); order = [t for t in order if t in keep]
    by_log = {}
    for t in order:
        by_log.setdefault(toks[t]["log_name"], []).append(t)
    U = len(order); pos = {t: i for i, t in enumerate(order)}
    box = np.zeros((U, NPAD, 4), np.float32); yaw = np.zeros((U, NPAD), np.float32); cls = np.full((U, NPAD), -1, np.int64)
    valid = np.zeros((U, NPAD), bool); rates = np.zeros((U, NPAD, 3), np.float32); rmask = np.zeros((U, NPAD), bool)
    census = Counter(); nvalid = np.zeros(U, np.int32)
    for ln in sorted(by_log):
        fr = C.load_log(Path(a.logs_root) / f"{ln}.pkl")
        ix = {f["token"]: i for i, f in enumerate(fr)}
        for t in by_log[ln]:
            i = ix[t]; cur = frame_agents(fr[i], is_ego_footprint, census)
            prev = None; dt = None
            if i > 0:
                dt = (int(fr[i]["timestamp"]) - int(fr[i - 1]["timestamp"])) * 1e-6
                if 0.45 <= dt <= 0.55:
                    prev = {d["tk"]: d for d in frame_agents(fr[i - 1], is_ego_footprint, Counter())}
                else:
                    census["prev_dt_out_of_band"] += 1
            rows = []
            for d in cur:
                if not (0.0 < d["cx"] <= R.x_fwd_m and abs(d["cy"]) <= R.y_half_m and abs(math.atan2(d["cy"], d["cx"])) <= FOV):
                    census["dropped_not_visible"] += 1; continue
                rows.append(d)
            rows.sort(key=lambda d: math.hypot(d["cx"], d["cy"]))
            if len(rows) > NPAD:
                census["truncated_agents"] += len(rows) - NPAD; rows = rows[:NPAD]
            u = pos[t]; nvalid[u] = len(rows)
            for k, d in enumerate(rows):
                box[u, k] = (d["cx"], d["cy"], d["l"], d["w"]); yaw[u, k] = d["yaw"]; cls[u, k] = cidx[d["cls"]]; valid[u, k] = True
                p = None if prev is None else prev.get(d["tk"])
                if p is not None:
                    dy = d["yaw"] - p["yaw"]; dy -= 2 * math.pi * math.floor((dy + math.pi) / (2 * math.pi))
                    rates[u, k] = ((d["cx"] - p["cx"]) / dt, (d["cy"] - p["cy"]) / dt, dy / dt); rmask[u, k] = True
                    census["rates_ok"] += 1
                else:
                    census["rates_none"] += 1
                census[f"kept:{d['cls']}"] += 1
    np.savez_compressed(a.out, tokens=np.array(order), box=box, yaw=yaw, cls=cls, valid=valid, rates=rates, rmask=rmask)
    rec = {"n_tokens": U, "npad": NPAD, "agents_per_token_mean": float(nvalid.mean()), "agents_per_token_max": int(nvalid.max()),
           "frac_tokens_with_no_agent": float((nvalid == 0).mean()), "census": dict(census), "classes": list(AGENT_CLASSES),
           "future_free": "t0 frame only; rates = backward difference to t0-0.5 s"}
    json.dump(rec, open(a.out + ".census.json", "w"), indent=1)
    print("ZZGTBUILT", json.dumps({k: rec[k] for k in ("n_tokens", "agents_per_token_mean", "agents_per_token_max", "frac_tokens_with_no_agent")}), flush=True)


if __name__ == "__main__":
    main()
