#!/usr/bin/env python3
"""hc40_iou.py -- HC40 drivable IoU per head -> iou.json {"HT_s0","HT_s1","HT_SHUF"} for `vdt_read.py calibrate --iou-json` (C-SHUF: HT_SHUF < 0.50; the others are reported).
Definition (card sec. 4 C-SHUF: "IoU on HC40, x in [0, 40) m, mask logit > 0"): per token, pred = logit__<head> > 0 on the 2 m grid [40,32]; truth = the label-store SDF [160,128] int8 (0.1 m units,
positive = inside drivable, aux_label_store.read_label) reduced to the 2 m grid as the frozen reader's block_mask does (>= half of the 4x4 fine cells have SDF > 0; eval/s1_read_v2.py block_mask);
cells with x centre in [0,40) m (head cell centres -8 + 2(i+.5)).  Pooled over all HC40 tokens: sum(inter)/sum(union).  Also reports the mean of per-token IoU and the log-mean.
UNVERIFIED against the frozen S1 reader's number: that one is CITY-REWEIGHTED with a log-cluster interval (FACTS.md: HA-s0 0.7802); this is the pooled point value on the 3,482 HC40 tokens.
Heads missing from the dumps are skipped (reported).  A HC40 token with no label raises (nothing is skipped).
  hc40_iou.py --dump-dir DIR --out iou.json [--store E:/Projects/TanitAD-artifacts/aux_drivable/label_store]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
PK = os.environ.get("VDT_PK", "F:/vdactrk_run/tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan")
KEY = {"s0": "HT_s0", "s1": "HT_s1", "shuf": "HT_SHUF"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--store", default="E:/Projects/TanitAD-artifacts/aux_drivable/label_store")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(PK, "refe"))
    import aux_label_store as ALS
    from pathlib import Path
    fs = sorted(f for f in os.listdir(a.dump_dir) if f.endswith(".npz") and not f.endswith(".tmp"))
    if not fs:
        raise SystemExit(f"no dumps in {a.dump_dir}")
    xc = -8.0 + (np.arange(40) + 0.5) * 2.0
    band = ((xc >= 0.0) & (xc < 40.0))[:, None]
    acc = {}
    ntok = 0
    for f in fs:
        z = np.load(os.path.join(a.dump_dir, f), allow_pickle=False)
        log = str(z["log"])
        _, blobs = ALS.read_shard(Path(a.store) / "shards" / f"{log}.aux1")
        heads = [k[len("logit__"):] for k in z.files if k.startswith("logit__")]
        for t_i, t in enumerate(z["token"]):
            t = str(t)
            if t not in blobs:
                raise SystemExit(f"{log}/{t}: no label in the store (HC40 tokens must all be labelled)")
            lab = ALS.decode_sdf(blobs[t]).astype(np.float32)                       # [160,128], x first
            frac = (lab > 0).astype(np.float32).reshape(40, 4, 32, 4).mean((1, 3))
            tm = frac >= 0.5
            for h in heads:
                pm = z["logit__" + h][t_i] > 0
                k = np.broadcast_to(band, pm.shape)
                inter, union = float((tm & pm & k).sum()), float(((tm | pm) & k).sum())
                d = acc.setdefault(h, {"inter": 0.0, "union": 0.0, "per": [], "logs": {}})
                d["inter"] += inter
                d["union"] += union
                d["per"].append(inter / union if union else float("nan"))
                lg = d["logs"].setdefault(log, [0.0, 0.0])
                lg[0] += inter
                lg[1] += union
        ntok += len(z["token"])
    out, detail = {}, {}
    for h, d in acc.items():
        key = KEY.get(h, "HT_" + h)
        out[key] = d["inter"] / d["union"]
        per = np.array(d["per"])
        lm = np.array([v[0] / v[1] for v in d["logs"].values() if v[1] > 0])
        detail[key] = {"pooled": out[key], "mean_per_token": float(np.nanmean(per)), "mean_per_log": float(lm.mean()), "n_tokens": int(len(per)), "n_logs": len(d["logs"])}
    json.dump(out, open(a.out, "w"), indent=1)
    json.dump({"tool": "hc40_iou/1", "iou": out, "detail": detail, "n_dump_tokens": ntok, "store": a.store}, open(a.out + ".detail.json", "w"), indent=1)
    print(json.dumps(detail))
    return 0


if __name__ == "__main__":
    sys.exit(main())
