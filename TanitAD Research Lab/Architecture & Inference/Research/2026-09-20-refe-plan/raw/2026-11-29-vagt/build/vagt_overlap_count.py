"""COUNT (read-only) of tokens that have BOTH an agent label (label store) AND a frame-map entry in the VDAC-TRK frame index,
split train (non-HC40 logs; and the POOL50 subset of them) vs HC40 calibration.

Usage: python vagt_overlap_count.py --frame-index <frame_index_564.json> --hc40 <HC40.txt> --pool50 <POOL50_logs.txt> --out <json>
Reads: the label store (via vagt_labels.read_log -> `tokens` only), the frame index JSON (opened 'rb', never written), the two lists.
Writes: only --out.  Prints and records the sha256 of every input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vagt_labels as VL


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame-index", required=True)
    ap.add_argument("--hc40", required=True)
    ap.add_argument("--pool50", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    raw = open(a.frame_index, "rb").read()
    fi = json.loads(raw.decode("utf-8"))
    idx = fi["logs"]
    hc40, pool50 = set(VL.read_name_list(a.hc40)), set(VL.read_name_list(a.pool50))
    rows = {"train_nonHC40": [0, 0, 0], "train_POOL50": [0, 0, 0], "HC40": [0, 0, 0], "outside_both": [0, 0, 0]}   # logs, labelled tokens, labelled AND in index
    detail = []
    for lg in VL.list_logs():
        toks = set(VL.log_tokens(lg))
        have = set(idx.get(lg, {}).keys())
        both = len(toks & have)
        if lg in hc40:
            groups = ["HC40"]
        else:
            groups = ["train_nonHC40"] + (["train_POOL50"] if lg in pool50 else [])
        if not groups:
            groups = ["outside_both"]
        for g in groups:
            rows[g][0] += 1
            rows[g][1] += len(toks)
            rows[g][2] += both
        detail.append({"log": lg, "labelled": len(toks), "in_index": both, "in_hc40": lg in hc40, "in_pool50": lg in pool50, "log_in_index": lg in idx})
    res = {"tool": "vagt_overlap_count/1", "inputs": {"frame_index": a.frame_index, "frame_index_sha256": hashlib.sha256(raw).hexdigest(), "frame_index_format": fi.get("format"),
                                                      "hc40_sha256": sha(a.hc40), "pool50_sha256": sha(a.pool50), "label_store": str(VL.store_dir()), "n_store_logs": len(detail)},
           "groups": {g: {"logs": v[0], "labelled_tokens": v[1], "labelled_and_in_frame_index": v[2]} for g, v in rows.items()},
           "store_logs_missing_from_index": sum(1 for d in detail if not d["log_in_index"]),
           "tokens_labelled_total": sum(d["labelled"] for d in detail), "tokens_labelled_and_indexed_total": sum(d["in_index"] for d in detail),
           "note": "frame-map membership, NOT on-disk frame presence (POOL50 frames are still being streamed)", "detail": detail}
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "detail"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
