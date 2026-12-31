"""refcv10 P7(b)+(c) R10-REDHOLD label builder (PhysicalAI line): the censored-HOLD patch set, from the v9 train release. CPU, numpy only.

    python build_r10_redhold_labels.py --release <v9_labels_train.npz> --out <store.npz> --counts <counts.json> [--expect-red 3437]

The set is rule (c) AND `red_propagated` (D3: red-propagated rows only). The run REFUSES (exit 2, no store written) when the red-propagated count differs from
``--expect-red`` (default 3437, the figure banked in p7_counts.json): a different count is a different release or a changed rule, and is reported, not patched.
Output is deterministic (sorted, fixed zip timestamps): the same release gives the same md5. No clip identifier is written, only the release's own int `sid`, `k` and row.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tanitad.refs import refcv10_redhold as rh  # noqa: E402

EXPECT_RED = 3437


def build(release_npz: str, out_path: str, counts_path: str | None, expect_red: int | None = EXPECT_RED) -> dict:
    z = np.load(release_npz, allow_pickle=False)
    rows = {k[5:]: z[k] for k in z.files if k.startswith("row__")}
    n = len(rows["k"])
    cnt = rh.counts(rows)
    cnt["release"] = {"md5": rh.file_md5(release_npz), "n_clips": int(len(z["clip__sid"])), "n_rows": int(n)}
    cnt["expect_red"] = expect_red
    if expect_red is not None and cnt["ruleC_candidates_with_red_propagated"] != expect_red:
        cnt["status"] = "COUNT_MISMATCH"
        if counts_path:
            json.dump(cnt, open(counts_path, "w"), indent=1, sort_keys=True)
        print(json.dumps(cnt, indent=1, sort_keys=True))
        raise SystemExit(f"[r10-redhold] ⛔ red-propagated candidates {cnt['ruleC_candidates_with_red_propagated']} != expected {expect_red}: reported, nothing built")
    m = rh.select_rows(rows)["cand_red"]
    ridx = np.nonzero(m)[0]
    # row -> clip sid through the release's own clip table (row0, n_rows)
    row0, nr, sid = z["clip__row0"], z["clip__n_rows"], z["clip__sid"]
    ci = np.searchsorted(row0, ridx, side="right") - 1
    if not ((ridx >= row0[ci]) & (ridx < row0[ci] + nr[ci])).all():
        raise SystemExit("[r10-redhold] ⛔ a patched row is outside its clip's row range")
    meta = {"release_md5": cnt["release"]["md5"], "rule": "ruleC & red_propagated: standstill (v_now_ms<0.3), lon_v7id<0, h_obs_s>=3, not reversing, v_hi_ms<=0.5; "
            "censored HOLD (lon_allowed_v7={HOLD}); PI D2/D3 2026-12-06", "builder": "stack/scripts/build_r10_redhold_labels.py", "line": "physicalai"}
    info = rh.write_store(out_path, sid[ci], rows["k"][ridx], ridx, meta)
    cnt.update({"status": "BUILT", "store_md5": info["md5"], "store_rows": info["n_rows"],
                "store_clips": int(len(np.unique(sid[ci]))), "store_bytes": os.path.getsize(out_path)})
    if counts_path:
        json.dump(cnt, open(counts_path, "w"), indent=1, sort_keys=True)
    return cnt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--counts", default=None)
    ap.add_argument("--expect-red", type=int, default=EXPECT_RED)
    a = ap.parse_args(argv)
    cnt = build(a.release, a.out, a.counts, a.expect_red)
    print(json.dumps(cnt, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
