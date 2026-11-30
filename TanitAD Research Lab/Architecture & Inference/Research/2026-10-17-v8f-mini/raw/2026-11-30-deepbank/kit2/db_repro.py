#!/usr/bin/env python3
"""db_repro.py -- k-bank-repro of card PREREG_V8F_DEEPBANK, and the pilot's reach read. CPU, numpy only plus tree_db's tanitad.data.v8f_dagger (load_shard).

  db_repro.py --new DIR --old DIR --out FILE [--pilot]

For each shard k of the NEW (ticks 1,2,3) bank, loads the OLD (lever 3, ticks 1,2) shard k and requires:
  * every NEW tick-1 and tick-2 row has an OLD row with the same key (ci, t0, tick), and in a full bank (not --pilot) the two sets of keys are EQUAL;
  * the rows are equal on all 12 record fields, BITWISE (the bytes, so NaN == NaN); the report gives per-field counts and the max abs difference;
  * with --pilot the NEW bank covers only the first clips, so its last chunk per shard can hold a different batch composition from the OLD run
    (a batched forward is not invariant to the batch's composition, generator docstring K-B1): rows are therefore also reported by chunk, and the pilot
    passes when every row in a chunk of identical composition is bitwise equal;
  * every NEW tick-3 row sits at j = t0 + 30.
It also reports, per tick, the counts by reason (ok / off_lat / off_head / end_edge / nonfinite), and the share of windows with an eligible tick-3 row.
Last line `ZZ DB-REPRO PASS|FAIL`."""
import argparse
import glob
import json
import os
import sys

TREE = os.environ.get("DB_TREE", "C:/Users/Admin/deepbank/tree_db")
for p in (TREE + "/stack", TREE + "/stack/scripts"):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np  # noqa: E402
from tanitad.data import v8f_dagger as DG  # noqa: E402

REASONS = ["ok", "off_lat", "off_head", "end_edge", "nonfinite"]


def keys(a):
    return list(zip(a["ci"].tolist(), a["t0"].tolist(), a["tick"].tolist()))


def chunk_of(a, batch):
    """the generator's chunk index of each record: windows in order, chunks of `batch` windows (records are window-major per tick block, so use the window order)."""
    wins = []
    seen = {}
    for ci, t0 in zip(a["ci"].tolist(), a["t0"].tolist()):
        if (ci, t0) not in seen:
            seen[(ci, t0)] = len(wins)
            wins.append((ci, t0))
    return np.array([seen[(ci, t0)] // batch for ci, t0 in zip(a["ci"].tolist(), a["t0"].tolist())]), wins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    newf = sorted(glob.glob(os.path.join(a.new, "shard_*of*.npz")))
    oldf = sorted(glob.glob(os.path.join(a.old, "shard_*of*.npz")))
    rep = {"new": a.new, "old": a.old, "pilot": a.pilot, "shards": [], "by_tick": {}, "problems": []}
    if not newf or len(newf) != len(oldf):
        rep["problems"].append(f"shard counts new {len(newf)} old {len(oldf)}")
    tick_counts = {}
    win_any3 = [0, 0]
    for fn, fo in zip(newf, oldf):
        if os.path.basename(fn) != os.path.basename(fo):
            rep["problems"].append(f"shard names {fn} vs {fo}")
            continue
        an, hn = DG.load_shard(fn)
        ao, ho = DG.load_shard(fo)
        srec = {"shard": os.path.basename(fn), "n_new": int(len(an["ci"])), "n_old": int(len(ao["ci"])), "ticks_header_new": hn.get("ticks"), "ticks_header_old": ho.get("ticks")}
        for t in np.unique(an["tick"]).tolist():
            m = an["tick"] == t
            tick_counts.setdefault(str(t), {r: 0 for r in REASONS})
            for i, r in enumerate(REASONS):
                tick_counts[str(t)][r] += int(((an["reason"] == i) & m).sum())
        m3 = an["tick"] == 3
        if m3.any():
            bad_j = int((an["j"][m3] != an["t0"][m3] + 30).sum())
            srec["tick3_rows"], srec["tick3_bad_j"] = int(m3.sum()), bad_j
            if bad_j:
                rep["problems"].append(f"{srec['shard']}: {bad_j} tick-3 rows not at j = t0 + 30")
            win_any3[0] += int(((an["reason"] == 0) & m3).sum())
            win_any3[1] += int(m3.sum())
        else:
            rep["problems"].append(f"{srec['shard']}: no tick-3 rows")
        sel = an["tick"] <= 2
        kn = keys({k: an[k][sel] for k in ("ci", "t0", "tick")})
        ko = keys(ao)
        idx_old = {k: i for i, k in enumerate(ko)}
        miss = [k for k in kn if k not in idx_old]
        if miss:
            rep["problems"].append(f"{srec['shard']}: {len(miss)} new tick-1/2 rows have no old row (first {miss[:3]})")
            continue
        if not a.pilot and set(kn) != set(ko):
            rep["problems"].append(f"{srec['shard']}: key sets differ (new {len(kn)}, old {len(ko)})")
        io = np.array([idx_old[k] for k in kn])
        chunk_new, _ = chunk_of({k: an[k][sel] for k in ("ci", "t0")}, a.batch)
        chunk_old_all, _ = chunk_of(ao, a.batch)
        chunk_old = chunk_old_all[io]
        neq_any = np.zeros(len(kn), bool)
        fields = {}
        for f in DG.RECORD_FIELDS:
            xn, xo = an[f][sel], ao[f][io]
            rb_n = xn.reshape(len(kn), -1).view(np.uint8) if xn.ndim > 1 else xn.reshape(-1, 1).view(np.uint8)
            rb_o = xo.reshape(len(kn), -1).view(np.uint8) if xo.ndim > 1 else xo.reshape(-1, 1).view(np.uint8)
            ne = (rb_n != rb_o).any(axis=1)
            neq_any |= ne
            d = np.abs(xn.astype(np.float64) - xo.astype(np.float64))
            d = d[np.isfinite(d)]
            fields[f] = {"rows_not_bitwise_equal": int(ne.sum()), "max_abs_diff": float(d.max()) if d.size else 0.0}
        srec["fields"] = fields
        srec["rows_compared"] = int(len(kn))
        srec["rows_not_bitwise_equal"] = int(neq_any.sum())
        if a.pilot:
            # a chunk of identical composition: the same windows in the same chunk index in both runs
            same = {}
            _, wins_new = chunk_of({k: an[k][sel] for k in ("ci", "t0")}, a.batch)
            _, wins_old = chunk_of(ao, a.batch)
            for c in sorted(set(chunk_new.tolist())):
                wn = wins_new[c * a.batch:(c + 1) * a.batch]
                wo = wins_old[c * a.batch:(c + 1) * a.batch]
                same[c] = (wn == wo)
            ident = np.array([same[c] for c in chunk_new.tolist()])
            srec["chunks_identical_composition"] = int(sum(same.values()))
            srec["chunks_total"] = len(same)
            srec["rows_in_identical_chunks"] = int(ident.sum())
            srec["rows_not_equal_in_identical_chunks"] = int((neq_any & ident).sum())
            srec["rows_not_equal_in_other_chunks"] = int((neq_any & ~ident).sum())
            if srec["rows_not_equal_in_identical_chunks"]:
                rep["problems"].append(f"{srec['shard']}: {srec['rows_not_equal_in_identical_chunks']} tick-1/2 rows differ in chunks of identical composition")
            if srec["rows_in_identical_chunks"] == 0:
                rep["problems"].append(f"{srec['shard']}: no chunk of identical composition (the check is vacuous)")
        elif srec["rows_not_bitwise_equal"]:
            rep["problems"].append(f"{srec['shard']}: {srec['rows_not_bitwise_equal']} tick-1/2 rows not bitwise equal to lever 3")
        rep["shards"].append(srec)
        del an, ao
    rep["by_tick"] = tick_counts
    for t, c in tick_counts.items():
        n = sum(c.values())
        c["n"] = n
        c["ok_share"] = c["ok"] / n if n else None
    rep["tick3_ok_share"] = win_any3[0] / win_any3[1] if win_any3[1] else None
    rep["pass"] = not rep["problems"]
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("by_tick", "tick3_ok_share", "problems")}))
    print("ZZ DB-REPRO", "PASS" if rep["pass"] else "FAIL")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
