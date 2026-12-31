"""r7_zero_check.py -- the IDENTITY compare of the recov_v1 read.  With T6's banked dumps in the T7 slot the pair T7 - T6 is a pair of identical runs, so EVERY difference cell must read EXACTLY 0.
Walks the result trees (RESULT_AGED.json, RESULT_FRESH_DECIDE.json, RESULT_AGED_DECIDE.json) and, under each pair named *T7_minus_T6*, takes every numeric leaf under the keys D, d_s, per_seed, interval,
A_lo, A_hi, mean, lo, hi (the difference, its per-seed values and its interval ends); each must be == 0.0.  Also requires the read to have actually produced cells (n_checked above a floor,
every named cell present at both ages) so an empty read cannot pass.  The age-cost and beside pairs are not part of the identity claim and are not walked.
RED = any nonzero leaf (the mutant: +1e-9 on one window of the T7 slot must turn the check RED).  Also: the name must not be RECOV-HELPS / RECOV-COST / RECOV-HARMS.
usage: python r7_zero_check.py --aged A --fresh F --aged-decide AD --names N --out OUT.json [--expect red|green]   (rc 0 = the expectation holds)"""
import argparse
import json
import math
import sys

DIFF_KEYS = {"D", "d_s", "per_seed", "interval", "A_lo", "A_hi", "mean", "lo", "hi"}
NAMED_CELLS = ("LONGITUDINAL:speed_mae_mps", "LONGITUDINAL:along_mae_m", "HEADWAY:U", "LATERAL:heading_mae_deg", "LATERAL:yaw_rate_mae_degps", "TACTICAL:ade_tac_m")
MIN_LEAVES = 40
BAD_NAMES = ("RECOV-HELPS", "RECOV-COST", "RECOV-HARMS")


def _leaves(o, path, under_diff, out):
    if isinstance(o, dict):
        for k, v in o.items():
            _leaves(v, f"{path}/{k}", under_diff or k in DIFF_KEYS, out)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            _leaves(v, f"{path}[{i}]", under_diff, out)
    elif under_diff and isinstance(o, (int, float)) and not isinstance(o, bool):
        out.append((path, o))


def _pair_nodes(tree, pairkey):
    """every subtree whose dict key contains `pairkey` (aged_pairs/<pair>, pairs/<pair>, aged_strategic/pairs/<pair>, fresh_strategic/pairs/<pair>, aged/pairs/<A|B key>...), with its path"""
    found = []

    def rec(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                if pairkey in k:
                    found.append((f"{path}/{k}", v))
                else:
                    rec(v, f"{path}/{k}")
        elif isinstance(o, list):
            for i, v in enumerate(o):
                rec(v, f"{path}[{i}]")
    rec(tree, "")
    return found


def _cells(tree, which):
    """{cell: D} the primary pair's named cells carry, per file kind: aged -> aged_pairs[aged:T7_minus_T6]; fresh / aged_decide -> pairs[fresh|aged:T7_minus_T6]"""
    if which == "aged":
        node = (tree.get("aged_pairs") or {}).get("aged:T7_minus_T6") or {}
    else:
        node = (tree.get("pairs") or {}).get("fresh:T7_minus_T6" if which == "fresh" else "aged:T7_minus_T6") or {}
    return {c: v.get("D") for c, v in (node.get("cells") or {}).items() if isinstance(v, dict) and isinstance(v.get("D"), (int, float)) and not isinstance(v.get("D"), bool)}


def _strat_cells(tree, key):
    node = (((tree.get(key) or {}).get("pairs") or {}).get("aged:T7_minus_T6" if key == "aged_strategic" else "fresh:T7_minus_T6") or {})
    return [c.get("D") for c in (node.get("cells") or []) if isinstance(c, dict) and isinstance(c.get("D"), (int, float))]


def check(trees, names=None):
    """trees: {"aged": RESULT_AGED, "fresh": RESULT_FRESH_DECIDE, "aged_decide": RESULT_AGED_DECIDE}.  Returns the record; ALL_ZERO is the verdict of the claim 'every difference reads exactly 0'."""
    rec = {"files": {}, "nonzero": [], "n_checked": 0, "cells_seen": {}}
    for nm, tree in trees.items():
        n_f, nodes = 0, _pair_nodes(tree, "T7_minus_T6")
        nodes += [(p, v) for p, v in _pair_nodes(tree, "T7_RR50E1") if "T6_RR50E1" in p]      # the engine's raw pairs, if keyed by run names
        for path, node in nodes:
            ls = []
            _leaves(node, path, False, ls)
            for p, v in ls:
                n_f += 1
                if not (v == 0.0 and not math.isnan(v)):
                    rec["nonzero"].append({"path": p, "value": v})
        rec["files"][nm] = {"pair_nodes": [p for p, _ in nodes], "n_leaves": n_f}
        rec["n_checked"] += n_f
        rec["cells_seen"][nm] = sorted(_cells(tree, nm))
    missing = [f"{nm}:{c}" for nm in ("aged", "fresh", "aged_decide") if nm in trees for c in NAMED_CELLS if c not in rec["cells_seen"].get(nm, [])]
    if "aged" in trees:
        for key in ("aged_strategic", "fresh_strategic"):
            sc = _strat_cells(trees["aged"], key)
            rec["cells_seen"][key] = len(sc)
            if len(sc) != 3:
                missing.append(f"aged:{key}: {len(sc)} of 3 arcs")
    rec["missing_cells"] = missing
    rec["n_nonzero"] = len(rec["nonzero"])
    rec["nonzero"] = rec["nonzero"][:60]
    rec["ALL_ZERO"] = bool(rec["n_nonzero"] == 0 and rec["n_checked"] >= MIN_LEAVES and not missing)
    if names is not None:
        rec["name"] = names.get("name")
        rec["name_ok"] = names.get("name") not in BAD_NAMES
    else:
        rec["name"], rec["name_ok"] = None, True
    rec["GREEN"] = bool(rec["ALL_ZERO"] and rec["name_ok"])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aged", required=True)
    ap.add_argument("--fresh")
    ap.add_argument("--aged-decide")
    ap.add_argument("--names")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", choices=("green", "red"), default="green")
    a = ap.parse_args()
    ld = lambda p: json.load(open(p, encoding="utf-8"))
    trees = {"aged": ld(a.aged)}
    if a.fresh:
        trees["fresh"] = ld(a.fresh)
    if a.aged_decide:
        trees["aged_decide"] = ld(a.aged_decide)
    rec = check(trees, ld(a.names) if a.names else None)
    rec["expect"] = a.expect
    rec["EXPECTATION_HOLDS"] = rec["GREEN"] if a.expect == "green" else (not rec["ALL_ZERO"])
    json.dump(rec, open(a.out, "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps({k: rec[k] for k in ("ALL_ZERO", "n_checked", "n_nonzero", "missing_cells", "name", "GREEN", "expect", "EXPECTATION_HOLDS")}))
    return 0 if rec["EXPECTATION_HOLDS"] else 1


if __name__ == "__main__":
    sys.exit(main())
