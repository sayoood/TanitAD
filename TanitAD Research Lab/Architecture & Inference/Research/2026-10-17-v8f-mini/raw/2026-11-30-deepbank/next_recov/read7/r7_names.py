"""r7_names.py (port of deepbank/read/db_names.py; diffs: arm names T6->T7 / D3K->T6, card names RECOV-*, the pair is T7 minus T6, `beside` carries T7-D3K, the three age costs and the two
beside cells of the card) -- applies the names of card PREREG_RECOV_V1 "Names" to the read's result files, MECHANICALLY.  Pure: reads JSON files, decides nothing the read did not measure.

Inputs (A minus B with A = T7, B = T6; cell verdicts are rh_read.cell_verdict, families rh_read.family_of, both as the read wrote them):
  --aged   RESULT_AGED.json           r7_aged.aged_read: the AGED pair through the note-N4 engine, with its STRATEGIC family and the FRESH STRATEGIC family on all of eval-141
  --fresh  RESULT_FRESH_DECIDE.json   the frozen readers' fresh read: LONGITUDINAL (with HEADWAY:U), LATERAL, TACTICAL
  --aged-frozen RESULT_AGED_DECIDE.json  (beside, names nothing) the frozen readers' aged read without the own-start handling
  --beside-cells BESIDE_CELLS.json    (beside, names nothing) carried offset at t0 T7 vs T6, pose-only ADE of T7 next to T6's 8.25 m
Card table, with the readings the DEEPBANK card's Amendment 5 committed before data (same code path):
  primary   = aged pair, cell TACTICAL:ade_tac_m.  BETTER = interval below 0, both seeds below 0, |D| > F (spread of T6 over seeds); WORSE = the mirror; else NOT-SEPARATED.
  "a family WORSE" = a family verdict WORSE at either age over LONGITUDINAL, LATERAL, TACTICAL, STRATEGIC (MIXED is listed under `mixed`, not counted).
  "U higher" = the HEADWAY:U cell verdict WORSE at either age.
  RECOV-HELPS      primary BETTER, no family WORSE on either grid, U not higher, every family computable on both grids
  RECOV-COST       primary BETTER, and a family WORSE or U higher
  RECOV-NO-GAIN    primary NOT-SEPARATED
  RECOV-HARMS      primary WORSE
  BLOCKED          a control failed (--blocked-reason, or ALL_CONTROLS_PASS not true)
  no name          primary NOT-COMPUTABLE, or HELPS blocked only by a NOT-COMPUTABLE family (the output says which)
usage: python r7_names.py --aged A.json --fresh F.json [--aged-frozen AF.json] [--beside-cells B.json] --out NAMES.json"""
import argparse
import json
import sys

PRIMARY_PAIR = {"aged": "aged:T7_minus_T6", "fresh": "fresh:T7_minus_T6"}
PRIMARY_CELL = "TACTICAL:ade_tac_m"
FAMILIES = ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC")


def families_at(age, aged, fresh):
    """{family: verdict} of T7 - T6 at one age, STRATEGIC included"""
    if age == "aged":
        pr = (aged.get("aged_pairs") or {}).get(PRIMARY_PAIR["aged"])
        f = dict(pr["families"]) if pr else {}
    else:
        pr = (fresh.get("pairs") or {}).get(PRIMARY_PAIR["fresh"])
        f = dict(pr["families"]) if pr else {}
        fs = aged.get("fresh_strategic_families") or {}
        f["STRATEGIC"] = fs.get(PRIMARY_PAIR["fresh"], "NOT-COMPUTABLE")
    return {k: f.get(k, "NOT-COMPUTABLE") for k in FAMILIES}


def u_at(age, aged, fresh):
    if age == "aged":
        pr = (aged.get("aged_pairs") or {}).get(PRIMARY_PAIR["aged"])
    else:
        pr = (fresh.get("pairs") or {}).get(PRIMARY_PAIR["fresh"])
    return ((pr or {}).get("cells") or {}).get("HEADWAY:U") or {"verdict": "NOT-COMPUTABLE"}


def name(aged, fresh, aged_frozen=None, blocked_reason=None, beside_cells=None):
    out = {"card": "PREREG_RECOV_V1 (Read, Names; mechanics of PREREG_V8F_DEEPBANK)", "pair": "T7 minus T6", "controls_pass": bool(aged.get("ALL_CONTROLS_PASS") is True)}
    pr = (aged.get("aged_pairs") or {}).get(PRIMARY_PAIR["aged"])
    prim = ((pr or {}).get("cells") or {}).get(PRIMARY_CELL) or {"verdict": "NOT-COMPUTABLE"}
    out["primary"] = {"pair": PRIMARY_PAIR["aged"], "cell": PRIMARY_CELL, "read": prim}
    fam = {age: families_at(age, aged, fresh) for age in ("aged", "fresh")}
    u = {age: u_at(age, aged, fresh) for age in ("aged", "fresh")}
    out["families"], out["U"] = fam, {k: v.get("verdict") for k, v in u.items()}
    worse = [f"{age}:{f}" for age in fam for f, v in fam[age].items() if v == "WORSE"]
    mixed = [f"{age}:{f}" for age in fam for f, v in fam[age].items() if v == "MIXED"]
    notc = [f"{age}:{f}" for age in fam for f, v in fam[age].items() if v == "NOT-COMPUTABLE"]
    u_hi = [age for age, v in u.items() if v.get("verdict") == "WORSE"]
    out.update(worse_families=worse, mixed=mixed, not_computable=notc, u_higher=u_hi)
    if aged_frozen is not None:
        b = ((aged_frozen.get("pairs") or {}).get(PRIMARY_PAIR["aged"]) or {}).get("cells", {}).get(PRIMARY_CELL)
        out["beside_aged_frozen_readers"] = {"read": b, "agrees_with_primary": None if b is None else b.get("verdict") == prim.get("verdict"),
                                             "note": "the frozen readers without the own-start handling of the pre-rolled runs; names nothing"}
    v = prim.get("verdict")
    if blocked_reason:
        out["name"], out["why"] = "BLOCKED", "a control failed: " + blocked_reason
    elif not out["controls_pass"]:
        out["name"], out["why"] = "BLOCKED", "a control of the read failed (RESULT_AGED.json ALL_CONTROLS_PASS is not true); read-control failure, the MM confirms before reporting"
    elif v == "NOT-SEPARATED":
        out["name"], out["why"] = "RECOV-NO-GAIN", "aged tactical track error not separated"
    elif v == "BETTER" and (worse or u_hi):
        out["name"], out["why"] = "RECOV-COST", "aged tactical better, with " + ", ".join([f"family WORSE {w}" for w in worse] + [f"U HIGHER {a}" for a in u_hi])
    elif v == "BETTER" and notc:
        out["name"], out["why"] = None, "aged tactical better, but these families are NOT-COMPUTABLE, so 'no family WORSE' cannot be shown: " + ", ".join(notc)
    elif v == "BETTER":
        out["name"], out["why"] = "RECOV-HELPS", "aged tactical better; no family WORSE at either age; U not higher at either age"
    elif v == "WORSE":
        out["name"], out["why"] = "RECOV-HARMS", "aged tactical track error WORSE (the label is not adopted; localise with the beside cells)"
    else:
        out["name"], out["why"] = None, f"primary cell {v}"
    ap_ = aged.get("aged_pairs") or {}
    out["beside"] = {"aged:T7_minus_D3K": ((ap_.get("aged:T7_minus_D3K") or {}).get("cells") or {}).get(PRIMARY_CELL),
                     "agecost": {k: (((aged.get("agecost_pairs") or {}).get("agecost:" + k) or {}).get("cells") or {}).get(PRIMARY_CELL) for k in ("T7", "T6", "D3K")},
                     "carried_offset_and_pose_only_ade": beside_cells,
                     "note": "names nothing"}
    out["straddles_floor"] = bool(prim.get("straddles_floor"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aged", required=True)
    ap.add_argument("--fresh", required=True)
    ap.add_argument("--aged-frozen")
    ap.add_argument("--beside-cells")
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocked-reason", help="a control failure of the card (identity, mutant, tests, reuse premise, read controls) -> BLOCKED")
    a = ap.parse_args()
    ld = lambda p: json.load(open(p, encoding="utf-8"))
    res = name(ld(a.aged), ld(a.fresh), ld(a.aged_frozen) if a.aged_frozen else None, a.blocked_reason, ld(a.beside_cells) if a.beside_cells else None)
    json.dump(res, open(a.out, "w", encoding="utf-8", newline="\n"), indent=1)
    print("NAME", res["name"], "|", res["why"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
