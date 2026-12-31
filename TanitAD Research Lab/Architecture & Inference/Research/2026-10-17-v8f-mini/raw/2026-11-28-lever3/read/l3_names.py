"""l3_names.py -- applies the names of card PREREG_V8F_LEVER3_V2 section 6 to the read's result files, mechanically (card Amendment 5;
written 2026-11-30 before any rollout of the four arms).  Pure: it reads three JSON files and decides nothing the read did not measure.

Inputs (all A minus B with A = D9K, B = D3K; cell verdicts are rh_read.cell_verdict, families rh_read.family_of, both as the read wrote them):
  --aged   RESULT_AGED.json           l3_aged.aged_read: the AGED pair through the note-N4 engine (own-start handling of the pre-rolled runs),
                                      with its STRATEGIC family, and (Amendment 5) the FRESH STRATEGIC family on all of eval-141
  --fresh  RESULT_FRESH_DECIDE.json   l3_read.decide on the frozen readers' fresh read: LONGITUDINAL (with HEADWAY:U), LATERAL, TACTICAL
  --aged-frozen RESULT_AGED_DECIDE.json  (beside, names nothing) the frozen readers' aged read without the own-start handling

Rules, as section 6 states them, with the readings Amendment 5 commits before data:
  primary   = aged pair, cell TACTICAL:ade_tac_m (tactical track error).
  BETTER/WORSE/NOT-SEPARATED of the primary come from the cell verdict: interval below 0, both seeds below 0 and |D| > floor (= spread of D3K
            over the two seeds) for BETTER; the mirror for WORSE.
  "a family WORSE" = a family verdict WORSE at either age, over LONGITUDINAL, LATERAL, TACTICAL and STRATEGIC.  A family verdict MIXED holds a
            WORSE cell and a BETTER cell; it is not WORSE by family_of, and the output lists it under `mixed` so the report shows it.
  "U HIGHER" = the HEADWAY:U cell verdict WORSE (A - B > 0 separated: D9K has the larger U) at either age.
  LEVER3-LONGER-B-HELPS  primary BETTER, no family WORSE fresh or aged, U not HIGHER at either age, and every family computable at both ages
  LEVER3-COST            primary BETTER, and a family WORSE or U HIGHER
  LEVER3-NO-GAIN         primary NOT-SEPARATED
  no name                primary WORSE (section 6 has no name for it), or primary NOT-COMPUTABLE, or HELPS blocked only by a family that is
                         NOT-COMPUTABLE (it cannot be shown "not WORSE"), or a control of the read failed.  The output says which.
  LEVER3-BLOCKED belongs to the build (controls, GPU smoke), not to this read.
usage: python l3_names.py --aged A.json --fresh F.json [--aged-frozen AF.json] --out NAMES.json"""
import argparse
import json
import sys

PRIMARY_PAIR = {"aged": "aged:D9K_minus_D3K", "fresh": "fresh:D9K_minus_D3K"}
PRIMARY_CELL = "TACTICAL:ade_tac_m"
FAMILIES = ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC")


def families_at(age, aged, fresh):
    """{family: verdict} of D9K - D3K at one age, STRATEGIC included"""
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


def name(aged, fresh, aged_frozen=None):
    out = {"card": "PREREG_V8F_LEVER3_V2 section 6, readings of Amendment 5", "pair": "D9K minus D3K", "controls_pass": bool(aged.get("ALL_CONTROLS_PASS") is True)}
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
    if not out["controls_pass"]:
        out["name"], out["why"] = None, "a control of the read failed (RESULT_AGED.json ALL_CONTROLS_PASS is not true)"
    elif v == "NOT-SEPARATED":
        out["name"], out["why"] = "LEVER3-NO-GAIN", "aged tactical track error not separated"
    elif v == "BETTER" and (worse or u_hi):
        out["name"], out["why"] = "LEVER3-COST", "aged tactical better, with " + ", ".join([f"family WORSE {w}" for w in worse] + [f"U HIGHER {a}" for a in u_hi])
    elif v == "BETTER" and notc:
        out["name"], out["why"] = None, "aged tactical better, but these families are NOT-COMPUTABLE, so 'no family WORSE' cannot be shown: " + ", ".join(notc)
    elif v == "BETTER":
        out["name"], out["why"] = "LEVER3-LONGER-B-HELPS", "aged tactical better; no family WORSE at either age; U not higher at either age"
    elif v == "WORSE":
        out["name"], out["why"] = None, "aged tactical track error WORSE: section 6 has no name for it; reported as measured"
    else:
        out["name"], out["why"] = None, f"primary cell {v}"
    out["straddles_floor"] = bool(prim.get("straddles_floor"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aged", required=True)
    ap.add_argument("--fresh", required=True)
    ap.add_argument("--aged-frozen")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ld = lambda p: json.load(open(p, encoding="utf-8"))
    res = name(ld(a.aged), ld(a.fresh), ld(a.aged_frozen) if a.aged_frozen else None)
    json.dump(res, open(a.out, "w", encoding="utf-8", newline="\n"), indent=1)
    print("NAME", res["name"], "|", res["why"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
