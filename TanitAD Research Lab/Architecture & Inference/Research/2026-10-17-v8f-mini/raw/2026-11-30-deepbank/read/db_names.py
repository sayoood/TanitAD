"""db_names.py (copy of lever 3's l3_names.py; diffs: arm names D9K->T6, card names DEEPBANK-*, HARMS and BLOCKED added, `beside` block, --blocked-reason) -- applies the names of card PREREG_V8F_DEEPBANK_DRAFT section 6 to the read's result files, mechanically (card Amendment 5;
written 2026-11-30 before any rollout of the four arms).  Pure: it reads three JSON files and decides nothing the read did not measure.

Inputs (all A minus B with A = T6, B = D3K; cell verdicts are rh_read.cell_verdict, families rh_read.family_of, both as the read wrote them):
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
  "U HIGHER" = the HEADWAY:U cell verdict WORSE (A - B > 0 separated: T6 has the larger U) at either age.
  DEEPBANK-HELPS  primary BETTER, no family WORSE fresh or aged, U not HIGHER at either age, and every family computable at both ages
  DEEPBANK-COST            primary BETTER, and a family WORSE or U HIGHER
  DEEPBANK-NO-GAIN         primary NOT-SEPARATED
  no name                primary WORSE (section 6 has no name for it), or primary NOT-COMPUTABLE, or HELPS blocked only by a family that is
                         NOT-COMPUTABLE (it cannot be shown "not WORSE"), or a control of the read failed.  The output says which.
  DEEPBANK-HARMS  primary WORSE (lever 3 had no name for it)
  DEEPBANK-BLOCKED a control failed: --blocked-reason (card section 4), or the read's own controls (ALL_CONTROLS_PASS not true)
usage: python l3_names.py --aged A.json --fresh F.json [--aged-frozen AF.json] --out NAMES.json"""
import argparse
import json
import sys

PRIMARY_PAIR = {"aged": "aged:T6_minus_D3K", "fresh": "fresh:T6_minus_D3K"}
PRIMARY_CELL = "TACTICAL:ade_tac_m"
FAMILIES = ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC")


def families_at(age, aged, fresh):
    """{family: verdict} of T6 - D3K at one age, STRATEGIC included"""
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


def name(aged, fresh, aged_frozen=None, blocked_reason=None):
    out = {"card": "PREREG_V8F_DEEPBANK_DRAFT section 6 (mechanics of lever 3 section 6 / Amendment 5)", "pair": "T6 minus D3K", "controls_pass": bool(aged.get("ALL_CONTROLS_PASS") is True)}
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
        out["name"], out["why"] = "DEEPBANK-BLOCKED", "build/arm control failed: " + blocked_reason
    elif not out["controls_pass"]:
        out["name"], out["why"] = "DEEPBANK-BLOCKED", "a control of the read failed (RESULT_AGED.json ALL_CONTROLS_PASS is not true); read-control failure, the MM confirms before reporting"
    elif v == "NOT-SEPARATED":
        out["name"], out["why"] = "DEEPBANK-NO-GAIN", "aged tactical track error not separated"
    elif v == "BETTER" and (worse or u_hi):
        out["name"], out["why"] = "DEEPBANK-COST", "aged tactical better, with " + ", ".join([f"family WORSE {w}" for w in worse] + [f"U HIGHER {a}" for a in u_hi])
    elif v == "BETTER" and notc:
        out["name"], out["why"] = None, "aged tactical better, but these families are NOT-COMPUTABLE, so 'no family WORSE' cannot be shown: " + ", ".join(notc)
    elif v == "BETTER":
        out["name"], out["why"] = "DEEPBANK-HELPS", "aged tactical better; no family WORSE at either age; U not higher at either age"
    elif v == "WORSE":
        out["name"], out["why"] = "DEEPBANK-HARMS", "aged tactical track error WORSE (6-s states hurt at this share; localise with the beside cells)"
    else:
        out["name"], out["why"] = None, f"primary cell {v}"
    # beside, names nothing: T6 - D9K aged, each arm's age cost (aged - fresh) on tactical track error
    ap_ = aged.get("aged_pairs") or {}
    out["beside"] = {"aged:T6_minus_D9K": ((ap_.get("aged:T6_minus_D9K") or {}).get("cells") or {}).get(PRIMARY_CELL),
                     "agecost": {k: (((aged.get("agecost_pairs") or {}).get("agecost:" + k) or {}).get("cells") or {}).get(PRIMARY_CELL) for k in ("T6", "D3K", "D9K")},
                     "note": "names nothing"}
    out["straddles_floor"] = bool(prim.get("straddles_floor"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aged", required=True)
    ap.add_argument("--fresh", required=True)
    ap.add_argument("--aged-frozen")
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocked-reason", help="a build/arm control failure of card section 4 (coverage under 0.5, k-bank-repro, k-reach, gate check) -> DEEPBANK-BLOCKED")
    a = ap.parse_args()
    ld = lambda p: json.load(open(p, encoding="utf-8"))
    res = name(ld(a.aged), ld(a.fresh), ld(a.aged_frozen) if a.aged_frozen else None, a.blocked_reason)
    json.dump(res, open(a.out, "w", encoding="utf-8", newline="\n"), indent=1)
    print("NAME", res["name"], "|", res["why"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
