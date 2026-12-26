"""combine_debiasclose.py -- card PREREG_V8F_PROOF_ADD159 (DEBIASCLOSE10K), section 4: the name and the committed consequence from DX (grid141 read) and DX-P30
(age read); the reader-run floor RV and RB beside; control d0 (DO, both settings, equals row 220's HV headway cells exactly). Refuses a name when any read's
controls did not all pass or d0 fails. Tier T1-kin/hb0.2; never driving performance.
  python -I -B combine_debiasclose.py --grid READ_GRID.json --p30-dx R.json --p30-rv R.json --p30-rb R.json --p30-do R.json --hk-result HEADCONST10K_RESULT.json --out OUT.json"""
import argparse
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "hc"))
import hc_common as HC  # noqa: E402

CONS = {
    "DEBIASCLOSE10K-ADOPT": "section 1 of the specification takes the debiased head (the head-mean closing minus B = -0.413 m/s, HB_TABLE.npz) as the closing input of the reader form, in place of the head (through the coordinating session)",
    "DEBIASCLOSE10K-WORSE": "section 1 keeps the head; the debiased head costs safety under the other reader training run; next lever: B estimated per reader on held-out frames, its own card",
    "DEBIASCLOSE10K-NOT-REPLICATED": "section 1 keeps the head; row 220's F gain did not carry across reader training runs; next lever: to the coordinating session with the measured F of both readers",
}
FAMS = ("LONGITUDINAL", "LATERAL", "TACTICAL", "STRATEGIC")
BESIDE = ("RV", "RB")


def words(blk):
    return {k: HC.u_word(blk["headway"][k]) for k in ("U", "C", "F")}


def worse(blk):
    return [f for f in FAMS if blk["families"][f] == "WORSE"]


def name_of(dx, dxp):
    w, pw = words(dx), words(dxp)
    if "HIGHER" in (w["U"], w["C"], pw["U"], pw["C"]) or worse(dx) or worse(dxp):
        nm = "DEBIASCLOSE10K-WORSE"
    elif w["F"] == "LOWER" and pw["F"] != "HIGHER":
        nm = "DEBIASCLOSE10K-ADOPT"
    else:
        nm = "DEBIASCLOSE10K-NOT-REPLICATED"
    return nm, {"grid141": w, "P30": pw}


def separated(blk):
    """count of separated cells (headway words not NOT-SEPARATED, family-cell verdicts outside OPEN) over all cells of one pair block."""
    hw = [k for k in ("U", "C", "F") if HC.u_word(blk["headway"][k]) != "NOT-SEPARATED"]
    fc = [k for k, v in blk.get("family_cells", {}).items() if v.get("verdict") != "OPEN"]
    return {"headway": hw, "family_cells": fc, "n_separated": len(hw) + len(fc), "n_cells": 3 + len(blk.get("family_cells", {}))}


def d0(g_do, p_do, hk):
    hv = (hk or {}).get("beside", {}).get("HV", {})
    a = g_do["headway"] == hv.get("grid141_headway")
    b = p_do["headway"] == hv.get("P30_headway")
    return {"grid141_equal": bool(a), "P30_equal": bool(b), "PASS": bool(a and b)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    for k in ("dx", "rv", "rb", "do"):
        ap.add_argument("--p30-" + k, required=True)
    ap.add_argument("--hk-result", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    g = HC.jl(a.grid)
    ps = {k: HC.jl(getattr(a, "p30_" + k.lower())) for k in ("DX", "RV", "RB", "DO")}
    if not (g and g.get("controls_all_pass") is True and all(p and p.get("controls_all_pass") is True for p in ps.values())):
        raise SystemExit("REFUSED: a read whose controls did not all pass has no name")
    c0 = d0(g["pairs"]["DO"], ps["DO"]["pair"], HC.jl(a.hk_result))
    if not c0["PASS"]:
        raise SystemExit("REFUSED: control d0 failed %s" % json.dumps(c0))
    nm, w = name_of(g["pairs"]["DX"], ps["DX"]["pair"])
    fam = {k: {"grid141_WORSE": g["checks"][k]["families_WORSE"], "P30_WORSE": ps[k]["checks"]["families_WORSE"],
               "grid141_BETTER": g["checks"][k]["families_BETTER"], "P30_BETTER": ps[k]["checks"]["families_BETTER"]} for k in ("DX",) + BESIDE}
    floor = {k: {"words": {"grid141": words(g["pairs"][k]), "P30": words(ps[k]["pair"])}, "grid141_headway": g["pairs"][k]["headway"], "P30_headway": ps[k]["pair"]["headway"],
                 "separated": {"grid141": separated(g["pairs"][k]), "P30": separated(ps[k]["pair"])}} for k in BESIDE}
    res = {"card": "PREREG_V8F_PROOF_ADD159",
           "tier": "T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance",
           "estimator": "paired episode-cluster bootstrap pooled over the three model seeds; it answers another draw of episodes; the replicate axis is the reader training run",
           "name": nm, "words": w, "consequence": CONS[nm], "d0": c0, "families": fam,
           "DX": {"grid141_headway": g["pairs"]["DX"]["headway"], "P30_headway": ps["DX"]["pair"]["headway"],
                  "separated": {"grid141": separated(g["pairs"]["DX"]), "P30": separated(ps["DX"]["pair"])}},
           "reader_run_floor": floor}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, io.open(a.out, "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
