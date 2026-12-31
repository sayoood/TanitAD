"""assemble_a183.py -- ADD183 (+AM1): joins the four-family cells (read_acfam_a183.py), the headway cells U, C, F (headway_read_r2.py) and the floor CTLb - CTL, applies the card's names WORD FOR WORD
and writes RESULT_A183.json + VERDICT_A183.md. Moves nothing: no bar, floor or name is edited here.

The rules (PREREG_V8F_PROOF_ADD183.md section 5, with CTL replaced by CTLr per AM1 section 3; pooled over the two bases):
  INTW-HELPS   : U (unsafe rate) or C (contact rate) separated BETTER for INT - CTLr, by more than the floor's |CTLb - CTL| (|D| > |floor D| on that cell), AND no cell of the four families separated worse
                (lower bound above 0 on an error cell)
  INTW-NO-COST : no family cell separated worse, and neither U nor C separated better beyond the floor
  INTW-COSTS   : any family cell separated worse; every such cell is listed
Decisions the card did not fix (stated, and reported with their effect on the name):
  D1 the headway cells U, C and F are error cells of the LONGITUDINAL family (distance keeping), so a headway cell whose lower bound is above 0 counts as a family cell separated worse;
     the name is also computed with the headway cells EXCLUDED from the worse test (name_if_headway_not_in_worse_test) so the coordinator can see whether D1 matters.
  D2 "separated better" = upper bound below 0 (lower is better on U and C); "separated worse" = lower bound above 0.
  D3 a cell with no floor value (floor not read) cannot be "beyond the floor": it never supports INTW-HELPS, and the gap is listed.
  D4 the controls gate (q3, strategic and headway engine controls ALL_PASS; both eval caches pass the identity check) must hold, otherwise the name is INTW-INVALID and the cell tables are still written.
Inputs (defaults under C:/Users/Admin/v8proof_reads_a183):  fam/read/acfam/READ_ACFAM_A183.json, fam/read/hw/RESULT_HEADWAY.json (pairs AC_INTW:AC_CTLrW, AC_INTW:AC_INT, AC_CTLrW:AC_CTLr, AC_INTW:AC_CTLr),
fam/read/hw_floor2/RESULT_HEADWAY.json (pair AC_CTLb:AC_CTL), fam/pull/cache_E0.ADD176_EVAL_CACHE.json and cache_E1_s0.ADD176_EVAL_CACHE.json (identity files fetched back from box 2).
"""
import io, json, os, sys
R = os.environ.get("A183_READS", "C:/Users/Admin/v8proof_reads_a183")
HWCELLS = ("U", "C", "F")
HW_PAIR = {"INTW-CTLrW": "AC_INTW_minus_AC_CTLrW", "INTW-INT": "AC_INTW_minus_AC_INT", "CTLrW-CTLr": "AC_CTLrW_minus_AC_CTLr", "INTW-CTLr": "AC_INTW_minus_AC_CTLr"}


def hwcells(src, tag):
    c = src["pairs"][tag]["cells"]
    return {k: {"D": c[k]["D"], "interval": [c[k]["A_lo"], c[k]["A_hi"]], "module_verdict": c[k]["verdict"]} for k in HWCELLS}


def classify(cells, floor_D):
    """cells {name: {D, interval}}, floor_D {name: floor D or None} -> {name: {worse, better, beyond_floor}}"""
    out = {}
    for k, c in cells.items():
        lo, hi = c["interval"]
        f = floor_D.get(k)
        worse = bool(lo is not None and lo > 0); better = bool(hi is not None and hi < 0)
        out[k] = {"D": c["D"], "interval": c["interval"], "separated_worse": worse, "separated_better": better, "floor_D": f,
                  "beyond_floor": None if f is None else bool(abs(c["D"]) > abs(f))}
    return out


def name_card(fam_cls, hw_cls, controls_ok):
    """The card's three names. fam_cls: family cells (q3 + strategic) of the primary pair; hw_cls: headway cells U, C, F of the primary pair. -> dict"""
    worse_fam = sorted(k for k, c in fam_cls.items() if c["separated_worse"])
    worse_hw = sorted("HEADWAY:" + k for k, c in hw_cls.items() if c["separated_worse"])
    helps_cells = sorted("HEADWAY:" + k for k in ("U", "C") if hw_cls[k]["separated_better"] and hw_cls[k]["beyond_floor"] is True)
    better_not_beyond = sorted("HEADWAY:" + k for k in ("U", "C") if hw_cls[k]["separated_better"] and hw_cls[k]["beyond_floor"] is not True)

    def nm(worse):
        if worse:
            return "INTW-COSTS"
        return "INTW-HELPS" if helps_cells else "INTW-NO-COST"
    name = nm(worse_fam + worse_hw)
    return {"name": name if controls_ok else "INTW-INVALID", "name_if_controls_ok": name, "controls_ok": controls_ok,
            "separated_worse_cells": worse_fam + worse_hw, "separated_worse_family_cells": worse_fam, "separated_worse_headway_cells": worse_hw,
            "U_or_C_separated_better_beyond_floor": helps_cells, "U_or_C_separated_better_but_not_beyond_floor": better_not_beyond,
            "name_if_headway_not_in_worse_test": nm(worse_fam)}


def eval_cache_ok(path, enc):
    sys.path.insert(0, os.environ.get("ACFAM_KIT", "F:/TanitAD-scratch/v8proof/rhacc10k/kit")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import box2_a183_queue as A
    d = json.load(io.open(path, encoding="utf-8"))
    p = []
    if d.get("arm") != enc: p.append("arm %s != %s" % (d.get("arm"), enc))
    if d.get("lora_sha256") != (A.LORA_SHA if enc == "E1_s0" else None): p.append("lora sha")
    if d.get("fails") or d.get("n_ok") != 141 or d.get("c5_every_field_but_pool4x10_identical") is not True: p.append("clips/c5")
    rl2 = (d.get("pool4x10_vs_source") or {}).get("rel_l2")
    if rl2 is None or (enc == "E0" and not rl2 <= A.E0_MAX_REL_L2) or (enc != "E0" and not rl2 >= A.E1_MIN_REL_L2): p.append("pool distance %s" % rl2)
    return {"ok": not p, "problems": p, "rel_l2_vs_source": rl2, "exact": (d.get("pool4x10_vs_source") or {}).get("exact"), "file": path}


def build(fam, hw, hwf, caches):
    fc = fam["pairs"]
    floor_fam = {k: (c.get("floor_CTLb_minus_CTL") or {}).get("D") for k, c in fc["INTW-CTLrW"]["cells"].items()}
    floor_hw = {k: hwcells(hwf, "AC_CTLb_minus_AC_CTL")[k]["D"] for k in HWCELLS}
    ctl_ok = bool(((fam.get("q3_engine") or {}).get("controls") or {}).get("ALL_PASS")) and bool((fam.get("strategic_engine") or {}).get("ALL_PASS")) and bool(hw["controls"]["ALL_PASS"]) \
        and all(v["ok"] for v in caches.values())
    out = {"tier": "T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged frames; the lead does not react): diagnostic, never driving performance", "evidence": "MEASURED (ours)",
           "B": 2000, "estimator": "paired episode-cluster bootstrap pooled over the two bases (RH_s0, RH_s1), B 2,000, rng 0; family cells two-level (seeds = bases, then episodes)",
           "controls": {"q3_engine_all_pass": ((fam.get("q3_engine") or {}).get("controls") or {}).get("ALL_PASS"), "strategic_all_pass": (fam.get("strategic_engine") or {}).get("ALL_PASS"),
                        "headway_all_pass": hw["controls"]["ALL_PASS"], "eval_caches": caches, "ALL": ctl_ok},
           "pairs": {}, "gaps": list(fam.get("gaps", []))}
    for nm, tag in HW_PAIR.items():
        fam_cls = classify({k: {"D": c["D"], "interval": c["interval"]} for k, c in fc[nm]["cells"].items()}, floor_fam)
        hw_cls = classify(hwcells(hw, tag), floor_hw)
        out["pairs"][nm] = {"family_cells": fam_cls, "headway_cells": hw_cls, "role": "PRIMARY" if nm == "INTW-CTLrW" else "beside (decides nothing)"}
        if nm == "INTW-CTLrW":
            out["name"] = name_card(fam_cls, hw_cls, ctl_ok)
        else:
            out["pairs"][nm]["separated_worse"] = sorted([k for k, c in fam_cls.items() if c["separated_worse"]] + ["HEADWAY:" + k for k, c in hw_cls.items() if c["separated_worse"]])
            out["pairs"][nm]["separated_better"] = sorted([k for k, c in fam_cls.items() if c["separated_better"]] + ["HEADWAY:" + k for k, c in hw_cls.items() if c["separated_better"]])
    missing_floor = sorted(k for k, v in {**floor_fam, **{"HEADWAY:" + k: v for k, v in floor_hw.items()}}.items() if v is None)
    if missing_floor:
        out["gaps"].append("D3: no floor value for cells %s (never 'beyond the floor')" % missing_floor)
    out["gaps"].append("mechanism read (T0, ADD155 A1 probe of the lead gap at L2/L3, INT vs CTLr, 30-60 m bin; names nothing) is NOT in this assemble")
    out["floor"] = {"family": floor_fam, "headway": floor_hw, "pair": "CTLb - CTL, base RH_s0, seed 0 (ADD156 banked dumps)"}
    return out


def md(res):
    n = res["name"]
    L = ["# VERDICT_A183 -- ADD183 (INTW vs CTLrW (both with the adapter warm-up))", "", "TIER: " + res["tier"], "", "Estimator: " + res["estimator"], "",
         "## Name: **%s**" % n["name"], "",
         "* controls all pass: %s (q3 %s, strategic %s, headway %s, eval caches %s)" % (res["controls"]["ALL"], res["controls"]["q3_engine_all_pass"], res["controls"]["strategic_all_pass"], res["controls"]["headway_all_pass"], {k: v["ok"] for k, v in res["controls"]["eval_caches"].items()}),
         "* family or headway cells separated worse (INTW - CTLrW): %s" % (", ".join(n["separated_worse_cells"]) or "none"),
         "* U or C separated better beyond the floor: %s; separated better but not beyond the floor: %s" % (", ".join(n["U_or_C_separated_better_beyond_floor"]) or "none", ", ".join(n["U_or_C_separated_better_but_not_beyond_floor"]) or "none"),
         "* name if the headway cells are NOT part of the worse test (decision D1): %s" % n["name_if_headway_not_in_worse_test"], ""]
    for nm, p in res["pairs"].items():
        L += ["## %s (%s)" % (nm, p["role"]), "", "| cell | D | interval | worse | better | floor D | beyond floor |", "|---|---|---|---|---|---|---|"]
        for grp, pre in (("family_cells", ""), ("headway_cells", "HEADWAY:")):
            for k, c in p[grp].items():
                f = c["floor_D"]
                L.append("| %s%s | %+.4f | [%+.4f, %+.4f] | %s | %s | %s | %s |" % (pre, k, c["D"], c["interval"][0], c["interval"][1], "YES" if c["separated_worse"] else "", "YES" if c["separated_better"] else "", "n/a" if f is None else "%+.4f" % f, "" if c["beyond_floor"] is None else ("YES" if c["beyond_floor"] else "no")))
        L.append("")
    L += ["## Gaps and decisions"] + ["* " + g for g in res["gaps"]]
    return "\n".join(L) + "\n"


def main(argv=None):
    ld = lambda p: json.load(io.open(p, encoding="utf-8"))
    fam = ld(R + "/fam/read/acfam/READ_ACFAM_A183.json"); hw = ld(R + "/fam/read/hw/RESULT_HEADWAY.json"); hwf = ld(R + "/fam/read/hw_floor2/RESULT_HEADWAY.json")
    caches = {e: eval_cache_ok("%s/fam/pull/cache_%s.ADD176_EVAL_CACHE.json" % (R, e), e) for e in ("E0", "E1_s0")}
    res = build(fam, hw, hwf, caches)
    O = os.environ.get("A183_OUT", R + "/RESULT")
    os.makedirs(O, exist_ok=True)
    json.dump(res, io.open(O + "/RESULT_A183.json", "w", encoding="utf-8", newline="\n"), indent=1)
    io.open(O + "/VERDICT_A183.md", "w", encoding="utf-8", newline="\n").write(md(res))
    print("NAME", res["name"]["name"], "(if controls ok: %s; headway excluded: %s)" % (res["name"]["name_if_controls_ok"], res["name"]["name_if_headway_not_in_worse_test"]), "worse:", res["name"]["separated_worse_cells"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
