"""a1_add165.py -- card ADD165: path-only wrapper that runs wua_a1.py and wua_a1_perm.py UNEDITED on each distance-bin arm with the 1/gap target, then the card.

  python -I a1_add165.py a1   --arm ARM --seed K
  python -I a1_add165.py perm --arm ARM --seed K          (target lead_gap)
  python -I a1_add165.py card                            -> C:/Users/Admin/wua_work/add165/RESULT_ADD165.json
Labels by a1_add162.label (wua_card.lab_enc plus the permutation part of ADD155 Amendment 3), unchanged; kI2 by a1_add162.ku1, unchanged.
"""
import argparse, json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True

sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua/add162")
import wua_a1 as A1  # noqa: E402
import a1_add162 as M  # noqa: E402

W = "C:/Users/Admin/wua_work"
D = f"{W}/add165"
B164 = "F:/TanitAD-scratch/v8proof/wua/add164/results"
EXT = {"pool400": f"{W}/pool400/ext", "eval141": f"{W}/ext"}
BASE = {"pool400": "F:/TanitAD-scratch/v8proof/wua/add163/results/a1/RESULT_A1_s{s}.json", "eval141": f"{W}/a1/RESULT_A1_s{{s}}.json"}
ARMS = {"POOL-NEAR": "pool400", "POOL-MID": "pool400", "EVAL-NEAR": "eval141", "EVAL-MID": "eval141", "EVAL-FAR": "eval141"}
OUT = f"{D}/RESULT_ADD165.json"
TG = "lead_gap"


def paths(arm):
    return f"{D}/{arm}", EXT[ARMS[arm]], f"{D}/{arm}/labels/WUA_LABELS.npz"


def card():
    import wua_card as WC
    C, ctl = {}, {"kI1": M.J(f"{D}/KI1.json"), "kI4_before": M.J(f"{D}/KI4_before.json"), "kI4_after": M.J(f"{D}/KI4_after.json"), "kI2": {}, "kI3": {}, "a1_controls": {}}
    for arm, corp in ARMS.items():
        w = paths(arm)[0]
        lin = {s: M.J(f"{w}/a1/RESULT_A1_s{s}.json") for s in M.SEEDS}
        perm = [M.J(f"{w}/a1/PERM_A1_s{s}_{TG}.json") for s in M.SEEDS]
        for rep in M.REPS:
            c = M.label(WC, lin, perm, rep, TG)
            c["r2_full_ego_per_seed"] = [None if not lin[s] else [round(lin[s]["cells"][f"{rep}|{TG}"].get("r2_full", float("nan")), 4), round(lin[s]["cells"][f"{rep}|{TG}"].get("r2_ego", float("nan")), 4)] for s in M.SEEDS]
            r164 = M.J(f"{B164}/RESULT_ADD164.json")["cells"][f"{arm}|{rep}"]
            c["metres_label_row241"] = r164["label"]
            c["inv_minus_metres_per_seed"] = [round(p["delta"] - q["delta"], 4) for p, q in zip(c["per_seed"], r164["per_seed"])]
            C[f"{arm}|{rep}"] = c
        base = {s: M.J(BASE[corp].format(s=s)) for s in M.SEEDS}
        ctl["kI2"][arm] = {f"s{s}": M.ku1(lin[s], base[s]) if lin[s] and base[s] else "MISSING" for s in M.SEEDS}
        ctl["kI3"][arm] = [p["alignment_vs_RESULT_A1"] if p else None for p in perm]
        ctl["a1_controls"][arm] = {f"s{s}": (WC.a1_controls(lin[s]) or "PASS") if lin[s] else "MISSING" for s in M.SEEDS}
    ok = (bool((ctl["kI1"] or {}).get("PASS")) and bool((ctl["kI4_before"] or {}).get("PASS")) and bool((ctl["kI4_after"] or {}).get("PASS"))
          and all(isinstance(v, dict) and v.get("PASS") for a in ctl["kI2"].values() for v in a.values())
          and all(x is not None and all(abs(float(y)) <= 1e-6 for y in x.values()) for a in ctl["kI3"].values() for x in a)
          and all(v == "PASS" or (isinstance(v, list) and v and all(m.startswith("c1_shuffle") for m in v)) for a in ctl["a1_controls"].values() for v in a.values()))
    ctl["all_pass"] = bool(ok)
    far = [r for r in M.REPS if C[f"EVAL-FAR|{r}"]["label"] == "ENCODED-BEYOND-EGO"]
    mid = [f"{a}|{r}" for a in ("POOL-MID", "EVAL-MID") for r in M.REPS if C[f"{a}|{r}"]["label"] == "ENCODED-BEYOND-EGO"]
    prim = ("INV-FAR-ENCODED" if len(far) >= 3 else "INV-FAR-PARTIAL" if far else "INV-FAR-NOT") if ok else None
    sec = ("INV-MID-HOLDS" if len(mid) == 10 else "INV-MID-PARTIAL" if mid else "INV-MID-NOT") if ok else None
    out = {"card": "ADD165", "tier": "T0 (world-model diagnostic on logged frames, never driving performance)", "target": "1/gap (1/m) in column lead_gap",
           "name_primary": prim, "far_encoded": far, "name_secondary": sec, "mid_encoded": mid, "cells": C, "controls": ctl,
           "inv_counts": M.J(f"{D}/INV_COUNTS.json"), "kM_fold_mean_r2": M.J(f"{D}/KM.json"),
           "note": "in-bin R^2 is against the bin's own 1/gap variance (card section 3); c1 misses are reported and do not invalidate (ADD155 AM3)"}
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({"primary": prim, "far_encoded": far, "secondary": sec, "mid_encoded": mid, "controls_pass": ok,
                      "labels": {k: v["label"] for k, v in C.items()}}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("a1", "perm", "card"))
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    if a.cmd == "card":
        return card()
    A1.WORK, A1.EXT, A1.LAB = paths(a.arm)
    os.makedirs(A1.WORK + "/a1", exist_ok=True)
    if a.cmd == "a1":
        return A1.main(["--seed", str(a.seed)])
    import wua_a1_perm as P
    return P.main(["--seed", str(a.seed), "--target", TG])


if __name__ == "__main__":
    sys.exit(main() or 0)
