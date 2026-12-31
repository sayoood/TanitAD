"""a1_add163.py -- card ADD163 arm POOL-400: path-only wrapper that runs wua_a1.py and wua_a1_perm.py UNEDITED on the pooled 400 clips, then the card.

  python -I a1_add163.py a1   --seed K
  python -I a1_add163.py perm --seed K --target {lead_gap,lead_present}
  python -I a1_add163.py card            -> C:/Users/Admin/wua_work/add163/RESULT_ADD163.json

Labels by a1_add162.label (wua_card.lab_enc plus the permutation part of ADD155 Amendment 3), unchanged.
"""
import argparse, json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True

sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua")
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua/add162")
import wua_a1 as A1  # noqa: E402
import a1_add162 as M  # noqa: E402

W = "C:/Users/Admin/wua_work"
P4 = f"{W}/pool400"
OUT = f"{W}/add163/RESULT_ADD163.json"
NAMED = ("L3|lead_gap", "TOK-MEAN|lead_gap", "TOK-GRID|lead_gap")


def J(p):
    return json.load(open(p)) if os.path.exists(p) else None


def card():
    import wua_card as WC
    a161 = J(f"{W}/train/RESULT_ADD161.json")
    a162 = J(f"{W}/add162/RESULT_ADD162.json")
    lin = {s: J(f"{P4}/a1/RESULT_A1_s{s}.json") for s in M.SEEDS}
    C, perms = {}, {}
    for tg in ("lead_gap", "lead_present"):
        perms[tg] = [J(f"{P4}/a1/PERM_A1_s{s}_{tg}.json") for s in M.SEEDS]
        for rep in M.REPS:
            k = f"{rep}|{tg}"
            c = M.label(WC, lin, perms[tg], rep, tg)
            t2 = a161["cells"][k]["train"]
            e9 = a161["cells"][k]["evalv9"]
            tb = a162["arms"]["TRAIN-B"]["cells"][k]
            c["train200_label"], c["trainb_label"], c["evalv9_label"] = t2["label"], tb["label"], e9["label"]
            for nm, src in (("train200", t2), ("trainb", tb)):
                c[f"pool_minus_{nm}_per_seed"] = [round(p["delta"] - q["delta"], 4) for p, q in zip(c["per_seed"], src["per_seed"])]
                c[f"width_ratio_vs_{nm}_per_seed"] = [round((p["ci"][1] - p["ci"][0]) / (q["ci"][1] - q["ci"][0]), 3) for p, q in zip(c["per_seed"], src["per_seed"])]
            C[k] = c
    enc = [k for k in NAMED if C[k]["label"] == "ENCODED-BEYOND-EGO"]
    kp = J(f"{P4}/KP.json") or {}
    ctl = {"kP1": kp.get("kP1"), "kP2": kp.get("kP2"), "kP4": kp.get("kP4"),
           "kP3_perm_align": {tg: [p["alignment_vs_RESULT_A1"] if p else None for p in perms[tg]] for tg in perms},
           "a1_controls": {f"s{s}": (WC.a1_controls(lin[s]) or "PASS") if lin[s] else "MISSING" for s in M.SEEDS}}
    ok = (bool(kp.get("PASS"))
          and all(x is not None and all(abs(float(y)) <= 1e-6 for y in x.values()) for v in ctl["kP3_perm_align"].values() for x in v)
          and all(v == "PASS" or (isinstance(v, list) and v and all(m.startswith("c1_shuffle") for m in v)) for v in ctl["a1_controls"].values()))
    ctl["all_pass"] = bool(ok)
    name = ("POOL-RESOLVES" if len(enc) == 3 else "POOL-PARTIAL" if enc else "POOL-NOT") if ok else None
    out = {"card": "ADD163", "tier": "T0 (world-model diagnostic on logged frames, never driving performance)",
           "arm": "POOL-400", "name": name, "named_cells": list(NAMED), "encoded_of_the_named": enc, "cells": C, "controls": ctl,
           "note": "c1 (shuffled-label) misses are reported and do not invalidate (ADD155 AM3, card section 4)"}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({"name": name, "encoded": enc, "controls_pass": ok,
                      "labels": {k: [C[k]["train200_label"], C[k]["trainb_label"], C[k]["evalv9_label"], C[k]["label"]] for k in C}}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("a1", "perm", "card"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--target", choices=tuple(M.BAR))
    a = ap.parse_args()
    if a.cmd == "card":
        return card()
    A1.WORK, A1.EXT, A1.LAB = P4, f"{P4}/ext", f"{P4}/labels/WUA_LABELS.npz"
    os.makedirs(A1.WORK + "/a1", exist_ok=True)
    if a.cmd == "a1":
        return A1.main(["--seed", str(a.seed)])
    import wua_a1_perm as P
    return P.main(["--seed", str(a.seed), "--target", a.target])


if __name__ == "__main__":
    sys.exit(main() or 0)
