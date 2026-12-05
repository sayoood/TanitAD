"""wua_train_a1.py -- card ADD161 (+ AM1): path-only wrapper that runs wua_a1.py and wua_a1_perm.py UNEDITED on another split, then the card.

  python -I wua_train_a1.py a1   --split {train,evalv9} --seed K
  python -I wua_train_a1.py perm --split {train,evalv9} --seed K --target {lead_gap,lead_present}
  python -I wua_train_a1.py card                                  -> C:/Users/Admin/wua_work/train/RESULT_ADD161.json

The only change: the module paths WORK, EXT, LAB of wua_a1 (which wua_a1_perm reads) point at the split's folders. EVAL-V9 reads ADD155's banked eval
extraction (read-only) with the v9-rule labels. The card labels each cell by wua_card.lab_enc (imported) AND the permutation part of ADD155 Amendment 3.
"""
import argparse, json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np

WUA = "F:/TanitAD-scratch/v8proof/wua"
sys.path.insert(0, WUA)
import wua_a1 as A1  # noqa: E402

SPLITS = {"train": ("C:/Users/Admin/wua_work/train", "C:/Users/Admin/wua_work/train/ext", "C:/Users/Admin/wua_work/train/labels/WUA_LABELS.npz"),
          "evalv9": ("C:/Users/Admin/wua_work/evalv9", "C:/Users/Admin/wua_work/ext", "C:/Users/Admin/wua_work/evalv9/labels/WUA_LABELS.npz")}
TGTS = ("lead_gap", "lead_present")
REPS = ("L1", "L2", "L3", "TOK-MEAN", "TOK-GRID")
BAR = {"lead_gap": 0.10, "lead_present": 0.05}


def point(split):
    A1.WORK, A1.EXT, A1.LAB = SPLITS[split]


def J(p):
    return json.load(open(p)) if os.path.exists(p) else None


def card():
    import wua_card as WC
    out = {"card": "ADD161 (+ AM1)", "tier": "T0 (world-model diagnostic on logged frames, never driving performance)", "cells": {}, "controls": {}}
    lab = {}
    for split in ("train", "evalv9"):
        w = SPLITS[split][0]
        lin = {s: J(f"{w}/a1/RESULT_A1_s{s}.json") for s in (0, 1, 2)}
        out["controls"][split] = {f"s{s}": (WC.a1_controls(lin[s]) or "PASS") if lin[s] else "MISSING" for s in (0, 1, 2)}
        for tg in TGTS:
            perm = [J(f"{w}/a1/PERM_A1_s{s}_{tg}.json") for s in (0, 1, 2)]
            out["controls"][split][f"perm_align_{tg}"] = [p["alignment_vs_RESULT_A1"] if p else None for p in perm]
            for rep in REPS:
                k = f"{rep}|{tg}"
                cells = [lin[s]["cells"].get(k) if lin[s] else None for s in (0, 1, 2)]
                base = WC.lab_enc(cells, BAR[tg])
                ex = [p["exceeds_all"][rep] if p else None for p in perm]
                lb = (base if all(e is True for e in ex) else "NOT-ENCODED") if all(e is not None for e in ex) else "n/a"
                lab[(split, k)] = lb
                out["cells"].setdefault(k, {})[split] = {"label": lb, "rule_base": base, "exceeds_all": ex, "perm_max": [round(p["perm_max"][rep], 4) if p else None for p in perm],
                                                       "per_seed": [None if c is None else {x: c.get(x) for x in ("delta", "ci", "n", "n_clips")} for c in cells]}
    ev = J(f"{WUA}/results/WUA_CARD.json")
    for k in out["cells"]:
        out["cells"][k]["row221_eval_label"] = ev["A1"][k]["label"] if ev and k in ev["A1"] else None
        d = [None if not (a and b) else round(a["delta"] - b["delta"], 4) for a, b in zip(out["cells"][k]["train"]["per_seed"], out["cells"][k]["evalv9"]["per_seed"])]
        out["cells"][k]["train_minus_evalv9_delta_per_seed"] = d
    kt = {"kT1": J("C:/Users/Admin/wua_work/train/KT1.json"), "kT2": J("C:/Users/Admin/wua_work/train/KT2.json"),
          "kT3": (J("C:/Users/Admin/wua_work/train/ext/WUA_RH_s0.json") or {}).get("kT3")}
    out["controls"]["kT1_pass"] = bool(kt["kT1"] and kt["kT1"]["PASS"])
    out["controls"]["kT2"] = kt["kT2"]
    out["controls"]["kT3"] = kt["kT3"]
    ok_a1 = all(v == "PASS" or (isinstance(v, list) and v and all(m.startswith("c1_shuffle") for m in v))
                for sp in ("train", "evalv9") for kk, v in out["controls"][sp].items() if kk.startswith("s"))
    al = all(all(x is not None and all(abs(float(y)) <= 1e-6 for y in x.values()) for x in out["controls"][sp][f"perm_align_{tg}"])
             for sp in ("train", "evalv9") for tg in TGTS)                 # ADD155 AM3: the refit reproduces every A1 point value within 1e-6
    k3 = bool(kt["kT3"] and kt["kT3"]["n_checked"] == kt["kT3"]["n_equal"] == 200)
    out["controls"]["all_pass"] = bool(out["controls"]["kT1_pass"] and ok_a1 and al and k3)
    out["controls"]["note"] = "c1 (shuffled-label) misses are reported and do not invalidate (ADD155 AM3, card section 4); kT2 failed as committed (AM1)"
    diff = [k for k in out["cells"] if lab[("train", k)].split(" ")[0] != lab[("evalv9", k)].split(" ")[0]]
    out["name"] = None if not out["controls"]["all_pass"] else ("TRAIN-V9-AGREES" if not diff else "TRAIN-V9-DIFFERS")
    out["differing_cells"] = diff
    out["name_as_committed"] = "withheld (kT2 failed: another presence definition, AM1)"
    json.dump(out, open("C:/Users/Admin/wua_work/train/RESULT_ADD161.json", "w"), indent=1)
    print(json.dumps({"name": out["name"], "differing": diff, "controls_all_pass": out["controls"]["all_pass"],
                      "labels": {k: {sp: out["cells"][k][sp]["label"] for sp in ("train", "evalv9")} for k in out["cells"]}}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("a1", "perm", "card"))
    ap.add_argument("--split", choices=list(SPLITS))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--target", choices=TGTS)
    a = ap.parse_args()
    if a.cmd == "card":
        return card()
    point(a.split)
    os.makedirs(A1.WORK + "/a1", exist_ok=True)
    if a.cmd == "a1":
        return A1.main(["--seed", str(a.seed)])
    import wua_a1_perm as P
    return P.main(["--seed", str(a.seed), "--target", a.target])


if __name__ == "__main__":
    sys.exit(main() or 0)
