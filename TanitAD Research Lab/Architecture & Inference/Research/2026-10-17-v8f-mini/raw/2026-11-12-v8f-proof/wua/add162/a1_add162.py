"""a1_add162.py -- card ADD162: path-only wrapper that runs wua_a1.py and wua_a1_perm.py UNEDITED on arms U60 and TRAIN-B, then the card.

  python -I a1_add162.py a1   --arm {u60,trainb} --seed K
  python -I a1_add162.py perm --arm {u60,trainb} --seed K --target {lead_gap,lead_present}
  python -I a1_add162.py card                                -> C:/Users/Admin/wua_work/add162/RESULT_ADD162.json

The only change: the module paths WORK, EXT, LAB of wua_a1 (which wua_a1_perm reads). Cell labels by wua_card.lab_enc (imported) and the permutation
part of ADD155 Amendment 3, exactly as wua/train/wua_train_a1.py.
"""
import argparse, json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np

WUA = "F:/TanitAD-scratch/v8proof/wua"
sys.path.insert(0, WUA)
import wua_a1 as A1  # noqa: E402

W = "C:/Users/Admin/wua_work"
ARMS = {"u60": (f"{W}/u60", f"{W}/ext", f"{W}/u60/labels/WUA_LABELS.npz"),
        "trainb": (f"{W}/trainb", f"{W}/trainb/ext", f"{W}/trainb/labels/WUA_LABELS.npz")}
REPS = ("L1", "L2", "L3", "TOK-MEAN", "TOK-GRID")
BAR = {"lead_gap": 0.10, "lead_present": 0.05}
SEEDS = (0, 1, 2)
OUT = f"{W}/add162/RESULT_ADD162.json"


def J(p):
    return json.load(open(p)) if os.path.exists(p) else None


def label(WC, lin, perm, rep, tg):
    cells = [lin[s]["cells"].get(f"{rep}|{tg}") if lin[s] else None for s in SEEDS]
    base = WC.lab_enc(cells, BAR[tg])
    ex = [p["exceeds_all"][rep] if p else None for p in perm]
    lb = (base if all(e is True for e in ex) else "NOT-ENCODED") if all(e is not None for e in ex) else "n/a"
    return {"label": lb, "rule_base": base, "exceeds_all": ex, "perm_max": [round(p["perm_max"][rep], 4) if p else None for p in perm],
            "per_seed": [None if c is None else {x: c.get(x) for x in ("delta", "ci", "n", "n_clips")} for c in cells]}


def leaves(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{pre}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from leaves(v, f"{pre}[{i}]")
    elif isinstance(x, bool) or x is None or isinstance(x, str):
        yield pre, x
    else:
        yield pre, float(x)


def ku1(u, r):
    """every cell and control of row 221's RESULT_A1 that is not lead_gap equals U60's within 1e-6."""
    mx, n, miss = 0.0, 0, []
    for sec in ("cells", "controls"):
        for k, v in r[sec].items():
            if "lead_gap" in k:
                continue
            if k not in u[sec]:
                miss.append(f"{sec}/{k}")
                continue
            a, b = dict(leaves(v)), dict(leaves(u[sec][k]))
            if set(a) != set(b):
                miss.append(f"{sec}/{k}:keys")
                continue
            for p in a:
                if isinstance(a[p], float) and isinstance(b[p], float):
                    if np.isnan(a[p]) and np.isnan(b[p]):
                        n += 1
                        continue
                    mx = max(mx, abs(a[p] - b[p])); n += 1
                elif a[p] != b[p]:
                    miss.append(f"{sec}/{k}{p}")
    return {"max_abs_diff": mx, "n_values": n, "mismatch": miss[:20], "n_mismatch": len(miss), "PASS": bool(not miss and mx <= 1e-6 and n > 0)}


def card():
    import wua_card as WC
    out = {"card": "ADD162", "tier": "T0 (world-model diagnostic on logged frames, never driving performance)", "arms": {}, "controls": {}}
    a161 = J(f"{W}/train/RESULT_ADD161.json")
    ev = J(f"{WUA}/results/WUA_CARD.json")
    # ---- U60
    w = ARMS["u60"][0]
    lin = {s: J(f"{w}/a1/RESULT_A1_s{s}.json") for s in SEEDS}
    r221 = {s: J(f"{W}/a1/RESULT_A1_s{s}.json") for s in SEEDS}
    perm = [J(f"{w}/a1/PERM_A1_s{s}_lead_gap.json") for s in SEEDS]
    U = {}
    for rep in REPS:
        k = f"{rep}|lead_gap"
        c = label(WC, lin, perm, rep, "lead_gap")
        c["row221_label"] = ev["A1"][k]["label"] if ev and k in ev["A1"] else None
        c["evalv9_label"] = a161["cells"][k]["evalv9"]["label"] if a161 else None
        r = [r221[s]["cells"][k]["delta"] if r221[s] else None for s in SEEDS]
        e = [p["delta"] if p else None for p in (a161["cells"][k]["evalv9"]["per_seed"] if a161 else [None] * 3)]
        u = [p["delta"] if p else None for p in c["per_seed"]]
        c["u60_minus_row221_per_seed"] = [None if None in (x, y) else round(x - y, 4) for x, y in zip(u, r)]
        c["u60_minus_evalv9_per_seed"] = [None if None in (x, y) else round(x - y, 4) for x, y in zip(u, e)]
        U[k] = c
    three = ("L1|lead_gap", "TOK-MEAN|lead_gap", "TOK-GRID|lead_gap")
    enc = [k for k in three if U[k]["label"] == "ENCODED-BEYOND-EGO"]
    ctl = {"kU1": {f"s{s}": ku1(lin[s], r221[s]) if lin[s] and r221[s] else "MISSING" for s in SEEDS},
           "kU2": (J(ARMS["u60"][2] + ".json") or {}).get("kU2"),
           "kU3_perm_align": [p["alignment_vs_RESULT_A1"] if p else None for p in perm],
           "a1_controls": {f"s{s}": (WC.a1_controls(lin[s]) or "PASS") if lin[s] else "MISSING" for s in SEEDS}}
    ok = (all(isinstance(v, dict) and v["PASS"] for v in ctl["kU1"].values()) and bool(ctl["kU2"] and ctl["kU2"]["PASS"])
          and all(x is not None and all(abs(float(y)) <= 1e-6 for y in x.values()) for x in ctl["kU3_perm_align"]))
    ctl["all_pass"] = bool(ok)
    name = ("CAP-EXPLAINS" if len(enc) == 3 else "CAP-PARTIAL" if enc else "CAP-NOT") if ok else None
    out["arms"]["U60"] = {"name": name, "encoded_of_the_three": enc, "cells": U, "controls": ctl}
    # ---- TRAIN-B
    w = ARMS["trainb"][0]
    lin = {s: J(f"{w}/a1/RESULT_A1_s{s}.json") for s in SEEDS}
    B, perms = {}, {}
    for tg in ("lead_gap", "lead_present"):
        perms[tg] = [J(f"{w}/a1/PERM_A1_s{s}_{tg}.json") for s in SEEDS]
        for rep in REPS:
            k = f"{rep}|{tg}"
            c = label(WC, lin, perms[tg], rep, tg)
            t2 = a161["cells"][k]["train"] if a161 else None
            e9 = a161["cells"][k]["evalv9"] if a161 else None
            c["train200_label"] = t2["label"] if t2 else None
            c["evalv9_label"] = e9["label"] if e9 else None
            b = [p["delta"] if p else None for p in c["per_seed"]]
            c["trainb_minus_train200_per_seed"] = [None if None in (x, (y or {}).get("delta")) else round(x - y["delta"], 4) for x, y in zip(b, t2["per_seed"] if t2 else [None] * 3)]
            c["trainb_minus_evalv9_per_seed"] = [None if None in (x, (y or {}).get("delta")) else round(x - y["delta"], 4) for x, y in zip(b, e9["per_seed"] if e9 else [None] * 3)]
            B[k] = c
    edge = ("TOK-MEAN|lead_gap", "TOK-GRID|lead_present")
    head = lambda s: (s or "").split(" ")[0]
    rep_t = [head(B[k]["label"]) == head(B[k]["train200_label"]) for k in edge]
    rep_e = [head(B[k]["label"]) == head(B[k]["evalv9_label"]) for k in edge]
    disagree = [k for k in B if head(B[k]["label"]) != head(B[k]["train200_label"])]
    kb = {"kB1": J(f"{w}/KB1.json"), "kT1": J(f"{w}/KT1.json"), "kT3": (J(f"{w}/ext/WUA_RH_s0.json") or {}).get("kT3"),
          "perm_align": {tg: [p["alignment_vs_RESULT_A1"] if p else None for p in perms[tg]] for tg in perms},
          "a1_controls": {f"s{s}": (WC.a1_controls(lin[s]) or "PASS") if lin[s] else "MISSING" for s in SEEDS}}
    okb = (bool(kb["kB1"] and kb["kB1"]["PASS"]) and bool(kb["kT1"] and kb["kT1"]["PASS"])
           and bool(kb["kT3"] and kb["kT3"]["n_checked"] == kb["kT3"]["n_equal"] == 200)
           and all(x is not None and all(abs(float(y)) <= 1e-6 for y in x.values()) for v in kb["perm_align"].values() for x in v)
           and all(v == "PASS" or (isinstance(v, list) and v and all(m.startswith("c1_shuffle") for m in v)) for v in kb["a1_controls"].values()))
    kb["all_pass"] = bool(okb)
    nameb = ("EDGE-REPLICATES" if all(rep_t) else "EDGE-CLIP-DRAW" if all(rep_e) else "EDGE-MIXED") if okb else None
    out["arms"]["TRAIN-B"] = {"name": nameb, "edge_equals_train200": dict(zip(edge, rep_t)), "edge_equals_evalv9": dict(zip(edge, rep_e)),
                              "cells_trainb_vs_train200_disagree": disagree, "n_disagree_of_10": len(disagree), "cells": B, "controls": kb}
    out["note"] = "c1 (shuffled-label) misses are reported and do not invalidate (ADD155 AM3, card section 4)"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(json.dumps({"U60": {"name": name, "encoded": enc, "labels": {k: [U[k]["row221_label"], U[k]["evalv9_label"], U[k]["label"]] for k in U}, "controls_pass": ok},
                      "TRAIN-B": {"name": nameb, "n_disagree_of_10": len(disagree), "disagree": disagree,
                                  "labels": {k: [B[k]["train200_label"], B[k]["evalv9_label"], B[k]["label"]] for k in B}, "controls_pass": okb}}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("a1", "perm", "card"))
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--target", choices=tuple(BAR))
    a = ap.parse_args()
    if a.cmd == "card":
        return card()
    A1.WORK, A1.EXT, A1.LAB = ARMS[a.arm]
    os.makedirs(A1.WORK + "/a1", exist_ok=True)
    if a.cmd == "a1":
        return A1.main(["--seed", str(a.seed)])
    import wua_a1_perm as P
    return P.main(["--seed", str(a.seed), "--target", a.target])


if __name__ == "__main__":
    sys.exit(main() or 0)
