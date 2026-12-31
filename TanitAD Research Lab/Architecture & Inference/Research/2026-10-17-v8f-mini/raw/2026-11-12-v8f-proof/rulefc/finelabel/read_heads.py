"""read_heads.py -- card PREREG_V8F_PROOF_ADD172 (+ AM1) section 3: one read job over five G25DC heads (F25DC_s148, F25DC_s149, R25DC_s150, and card ADD158's
G25DC_s148 and _s149 as C25DC_s148 / _s149) on the held-out clips and the eval clips, against the coarse label (R1, the read of record: ADD158's reads) and the fine
label (R2; eval only on the clips with 0.1 s rows, with amendment 1's validity rule). Label effect, run-to-run floor, label reliability, k-repro, c9 and the names
of card section 5. Tier T0; never driving performance. Inference input: camera tokens only.

  python -I read_heads.py --root D:/tanitad/finelabel --out D:/tanitad/finelabel/runs/READ.json --head F25DC_s148=<pt>:<sha8> ... --repro C25DC_s148=<ADD158 GRID.json> ...
"""
import argparse
import itertools
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "leadspeed"), os.path.join(HERE, "..", "leadacc"), os.path.join(HERE, "..", "grid_b2"), "D:/tanitad/leadspeed", "D:/tanitad/leadacc", HERE):
    if os.path.isdir(_p):
        sys.path.insert(0, os.path.abspath(_p))
import finelabel as FL  # noqa: E402
import grid as G  # noqa: E402
import leadacc as A  # noqa: E402
import leadspeed as L  # noqa: E402
import train_acc_box2 as TA  # noqa: E402
import train_full_box2 as F  # noqa: E402

CARD = "PREREG_V8F_PROOF_ADD172 + AM1"
FINE_ARMS = ("F25DC_s148", "F25DC_s149")
COARSE_RUNS = ("C25DC_s148", "C25DC_s149", "R25DC_s150")
PAIR = {"F25DC_s148": "C25DC_s148", "F25DC_s149": "C25DC_s149"}


def bar(q):
    return q["A"] >= 0.30 and q["dA_floor"]["ci95"][0] > 0


def decide(R):
    """card section 5 from the reads R."""
    out = {"per_run": {}}
    for f in FINE_ARMS:
        r1h, r1e = R["R1"]["held_out"][f], R["R1"]["eval"][f]
        out["per_run"][f] = {"name": A.name_of(r1h["A"], r1h["dA_floor"]["ci95"][0], r1h["S"], prefix="FINELABEL"),
                             "eval141_name": A.name_of(r1e["A"], r1e["dA_floor"]["ci95"][0], r1e["S"], prefix="FINELABEL")}
    n0, n1 = (out["per_run"][f]["name"] for f in FINE_ARMS)
    out["card_name"] = n0 if n0 == n1 else "FINELABEL-SEED-SPLIT"

    def lever(rd, w):
        le, N = R["label_effect"][rd][w], R["floor_N"][rd][w]
        return all(le[f]["ci95"][0] > 0 and le[f]["diff"] > N for f in FINE_ARMS)
    lv = lever("R1", "eval")
    out["label_effect_R1_eval141"] = "LABEL-LEVER" if lv else "within the run-to-run floor"
    out["label_effect_R1_held_out_beside"] = "LABEL-LEVER" if lever("R1", "held_out") else "within the run-to-run floor"
    r1 = all(bar(R["R1"]["eval"][f]) for f in FINE_ARMS)
    r2 = all(bar(R["R2"]["eval"][f]) for f in FINE_ARMS)
    if r1:
        out["consequence"] = "(a) met: the fine-label head is the forecast input of card ADD144 (successor card, the PI's go)"
    elif r2:
        out["consequence"] = "(b) R1 short; R2 on eval-139 clears the bar at both seeds: not the forecast input under this card; the bar question is the PI's"
    elif lv:
        out["consequence"] = "(c) neither passes, LABEL-LEVER: next lever more labelled clips with the fine label (a data card, PI decision)"
    else:
        out["consequence"] = "(d) neither passes, no label effect: next lever more labelled clips (a data card, PI decision)"
    out["consequence_met"] = bool(r1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/tanitad/finelabel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--leadf", default="D:/tanitad/data/v9/lead_train4572.npz")
    ap.add_argument("--evalf", default="D:/tanitad/data/v9/lead_eval139.npz")
    ap.add_argument("--join", default="D:/tanitad/rhacc10k/pins/join_eval141.npz")
    ap.add_argument("--head", action="append", required=True, help="name=path:sha256-prefix")
    ap.add_argument("--repro", action="append", default=[], help="name=ADD158 GRID.json")
    ap.add_argument("--n-ho", type=int, default=None)
    ap.add_argument("--n-eval", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    res = {"card": CARD, "tier": "T0 (a head on cached tokens of logged frames); never driving performance", "controls": {}, "timing": {},
           "sha256": {n: F.sha_file(os.path.join(HERE, n)) for n in ("read_heads.py", "finelabel.py")}}
    try:
        import torch
        b = json.load(open(os.path.join(a.root, "BUILD.json"), encoding="utf-8"))
        if b.get("status") != "BUILT":
            raise RuntimeError("store not built: %s" % b.get("status"))
        res["store_manifest_sha256"] = b["store_manifest_sha256"]
        man = F.jl_lines(os.path.join(a.root, "STORE_MANIFEST.jsonl"))
        ho = [r for r in man if r["split"] == "held_out"][:a.n_ho]
        evm = [r for r in man if r["split"] == "eval"][:a.n_eval]
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = G.ARMS["G25DC"]
        H, (s0, s1) = cfg["H"], cfg["sl"]
        heads = {}
        res["heads"] = {}
        for spec in a.head:
            name, rest = spec.split("=", 1)
            pth, pre = rest.rsplit(":", 1)
            h = F.sha_file(pth)
            if not h.startswith(pre):
                raise RuntimeError("%s: sha256 %s does not start with %s" % (name, h[:16], pre))
            m = G.make_grid_head(H, cfg["dil"], cfg["splits"]).to(dev)
            m.load_state_dict(torch.load(pth, map_location=dev))
            m.eval()
            heads[name] = m
            res["heads"][name] = {"path": pth, "sha256": h}
        z = np.load(a.leadf, allow_pickle=True)
        ze = np.load(a.evalf, allow_pickle=True)
        rows, rows_e = FL.rows_by_clip(z["sha12"]), FL.rows_by_clip(ze["sha12"])
        J = np.load(a.join, allow_pickle=True)
        jclip = [str(c) for c in J["clip"]]

        def coarse(r, T):
            if r["split"] != "eval":
                ix = rows[r["sha12"]]
                return L.token_labels(z["k"][ix], z["has"][ix], z["lead"][ix], z["gap"][ix], T)
            ci = jclip.index(r["clip"])
            o, n = int(J["off"][ci]), int(J["n"][ci])
            lv = (np.asarray(J["lead_valid"][o:o + n]) == 1).astype(int)
            hv = np.asarray(J["has"][o:o + n]).astype(int)
            return L.token_labels(2 * np.arange(n), hv, lv, np.asarray(J["lead_gap"][o:o + n], np.float64), T)

        def fine(r, T):
            if r["split"] != "eval":
                ix = rows[r["sha12"]]
                return FL.fine_labels(z["k"][ix], z["has"][ix], z["lead"][ix], z["gap"][ix], T)
            ix = rows_e.get(r["sha12"])
            if ix is None:
                return None
            ve = FL.join_valid(J, jclip.index(r["clip"]))                                   # amendment 1
            return FL.fine_labels(ze["k"][ix], ze["has"][ix], ze["lead"][ix], ze["gap"][ix], T, valid_even=ve)

        S = {rd: {w: {n: [] for n in heads} for w in ("held_out", "eval")} for rd in ("R1", "R2")}
        rel = {w: [] for w in ("held_out", "eval")}
        planted, no_fine, n_eval_fine = [], [], 0
        for w, recs in (("held_out", ho), ("eval", evm)):
            t0 = time.time()
            for r in recs:
                st = G.open_store(os.path.join(a.root, r["file"]), r["T"])
                v = np.fromfile(os.path.join(a.root, r["v"]), dtype=np.float64)
                pres, g, cc = coarse(r, r["T"])
                fl = fine(r, r["T"])
                outs = {n: TA.head_outputs(torch, m, st[:, s0:s1], dev, H) for n, m in heads.items()}
                base1 = {"v": v, "pres_lab": pres, "gap_lab": g, "clos_lab": cc, "clos_lab2": A.closing_labels(pres, g, run_max=10), "d_lab": A.d_labels(cc)}
                for n, (P, Gp, C, Dd) in outs.items():
                    S["R1"][w][n].append(A.clip_sums(A.clip_vectors(dict(base1, clos_head=C, d_head=Dd))))
                if fl is None:
                    no_fine.append(r["clip"])
                    continue
                n_eval_fine += int(w == "eval")
                cf = fl[2]
                base2 = {"v": v, "pres_lab": fl[0], "gap_lab": fl[1], "clos_lab": cf, "d_lab": A.d_labels(cf)}
                for n, (P, Gp, C, Dd) in outs.items():
                    S["R2"][w][n].append(A.clip_sums(A.clip_vectors(dict(base2, clos_head=C, d_head=Dd))))
                rel[w].append(A.clip_sums(A.clip_vectors(dict(base2, clos_head=cc, d_head=A.d_labels(cc)))))
                if w == "held_out":
                    planted.append(A.clip_sums(A.clip_vectors(dict(base2, clos_head=cf, d_head=A.d_labels(cf)))))
            res["timing"]["read_%s_s" % w] = round(time.time() - t0, 1)
        res["clips"] = {"held_out": len(ho), "eval_R1": len(evm), "eval_R2": n_eval_fine, "no_fine_rows": no_fine}
        R = {"R1": {}, "R2": {}, "label_effect": {}, "floor_N": {}}
        for rd in ("R1", "R2"):
            R["label_effect"][rd], R["floor_N"][rd] = {}, {}
            for w in ("held_out", "eval"):
                R[rd][w] = {}
                for n in heads:
                    q = A.reads(S[rd][w][n])
                    q["dA_floor"] = A.paired(S[rd][w][n], "A", S[rd][w][n], "A_floor", n_boot=a.n_boot, seed=151)
                    R[rd][w][n] = q
                R["label_effect"][rd][w] = {f: A.paired(S[rd][w][f], "A", S[rd][w][PAIR[f]], "A", n_boot=a.n_boot, seed=152)
                                            for f in FINE_ARMS if f in heads and PAIR[f] in heads}
                cr = [n for n in COARSE_RUNS if n in heads]
                R["floor_N"][rd][w] = max([abs(R[rd][w][x]["A"] - R[rd][w][y]["A"]) for x, y in itertools.combinations(cr, 2)] or [float("nan")])
        res.update(R)
        res["label_reliability"] = {w: A.reads(rel[w])["A"] for w in rel}
        res["label_reliability"]["note"] = "r between the coarse and the fine label's 1 s change of lead speed, frames where both exist; names nothing"
        pq = A.reads(planted)
        res["controls"]["c9_planted_fine"] = {"S": pq["S"], "A": pq["A"], "PASS": bool(abs(pq["S"] - 1.0) < 1e-9 and abs(pq["A"] - 1.0) < 1e-9)}
        rp = {}
        for spec in a.repro:
            name, pth = spec.split("=", 1)
            g0 = json.load(open(pth, encoding="utf-8"))
            dh = abs(R["R1"]["held_out"][name]["A"] - g0["held_out"]["A"])
            de = abs(R["R1"]["eval"][name]["A"] - g0["eval141"]["A"])
            rp[name] = {"dA_held_out": dh, "dA_eval141": de, "PASS": bool(dh <= 1e-4 and de <= 1e-4)}
        res["controls"]["k_repro"] = {"runs": rp, "PASS": bool(rp) and all(x["PASS"] for x in rp.values())}
        res["controls_all_pass"] = all(v["PASS"] for v in res["controls"].values())
        if res["controls_all_pass"] and all(f in heads for f in FINE_ARMS) and all(c in heads for c in COARSE_RUNS):
            res["decision"] = decide(R)
    except Exception as ex:                                                                     # noqa: BLE001
        res["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:500])
        res["traceback"] = traceback.format_exc()[-2000:]
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=1, default=float)[:6000], flush=True)
    return res


if __name__ == "__main__":
    main()
    sys.exit(0)
