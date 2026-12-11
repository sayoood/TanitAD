"""train_grid_fl.py -- card PREREG_V8F_PROOF_ADD172 (FINELABEL): card ADD158's train_grid_dev.py with one change, the training label of the closing and its
1 s change (--label fine: the 0.1 s lead rows, finelabel.py; --label coarse: ADD158's exactly). Presence and gap targets, head, store, steps and the reads of
record (R1, the coarse label, as ADD158) are unchanged. Tier T0; never driving performance. Inference input: camera tokens only.

  python -I train_grid_fl.py --arm G25DC --label fine --out D:/tanitad/finelabel/runs/F25DC_s148 --train-seed 148 --ref-ckpt <K25D head> --ref-sha <sha256>
"""
import argparse
import json
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "..", "leadspeed"), os.path.join(HERE, "..", "leadacc"), "D:/tanitad/leadspeed", "D:/tanitad/leadacc", HERE):
    if os.path.isdir(_p):
        sys.path.insert(0, os.path.abspath(_p))
import finelabel as FL  # noqa: E402
import grid as G  # noqa: E402
import leadacc as A  # noqa: E402
import leadspeed as L  # noqa: E402
import train_acc_box2 as TA  # noqa: E402
import train_full_box2 as F  # noqa: E402

CARD = "PREREG_V8F_PROOF_ADD172"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(G.ARMS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True, choices=("fine", "coarse"))
    ap.add_argument("--root", default="D:/tanitad/finelabel")
    ap.add_argument("--leadf", default="D:/tanitad/data/v9/lead_train4572.npz")
    ap.add_argument("--join", default="D:/tanitad/rhacc10k/pins/join_eval141.npz")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--ckpt-every", type=int, default=10000)
    ap.add_argument("--train-seed", type=int, default=148)
    ap.add_argument("--n-fit", type=int, default=None)
    ap.add_argument("--n-ho", type=int, default=None)
    ap.add_argument("--n-eval", type=int, default=None)
    ap.add_argument("--ref-ckpt", default=None, help="card ADD153's K25D head (4x10 tokens), read beside")
    ap.add_argument("--ref-sha", default=None)
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("--no-marker", action="store_true")
    a = ap.parse_args(argv)
    cfg = G.ARMS[a.arm]
    H, (s0, s1) = cfg["H"], cfg["sl"]
    os.makedirs(a.out, exist_ok=True)
    leadf = a.leadf
    res = {"card": CARD, "label": a.label, "tier": "T0 (a head on cached tokens of logged frames); never driving performance", "arm": a.arm,
           "cfg": {"H": H, "dil": list(cfg["dil"]), "splits": list(cfg["splits"]), "token_slice": [s0, s1]}, "controls": {}, "timing": {},
           "sha256": {n: F.sha_file(os.path.join(HERE, n)) for n in ("train_grid_fl.py", "finelabel.py")}}
    res["sha256"]["grid.py"] = F.sha_file(G.__file__)
    res["sha256"]["leadacc.py"] = F.sha_file(os.path.join(os.path.dirname(A.__file__), "leadacc.py"))
    try:
        import torch
        b = json.load(open(os.path.join(a.root, "BUILD.json"), encoding="utf-8"))
        if b.get("status") != "BUILT":
            raise RuntimeError("store not built with every control passed: %s" % b.get("status"))
        res["store"] = {"manifest_sha256": b["store_manifest_sha256"], "build_controls": {k: v["PASS"] for k, v in b["controls"].items()}}
        res["controls"]["c5_store_bytes"] = {"from": "BUILD.json", "PASS": bool(b["controls"]["c5_store_bytes"]["PASS"])}
        man = F.jl_lines(os.path.join(a.root, "STORE_MANIFEST.jsonl"))
        if F.sha_file(os.path.join(a.root, "STORE_MANIFEST.jsonl")) != b["store_manifest_sha256"]:
            raise RuntimeError("store manifest changed after the build")
        fit = [r for r in man if r["split"] == "fit"]
        ho = [r for r in man if r["split"] == "held_out"]
        evm = [r for r in man if r["split"] == "eval"]
        if a.n_fit is not None:
            fit = fit[:a.n_fit]
        if a.n_ho is not None:
            ho = ho[:a.n_ho]
        if a.n_eval is not None:
            evm = evm[:a.n_eval]
        fi, hi, ei = {r["clip"] for r in fit}, {r["clip"] for r in ho}, {r["clip"] for r in evm}
        res["seeds"] = {"split": 148, "train": a.train_seed}
        res["split"] = {"fit_used": len(fit), "held_out": len(ho), "eval": len(evm)}
        res["controls"]["c2_disjoint"] = {"fit_and_held_out": len(fi & hi), "fit_and_eval": len(fi & ei), "PASS": not (fi & hi) and not (fi & ei)}
        ca0, own0 = F.commit_avail_gb(), F.own_commit_gb()
        need0 = F.GUARD_GB + len(fit) * F.MB_PER_CLIP / 1000.0 + max(0.0, F.PROC_GB - own0)
        res["guard"] = {"commit_avail_at_start_GB": round(ca0, 2), "need_GB": round(need0, 2), "violations": 0}
        if not a.no_guard and not (ca0 >= need0):
            res["name"] = "GRID8X20-STOPPED-MEMORY"
            raise RuntimeError("memory guard at start: commit available %.2f GB < %.2f GB" % (ca0, need0))
        z = np.load(leadf, allow_pickle=True)
        sha, k, has, lead, gap = z["sha12"], z["k"], z["has"], z["lead"], z["gap"]
        order = np.argsort(sha, kind="stable")
        sha_s = sha[order]
        uniq, start = np.unique(sha_s, return_index=True)
        rows = {u: order[s:e] for u, s, e in zip(uniq, start, list(start[1:]) + [len(sha_s)])}
        J = np.load(a.join, allow_pickle=True)
        jclip = [str(c) for c in J["clip"]]

        def labels(r, T):
            if r["split"] != "eval":
                ix = rows[r["sha12"]]
                return L.token_labels(k[ix], has[ix], lead[ix], gap[ix], T)
            ci = jclip.index(r["clip"])
            o, n = int(J["off"][ci]), int(J["n"][ci])
            lv = (np.asarray(J["lead_valid"][o:o + n]) == 1).astype(int)
            hv = np.asarray(J["has"][o:o + n]).astype(int)
            return L.token_labels(2 * np.arange(n), hv, lv, np.asarray(J["lead_gap"][o:o + n], np.float64), T)

        def labels_fine(r, T):
            ix = rows[r["sha12"]]
            return FL.fine_labels(k[ix], has[ix], lead[ix], gap[ix], T)

        def load(r):
            st = G.open_store(os.path.join(a.root, r["file"]), r["T"])
            v = np.fromfile(os.path.join(a.root, r["v"]), dtype=np.float64)
            return st, v

        t0 = time.time()
        fit_d = []
        for r in fit:
            st, v = load(r)
            pres, g, clos = labels(r, r["T"])
            dd = {"tok": st[:, s0:s1], "v": v, "pres": pres, "gap": g, "clos_c": clos, "d_c": A.d_labels(clos)}
            if a.label == "fine":
                _, _, cf = labels_fine(r, r["T"])
                dd["clos"], dd["d"] = cf, A.d_labels(cf)
            else:
                dd["clos"], dd["d"] = clos, dd["d_c"]
            fit_d.append(dd)
        res["timing"]["load_fit_s"] = round(time.time() - t0, 1)
        res["train_label_digest"] = FL.digest([dd["clos"] for dd in fit_d])
        # c6 window bytes, k3 token slice
        tk = fit_d[0]["tok"]
        full = G.open_store(os.path.join(a.root, fit[0]["file"]), fit[0]["T"])
        ok6 = True
        for t in sorted({A.T_MIN, H - 2, tk.shape[0] - 1}):
            w, m = A.window(tk, t, H)
            s = t - H + 1
            npad = max(0, -s)
            ok6 &= bool(np.array_equal(w[npad:], np.asarray(full[max(0, s):t + 1, s0:s1])) and not w[:npad].any() and m.sum() == H - npad)
        res["controls"]["c6_window"] = {"H": H, "PASS": bool(ok6)}
        res["controls"]["k3_token_slice"] = {"slice": [s0, s1], "tokens": int(tk.shape[1]),
                                             "PASS": bool(tk.shape[1] == sum(cfg["splits"]) and (a.arm != "G25D" or (s0 == 40 and np.array_equal(np.asarray(tk[0]), np.asarray(full[0, 40:72])))))}
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(a.train_seed)
        head = G.make_grid_head(H, cfg["dil"], cfg["splits"]).to(dev)
        res["n_params"] = int(sum(p.numel() for p in head.parameters()))
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
        idx = [(ci, int(t)) for ci, dd in enumerate(fit_d) for t in A.window_ends(dd["tok"].shape[0])]
        gen = np.random.default_rng(a.train_seed)

        def batch(pairs):
            ws = [A.window(fit_d[c]["tok"], t, H) for c, t in pairs]
            x = TA.to_x(torch, np.stack([w for w, _ in ws]), dev)
            v = torch.from_numpy(np.stack([m for _, m in ws])).to(dev)
            f = lambda key: torch.tensor([fit_d[c][key][t] for c, t in pairs], dtype=torch.float32, device=dev)  # noqa: E731
            return x, v, f("pres"), f("gap"), f("clos"), f("d")

        losses, dl, ckpts, t1 = [], [], {}, time.time()
        for step in range(1, a.steps + 1):
            pairs = [idx[i] for i in gen.integers(0, len(idx), 64)]
            x, v, p, g, c_, d_ = batch(pairs)
            t = A.loss_terms(head(x, v), p, g, c_, d_)
            loss = t["pres"] + t["gap"] + t["clos"] + t["d"]
            if step == 1:
                # c8: the targets in the loss are the declared label, recomputed from the label file, and (fine) differ from the coarse label
                pairs1 = pairs
                decl_c, decl_d, coarse_d = [], [], []
                for c, tt in pairs1:
                    r = fit[c]
                    _, _, cc = labels(r, r["T"])
                    cd = (labels_fine(r, r["T"])[2] if a.label == "fine" else cc)
                    decl_c.append(cd[tt]); decl_d.append(A.d_labels(cd)[tt]); coarse_d.append(A.d_labels(cc)[tt])
                decl_c, decl_d, coarse_d = (np.asarray(x, np.float64) for x in (decl_c, decl_d, coarse_d))
                eq = lambda x, y: bool(np.array_equal(np.isnan(x), np.isnan(y)) and np.allclose(np.nan_to_num(x), np.nan_to_num(y), rtol=0, atol=1e-5))  # noqa: E731
                both = np.isfinite(decl_d) & np.isfinite(coarse_d)
                ndiff = int((np.abs(decl_d[both] - coarse_d[both]) > 1e-9).sum())
                ok_eq = eq(c_.detach().cpu().double().numpy(), decl_c) and eq(d_.detach().cpu().double().numpy(), decl_d)
                ok8 = ok_eq and (ndiff > 0 if a.label == "fine" else ndiff == 0)
                res["controls"]["c8_label_reached_loss"] = {"label": a.label, "windows": len(pairs1), "targets_equal_declared": bool(ok_eq),
                                                            "d_differs_from_coarse": ndiff, "frames_both_finite": int(both.sum()), "PASS": bool(ok8)}
                gw = torch.autograd.grad(t["d"], head.out.weight, retain_graph=True)[0]
                res["controls"]["c7_d_trained"] = {"grad_abs_d_row": float(gw[3].abs().sum()), "grad_abs_other_rows": float(gw[:3].abs().sum()),
                                                   "PASS": bool(float(gw[3].abs().sum()) > 0 and float(gw[:3].abs().sum()) == 0.0)}
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.item()))
            dl.append(float(t["d"].item()))
            if step % a.ckpt_every == 0 or step == a.steps:
                pth = os.path.join(a.out, "head_%d.pt" % step)
                torch.save(head.state_dict(), pth)
                ckpts[step] = F.sha_file(pth)
                print("step", step, "loss100", round(float(np.mean(losses[-100:])), 4), "s", round(time.time() - t1, 1), flush=True)
        n1 = min(1000, len(losses) // 2)
        tr = time.time() - t1
        res["train"] = {"steps": len(losses), "windows_fit": len(idx), "seconds": round(tr, 1), "s_per_step": round(tr / max(1, len(losses)), 4),
                        "loss_first1000": round(float(np.mean(losses[:n1])), 4), "loss_last1000": round(float(np.mean(losses[-n1:])), 4),
                        "d_loss_first1000": round(float(np.mean(dl[:n1])), 4), "d_loss_last1000": round(float(np.mean(dl[-n1:])), 4),
                        "finite": bool(np.isfinite(losses).all()), "ckpt_sha256": {str(s): h for s, h in ckpts.items()}}
        res["controls"]["c1_run"] = {"steps_done": len(losses), "PASS": bool(np.isfinite(losses).all() and len(losses) == a.steps and np.mean(losses[-n1:]) < np.mean(losses[:n1]))}
        rec = os.path.join(a.out, "head_%d.pt" % a.steps)
        head.load_state_dict(torch.load(rec, map_location=dev))
        head.eval()
        res["controls"]["c4_checkpoint"] = {"sha256_at_save": ckpts.get(a.steps), "sha256_at_read": F.sha_file(rec), "PASS": ckpts.get(a.steps) == F.sha_file(rec)}
        del fit_d
        ref = None
        if a.ref_ckpt:
            hr = F.sha_file(a.ref_ckpt)
            if not (a.ref_sha and hr.startswith(a.ref_sha)):
                raise RuntimeError("reference checkpoint sha256 %s does not start with %s" % (hr[:16], a.ref_sha))
            c = A.ARMS["K25D"]
            ref = A.make_acc_head(c["H"], c["dil"], c["motion"]).to(dev)
            ref.load_state_dict(torch.load(a.ref_ckpt, map_location=dev))
            ref.eval()
            res["ref"] = {"ckpt": a.ref_ckpt, "sha256": hr, "arm": "K25D (card ADD153), 4x10 tokens = store tokens 0..39"}

        def stream(recs):
            out, tt = [], time.time()
            for r in recs:
                st, v = load(r)
                pres, g, clos = labels(r, r["T"])
                P, Gp, C, Dd = TA.head_outputs(torch, head, st[:, s0:s1], dev, H)
                pc = {"v": v, "pres_lab": pres, "gap_lab": g, "clos_lab": clos, "clos_lab2": A.closing_labels(pres, g, run_max=10), "d_lab": A.d_labels(clos),
                      "pres_head": P, "gap_head": Gp, "clos_head": C, "d_head": Dd}
                if ref is not None:
                    _, _, pc["clos_ref"], pc["d_ref"] = TA.head_outputs(torch, ref, st[:, 0:40], dev, 25)
                out.append(pc)
            return out, time.time() - tt

        def summarise(pcs):
            cs = [A.clip_sums(A.clip_vectors(d)) for d in pcs]
            q = A.reads(cs)
            rq = F.read_quantities(pcs)
            q["S"], q["gap_mae_m"], q["presence_auc"] = rq["S"], rq["gap_mae_m"], rq["presence_auc"]
            return q, cs

        pho, s_ho = stream(ho)
        pev, s_ev = stream(evm)
        res["timing"].update({"read_held_out_s": round(s_ho, 1), "read_eval_s": round(s_ev, 1)})
        for w, pcs in (("held_out", pho), ("eval141", pev)):
            q, cs = summarise(pcs)
            res[w] = q
            res["dA_floor_" + w] = A.paired(cs, "A", cs, "A_floor", seed=151)
            if ref is not None:
                cr = [A.clip_sums(A.clip_vectors(dict(d, clos_head=d["clos_ref"], d_head=d["d_ref"]))) for d in pcs]
                res["paired_vs_K25D_" + w] = {"S_ref": A.reads(cr)["S"], "A_ref": A.reads(cr)["A"], "dS": A.paired(cs, "S", cr, "S", seed=150), "dA": A.paired(cs, "A", cr, "A", seed=150)}
        res["held_out_halves"] = [summarise(pho[0::2])[0], summarise(pho[1::2])[0]]
        pq = A.reads([A.clip_sums(A.clip_vectors(dict(d, clos_head=d["clos_lab"], d_head=d["d_lab"]))) for d in pho])
        res["controls"]["c3_planted_read"] = {"S": pq["S"], "A": pq["A"], "PASS": bool(abs(pq["S"] - 1.0) < 1e-9 and abs(pq["A"] - 1.0) < 1e-9)}
        ok = all(v["PASS"] for v in res["controls"].values())
        res["controls_all_pass"] = ok
        if ok:
            res["name"] = A.name_of(res["held_out"]["A"], res["dA_floor_held_out"]["ci95"][0], res["held_out"]["S"], prefix="FINELABEL")
            res["eval141_name"] = A.name_of(res["eval141"]["A"], res["dA_floor_eval141"]["ci95"][0], res["eval141"]["S"], prefix="FINELABEL")
    except Exception as ex:                                                                     # noqa: BLE001
        res["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:500])
        res["traceback"] = traceback.format_exc()[-2000:]
        res.setdefault("name", None)
    json.dump(res, open(os.path.join(a.out, "GRID.json"), "w", encoding="utf-8"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ("traceback", "held_out_halves")}, indent=1, default=float), flush=True)
    if not a.no_marker:
        print("QUEUE-COMPLETE", time.strftime("%Y-%m-%dT%H:%M:%S"), flush=True)
    return res


if __name__ == "__main__":
    main()
    sys.exit(0)
