"""HEADDIAG_DS T0 (navtrain out-of-fold, rebuilt-cache labels, NOT harness-exact).  Re-fits the 5 log-fold heads of each DATA-SCALE seed EXACTLY as
safehead_train.cv_select does (the trainer's own HeadModel/fit imported from ref/safehead_train.py = refe/ at commit 15170090; same data, seed, lr, steps, batch, gamma),
keeps each fold head's OOF logits at every saved step, and applies the HEADDIAG veto rule: tau chosen on the OTHER folds' OOF scores, applied to the held-out fold.
CONTROL: the re-fit's per-step OOF pdms / safety-miss must equal cv_select.json per_step (same seed).  CPU only, no gate token (analysis re-fit, not a launch)."""
import json, sys, os, types, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
from scipy.stats import rankdata
REF = "E:/Projects/TanitAD-artifacts/headdiag_ds/ref"
sys.path.insert(0, REF)
sys.modules["safehead_cvm"] = types.ModuleType("safehead_cvm")        # the trainer imports it at module level only; cv5m table code is not used here
import safehead_data as D
import safehead_train as ST
import torch
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
sys.path.insert(0, "E:/Projects/TanitAD-artifacts/headdiag_ds"); from headdiag_ds import Boot, pfail
A = "E:/Projects/TanitAD-artifacts/"; OUT = A + "headdiag_ds/"; DS = A + "datascale/run1/"
SAVE = (0, 250, 500, 1000, 2000); ROWS = [0, 1, 3, 5]; NF = 5

t0 = time.time()
c = D.load_cache(DS + "index_185_sealed.csv", splits=D.SPLITS_NAVTRAIN, require_sealed=True)
n = len(c["token"]); ar = np.arange(n); print("loaded", n, time.time() - t0, flush=True)
W0, b0 = D.c1_head_from_checkpoint("F:/safehead_cache/ckpt/C1/model_final.pt")
LG, SS, PK = c["logits"], c["s"], c["pick"]
logs = np.array(c["log"]); fol = D.cv_folds(logs, NF); tok_fold = np.array([fol[l] for l in logs])
Y = np.stack([c[D.ROW_LABEL_ALL[r]] for r in ROWS], -1).astype(np.float32)
St = torch.from_numpy(np.ascontiguousarray(SS)); Yt = torch.from_numpy(Y)
T = {m: c["tr_" + m].astype(np.float64) for m in ("nc", "dac", "ttc", "ep", "c", "ddc", "pdms")}
a = D.agg32(LG); assert (a.argmax(1) == PK).all(), "agg32 argmax != cache pick"
kship = PK.astype(int)
passing = (T["nc"] > 0) & (T["dac"] > 0)
nc_s, dac_s = T["nc"][ar, kship], T["dac"][ar, kship]
zeroed = ((nc_s == 0) | (dac_s == 0)) & passing.any(1); z_nc = (nc_s == 0) & passing.any(1); z_dac = (dac_s == 0) & passing.any(1)
print("zeroed", int(zeroed.sum()), "nc", int(z_nc.sum()), "dac", int(z_dac.sum()), flush=True)
bt = Boot(list(logs)); fold = tok_fold
pd_ship = T["pdms"][ar, kship]
M = ("nc", "dac", "ttc", "ep", "c", "ddc", "pdms")
def auc(v, pos):
    neg = ~pos; r = rankdata(v); n1, n0 = pos.sum(), neg.sum(); return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def prec_at_recall(v, rec):
    o = np.argsort(-v, kind="mergesort"); hit = np.cumsum(zeroed[o]); k = int(np.searchsorted(hit, np.ceil(rec * zeroed.sum()))) + 1
    thr = v[o][k - 1]; fl = v >= thr
    return {"flagged": int(fl.sum()), "precision": float((fl & zeroed).sum() / fl.sum()), "recall": float((fl & zeroed).sum() / zeroed.sum())}
grid = [0.001, 0.005, 0.01, 0.02, 0.03] + [round(x, 2) for x in np.arange(0.05, 0.951, 0.05)] + [1.0]
def veto(PFall):
    PFs = PFall[ar, kship]
    def apply(tau):
        sel = kship.copy(); ok = PFall <= tau; alt = np.where(ok, a, -np.inf).argmax(1); do = (PFs > tau) & ok.any(1); sel[do] = alt[do]; return sel
    selpd = {t: T["pdms"][ar, apply(t)] for t in grid}
    sel_oof = kship.copy(); taus = []
    for f in range(NF):
        tr = fold != f; best = max(grid, key=lambda t: (selpd[t][tr].mean(), t)); taus.append(best); s = apply(best); sel_oof[fold == f] = s[fold == f]
    sw = sel_oof != kship; d = {m: bt.ci((T[m][ar, sel_oof] - T[m][ar, kship]) * 100) for m in M}
    d.update({"fold_taus": taus, "n_switched": int(sw.sum()), "n_switched_zeroed": int((sw & zeroed).sum()),
              "precision": float((sw & zeroed).sum() / max(sw.sum(), 1)), "recall": float((sw & zeroed).sum() / zeroed.sum()),
              "n_pdms_worse": int((sw & (T["pdms"][ar, sel_oof] < pd_ship)).sum()), "n_pdms_better": int((sw & (T["pdms"][ar, sel_oof] > pd_ship)).sum())})
    d["insample_best_tau_dPDMS_NOT_A_RESULT"] = max(float((T["pdms"][ar, apply(t)] - pd_ship).mean() * 100) for t in grid)
    return d
def entry(L):
    pfa = pfail(L); pfh = pfa[ar, kship]
    return {"auc_zeroed": auc(pfh, zeroed), "auc_zeroed_nc_only": auc(pfh, z_nc), "auc_zeroed_dac_only": auc(pfh, z_dac),
            "auc_nc_logit_vs_nc_zeroed": auc(-L[ar, kship, 0], z_nc), "auc_dac_logit_vs_dac_zeroed": auc(-L[ar, kship, 1], z_dac),
            "prec_recall": {f"rec{int(r*100)}": prec_at_recall(pfh, r) for r in (.25, .5, .75)}, "veto_oof": veto(pfa),
            "switch_rate_of_read_pick": float((D.select(L) != kship).mean())}
res = {"n": n, "n_logs": len(set(logs)), "n_zeroed": int(zeroed.sum()), "n_zeroed_nc": int(z_nc.sum()), "n_zeroed_dac": int(z_dac.sum()),
       "label_caveat": "rebuilt-cache tr_* labels (DATA_CONTRACT: approximate, not harness-exact) -> T0, not T1", "c1_step0": entry(LG), "arms": {}}
print("c1 T0 auc", res["c1_step0"]["auc_zeroed"], "veto", res["c1_step0"]["veto_oof"]["pdms"], flush=True)
for seed in (0, 1):
    cvs = json.load(open(f"{DS}dsh_s{seed}/cv_select.json"))
    oof = {s: np.zeros((n, D.N_PROP, D.N_OUT), np.float32) for s in SAVE}
    for k in range(NF):
        trk, tek = np.where(tok_fold != k)[0], np.where(tok_fold == k)[0]
        Mk = ST.HeadModel(ROWS, 0, W0, b0, 3e-4, None, seed)
        def on_save(step, st, tek=tek):
            oof[step][tek] = D.head_logits(LG[tek], SS[tek], ST.head_dict(st, W0, b0, ROWS, 0))
        ST.fit(Mk, St[torch.from_numpy(trk)], Yt[torch.from_numpy(trk)], steps=2000, batch=32, gamma=2.0, seed=seed, save=set(SAVE), on_save=on_save, metrics=None, extra_label=None)
        print("seed", seed, "fold", k, "done", round(time.time() - t0), flush=True)
    ctrl = {}
    for s in SAVE:
        k = D.select(oof[s]); p = T["pdms"][ar, k]; safe = (T["nc"] == 1) & (T["dac"] == 1) & (T["ttc"] == 1)
        miss = float(((~safe[ar, k]) & safe.any(1)).mean()); rec = cvs["per_step"][str(s)]
        ctrl[str(s)] = {"refit_oof_pdms": float(p.mean() * 100), "recorded_oof_pdms": rec["oof_pdms"], "refit_miss": miss, "recorded_miss": rec["oof_safety_miss_rate"],
                        "abs_diff_pdms": abs(float(p.mean() * 100) - rec["oof_pdms"])}
    res.setdefault("control_refit_vs_cv_select", {})[f"s{seed}"] = ctrl
    print("control", seed, {s: round(v["abs_diff_pdms"], 6) for s, v in ctrl.items()}, flush=True)
    for s in SAVE[1:]:
        e = entry(oof[s]); res["arms"][f"ds185/dsh_s{seed}/{s}"] = e
        print("T0 seed", seed, "step", s, "auc", round(e["auc_zeroed"], 4), "veto", round(e["veto_oof"]["pdms"]["point"], 4), round(e["veto_oof"]["pdms"]["lo"], 4), "nsw", e["veto_oof"]["n_switched"], "hit", e["veto_oof"]["n_switched_zeroed"], flush=True)
        json.dump(res, open(OUT + "HEADDIAG_DS_T0.json", "w"), indent=1)
print("DONE", time.time() - t0)
