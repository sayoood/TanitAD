"""HEADDIAG_DS (T1, navtest): headdiag.py re-run with the DATA-SCALE 185-log heads (datascale/run1/dsh_s0, dsh_s1) and the run1 heads as reference.
Identical definitions/estimator to E:/Projects/TanitAD-artifacts/headdiag/headdiag.py (zeroed set, p_fail=1-sig(nc)sig(dac), 5-fold log-CV tau, paired log-cluster
bootstrap 10,000 draws seed 20260927). Additions: precision at recall 0.75, separate NC / DAC zeroed-set AUCs, DAC_SENSITIVITY-style miss rate.  CPU only."""
import json, sys, os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, "E:/Projects/TanitAD-artifacts/headdiag")
import safehead_data_export as D
A = "E:/Projects/TanitAD-artifacts/"; OUT = A + "headdiag_ds/"; SH = A + "safehead/run1/"; DS = A + "datascale/run1/"
M = ("nc", "dac", "ttc", "ep", "c", "ddc", "pdms"); ROWS = (0, 1, 3, 5)


class Boot:
    def __init__(self, logs, n_boot=10000, seed=20260927):
        ul = sorted(set(logs)); pos = {l: i for i, l in enumerate(ul)}
        self.li = np.array([pos[l] for l in logs]); self.L = len(ul)
        self.n = np.bincount(self.li, minlength=self.L).astype(float)
        self.D = np.random.default_rng(seed).integers(0, self.L, (n_boot, self.L)); self.nD = self.n[self.D].sum(1)
    def ci(self, v):
        v = np.asarray(v, float); s = np.bincount(self.li, weights=v, minlength=self.L); m = s[self.D].sum(1) / self.nD
        return {"point": float(v.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5))}

def sig(x): x = np.asarray(x, np.float32); return 1.0 / (1.0 + np.exp(-x))
def pfail(L): return 1 - sig(L[..., 0]) * sig(L[..., 1])

if __name__ == "__main__":
    rows = {}
    for f in ("full_C1_s0of2.jsonl", "full_C1_s1of2.jsonl"):
        for ln in open(A + "scorer_gym_20261107/p5c_next/propscore/" + f, encoding="utf-8"):
            if ln.strip(): r = json.loads(ln); rows[r["token"]] = r
    z = np.load(A + "trkscore/work/trk_c1/trk_c1.npz", allow_pickle=True)
    tok = [str(t) for t in z["token"]]; kship = z["k_ship"].astype(int); BL = z["s_plan"].astype(np.float32); N = len(tok); ar = np.arange(N)
    logs = [rows[t]["log"] for t in tok]
    T = {m: np.array([rows[t]["tr"][m] for t in tok], np.float64) for m in M}
    a = D.agg32(BL); assert (a.argmax(1) == kship).all()
    c = D.load_cache(SH + "nt_sealed.csv", splits=("navtest",), require_sealed=True, labels=False)
    ci = {t: i for i, t in enumerate(c["token"])}; I = np.array([ci[t] for t in tok])
    S = c["s"][I]; CL = c["logits"][I]; CP = c["pick"][I]; del c
    chk = {"cache_pick_eq_kship": int((CP == kship).sum()), "max_abs_cache_logit_vs_trk_c1_splan": float(np.abs(CL - BL).max()), "N": N}
    print(chk, flush=True)
    passing = (T["nc"] > 0) & (T["dac"] > 0)
    pd_ship = T["pdms"][ar, kship]; nc_s, dac_s = T["nc"][ar, kship], T["dac"][ar, kship]
    zeroed = ((nc_s == 0) | (dac_s == 0)) & passing.any(1); nz = ~zeroed
    z_nc = (nc_s == 0) & passing.any(1); z_dac = (dac_s == 0) & passing.any(1)
    chk.update({"n_zeroed": int(zeroed.sum()), "n_zeroed_nc": int(z_nc.sum()), "n_zeroed_dac": int(z_dac.sum())})
    bt = Boot(logs); ulogs = sorted(set(logs)); fold = np.array([{l: i % 5 for i, l in enumerate(ulogs)}[l] for l in logs])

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
        for f in range(5):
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
                "switch_rate_of_read_pick": float((D.select(L) != kship).mean()), "max_abs_dlogit_vs_C1": float(np.abs(L - BL).max())}
    res = {"checks": chk, "c1_step0": entry(BL), "arms": {}}
    print("c1", res["c1_step0"]["auc_zeroed"], res["c1_step0"]["veto_oof"]["pdms"], flush=True)
    for fam, base, names in (("ds185", DS, ("dsh_s0", "dsh_s1")), ("run1_35", SH, ("sh_s0", "sh_s1"))):
        for nm in names:
            for st in (250, 500, 1000, 2000):
                h = D.load_head(f"{base}{nm}/head_step{st:05d}.npz")
                L = D.delta_logits(BL, S, h["W"], h["b"], h["W0"], h["b0"], ROWS)
                e = entry(L); res["arms"][f"{fam}/{nm}/{st}"] = e
                print(fam, nm, st, "auc", round(e["auc_zeroed"], 4), "veto", round(e["veto_oof"]["pdms"]["point"], 4), e["veto_oof"]["pdms"]["lo"], "nsw", e["veto_oof"]["n_switched"], "hit", e["veto_oof"]["n_switched_zeroed"], flush=True)
                json.dump(res, open(OUT + "HEADDIAG_DS_T1.json", "w"), indent=1)
    print("DONE")
