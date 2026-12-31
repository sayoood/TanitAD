"""CPU-only read of A1's banked fan + banked per-candidate NAVSIM v1.1 sub-scores: what could a better GENERATOR give the pick,
if the rank key stays what it is? No fit, no training. Rank key = the banked emitted sel_idx."""
import json, os, sys
import numpy as np
FAN, SCD, OUT = sys.argv[1:4]
f = np.load(FAN, allow_pickle=False)
tok = f["token"].astype(str); sel = f["sel_idx"].astype(int); at = f["anchor_traj"].astype(np.float64)
key = f["sel_score_v3"].astype(np.float64)
n, c = at.shape[:2]
S = {k: np.full((n, c), np.nan) for k in ("nc", "dac", "ep", "ttc", "c", "pdms")}
for i, t in enumerate(tok):
    z = np.load(os.path.join(SCD, t + ".npz"), allow_pickle=False)
    for k in S: S[k][i] = z[k]
pd = S["pdms"]; ar = np.arange(n)
own = pd[ar, sel]; r = {"n": int(n), "c": int(c), "nan": int(np.isnan(pd).sum())}
srt = -np.sort(-pd, 1)
r["own"] = own.mean()*100; r["oracle"] = srt[:,0].mean()*100; r["fan_mean"] = pd.mean()*100
r["fan@10"] = srt[:, 9].mean()*100; r["fan@50"] = srt[:, 49].mean()*100
order = np.argsort(-key, 1); top16 = order[:, :16]
r["argmax_key_eq_sel"] = float((order[:,0]==sel).mean())
r["top16_mean"] = np.take_along_axis(pd, top16, 1).mean()*100
r["own_loss_terms"] = {"P(nc<1)": float((S["nc"][ar,sel]<1).mean()), "P(dac<1)": float((S["dac"][ar,sel]<1).mean()),
  "P(ttc<1)": float((S["ttc"][ar,sel]<1).mean()), "P(c<1)": float((S["c"][ar,sel]<1).mean()), "ep": float(S["ep"][ar,sel].mean())}
def form(nc,dac,ttc,cc,ep): return nc*dac*(5*ttc+5*ep+2*cc)/12
o = {k: S[k][ar, sel] for k in S}
r["formula_maxabs"] = float(np.abs(form(o["nc"],o["dac"],o["ttc"],o["c"],o["ep"])-own).max())
# what fixing ONE term on the picked plan is worth, others held (a ceiling per term)
one = np.ones(n)
r["fix_term_ceiling"] = {"nc": (form(one,o["dac"],o["ttc"],o["c"],o["ep"])-own).mean()*100, "dac": (form(o["nc"],one,o["ttc"],o["c"],o["ep"])-own).mean()*100,
  "ttc": (form(o["nc"],o["dac"],one,o["c"],o["ep"])-own).mean()*100, "ep": (form(o["nc"],o["dac"],o["ttc"],o["c"],one)-own).mean()*100,
  "nc+dac+ttc": (form(one,one,one,o["c"],o["ep"])-own).mean()*100}
# local headroom: knots at .5 1 1.5 2 3 4 s (first 6) are what NAVSIM's 4 s horizon scores
P = at[:, :, :6]; pk = P[ar, sel][:, None]
d = np.linalg.norm(P - pk, axis=-1).max(-1)     # max pointwise distance to the picked plan over 4 s, metres
loc = {}
for rad in (0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0):
    m = d <= rad
    best = np.where(m, pd, -1).max(1)
    cnt = m.sum(1)
    mean_loc = np.where(m, pd, 0).sum(1)/cnt
    fail = (o["nc"] < 1) | (o["dac"] < 1) | (o["ttc"] < 1)
    ok = np.where(m, (S["nc"]==1)&(S["dac"]==1)&(S["ttc"]==1), False).any(1)
    loc[str(rad)] = {"H_local": (best-own).mean()*100, "mean_neighbours": float(cnt.mean()-1), "frac_tokens_no_neighbour": float((cnt==1).mean()),
      "local_mean_minus_own": (mean_loc-own).mean()*100, "failing_picks_with_safe_neighbour": float(ok[fail].mean()), "P_fail": float(fail.mean())}
r["local"] = loc
# reward spread among near neighbours of the top-16 candidates (a proxy for a 4-sample group): each with its 3 nearest fan members
T = np.take_along_axis(at, top16[:, :, None, None], 1)[:, :, :6]
std0 = []; nd = []; gatevar = []
for i in range(n):
    dd = np.linalg.norm(T[i][:, None] - P[i][None], axis=-1).max(-1)   # 16 x 149
    nn = np.argsort(dd, 1)[:, :4]                                       # itself + 3 nearest
    g = pd[i][nn]; std0.append((g.max(1)-g.min(1)) < 1e-6)
    nd.append(np.take_along_axis(dd, nn, 1)[:, 1:].mean(1))
    gate = ((S["nc"][i]<1)|(S["dac"][i]<1))[nn]; gatevar.append(gate.any(1)&~gate.all(1))
std0 = np.array(std0); nd = np.array(nd); gatevar = np.array(gatevar)
r["nn4"] = {"frac_groups_zero_spread": float(std0.mean()), "median_nn_dist_m": float(np.median(nd)), "frac_groups_mixed_gate": float(gatevar.mean()),
  "frac_tokens_all16_zero": float(std0.all(1).mean())}
r["frac_fan_ge"] = {str(b): float((pd >= b).mean()) for b in (0.9, 0.95, 0.99, 1.0-1e-6)}
r["frac_top16_ge"] = {str(b): float((np.take_along_axis(pd, top16, 1) >= b).mean()) for b in (0.9, 0.95, 0.99, 1.0-1e-6)}
r["own_ge"] = {str(b): float((own >= b).mean()) for b in (0.9, 0.95, 0.99, 1.0-1e-6)}
r["fan_fail_gate"] = float(((S["nc"]<1)|(S["dac"]<1)).mean()); r["top16_fail_gate"] = float(np.take_along_axis(((S["nc"]<1)|(S["dac"]<1)), top16, 1).mean())
json.dump(r, open(OUT, "w"), indent=1, default=float); print(json.dumps(r, indent=1, default=float))
