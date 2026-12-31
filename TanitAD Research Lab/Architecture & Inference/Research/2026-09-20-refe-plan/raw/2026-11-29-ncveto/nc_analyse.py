"""nc_analyse.py -- NC-VETO feasibility analysis (numpy only; tanitad venv). Reads ncveto/full/nc_*.npz (nc_dump.py) + the banked C1 table.
Writes ncveto/NC_FEASIBILITY.json and ncveto/NC_RESULTS_AUTO.md. DESCRIPTIVE, T1 (navtest tracked harness). Seed 20260927, 10,000 draws, log-cluster bootstrap
(Boot copied from vetodiag.py). Tolerates a partial dump (restricts to dumped tokens) for smoke runs: the JSON records n."""
import glob, json, sys
import numpy as np

A = "E:/Projects/TanitAD-artifacts/"
OUT = A + "ncveto/"
FULLDIR = sys.argv[1] if len(sys.argv) > 1 else OUT + "full/"
M = ("nc", "dac", "ttc", "ep", "c", "ddc", "pdms")


class Boot:
    def __init__(self, logs, n_boot=10000, seed=20260927):
        ul = sorted(set(logs)); pos = {l: i for i, l in enumerate(ul)}
        self.li = np.array([pos[l] for l in logs]); self.L = len(ul)
        self.n = np.bincount(self.li, minlength=self.L).astype(float)
        self.D = np.random.default_rng(seed).integers(0, self.L, (n_boot, self.L))
        self.nD = self.n[self.D].sum(1)

    def draws(self, v):
        s = np.bincount(self.li, weights=np.asarray(v, float), minlength=self.L)
        return s[self.D].sum(1) / self.nD

    def ci(self, v):
        v = np.asarray(v, float); m = self.draws(v)
        return {"point": float(v.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5))}

    def ratio(self, num, den):
        mn, md = self.draws(num), self.draws(den)
        r = mn / md
        return {"point": float(np.mean(num) / np.mean(den)), "lo": float(np.percentile(r, 2.5)), "hi": float(np.percentile(r, 97.5))}


def agg32(L):
    L = np.asarray(L, np.float32)
    p = 1.0 / (1.0 + np.exp(-L))
    return (p[..., 0] * p[..., 1]) * (5 * p[..., 2] + 5.0 * p[..., 3] + 2 * p[..., 4]) / (7 + 5.0)


# ---- C1 table
rows = {}
for f in ("full_C1_s0of2.jsonl", "full_C1_s1of2.jsonl"):
    for ln in open(A + "scorer_gym_20261107/p5c_next/propscore/" + f, encoding="utf-8"):
        if ln.strip():
            r = json.loads(ln); rows[r["token"]] = r
z = np.load(A + "trkscore/work/trk_c1/trk_c1.npz", allow_pickle=True)
tok_all = [str(t) for t in z["token"]]
kship_all = z["k_ship"].astype(int); S_all = z["s_plan"].astype(np.float32)
pos_all = {t: i for i, t in enumerate(tok_all)}
# ---- dump
D = {}
for f in sorted(glob.glob(FULLDIR + "nc_*of*_part*.npz")):
    if f.endswith(".tmp.npz"): continue
    d = np.load(f, allow_pickle=True)
    for k in d.files: D.setdefault(k, []).append(d[k])
D = {k: np.concatenate(v) for k, v in D.items()}
dtok = [str(t) for t in D["token"]]
sel = np.array([pos_all[t] for t in dtok])
N = len(dtok)
kship = kship_all[sel]; S = S_all[sel]
logs = [rows[t]["log"] for t in dtok]
T = {m: np.array([rows[t]["tr"][m] for t in dtok], np.float64) for m in M}
ar = np.arange(N)
a = agg32(S)
assert int((a.argmax(1) == kship).sum()) == N
pd_ship = T["pdms"][ar, kship]
B = Boot(logs)
res = {"n": N, "full": N == 12146, "tier": "T1 navtest tracked harness (banked C1 table), DESCRIPTIVE",
       "estimator": "paired log-cluster bootstrap, 10,000 draws, seed 20260927, %d logs" % B.L}
res["mean_ship_pdms_x100"] = float(pd_ship.mean() * 100)
# controls
nc_c = D["nc_c"].astype(float)
res["control_c_eq_table_nc"] = {"equal": int((nc_c == T["nc"]).sum()), "of": int(nc_c.size)}
res["control_c2_eq_c"] = int((D["nc_c2"] == D["nc_c"]).sum())
nc_s = T["nc"][ar, kship]
dac_s = T["dac"][ar, kship]
passing = (T["nc"] > 0) & (T["dac"] > 0)
zeroed = ((nc_s == 0) | (dac_s == 0)) & passing.any(1)
S138 = zeroed & (nc_s == 0)
res["n_ship_nc0_all"] = int((nc_s == 0).sum()); res["n_S138_zeroed_nc0_with_passing_alt"] = int(S138.sum())
res["n_ship_nc0_with_nc_pos_alt"] = int(((nc_s == 0) & (T["nc"] > 0).any(1)).sum())

# ---- Q1 decomposition (ship picks with NC==0), event detail from variant c at [token, kship]
ev = {k: D[k][ar, kship] for k in ("e_t", "e_cls", "e_ctype", "e_speed", "e_int0", "e_dist", "e_bear", "e_stopped", "e_multi")}
m_nc0 = nc_s == 0
CLSN = {0: "vehicle", 1: "pedestrian", 2: "bicycle"}
CTN = {0: "ACTIVE_FRONT", 1: "STOPPED_TRACK", 2: "ACTIVE_LATERAL(+multi-lane/offroad)", 3: "ACTIVE_REAR", 4: "STOPPED_EGO"}
ok_ev = ~np.isnan(ev["e_t"][m_nc0]).any()
res["ship_nc0_events_all_present"] = bool(ok_ev)
alt_nc = np.where(T["nc"] > 0, a, -np.inf); k_c = alt_nc.argmax(1); has_c = (T["nc"] > 0).any(1)
gain_c = np.where(m_nc0 & has_c, T["pdms"][ar, k_c] - pd_ship, 0.0)       # per-token PDMS gain of the perfect NC veto
res["ceiling_c_gain_x100_over_N"] = float(gain_c.sum() / N * 100)


def cat_table(mask, key, names, extra=None):
    out = {}
    for v, nm in names.items():
        mm = mask & (ev[key] == v)
        out[nm] = {"n": int(mm.sum()), "gain_x100_over_N": float(gain_c[mm].sum() / N * 100)}
    return out


def bins(mask, key, edges, names=None):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        mm = mask & (ev[key] >= lo) & (ev[key] < hi)
        out["[%g,%g)" % (lo, hi)] = {"n": int(mm.sum()), "gain_x100_over_N": float(gain_c[mm].sum() / N * 100)}
    return out


Q1 = {"class": cat_table(m_nc0, "e_cls", CLSN), "collision_type": cat_table(m_nc0, "e_ctype", CTN),
      "present_at_t0": {"yes": {"n": int((m_nc0 & (ev["e_int0"] == 1)).sum()), "gain_x100_over_N": float(gain_c[m_nc0 & (ev["e_int0"] == 1)].sum() / N * 100)},
                        "no (appears later)": {"n": int((m_nc0 & (ev["e_int0"] == 0)).sum()), "gain_x100_over_N": float(gain_c[m_nc0 & (ev["e_int0"] == 0)].sum() / N * 100)}},
      "stopped_track(|v|<=0.05 at first sight)": {"stopped": {"n": int((m_nc0 & (ev["e_stopped"] == 1)).sum()), "gain_x100_over_N": float(gain_c[m_nc0 & (ev["e_stopped"] == 1)].sum() / N * 100)},
                                                  "moving": {"n": int((m_nc0 & (ev["e_stopped"] == 0)).sum()), "gain_x100_over_N": float(gain_c[m_nc0 & (ev["e_stopped"] == 0)].sum() / N * 100)}},
      "first_collision_time_s": bins(m_nc0, "e_t", [0, 10, 20, 30, 41.0]),   # in 0.1 s steps: 0-1,1-2,2-3,3-4 s
      "agent_speed_mps_at_first_sight": bins(m_nc0, "e_speed", [0, 0.05, 0.5, 2, 5, 10, 100]),
      "dist_ego_centre_to_agent_centre_at_first_sight_m": bins(m_nc0, "e_dist", [0, 5, 10, 20, 30, 50, 1000]),
      "ego_in_multilane_or_offroad_at_collision": {"yes": int((m_nc0 & (ev["e_multi"] == 1)).sum()), "no": int((m_nc0 & (ev["e_multi"] == 0)).sum())}}
# cross: class x present x stopped
cross = {}
for cn, cv in CLSN.items():
    for pn, pv in (("t0", 1), ("later", 0)):
        for sn_, sv in (("stopped", 1), ("moving", 0)):
            mm = m_nc0 & (ev["e_cls"] == cn) & (ev["e_int0"] == pv) & (ev["e_stopped"] == sv)
            if mm.sum(): cross["%s|%s|%s" % (cv, pn, sn_)] = {"n": int(mm.sum()), "gain_x100_over_N": float(gain_c[mm].sum() / N * 100)}
Q1["cross_class_t0_motion"] = cross
bear = ev["e_bear"][m_nc0]
Q1["bearing_deg_at_first_sight(front |b|<45, side, rear |b|>135)"] = {
    "front": int((np.abs(bear) < 45).sum()), "side": int(((np.abs(bear) >= 45) & (np.abs(bear) <= 135)).sum()), "rear": int((np.abs(bear) > 135).sum())}
res["Q1_ship_nc0_decomposition"] = Q1
res["Q1_note_visibility"] = "UNVERIFIED: the v1.1 metric cache holds only a PDMObservation (boxes), no visibility/lidar-point count; distance and bearing at first sight are the only proxies."

# ---- Q2 veto bounds
VAR = {"c": ("(c) true future, all agents (CONTROL = ceiling)", "nc_c"),
       "d": ("(d) agents present at t0, TRUE future (perfect perception + perfect forecast)", "nc_d"),
       "a": ("(a) agents present at t0, constant-velocity forecast", "nc_a"),
       "b": ("(b) stationary-at-t0 agents (|v|<=0.05), held still", "nc_b"),
       "b2": ("(b2) agents |v|<=0.5 at t0, held still (v:=0)", "nc_b2")}
Q2 = {}
gains = {}
for v, (name, key) in VAR.items():
    pas = D[key] > 0
    k = np.where(pas, a, -np.inf).argmax(1)
    none = ~pas.any(1); k[none] = kship[none]
    sw = k != kship
    flag_ship = ~pas[ar, kship]
    r = {"name": name, "n_switched": int(sw.sum()), "n_ship_flagged": int(flag_ship.sum()), "n_no_survivor": int(none.sum()),
         "n_switched_pdms_better": int((sw & (T["pdms"][ar, k] > pd_ship)).sum()), "n_switched_pdms_worse": int((sw & (T["pdms"][ar, k] < pd_ship)).sum()),
         "flag_true_positive(ship really nc0)": int((flag_ship & m_nc0).sum()), "flag_false_positive(ship nc>0)": int((flag_ship & ~m_nc0).sum()),
         "recall_on_ship_nc0": float((flag_ship & m_nc0).sum() / max(m_nc0.sum(), 1)),
         "recall_on_S138": float((flag_ship & S138).sum() / max(S138.sum(), 1)),
         "n_ship_nc0_missed": int((~flag_ship & m_nc0).sum())}
    for m in ("pdms", "ep", "nc", "dac", "ttc", "c"):
        r[m] = B.ci((T[m][ar, k] - T[m][ar, kship]) * 100)
    gains[v] = (T["pdms"][ar, k] - pd_ship) * 100
    # ship pick's check in S138 split by presence/motion
    Q2[v] = r
res["Q2_veto"] = Q2
res["Q2_share_of_ceiling"] = {v: B.ratio(gains[v], gains["c"]) for v in VAR if v != "c"}
# who is missed: among ship nc0 picks, categories flagged by each variant
miss = {}
for v, (name, key) in VAR.items():
    flagged = ~(D[key] > 0)[ar, kship]
    miss[v] = {"by_present_stopped": {nm: {"flagged": int((m_nc0 & flagged & cond).sum()), "of": int((m_nc0 & cond).sum())}
                                       for nm, cond in (("t0_stopped", (ev["e_int0"] == 1) & (ev["e_stopped"] == 1)), ("t0_moving", (ev["e_int0"] == 1) & (ev["e_stopped"] == 0)),
                                                        ("appears_later", ev["e_int0"] == 0))},
               "by_class": {CLSN[c]: {"flagged": int((m_nc0 & flagged & (ev["e_cls"] == c)).sum()), "of": int((m_nc0 & (ev["e_cls"] == c)).sum())} for c in CLSN}}
res["Q2_flag_by_category"] = miss
json.dump(res, open(OUT + "NC_FEASIBILITY.json", "w"), indent=1)


# ---- markdown block
def f3(c): return "%+.3f [%+.3f, %+.3f]" % (c["point"], c["lo"], c["hi"])


L = ["# NC_RESULTS_AUTO (generated by nc_analyse.py; n = %d tokens, %d logs; %s)" % (N, B.L, res["estimator"]), "",
     "Controls: variant c nc == table tr.nc on %d / %d proposals; c2 == c on %d / %d." % (res["control_c_eq_table_nc"]["equal"], res["control_c_eq_table_nc"]["of"], res["control_c2_eq_c"], nc_c.size),
     "Ship picks with NC==0: %d; with an nc>0 alternative: %d; vetodiag's zeroed NC set (S138): %d." % (res["n_ship_nc0_all"], res["n_ship_nc0_with_nc_pos_alt"], res["n_S138_zeroed_nc0_with_passing_alt"]), "",
     "## Q2 veto bounds (delta vs C1, x100, tracked execution scored by the harness table)", "",
     "| checker | switched (better/worse) | dPDMS | dEP | dTTC | dNC | dDAC | recall on ship-NC0 | false flags | share of ceiling |", "|---|---|---|---|---|---|---|---|---|---|"]
for v in VAR:
    r = Q2[v]; sh = res["Q2_share_of_ceiling"].get(v)
    L.append("| %s | %d (%d/%d) | %s | %s | %s | %s | %s | %.3f | %d | %s |" % (r["name"], r["n_switched"], r["n_switched_pdms_better"], r["n_switched_pdms_worse"], f3(r["pdms"]), f3(r["ep"]), f3(r["ttc"]), f3(r["nc"]), f3(r["dac"]),
                                                                   r["recall_on_ship_nc0"], r["flag_false_positive(ship nc>0)"], ("%.3f [%.3f, %.3f]" % (sh["point"], sh["lo"], sh["hi"])) if sh else "1 (control)"))
L += ["", "## Q1 decomposition of the ship picks with NC==0 (n=%d); gain = PDMS gain of the perfect NC veto attributed to the category (x100 over N)" % res["n_ship_nc0_all"], ""]
for sec, dct in Q1.items():
    L.append("**%s**" % sec)
    if isinstance(dct, dict):
        for k2, v2 in dct.items():
            L.append("- %s: %s" % (k2, json.dumps(v2)))
    L.append("")
L += ["## Flag rate by category (ship NC==0 picks flagged by each checker)", ""]
for v in VAR:
    L.append("- %s: %s" % (v, json.dumps(miss[v])))
open(OUT + "NC_RESULTS_AUTO.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L[:20]))

# ---- assemble NC_FEASIBILITY.md = auto headline + static analysis text + auto results
import os
head = ["# NC-veto feasibility on C1's navtest picks (descriptive, T1)", "",
        "**AUTO HEADLINE (n = %d tokens, %d logs):** perfect NC veto (c, control) %s. " % (N, B.L, f3(Q2["c"]["pdms"]))
        + "; ".join("%s: %s (%.0f%% of ceiling, CI %.2f to %.2f)" % (v, f3(Q2[v]["pdms"]), 100 * res["Q2_share_of_ceiling"][v]["point"], res["Q2_share_of_ceiling"][v]["lo"], res["Q2_share_of_ceiling"][v]["hi"]) for v in ("d", "a", "b", "b2")), ""]
st = OUT + "NC_FEASIBILITY_static.md"
body = open(st, encoding="utf-8").read() if os.path.exists(st) else ""
open(OUT + "NC_FEASIBILITY.md", "w", encoding="utf-8").write("\n".join(head) + "\n" + body + "\n" + "\n".join(L) + "\n")
