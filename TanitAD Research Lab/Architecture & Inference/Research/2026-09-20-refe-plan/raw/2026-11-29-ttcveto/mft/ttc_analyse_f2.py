"""ttc_analyse.py -- TTC-VETO feasibility analysis (numpy only; tanitad venv). Reads ttcveto/full/ttc_*.npz (ttc_dump.py) + the banked C1 table.
Usage: python ttc_analyse.py [dump_dir] [out_dir]   (defaults: ttcveto/full/, ttcveto/). Tolerates a partial dump (restricts to dumped tokens): the JSON records n.
DESCRIPTIVE, T1 (navtest tracked harness, banked C1 table). Estimator: paired log-cluster bootstrap, 10,000 draws, seed 20260927, 136 navtest logs (Boot copied from selector_lab/lab_common.py = vetodiag.py).
It answers "another draw of logs", not "another training run" (H-ESTIM-SEED-1). Nothing here is tuned on navtest.

RULES FIXED BEFORE ANY RESULT WAS LOOKED AT:
 variants      : c (cache observation; = oracle ceiling and control), d (t0 agents, true future), a (t0 agents, constant velocity), b (stationary-at-t0 + static, held still). c2 is a control only.
 checker bits  : variant v's own nc / ttc dump bits (survive iff score > 0); DAC bit = the banked table's TRUE dac (oracle; the VDAC-TRK stand-in).
 checkers      : ttc | nc_ttc | dac_nc_ttc | dac_ttc   (dac_ttc = the MM's PART_B3 row, kept so the stand-in control reproduces +4.027 / +5.529)
 rankings      : ttc, nc_ttc          -> agg32, pdac*prog, pdac*p_ep      (C1's own DAC probability stays in the rank, as partB3_agent.py RANK2)
                 dac_nc_ttc, dac_ttc  -> agg32, prog, p_ep                (the DAC oracle replaces the p_dac factor, as partB3_agent.py RANK)
                 prog = (5 p_ep + 5 p_ttc + 2 p_c)/12, p_* = sigmoid(C1 logits), column order (nc, dac, ep, ttc, c)
 pick rule     : argmax of the ranking among survivors; no survivor -> C1's pick (partB3 pick_from).
 ceiling       : the SAME checker x ranking under variant c.  share = paired-bootstrap ratio mean(gain_v)/mean(gain_c).
No threshold is chosen after looking."""
import glob, json, sys
import numpy as np

A = "E:/Projects/TanitAD-artifacts/"
FULLDIR = sys.argv[1] if len(sys.argv) > 1 else A + "ttcveto/full/"
OUT = sys.argv[2] if len(sys.argv) > 2 else A + "ttcveto/"
M = ("nc", "dac", "ttc", "ep", "c", "ddc", "pdms")


class Boot:   # copied from selector_lab/lab_common.py / ncveto/nc_analyse.py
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


def sig(x):
    x = np.asarray(x, np.float32); return 1.0 / (1.0 + np.exp(-x))


def agg32(L):
    p = sig(L)
    return (p[..., 0] * p[..., 1]) * (5 * p[..., 2] + 5.0 * p[..., 3] + 2 * p[..., 4]) / (7 + 5.0)


rows = {}
for f in ("full_C1_s0of2.jsonl", "full_C1_s1of2.jsonl"):
    for ln in open(A + "scorer_gym_20261107/p5c_next/propscore/" + f, encoding="utf-8"):
        if ln.strip():
            r = json.loads(ln); rows[r["token"]] = r
z = np.load(A + "trkscore/work/trk_c1/trk_c1.npz", allow_pickle=True)
tok_all = [str(t) for t in z["token"]]
kship_all = z["k_ship"].astype(int); S_all = z["s_plan"].astype(np.float32)
pos_all = {t: i for i, t in enumerate(tok_all)}
D = {}
for f in sorted(glob.glob(FULLDIR + "ttc_*of*_part*.npz")):
    if f.endswith(".tmp.npz"): continue
    d = np.load(f, allow_pickle=True)
    for k in d.files: D.setdefault(k, []).append(d[k])
D = {k: np.concatenate(v) for k, v in D.items()}
dtok = [str(t) for t in D["token"]]
sel = np.array([pos_all[t] for t in dtok])
N = len(dtok); FULL = N == 12146
kship = kship_all[sel]; S = S_all[sel]
logs = [rows[t]["log"] for t in dtok]
T = {m: np.array([rows[t]["tr"][m] for t in dtok], np.float64) for m in M}
ar = np.arange(N)
a = agg32(S); p = sig(S)
assert int((a.argmax(1) == kship).sum()) == N
pd_ship = T["pdms"][ar, kship]
B = Boot(logs)
prog = (5 * p[..., 2] + 5 * p[..., 3] + 2 * p[..., 4]) / 12.0
pdac = p[..., 1]
res = {"n": N, "full": FULL, "tier": "T1 navtest tracked harness (banked C1 table), DESCRIPTIVE",
       "estimator": "paired log-cluster bootstrap, 10,000 draws, seed 20260927, %d logs" % B.L, "mean_ship_pdms_x100": float(pd_ship.mean() * 100)}

# ---------------- controls
ctl = {}
nprop = int(D["nc_c"].size)
ctl["1_ttc_c_eq_table"] = {"equal": int((D["ttc_c"] == T["ttc"]).sum()), "of": nprop}
ctl["2_nc_c_eq_table"] = {"equal": int((D["nc_c"] == T["nc"]).sum()), "of": nprop}
ctl["3_c2_eq_c_ttc"] = {"equal": int((D["ttc_c2"] == D["ttc_c"]).sum()), "of": nprop}
ctl["3_c2_eq_c_nc"] = {"equal": int((D["nc_c2"] == D["nc_c"]).sum()), "of": nprop}
ok123 = all(v["equal"] == v["of"] for v in ctl.values()) and (nprop == 777344 if FULL else True)
# control 5 (MM phantom fix): fewer agents can only raise nc / ttc scores; no phantoms => identical
nph = D["nph"].astype(int); z0 = nph == 0
c5 = {}
for v0, v in (("d0", "d"), ("a0", "a")):
    for m in ("nc", "ttc"):
        c5["%s_ge_%s_%s" % (v0, v, m)] = {"ok": int((D[m + "_" + v0] >= D[m + "_" + v] - 1e-12).sum()), "of": nprop}
        c5["%s_eq_%s_%s_where_nph0" % (v0, v, m)] = {"ok": int((D[m + "_" + v0][z0] == D[m + "_" + v][z0]).sum()), "of": int(z0.sum() * 64)}
ok5 = all(x["ok"] == x["of"] for x in c5.values())
ctl["5_phantom_monotone"] = c5
res["phantoms"] = {"tokens_with_phantom": int((nph > 0).sum()), "of": N, "mean_nph": float(nph.mean()), "max_nph": int(nph.max())}

# ---------------- checkers
dac_o = T["dac"] > 0


def bits(v):
    return {"nc": D["nc_" + v] > 0, "ttc": D["ttc_" + v] > 0}


def pick_from(ok, sc):
    k = np.where(ok, sc, -np.inf).argmax(1); none = ~ok.any(1); k[none] = kship[none]; return k


R2 = {"agg32": a, "pdac*prog": pdac * prog, "pdac*p_ep": pdac * p[..., 2]}
R1 = {"agg32": a, "prog": prog, "p_ep": p[..., 2]}
CHK = {"nc": (lambda b: b["nc"], R2), "ttc": (lambda b: b["ttc"], R2), "nc_ttc": (lambda b: b["nc"] & b["ttc"], R2),
       "dac_nc_ttc": (lambda b: dac_o & b["nc"] & b["ttc"], R1), "dac_ttc": (lambda b: dac_o & b["ttc"], R1)}
VARN = {"c": "c: true future, all agents (CONTROL = oracle ceiling)", "d": "d: agents present at t0, TRUE future",
        "a": "a: agents present at t0, constant-velocity forecast", "b": "b: stationary-at-t0 agents + static, held still",
        "d0": "d0: agents ANNOTATED in the t0 frame (cache phantoms excluded), TRUE future",
        "a0": "a0: agents ANNOTATED in the t0 frame (cache phantoms excluded), constant-velocity forecast",
        "d0m": "d0m: as d0, MAP-FREE checker (every map-derived NC / TTC term = True)",
        "a0m": "a0m: as a0, MAP-FREE checker (every map-derived NC / TTC term = True)"}
VB = {v: bits(v) for v in VARN}
ship_ttc0 = T["ttc"][ar, kship] == 0
ship_nc0 = T["nc"][ar, kship] == 0
res["n_ship_ttc0"] = int(ship_ttc0.sum()); res["ship_ttc0_rate"] = float(ship_ttc0.mean())
res["n_ship_nc0"] = int(ship_nc0.sum()); res["n_ship_dac0"] = int((T["dac"][ar, kship] == 0).sum())

cells = {}; gains = {}
for cn, (fn, RK) in CHK.items():
    for rn, sc in RK.items():
        for v in VARN:
            ok = fn(VB[v]); k = pick_from(ok, sc); sw = k != kship
            g = (T["pdms"][ar, k] - pd_ship) * 100
            gains[(cn, rn, v)] = g
            r = {m: B.ci((T[m][ar, k] - T[m][ar, kship]) * 100) for m in ("pdms", "ep", "ttc", "nc", "dac")}
            r.update({"n_switched": int(sw.sum()), "n_switched_better": int((sw & (T["pdms"][ar, k] > pd_ship)).sum()),
                      "n_switched_worse": int((sw & (T["pdms"][ar, k] < pd_ship)).sum()),
                      "n_ship_flagged": int((~ok[ar, kship]).sum()), "n_no_survivor": int((~ok.any(1)).sum())})
            cells[f"{cn}|{rn}|{v}"] = r
for key, r in cells.items():
    cn, rn, v = key.split("|")
    r["share_of_ceiling"] = B.ratio(gains[(cn, rn, v)], gains[(cn, rn, "c")]) if v != "c" else None
res["cells"] = cells

# control 4: c variant reproduces the MM's oracle numbers
mm = json.load(open(A + "selector_lab/PART_B3_AGENT.json"))["oracle"]
lit = {"ttc|agg32": 2.450, "nc_ttc|agg32": 2.466, "nc_ttc|pdac*p_ep": 3.650, "dac_ttc|agg32": 4.027, "dac_ttc|p_ep": 5.529}
c4 = {}
for mk, mv in mm.items():
    cn, rn = mk.split("|")
    if cn in CHK and f"{cn}|{rn}|c" in cells:
        c4[mk] = {"mine": cells[f"{cn}|{rn}|c"]["pdms"]["point"], "partB3": mv["pdms"]["point"], "abs_diff": abs(cells[f"{cn}|{rn}|c"]["pdms"]["point"] - mv["pdms"]["point"]),
                  "n_switched_mine": cells[f"{cn}|{rn}|c"]["n_switched"], "n_switched_partB3": mv["n_switched"]}
ctl["4_oracle_reproduces_partB3"] = c4
c4_ok = FULL and bool(c4) and all(v["abs_diff"] < 1e-6 and v["n_switched_mine"] == v["n_switched_partB3"] for v in c4.values())
ctl["4_literals_MM_msg"] = {k: {"literal": x, "mine": cells[k.replace("|", "|") + "|c"]["pdms"]["point"]} for k, x in lit.items() if k + "|c" in cells}
res["controls"] = ctl
res["controls_pass"] = {"1-3": ok123, "4": c4_ok, "5": ok5, "ALL": bool(ok123 and c4_ok and ok5)}
if not FULL: res["controls_pass"]["note"] = "partial dump (smoke): control 4 not evaluated"

# ---------------- per-variant flag quality
FL = {}
for v in VARN:
    b = VB[v]
    ft = ~b["ttc"][ar, kship]; fn_ = ~b["nc"][ar, kship]
    FL[v] = {"ttc": {"flagged": int(ft.sum()), "true_positive(ship ttc0)": int((ft & ship_ttc0).sum()), "false_flag(ship true ttc=1)": int((ft & ~ship_ttc0).sum()),
                     "recall_on_ship_ttc0": float((ft & ship_ttc0).sum() / max(ship_ttc0.sum(), 1)), "missed": int((~ft & ship_ttc0).sum())},
             "nc": {"flagged": int(fn_.sum()), "true_positive(ship nc0)": int((fn_ & ship_nc0).sum()), "false_flag(ship true nc>0)": int((fn_ & ~ship_nc0).sum()),
                    "recall_on_ship_nc0": float((fn_ & ship_nc0).sum() / max(ship_nc0.sum(), 1))}}
res["flag_quality_by_variant"] = FL

# ---------------- decomposition of ship TTC==0 picks (variant c event detail at [token, kship])
ev = {k: D[k][ar, kship] for k in ("te_t", "te_step", "te_cls", "te_int0", "te_speed", "te_stopped", "te_ahead", "te_dist", "te_bear", "te_ego_speed")}
m0 = ship_ttc0
res["ship_ttc0_events_all_present"] = bool(not np.isnan(ev["te_t"][m0]).any())
g_or = gains[("ttc", "agg32", "c")] / 100.0          # per-token PDMS gain (x1) of the oracle TTC veto, agg32 ranking
CLSN = {0: "vehicle", 1: "pedestrian", 2: "bicycle", 3: "traffic_cone", 4: "barrier", 5: "czone_sign", 6: "generic_object", 9: "other"}
flag_v = {v: ~VB[v]["ttc"][ar, kship] for v in VARN}


def cell(mm_):
    d = {"n": int(mm_.sum()), "gain_x100_over_N": float(g_or[mm_].sum() / N * 100)}
    for v in ("d", "a", "b", "d0", "a0", "d0m", "a0m"): d["flagged_by_" + v] = int((mm_ & flag_v[v]).sum())
    return d


def bins(key, edges):
    return {"[%g,%g)" % (lo, hi): cell(m0 & (ev[key] >= lo) & (ev[key] < hi)) for lo, hi in zip(edges[:-1], edges[1:])}


Q = {"class": {nm: cell(m0 & (ev["te_cls"] == c)) for c, nm in CLSN.items() if (m0 & (ev["te_cls"] == c)).any()},
     "present_at_t0": {"yes": cell(m0 & (ev["te_int0"] == 1)), "no (appears later)": cell(m0 & (ev["te_int0"] == 0))},
     "stopped(|v|<=0.05)_vs_moving": {"stopped": cell(m0 & (ev["te_stopped"] == 1)), "moving": cell(m0 & (ev["te_stopped"] == 0))},
     "infraction_branch": {"agent_ahead": cell(m0 & (ev["te_ahead"] == 1)), "lane/intersection_branch (not ahead)": cell(m0 & (ev["te_ahead"] == 0))},
     "time_to_first_ttc_infraction_s": bins("te_t", [0, 10, 20, 30, 41.0]),
     "ego_speed_mps_at_infraction": bins("te_ego_speed", [0, 2, 5, 10, 15, 100]),
     "agent_speed_mps_at_first_sight": bins("te_speed", [0, 0.05, 0.5, 2, 5, 10, 100]),
     "dist_rear_axle_to_agent_centroid_m": bins("te_dist", [0, 5, 10, 20, 30, 50, 1000]),
     "bearing(front |b|<45 / side / rear)": {"front": cell(m0 & (np.abs(ev["te_bear"]) < 45)), "side": cell(m0 & (np.abs(ev["te_bear"]) >= 45) & (np.abs(ev["te_bear"]) <= 135)),
                                             "rear": cell(m0 & (np.abs(ev["te_bear"]) > 135))}}
cross = {}
for c, nm in CLSN.items():
    for pn, pv in (("t0", 1), ("later", 0)):
        for sn_, sv in (("stopped", 1), ("moving", 0)):
            mm_ = m0 & (ev["te_cls"] == c) & (ev["te_int0"] == pv) & (ev["te_stopped"] == sv)
            if mm_.sum(): cross["%s|%s|%s" % (nm, pn, sn_)] = cell(mm_)
Q["cross_class_t0_motion"] = cross
res["Q_ship_ttc0_decomposition"] = Q
json.dump(res, open(OUT + "TTC_FEASIBILITY.json", "w"), indent=1)


# ---------------- markdown
def f3(c): return "%+.3f [%+.3f, %+.3f]" % (c["point"], c["lo"], c["hi"])


L = ["# TTC_RESULTS_AUTO (generated by ttc_analyse.py; n = %d tokens, %d logs; %s)" % (N, B.L, res["estimator"]), "",
     "**CONTROLS %s.** 1) variant c ttc == table tr.ttc on %d / %d; 2) c nc == table tr.nc on %d / %d; 3) c2 == c: ttc %d / %d, nc %d / %d; 4) oracle reproduction vs PART_B3_AGENT.json (|diff| < 1e-6 and equal n_switched): %s."
     % ("ALL PASS" if res["controls_pass"]["ALL"] else "NOT ALL PASSED (numbers VOID)" if FULL else "(partial dump; smoke)", ctl["1_ttc_c_eq_table"]["equal"], ctl["1_ttc_c_eq_table"]["of"], ctl["2_nc_c_eq_table"]["equal"],
        ctl["2_nc_c_eq_table"]["of"], ctl["3_c2_eq_c_ttc"]["equal"], ctl["3_c2_eq_c_ttc"]["of"], ctl["3_c2_eq_c_nc"]["equal"], ctl["3_c2_eq_c_nc"]["of"],
        ("PASS" if c4_ok else "FAIL/not evaluated") + " " + json.dumps({k: round(v["abs_diff"], 12) for k, v in c4.items()})), "",
     "Ship picks: TTC==0 %d (%.2f %%), NC==0 %d, DAC==0 %d. Mean ship PDMS x100 %.4f." % (res["n_ship_ttc0"], 100 * res["ship_ttc0_rate"], res["n_ship_nc0"], res["n_ship_dac0"], res["mean_ship_pdms_x100"]), "",
     "## Veto cells: delta vs C1 x100 (T1), paired log-cluster bootstrap; share = ratio to the same checker x ranking under variant c", "",
     "| checker | ranking | variant | switched (b/w) | dPDMS | dEP | dTTC | dNC | dDAC | share of ceiling |", "|---|---|---|---|---|---|---|---|---|---|"]
for key, r in cells.items():
    cn, rn, v = key.split("|"); sh = r["share_of_ceiling"]
    L.append("| %s | %s | %s | %d (%d/%d) | %s | %s | %s | %s | %s | %s |" % (cn, rn, v, r["n_switched"], r["n_switched_better"], r["n_switched_worse"], f3(r["pdms"]), f3(r["ep"]), f3(r["ttc"]), f3(r["nc"]), f3(r["dac"]),
                                                                              ("%.3f [%.3f, %.3f]" % (sh["point"], sh["lo"], sh["hi"])) if sh else "1 (control)"))
L += ["", "## Flag quality per variant (C1's pick)", ""]
for v in VARN: L.append("- %s: %s" % (VARN[v], json.dumps(FL[v])))
L += ["", "## Decomposition of C1's TTC==0 picks (n=%d); gain = PDMS gain of the oracle TTC veto (agg32) attributed to the category, x100 over N; flagged_by_* = picks the variant's TTC bit flags" % res["n_ship_ttc0"], ""]
for sec, dct in Q.items():
    L.append("**%s**" % sec)
    for k2, v2 in dct.items(): L.append("- %s: %s" % (k2, json.dumps(v2)))
    L.append("")
open(OUT + "TTC_RESULTS_AUTO.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L[:12]))
