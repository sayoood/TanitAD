"""joint_read.py [JF0 [TF0]]: judges card H-HACT2-15 (PREREG_HACT2P.md). Reading only. One training seed; every interval is a paired bootstrap over recordings (clips for our own set).

Reads work2/infer/<J>_d.npz, <J>_r1s0.npz (hact2_read.py look, one camera; D with --exchange), <J>_dc.npz (every fifth scene of D, all sets of cameras), <J>_own.npz (hact2_read.py own), <T>_d.npz, <T>_dx.npz (the twin with --exchange)."""
import json, os, sys
import numpy as np
H = "/home/nvidia/hact"; CODE = os.environ.get("CODE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path[:0] = [CODE + "/stack", CODE + "/stack/scripts"]
import hact_read as R1, hact2_read as R2
from tanitad.models import hact2 as M
J, T = (sys.argv[1:] + ["Jf0", "Tf0"][len(sys.argv) - 1:])[:2]
I, W, LAB, OWN = os.environ.get("INF", f"{H}/work2/infer"), f"{H}/work2", os.environ.get("LAB", f"{H}/work2/lev"), os.environ.get("OWN", f"{H}/work2/own")
PRICES, NB, MOVED = (0.005, 0.01, 0.02, 0.04, 0.08), 2000, 0.7
z = lambda p: dict(np.load(p, allow_pickle=False))
out, verdict = {}, {}
f3 = lambda v: "%+.2f [%+.2f, %+.2f]" % tuple(v)


def boot_n(d, log):
    return R2.boot(d, log, NB)


# ---------------------------------------------------------------- the blind table: turn command and speed, no picture
def cell_of(cmd, v0):
    return cmd.astype(int) * 100 + np.minimum((np.maximum(v0, 0) // 2).astype(int), 20)


class Blind:
    def __init__(self, parts):
        """parts: [(pack fields, labels)] of the TRAINING scenes."""
        self.c = np.concatenate([cell_of(p["cmd"], p["v0"]) for p, _ in parts])
        self.l = {k: np.concatenate([l[k] for _, l in parts]) for k in ("far_xy", "far_ok", "next_id", "lat", "lon", "light")}

    def rows(self, c):                                                       # a cell nobody saw in training falls back on its command
        m = self.c == c
        return m if m.sum() >= 5 else self.c // 100 == c // 100

    def place(self, cmd, v0):
        q, o = cell_of(cmd, v0), np.zeros((len(cmd), 4, 2))
        for c in np.unique(q):
            m = self.rows(c)
            for t in range(4):
                w = m & self.l["far_ok"][:, t]
                w = w if w.any() else self.l["far_ok"][:, t]
                o[q == c, t] = self.l["far_xy"][w, t].mean(0)
        return o

    def name(self, k, cmd, v0):
        q, o = cell_of(cmd, v0), np.zeros(len(cmd), int)
        for c in np.unique(q):
            y = self.l[k][self.rows(c)]
            y = y[y >= 0]
            o[q == c] = np.bincount(y if len(y) else self.l[k][self.l[k] >= 0]).argmax()
        return o


def macro(y, a, b, log, least=30):
    """Mean over the names with ``least`` scenes of the share right: a, b and a - b, each with its interval over recordings."""
    ok = y >= 0
    y, a, b, log = y[ok], a[ok], b[ok], log[ok]
    names = [c for c in np.unique(y) if (y == c).sum() >= least]
    u, g = np.unique(log, return_inverse=True)
    n, ha, hb = (np.stack([np.bincount(g, w * (y == c), len(u)) for c in names], 1) for w in (np.ones(len(y)), (a == y) * 1.0, (b == y) * 1.0))
    r = np.random.default_rng(0).integers(0, len(u), (NB, len(u)))
    share = lambda h, i: np.nanmean(np.where(n[i].sum(-2) > 0, 100 * h[i].sum(-2) / np.maximum(n[i].sum(-2), 1), np.nan), -1)
    x = share(ha, r) - share(hb, r)
    allr = np.arange(len(u))
    return {"names": [int(c) for c in names], "n": [int((y == c).sum()) for c in names], "right_per_name": [round(100 * float((a[y == c] == c).mean()), 1) for c in names], "table_per_name": [round(100 * float((b[y == c] == c).mean()), 1) for c in names],
            "model": float(share(ha, allr)), "table": float(share(hb, allr)), "difference": [float(share(ha, allr) - share(hb, allr)), *map(float, np.percentile(x, [2.5, 97.5]))]}


def levels(tag, P, L, S, B, key, log):
    """B, C, D of the card on one set."""
    o = {}
    d = np.linalg.norm(S["one_say_far_xy"] - L["far_xy"], axis=-1)
    b = np.linalg.norm(B.place(P["cmd"], P["v0"]) - L["far_xy"], axis=-1)
    straight = np.linalg.norm(np.stack([P["v0"][:, None] * np.array(M.FAR_T, float), np.zeros((len(d), 4))], -1) - L["far_xy"], axis=-1)
    for t, s in enumerate(M.FAR_T):
        w = np.where(L["far_ok"][:, t], 1.0, np.nan)
        o[f"place_{s:g}s"] = {"n": int(L["far_ok"][:, t].sum()), "model_m": boot_n(d[:, t] * w, log), "table_m": boot_n(b[:, t] * w, log), "same_speed_straight_on_m": boot_n(straight[:, t] * w, log), "model_minus_table_m": boot_n((d - b)[:, t] * w, log),
                              "speed_error_ms": boot_n(np.abs(S["one_say_far_v"] - L["far_v"])[:, t] * w, log)}
    err = np.abs(S["one_say_far_xy"] - L["far_xy"]).sum(-1)
    scale = np.exp(S["one_say_far_s"])
    q = np.where(L["far_ok"], scale, np.nan)
    th = np.nanmedian(q, 0)
    o["doubt"] = {f"{s:g}s": {"error_m_where_sure": float(err[:, t][L["far_ok"][:, t] & (scale[:, t] <= th[t])].mean()), "error_m_where_unsure": float(err[:, t][L["far_ok"][:, t] & (scale[:, t] > th[t])].mean())} for t, s in enumerate(M.FAR_T)}
    for k, lab, names in (("next", "next_id", M.NEXT), ("light", "light", M.LIGHT), ("lat", "lat", M.LAT), ("lon", "lon", M.LON)):
        y, a = L[lab].astype(int), S[f"one_say_{k}"].argmax(-1)
        if (y >= 0).sum() == 0:
            o[k] = {"n": 0, "why": "no scene of this set carries this label"}
            continue
        bt = B.name(lab, P["cmd"], P["v0"])
        w = np.where(y >= 0, 1.0, np.nan)
        o[k] = {"n": int((y >= 0).sum()), "right": boot_n(100.0 * (a == y) * w, log), "table_right": boot_n(100.0 * (bt == y) * w, log), "right_minus_table": boot_n(100.0 * ((a == y) * 1.0 - (bt == y)) * w, log), "mean_over_names": macro(y, a, bt, log), "class_order": list(names)}
    out[f"levels_{tag}"] = o
    print(f"== levels on {tag}: {len(log)} scenes, {len(np.unique(log))} recordings")
    for s in M.FAR_T:
        q = o[f"place_{s:g}s"]
        print(f"   place at {s:g} s, n {q['n']}: off by {q['model_m'][0]:.1f} m; table {q['table_m'][0]:.1f}, same speed straight on {q['same_speed_straight_on_m'][0]:.1f}; model minus table {f3(q['model_minus_table_m'])}")
    for k in ("next", "lat", "lon", "light"):
        q = o[k]
        print(f"   {k}: " + (q["why"] if not q["n"] else f"n {q['n']}, right {q['right'][0]:.1f} %, table {q['table_right'][0]:.1f} %, difference {f3(q['right_minus_table'])}; mean over names {q['mean_over_names']['model']:.1f} against {q['mean_over_names']['table']:.1f}, difference {f3(q['mean_over_names']['difference'])}; per name {dict(zip([q['class_order'][i] for i in q['mean_over_names']['names']], zip(q['mean_over_names']['right_per_name'], q['mean_over_names']['table_per_name'], q['mean_over_names']['n'])))}"))
    return o


def pick(S, price=0.0, how="one", x=""):
    """The pick at a price per metre off the tactical goal; ``x`` = "_x": with another scene's tactical goal."""
    return (S[f"{how}{x}_score"].astype(np.float64) - M.SAY_SCALE * price * S[f"{how}{x}_leave"].astype(np.float64)).argmax(1)


def pack(n):
    q = np.load(f"{W}/pack2_{n}.npz")
    return {k: q[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "v0", "fan", "log_xy", "log_ok")}


def main():
    P, SJ, ST, STX = pack("d"), z(f"{I}/{J}_d.npz"), z(f"{I}/{T}_d.npz"), z(f"{I}/{T}_dx.npz")
    for S in (SJ, ST, STX):
        assert np.array_equal(S["token"], P["token"])
    log = P["log"].astype(str)
    vJ, vT = R2.values(P, pick(SJ)), R2.values(P, R1.pick(P["key"], ST["res"]))
    out["score_D"] = {k: boot_n(vJ[k] - vT[k], log) for k in vJ}
    out["score_D_values"] = {n: {k: float(np.nanmean(v[k])) for k in v} for n, v in ((J, vJ), (T, vT))}
    print(f"== D, {len(log)} scenes: {T} {vT['PDMS'].mean():.2f}, {J} {vJ['PDMS'].mean():.2f} | " + " | ".join(f"{k} {f3(v)}{' separated' if v[1] > 0 or v[2] < 0 else ''}" for k, v in out["score_D"].items()))
    a = out["score_D"]["PDMS"]
    verdict["A"] = bool(a[0] >= -0.2 and a[1] >= -0.5)

    tr = [({k: np.load(f"{W}/pack2_{n}.npz")[k] for k in ("cmd", "v0")}, z(f"{LAB}/lev_{n}.npz")) for n in ("train", "x")]
    L = z(f"{LAB}/lev_d.npz")
    assert np.array_equal(L["token"], P["token"])
    o = levels("D", P, L, SJ, Blind(tr), "d", log)
    verdict["B"] = all(o[f"place_{t}s"]["model_minus_table_m"][2] < 0 for t in (10, 20, 30))
    verdict["C"] = o["next"]["right_minus_table"][1] > 0
    verdict["D"] = all(o[k]["mean_over_names"]["difference"][1] > 0 for k in ("lat", "lon"))

    E, own_tr = z(f"{OWN}/eval139/own_eval139.npz"), z(f"{OWN}/train/own_train.npz")
    SO = z(f"{I}/{J}_own.npz")
    assert np.array_equal(SO["token"], E["token"])
    levels("E", E, E, SO, Blind([(own_tr, own_tr)]), "own", np.array([t.split(":")[0] for t in E["token"].astype(str)]))
    out["own_world"] = {k[5:]: float(SO[k]) for k in SO if k.startswith("loss_m_")}

    # E of the card: the price is chosen on R1, then read on D
    PR, SR = pack("r1s0"), z(f"{I}/{J}_r1s0.npz")
    assert np.array_equal(SR["token"], PR["token"])
    r0 = R2.values(PR, pick(SR))["PDMS"]
    lad = {p: float((R2.values(PR, pick(SR, p))["PDMS"] - r0).mean()) for p in PRICES}
    price = max([p for p in PRICES if lad[p] >= -0.1], default=0.0)
    xy = lambda p: P["fan"][np.arange(len(p)), p, 5]                          # the plans' places after 4 s, the time of the tactical goal
    far = lambda v: np.linalg.norm(v, axis=-1)
    w = (np.isfinite(P["key"]).any(1)) & SJ["exchanged_with_other_drive"].astype(bool)

    def follow(S, p):
        dg = (far(S["one_x_goals"][:, 1, :2]) - far(S["one_goals"][:, 1, :2]))[w]
        dp = (far(xy(pick(S, p, x="_x"))) - far(xy(pick(S, p))))[w]
        u, g = np.unique(log[w], return_inverse=True)
        a_, b_ = np.bincount(g, dg * dp, len(u)), np.bincount(g, dg * dg, len(u))
        r = np.random.default_rng(0).integers(0, len(u), (NB, len(u)))
        return [float(a_.sum() / b_.sum()), *map(float, np.percentile(a_[r].sum(1) / b_[r].sum(1), [2.5, 97.5]))]
    def leave(g):                                                            # the model's own rule, for a goal put elsewhere; everything else stays as the model said it
        return np.clip(far(P["fan"][:, :, 5] - g[:, None]) - M.FREE[0] - M.FREE[1] * far(g)[:, None], 0, 10)
    g0 = SJ["one_goals"][:, 1, :2].astype(np.float64)
    fin = np.isfinite(SJ["one_score"])
    assert np.abs(leave(g0) - SJ["one_leave"])[fin].max() < 0.05, "the rule read here is not the model's"

    def moved(S, p):
        """The tactical goal at MOVED times its distance: by which share does the pick's distance after 4 s follow?"""
        g_ = S["one_goals"][:, 1, :2].astype(np.float64)
        sc = S["one_score"].astype(np.float64)
        k_ = far(g_) > 10
        a_ = [far(xy((sc - M.SAY_SCALE * p * leave(q)).argmax(1))) for q in (g_, g_ * MOVED)]
        dg, dp = ((MOVED - 1) * far(g_))[k_], (a_[1] - a_[0])[k_]
        u, g = np.unique(log[k_], return_inverse=True)
        x, y = np.bincount(g, dg * dp, len(u)), np.bincount(g, dg * dg, len(u))
        r = np.random.default_rng(0).integers(0, len(u), (NB, len(u)))
        return [float(x.sum() / y.sum()), *map(float, np.percentile(x[r].sum(1) / y[r].sum(1), [2.5, 97.5])), int(k_.sum())]
    out["goal"] = {"moved": moved(SJ, price), "moved_price_0": moved(SJ, 0.0), "moved_twin": moved(STX, 0.0), "price_ladder_on_R1": lad, "price": price, "follow_twin_price_0": follow(STX, 0.0), "follow_price_0": follow(SJ, 0.0), "follow": follow(SJ, price), "cost_on_D": boot_n(R2.values(P, pick(SJ, price))["PDMS"] - vJ["PDMS"], log),
                   "ladder_on_D": {p: {"cost": boot_n(R2.values(P, pick(SJ, p))["PDMS"] - vJ["PDMS"], log), "follow": follow(SJ, p), "moved": moved(SJ, p)} for p in PRICES}}
    g = out["goal"]
    print(f"== the pick and the tactical goal: price {price} (R1 ladder { {p: round(v, 2) for p, v in lad.items()} }); goal put at {MOVED} of its distance: the pick follows by {g['moved'][0]:.2f} [{g['moved'][1]:.2f}, {g['moved'][2]:.2f}] ({g['moved'][3]} scenes; price 0 {g['moved_price_0'][0]:.2f}, {T} {g['moved_twin'][0]:.2f}); length follows {g['follow'][0]:.2f} [{g['follow'][1]:.2f}, {g['follow'][2]:.2f}] of an exchanged goal; at price 0 {g['follow_price_0'][0]:.2f}, {T} {g['follow_twin_price_0'][0]:.2f}; cost on D {f3(g['cost_on_D'])}")
    for p, q in g["ladder_on_D"].items():
        print(f"   price {p}: cost {f3(q['cost'])}, moved goal {q['moved'][0]:.2f}, exchanged goal {q['follow'][0]:.2f}")
    verdict["E"] = bool(price > 0 and g["moved"][1] >= 0.4 and g["cost_on_D"][0] >= -0.2)

    # F: sets of cameras
    SC = z(f"{I}/{J}_dc.npz")
    r = np.array([{t: i for i, t in enumerate(P["token"])}[t] for t in SC["token"]])
    PC = {k: v[r] for k, v in P.items()}
    lc = log[r]
    val = {n: R2.values(PC, pick(SC, how=n)) for n in [str(x) for x in SC["cameras"]]}
    val["planner"] = R2.values(PC, R1.pick(PC["key"], None))
    out["cameras"] = {n: {"PDMS": float(v["PDMS"].mean()), "minus_one": boot_n(v["PDMS"] - val["one"]["PDMS"], lc), "minus_planner": boot_n(v["PDMS"] - val["planner"]["PDMS"], lc)} for n, v in val.items()}
    print(f"== cameras, {len(r)} scenes of D")
    for n, q in out["cameras"].items():
        print(f"   {n}: {q['PDMS']:.2f}; against one {f3(q['minus_one'])}; against the planner {f3(q['minus_planner'])}")
    q = out["cameras"]
    verdict["F"] = all(q[n]["minus_one"][0] >= -0.5 for n in ("two", "three", "five")) and all(q[n]["minus_planner"][0] > 0 for n in ("narrow", "two_of_three"))
    v = {"LEVELS MEET THE DEFINITION": all(verdict[k] for k in "BCDE"), "CAMERAS ARE FREE": verdict["F"]}
    v["ADOPT"] = verdict["A"] and v["LEVELS MEET THE DEFINITION"]
    out["verdict"] = {**verdict, **v}
    json.dump(out, open(f"{os.environ.get('OUT', W)}/READ_JOINT_{J}.json", "w"), indent=1, default=float)
    print("ZZJOINTREAD " + " ".join(f"{k}:{'pass' if x else 'FAIL'}" for k, x in verdict.items()) + " | " + " | ".join(f"{k}: {'YES' if x else 'NO'}" for k, x in v.items()))


if __name__ == "__main__":
    main()
