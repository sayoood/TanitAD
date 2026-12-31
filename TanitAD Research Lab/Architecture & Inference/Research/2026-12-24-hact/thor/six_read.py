"""six_read.py judge [options] | res LOOK.npz OUT.npz : judges card H-HACT2-23 (PREREG_HACT2X.md), arm Vf0 against its twin Tf0. Reads stored npz files only, no model is run.

One training seed; every interval is a paired bootstrap over recordings, B 2,000, seed 0, 95 %: another draw of drives, not another training run.

--six     hact2_read.py look --cameras six --maps (D)                                                  marks 1, 2, and the picks all else is held against
--sets    hact2_read.py look --cameras one,front3,four,no_F0,no_L0,no_R0,no_L1,no_R1,no_B0 (D)         marks 3 and 4
--ego     six_ego.py run (the 1,168 scenes of card H-HACT2-22, five exchanges)                          mark 5
--twin    Tf0's stored picks on D (the file joint_read.py judges against)

Where the card can be read in two ways the choice built here is named in the txt, and the other reading stands beside it."""
import argparse, contextlib, glob, io, json, os, sys
import numpy as np

H = os.environ.get("HACT_ROOT", "/home/nvidia/hact")
CODE = os.environ.get("CODE", f"{H}/x/tree_mm")
sys.path[:0] = [CODE + "/stack", CODE + "/stack/scripts"]
sys.path.append(H)                                          # joint_read.py, for the levels
os.environ.setdefault("CODE", CODE)
import hact_read as R1, hact2_read as R2

NB = 2000
ONE_OF = ("F0", "L0", "R0", "L1", "R1", "B0")
MARK3 = ("one", "front3", "four")
NO = tuple("no_" + n for n in ONE_OF)
SAY_SET = {"one": "today's picture", "front3": "three at full width", "four": "F0 L0 R0 B0", **{"no_" + n: "without " + n for n in ONE_OF}, "six": "six cameras"}
BANDS = ((3.0, 10.0), (10.0, 20.0), (20.0, 30.0))
FAR_BAND = (30.0, 34.0)                                     # the last row behind lies here: beside, no mark
SIDE_DEG, REAR_DEG = 60.0, 125.0
KINDS = ("vehicle", "person or bicycle", "other object")
KN = [0, 1, 2, 3, 5, 7, 9, 11]                              # where the eight points of a plan stand in log_xy (as ego_copy.py)
SP = 5                                                      # the point at 4 s
CONDS = ("as it is", "picture of a twin", "no acceleration, no yaw rate", "speed +20 %", "speed -20 %")
HIGHER_IS_WORSE = ("zero", "human_m")
TXT = []


def say(t=""):
    TXT.append(str(t))
    print(t)


def refuse(t):
    raise SystemExit("ZZREFUSE_" + t)


def f3(v):
    return "%+.2f [%+.2f, %+.2f]" % tuple(v)


def load(path, what):
    if not path or not os.path.isfile(path):
        refuse(f"file: {what} is not there: {path}")
    return dict(np.load(path, allow_pickle=False))


def same_scenes(z, P, what):
    """The file speaks of the pack's scenes, all of them, in the pack's order."""
    a, b = z["token"].astype(str), P["token"].astype(str)
    if len(a) != len(b) or not np.array_equal(a, b):
        gone = sorted(set(P["log"].astype(str)[~np.isin(b, a)]))
        whole = [g for g in gone if not np.isin(b[P["log"].astype(str) == g], a).any()]
        if whole:
            refuse(f"recording: {what} holds nothing of {len(whole)} recordings, the first {whole[0]}")
        if set(a) == set(b) and len(a) == len(b):
            refuse(f"token_order: {what} holds the pack's scenes in another order")
        refuse(f"token: {what} holds {len(a)} scenes, the pack {len(b)}; {int((~np.isin(b, a)).sum())} of the pack's are not in it")
    return z


def pick_of(score):
    if not np.isfinite(score).any(1).all():
        refuse("score: a scene without a single plan that has a score")
    return np.where(np.isfinite(score), score, -np.inf).argmax(1)


def sc(y):
    return 100 * y[..., 0] * y[..., 1] * (5 * y[..., 4] + 5 * y[..., 2] + 2 * y[..., 3]) / 12


def boot_f(log, f, w=None):
    """``f(rows)`` over 2,000 draws of logs -> value, 2.5 %, 97.5 % (ego_read.boot)."""
    rows = np.arange(len(log)) if w is None else np.flatnonzero(w)
    u = np.unique(log[rows])
    by = {x: rows[log[rows] == x] for x in u}
    g = np.random.default_rng(0)
    v = [f(np.concatenate([by[x] for x in g.choice(u, len(u))])) for _ in range(NB)]
    return [round(float(x), 3) for x in (f(rows), *np.nanpercentile(v, [2.5, 97.5]))]


# ------------------------------------------------------------------------------------------------ rows of scores
def rows_against(name, v, vT, log, worse):
    """Every term of one set of picks against the twin's; the separated-worse ones are collected."""
    out = {}
    for k in v:
        r = R2.boot(v[k] - vT[k], log, NB)
        bad = bool(r[1] > 0) if k in HIGHER_IS_WORSE else bool(r[2] < 0)
        out[k] = {"value": float(np.nanmean(v[k])), "twin": float(np.nanmean(vT[k])), "minus_twin": r, "separated_worse": bad}
        if bad:
            worse.append(f"{name:24s} {k:10s} {out[k]['value']:8.2f} against {out[k]['twin']:8.2f}: {f3(r)}")
    return out


# ------------------------------------------------------------------------------------------------ average precision
class Pool:
    """Cells of one region pooled over scenes: per distinct score and recording how many cells and how many of them hold a road user. AP is exact (ties share one threshold) and a draw of recordings is one product."""

    def __init__(self, score, label, rec, n_rec):
        u, inv = np.unique(score, return_inverse=True)
        key = (len(u) - 1 - inv.reshape(-1)) * n_rec + rec          # the highest score first
        self.all = np.bincount(key, None, len(u) * n_rec).reshape(len(u), n_rec).astype(np.float64)
        self.pos = np.bincount(key, label.astype(np.float64), len(u) * n_rec).reshape(len(u), n_rec)
        self.cells, self.taken = int(len(rec)), int(label.sum())

    def ap(self, weights):
        """``weights`` [draws, recordings] -> AP [draws]; nan where a draw holds no road user."""
        out = np.full(len(weights), np.nan)
        for s in range(0, len(weights), 100):
            w = weights[s:s + 100].T
            p, t = self.pos @ w, self.all @ w
            cp, ct = np.cumsum(p, 0), np.cumsum(t, 0)
            total = cp[-1] if len(cp) else np.zeros(w.shape[1])
            x = (p * np.divide(cp, ct, out=np.zeros_like(cp), where=ct > 0)).sum(0)
            out[s:s + 100] = np.divide(x, total, out=np.full_like(x, np.nan), where=total > 0)
        return out


def weights_of(n_rec):
    g = np.random.default_rng(0)
    r = g.integers(0, n_rec, (NB, n_rec))
    w = np.stack([np.bincount(x, None, n_rec) for x in r]).astype(np.float64)
    return np.concatenate([np.ones((1, n_rec)), w])          # row 0 = the data as they are


def interval(x):
    """x [1 + draws]"""
    return [float(x[0]), *map(float, np.nanpercentile(x[1:], [2.5, 97.5]))]


class Maps:
    def __init__(self, S, log):
        for k in ("six_occ_now", "six_occ_2s", "six_seen", "true_occ_now", "true_occ_2s", "true_there_now", "true_there_2s", "cell_xy"):
            if k not in S:
                refuse(f"maps: the file of six cameras holds no {k} (hact2_read.py look --maps)")
        n = len(log)
        cell = S["cell_xy"].reshape(-1, 2).astype(np.float64)
        self.cell, self.dist = cell, np.hypot(cell[:, 0], cell[:, 1])
        self.deg = np.abs(np.degrees(np.arctan2(cell[:, 1], cell[:, 0])))
        flat = lambda a: a.reshape(n, 3, -1) if a.ndim == 4 else a.reshape(n, -1)
        self.now, self.later = flat(S["six_occ_now"]), flat(S["six_occ_2s"])
        self.true, self.true2 = flat(S["true_occ_now"]).astype(bool), flat(S["true_occ_2s"]).astype(bool)
        self.seen = S["six_seen"].reshape(n, -1).astype(bool)
        self.there, self.there2 = S["true_there_now"].astype(bool), S["true_there_2s"].astype(bool)
        _, self.rec = np.unique(log, return_inverse=True)
        self.n_rec = len(np.unique(log))
        self.W = weights_of(self.n_rec)

    def region(self, name, band):
        d = (self.dist >= band[0]) & (self.dist < band[1])
        a = {"front": self.deg <= SIDE_DEG, "side and behind": self.deg > SIDE_DEG, "beside": (self.deg > SIDE_DEG) & (self.deg <= REAR_DEG), "behind": self.deg > REAR_DEG}[name]
        return d & a

    def gather(self, what, region, band, kinds, later=False):
        """Seen cells of one region and band -> pool. ``what``: now | imagined | still; ``kinds``: the kinds that count as one road user (score: the highest of their logits)."""
        c = np.flatnonzero(self.region(region, band))
        scene = self.there & self.there2 if later else self.there
        s, j = np.nonzero(self.seen[:, c] & scene[:, None])
        j = c[j]
        k = list(kinds)
        lab = (self.true2 if later else self.true)[s, :, j][:, k].any(1) if len(s) else np.zeros(0, bool)
        if what == "still":                                           # nothing moves: the true map of now taken as the forecast
            score = self.true[s, :, j][:, k].any(1).astype(np.float16) if len(s) else np.zeros(0, np.float16)
        else:
            score = (self.later if what == "imagined" else self.now)[s, :, j][:, k].max(1) if len(s) else np.zeros(0, np.float16)
        return Pool(score, lab, self.rec[s], self.n_rec)


def mark2(M, groups):
    """``groups``: what counts as one question, a tuple of tuples of kinds; the number of a band is the mean over them, the number of a region the mean over the three bands."""
    out, empty = {"cells": {}, "ap": {}}, []
    A = {}
    for b in BANDS:
        for g in groups:
            tag = f"{b[0]:g} to {b[1]:g} m, {' and '.join(KINDS[i] for i in g)}"
            P = {"front": M.gather("now", "front", b, g), "side and behind": M.gather("now", "side and behind", b, g),
                 "imagined": M.gather("imagined", "side and behind", b, g, True), "still": M.gather("still", "side and behind", b, g, True)}
            out["cells"][tag] = {n: {"cells": p.cells, "with a road user": p.taken} for n, p in P.items()}
            if any(p.taken == 0 for p in P.values()):
                empty.append(tag)
                continue
            A[tag] = {n: p.ap(M.W) for n, p in P.items()}
            out["ap"][tag] = {n: interval(x) for n, x in A[tag].items()}
    out["left_out"] = empty
    if not A:
        out.update(ratio=None, gain=None, passes=False)
        return out
    mean = {}
    for n in ("front", "side and behind", "imagined", "still"):
        per_band = []
        for b in BANDS:
            x = [v[n] for t, v in A.items() if t.startswith(f"{b[0]:g} to ")]
            if x:
                per_band.append(np.mean(x, 0))
        mean[n] = np.mean(per_band, 0)
    out["mean"] = {n: interval(x) for n, x in mean.items()}
    out["ratio"], out["gain"] = interval(mean["side and behind"] / mean["front"]), interval(mean["imagined"] - mean["still"])
    out["passes_ratio"], out["passes_gain"] = bool(out["ratio"][0] >= 0.8), bool(out["gain"][1] > 0)
    out["passes"] = out["passes_ratio"] and out["passes_gain"]
    return out


def road_users(P, around, M, seen):
    """Road users of now by region and band, counted per scene: the centre's distance and direction from the car; counted where the nearest cell is one a camera looks towards."""
    at = {}
    z = np.load(around)
    for i, t in enumerate(z["token"].astype(str)):
        at[t] = i
    miss = [t for t in P["token"].astype(str) if t not in at]
    if miss:
        refuse(f"token: {len(miss)} scenes are not in the list of side pictures")
    r = np.array([at[t] for t in P["token"].astype(str)])
    box = np.concatenate([P["box"][:, :, 0, :2], z["rear_box"][r][:, :, 0, :2]], 1).astype(np.float64)
    ok = np.concatenate([P["box_ok"][:, :, 0], z["rear_ok"][r][:, :, 0]], 1) & M.there[:, None]
    kind = np.concatenate([P["kind"], z["rear_kind"][r]], 1)
    s, a = np.nonzero(ok)
    xy = box[s, a]
    near = np.empty(len(s), np.int64)
    for q in range(0, len(s), 20000):
        near[q:q + 20000] = ((xy[q:q + 20000, None] - M.cell[None]) ** 2).sum(-1).argmin(1)
    d, deg, v = np.hypot(xy[:, 0], xy[:, 1]), np.abs(np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))), seen[s, near]
    out = {}
    for name, m in (("front", deg <= SIDE_DEG), ("side and behind", deg > SIDE_DEG), ("beside", (deg > SIDE_DEG) & (deg <= REAR_DEG)), ("behind", deg > REAR_DEG)):
        for b in (*BANDS, FAR_BAND):
            w = m & v & (d >= b[0]) & (d < b[1])
            out[f"{name}, {b[0]:g} to {b[1]:g} m"] = {KINDS[k]: int((w & (kind[s, a] == k)).sum()) for k in range(3)}
    return out


# ------------------------------------------------------------------------------------------------ mark 5
def mark5(a, P, log, six_pick):
    e, twins = load(a.echo, "the echo"), sorted(glob.glob(os.path.join(a.twins, "run?.npz")))
    same_scenes(e, P, "the echo")
    if not twins:
        refuse(f"file: no stored twins in {a.twins}")
    T = [np.load(f) for f in twins]
    I0, J0 = (np.concatenate([q[c] for q in T]) for c in "IJ")
    o = np.argsort(I0)
    I0, J0 = I0[o], J0[o]
    z = load(a.ego, "the exchanges (six_ego.py)")
    o = np.argsort(z["I"])
    I, J = z["I"][o], z["J"][o]
    if not (np.array_equal(I, I0) and np.array_equal(J, J0)):
        refuse(f"twins: the exchanges are not on the scenes and twins of card H-HACT2-22 ({len(I)} against {len(I0)})")
    if len(I) != a.ego_scenes or len(np.unique(I)) != len(I) or (log[I] == log[J]).any():
        refuse(f"twins: {len(I)} scenes, {a.ego_scenes} are the card's; a scene twice or a twin of its own recording")
    for k, q in (("token", I), ("twin_token", J)):
        if not np.array_equal(z[k][o].astype(str), P["token"].astype(str)[q]):
            refuse(f"token: the exchanges name other scenes than the pack at their rows ({k})")
    pk = [z[f"pick{c}"][o] for c in range(len(CONDS))]
    gl = [z[f"goal{c}"][o].astype(np.float64) for c in range(len(CONDS))]
    lg, v = log[I], P["v0"].astype(np.float64)
    say_ = sc(P["terms"][I[:, None], np.stack(pk, 1)].astype(np.float64))
    echo = e["echo"].astype(np.float64)
    hum = P["log_xy"][:, KN].astype(np.float64)
    good = P["log_ok"][:, KN].all(1)
    ge = [g[:, 1, :2] - echo[I, SP] for g in gl]
    ok, own, oth = good[I] & good[J], (hum[I, SP] - echo[I, SP]), hum[J, SP] - echo[J, SP]
    out = {"scenes": len(I), "recordings": len(np.unique(lg)), "control_picks_repeated": float((pk[0] == six_pick[I]).mean()), "cond": {}}
    for c, name in enumerate(CONDS):
        q = {"points": boot_f(lg, lambda r, c=c: say_[r, c].mean())}
        if c:
            q["minus_as_it_is"] = boot_f(lg, lambda r, c=c: (say_[r, c] - say_[r, 0]).mean())
            q["other_pick_share"] = round(float((pk[c] != pk[0]).mean()), 3)
            q["goal_4s_moved_m"] = round(float(np.linalg.norm(gl[c][:, 1, :2] - gl[0][:, 1, :2], axis=1).mean()), 2)
        out["cond"][name] = q

    def both(g, x, k):
        return lambda r: np.linalg.lstsq(np.column_stack([own[r, x], oth[r, x]]), g[r, x], rcond=None)[0][k]
    w = {}
    for x, t in ((0, "ahead"), (1, "side")):
        w[t] = {"as it is: its own driver": boot_f(lg, both(ge[0], x, 0), ok), "as it is: the twin's driver": boot_f(lg, both(ge[0], x, 1), ok),
                "picture of a twin: the PICTURE's driver": boot_f(lg, both(ge[1], x, 1), ok), "picture of a twin: the driver whose MOTION it got": boot_f(lg, both(ge[1], x, 0), ok)}
    out["exchange_of_pictures_weights"] = w
    follow = {}
    for c, q in ((3, 0.2), (4, -0.2)):
        dv = q * v[I] * 4
        m = v[I] > 2
        follow[CONDS[c]] = {"goal_4s_follows": boot_f(lg, lambda r, c=c, dv=dv: (dv[r] * (gl[c][r, 1, 0] - gl[0][r, 1, 0])).sum() / (dv[r] * dv[r]).sum(), m),
                            "pick_follows": boot_f(lg, lambda r, c=c, dv=dv: (dv[r] * (P["fan"][I[r], pk[c][r], SP, 0] - P["fan"][I[r], pk[0][r], SP, 0])).sum() / (dv[r] * dv[r]).sum(), m)}
    out["false_speed"] = follow
    loss = out["cond"][CONDS[2]]["minus_as_it_is"]
    out["passes_without_the_two"] = bool(loss[1] >= -1)
    out["passes_false_speed"] = bool(max(q["goal_4s_follows"][2] for q in follow.values()) <= 0.5)
    out["control_ok"] = bool(out["control_picks_repeated"] >= 0.98)
    out["passes"] = out["passes_without_the_two"] and out["passes_false_speed"] and out["control_ok"]
    out["form_of_mark_3_of_H-HACT2-22"] = bool(all(w[t]["picture of a twin: the PICTURE's driver"][1] >= 0.5 and w[t]["picture of a twin: the driver whose MOTION it got"][2] <= 0.2 for t in w)
                                               and out["cond"][CONDS[1]]["minus_as_it_is"][2] < 0)
    return out


# ------------------------------------------------------------------------------------------------ road users outside today's picture
def outside(P, pick):
    """The card's "40 scenes" (cam_size.py, from the pack alone): the pick fails the collision or the distance check, and the road user of the pack's list nearest to the car at that step stood more than 60 degrees
    off the front at the decision."""
    n = np.arange(len(pick))
    Y = P["terms"][n, pick].astype(np.float64)
    TB, TT = np.array([0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6]), np.array([0, .5, 1, 1.5, 2, 3, 4, 5, 6])
    box, ok, tf = P["box"], P["box_ok"], P["t_fail"][n, pick].astype(int)
    fan = np.concatenate([np.zeros((len(pick), 1, 2)), P["fan"][n, pick]], 1).astype(np.float64)
    out = np.zeros(len(pick), bool)
    for i in np.flatnonzero((Y[:, 0] < 1) | (Y[:, 2] < 1)):
        t = min(max(tf[i, 1 if Y[i, 0] < 1 else 2], 1), 40) / 10
        c = np.array([np.interp(t, TT, fan[i, :, q]) for q in (0, 1)])
        j = np.abs(TB - t).argmin()
        a = np.flatnonzero(ok[i, :, j] & ok[i, :, 0])
        if not len(a):
            continue
        q = a[np.linalg.norm(box[i, a, j, :2].astype(np.float64) - c - [1.4, 0], axis=1).argmin()]
        b = box[i, q, 0, :2].astype(np.float64) - [1.4, 0]
        out[i] = abs(np.degrees(np.arctan2(b[1], b[0]))) > 60
    return out


# ------------------------------------------------------------------------------------------------ the levels against the blind table
def levels(a, P, S, log):
    import joint_read as JR
    from tanitad.models import hact2 as M
    tr = [({k: np.load(p)[k] for k in ("cmd", "v0")}, dict(np.load(l))) for p, l in (q.split("=") for q in a.levels_train)]
    L = same_scenes(load(a.levels_d, "the labels of the levels on D"), P, "the labels of the levels")
    V = {"one_" + k[4:]: v for k, v in S.items() if k.startswith("six_say_")}
    with contextlib.redirect_stdout(io.StringIO()) as told:
        o = JR.levels("D", P, L, V, JR.Blind(tr), "d", log)
    y, got = L["lat"].astype(int), V["one_say_lat"].argmax(-1)
    lc = (y == M.LAT.index("change left")) | (y == M.LAT.index("change right"))
    o["lane_changes"] = {"labelled": int(lc.sum()), "said_right": int((got[lc] == y[lc]).sum()), "said_at_all": int(np.isin(got, [M.LAT.index("change left"), M.LAT.index("change right")]).sum())}
    return o, told.getvalue()


def judge(a):
    z = load(a.pack, "the pack of D")
    P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "v0", "a0", "yr", "fan", "log_xy", "log_ok", "box", "box_ok", "kind", "t_fail")}
    log = P["log"].astype(str)
    if len(log) != a.scenes or len(np.unique(log)) != a.recordings:
        refuse(f"scenes: the pack holds {len(log)} scenes of {len(np.unique(log))} recordings, D is {a.scenes} of {a.recordings}")
    S, C, T = load(a.six, "the reading with six cameras"), load(a.sets, "the reading with the other sets"), load(a.twin, "the twin's picks")
    for q, what in ((S, "the reading with six cameras"), (C, "the reading with the other sets"), (T, "the twin's picks")):
        same_scenes(q, P, what)
    if "six_score" not in S:
        refuse("cameras: the file of six cameras holds no six_score")
    for n in (*MARK3, *NO):
        if n + "_score" not in C:
            refuse(f"cameras: the other sets lack {n}")
    for q, what in ((S, "six"), (C, "sets")):
        if "hide" in q and str(q["hide"]) != "none":
            refuse(f"hide: the file of {what} was read with the motion hidden ({q['hide']}); the marks are read with it")
    picks = {"six": pick_of(S["six_score"]), **{n: pick_of(C[n + "_score"]) for n in (*MARK3, *NO)}}
    twin_pick, planner = np.asarray(R1.pick(P["key"], T["res"])), np.asarray(R1.pick(P["key"], None))
    V = {n: R2.values(P, p) for n, p in picks.items()}
    vT, vPL = R2.values(P, twin_pick), R2.values(P, planner)
    out, verdict, worse = {"scenes": len(log), "recordings": len(np.unique(log)), "files": {k: v for k, v in vars(a).items() if k not in ("cmd",)}}, {}, []

    say(f"{'H-HACT2-23' if a.name == 'Vf0' else 'the marks of H-HACT2-23'}, arm {a.name} against its twin {a.twin_name}; D: {len(log)} scenes of {len(np.unique(log))} recordings; open loop, NAVSIM v1.1 PDMS (tier: open loop, never a closed loop claim)")
    say("interval: paired bootstrap over recordings, B 2,000, seed 0, 95 %; one training seed, so it says nothing about another training run\n")
    out["rows"] = {n: rows_against(SAY_SET[n], V[n], vT, log, worse) for n in V}

    q = out["rows"]["six"]
    d = q["PDMS"]["minus_twin"]
    verdict["1"] = bool(d[0] >= -0.2 and d[1] >= -0.5 and not any(q[k]["separated_worse"] for k in ("NC", "DAC", "TTC")))
    say(f"== 1 costs nothing: {a.twin_name} {q['PDMS']['twin']:.2f}, six cameras {q['PDMS']['value']:.2f}, difference {f3(d)} (passes at least -0.2, lower end at least -0.5)")
    for k in ("NC", "DAC", "TTC", "C", "EP"):
        say(f"   {k:4s} {q[k]['value']:7.2f} against {q[k]['twin']:7.2f}: {f3(q[k]['minus_twin'])}{'  SEPARATED WORSE' if q[k]['separated_worse'] else ''}")
    say(f"   -> {'pass' if verdict['1'] else 'FAIL'}")
    if a.twin_look and os.path.isfile(a.twin_look):
        z = same_scenes(load(a.twin_look, "the twin read on the pictures"), P, "the twin read on the pictures")
        v = R2.values(P, np.asarray(R1.pick(P["key"], z["res"])))
        out["beside_twin_read_on_pictures"] = {"twin": float(v["PDMS"].mean()), "six_minus_it": R2.boot(V["six"]["PDMS"] - v["PDMS"], log, NB)}
        say(f"   beside: {a.twin_name} read on the pictures themselves, as {a.name} is: {v['PDMS'].mean():.2f}; six minus it {f3(out['beside_twin_read_on_pictures']['six_minus_it'])}")

    out["cameras"] = {n: {"PDMS": float(V[n]["PDMS"].mean()), "six_minus_it": R2.boot(V["six"]["PDMS"] - V[n]["PDMS"], log, NB), "minus_planner": R2.boot(V[n]["PDMS"] - vPL["PDMS"], log, NB)} for n in V}
    out["planner"] = float(vPL["PDMS"].mean())
    say(f"\n== 3 any car: each set loses at most 0.5 points against six ({out['cameras']['six']['PDMS']:.2f}); the mean decides, the interval stands beside")
    for n in MARK3:
        c = out["cameras"][n]
        say(f"   {SAY_SET[n]:22s} {c['PDMS']:.2f}; loses {f3(c['six_minus_it'])}{'  (the upper end is over 0.5: with an interval reading this set would not pass)' if c['six_minus_it'][0] <= 0.5 < c['six_minus_it'][2] else ''}")
    verdict["3"] = all(out["cameras"][n]["six_minus_it"][0] <= 0.5 for n in MARK3)
    say(f"   -> {'pass' if verdict['3'] else 'FAIL'}")
    say(f"\n== 4 one fails: every case above the planner's own pick ({out['planner']:.2f}), lower end above 0")
    for n in NO:
        c = out["cameras"][n]
        say(f"   {SAY_SET[n]:22s} {c['PDMS']:.2f}; above the planner {f3(c['minus_planner'])}")
    verdict["4"] = all(out["cameras"][n]["minus_planner"][1] > 0 for n in NO)
    say(f"   -> {'pass' if verdict['4'] else 'FAIL'}")

    M = Maps(S, log)
    main = mark2(M, ((0, 1),))                                   # the card's words are one question: "a road user stands here now" (PREREG_HACT2X_READING.md)
    other = {"a question for vehicles and one for persons and bicycles, mean of the two": mark2(M, ((0,), (1,))), "one question, other objects count too": mark2(M, ((0, 1, 2),))}
    beside = {"other objects alone": mark2(M, ((2,),))}
    out["sees_around"] = {"built": main, "other_readings": other, "beside": beside}
    users = road_users(P, a.around, M, M.seen) if a.around else None
    out["sees_around"]["road_users"] = users
    verdict["2"] = main["passes"]
    say("\n== 2 sees around: average precision (AP) of 'a road user stands here now', cells a camera looks towards, pooled over all scenes. Beside and behind = over 60 degrees off the front, distance from the car")
    say("   THE MARK: one question per cell, does a vehicle, a person or a bicycle stand here; AP per band, mean over the three bands. Cones, barriers and other objects are no road users here.")
    for tag, c in main["cells"].items():
        line = f"   {tag:38s} cells with a road user / cells: front {c['front']['with a road user']:,}/{c['front']['cells']:,}, side and behind {c['side and behind']['with a road user']:,}/{c['side and behind']['cells']:,}"
        if tag in main["ap"]:
            x = main["ap"][tag]
            line += f"; AP front {x['front'][0]:.3f}, side and behind {x['side and behind'][0]:.3f}; 2 s imagined {x['imagined'][0]:.3f}, nothing moves {x['still'][0]:.3f}"
        say(line)
    if users:
        say("   road users of now per band (vehicle, person or bicycle, other object; one per scene it stands in):")
        for reg in ("front", "side and behind"):
            say("     " + f"{reg:16s} " + " | ".join(f"{b[0]:g} to {b[1]:g} m: " + ", ".join(f"{v:,}" for v in users[f'{reg}, {b[0]:g} to {b[1]:g} m'].values()) for b in BANDS))
    if main["left_out"]:
        say(f"   LEFT OUT of both sides, no road user in one of them: {main['left_out']}")

    def two(name, r):
        if r["ratio"] is None:
            say(f"   {name}: no band holds a road user -> FAIL")
            return
        say(f"   {name}: front {r['mean']['front'][0]:.3f}, side and behind {r['mean']['side and behind'][0]:.3f}, share of the front {r['ratio'][0]:.3f} [{r['ratio'][1]:.3f}, {r['ratio'][2]:.3f}] (passes at 0.8); "
            f"2 s imagined {r['mean']['imagined'][0]:.3f} against nothing moves {r['mean']['still'][0]:.3f}: {r['gain'][0]:+.3f} [{r['gain'][1]:+.3f}, {r['gain'][2]:+.3f}] (passes with the lower end above 0) -> {'pass' if r['passes'] else 'FAIL'}")
    two("THE MARK", main)
    for n, r in other.items():
        two("other reading, " + n, r)
    for n, r in beside.items():
        two("beside, " + n, r)
    say("   note: 'nothing moves' answers only yes or no per cell, the imagined map grades its answer; AP favours a graded answer")

    far = {}
    for reg in ("beside", "behind"):
        for b in (*BANDS, FAR_BAND):
            for k in (0, 1):
                p = M.gather("now", reg, b, (k,))
                far[f"{reg}, {b[0]:g} to {b[1]:g} m, {KINDS[k]}"] = {"cells": p.cells, "with_a_road_user": p.taken, "AP": float(p.ap(M.W[:1])[0]) if p.taken else None,
                                                                   "share_taken": round(p.taken / p.cells, 5) if p.cells else None}
    out["how_far_behind"] = far

    m5 = mark5(a, P, log, picks["six"])
    out["drives_by_the_picture"] = m5
    verdict["5"] = m5["passes"]
    say(f"\n== 5 drives by the picture: {m5['scenes']} scenes of {m5['recordings']} recordings, the scenes and twins of card H-HACT2-22")
    say(f"   control: the run as it is repeats the pick of the reading with six cameras in {100 * m5['control_picks_repeated']:.1f} % (at least 98 %){'' if m5['control_ok'] else '  CONTROL FAILED: mark 5 cannot pass'}")
    for name, q in m5["cond"].items():
        say(f"   {name:30s} {q['points'][0]:.2f} points" + (f"; minus as it is {f3(q['minus_as_it_is'])}; other pick {100 * q['other_pick_share']:.0f} %; 4 s goal moved {q['goal_4s_moved_m']:.2f} m" if "minus_as_it_is" in q else ""))
    for name, q in m5["false_speed"].items():
        say(f"   {name}: 4 s goal follows by {q['goal_4s_follows'][0]:.3f} [{q['goal_4s_follows'][1]:.3f}, {q['goal_4s_follows'][2]:.3f}] (upper end at most 0.5); pick follows by {q['pick_follows'][0]:.3f}")
    say(f"   BUILT: the two conditions the card's row names (without the two: {'pass' if m5['passes_without_the_two'] else 'FAIL'}; false speed: {'pass' if m5['passes_false_speed'] else 'FAIL'}); the card lists the exchange of pictures under 'no marks'")
    for t, w in m5["exchange_of_pictures_weights"].items():
        say(f"   no mark, {t}: goal's weight on the PICTURE's driver {f3(w['picture of a twin: the PICTURE' + chr(39) + 's driver'])}{' (0.53 in Tf0)' if t == 'ahead' else ''}, on the driver whose MOTION it got {f3(w['picture of a twin: the driver whose MOTION it got'])}")
    say(f"   other reading ('marks 3 and 5 of H-HACT2-22 again' as two marks): mark 3 of that card would {'pass' if m5['form_of_mark_3_of_H-HACT2-22'] else 'FAIL'}, "
        f"so this mark would {'pass' if m5['passes'] and m5['form_of_mark_3_of_H-HACT2-22'] else 'FAIL'}")
    say(f"   -> {'pass' if verdict['5'] else 'FAIL'}")

    say("\n== reported beside, no marks")
    hum, good = P["log_xy"][:, KN].astype(np.float64), P["log_ok"][:, KN].all(1)
    hv = np.linalg.norm(P["log_xy"][:, 7] - P["log_xy"][:, 6], axis=1) / 0.5
    stop = good & (P["v0"] > 3) & (hv < 0.5)
    n_ = np.arange(len(log))
    stops = {}
    for name, p in ((a.name + ", six cameras", picks["six"]), (a.twin_name, twin_pick), ("planner alone", planner)):
        plan = P["fan"][n_, p].astype(np.float64)
        x = (np.linalg.norm(plan[:, 5] - plan[:, 4], axis=1) < 1).astype(float)
        stops[name] = boot_f(log, lambda r, x=x: x[r].mean(), stop) if stop.any() else None
    out["stops_picked"] = {"n": int(stop.sum()), **stops}
    say(f"   stops picked, of {int(stop.sum())} scenes where the driver stops: " + "; ".join(f"{n} {100 * v[0]:.1f} % [{100 * v[1]:.1f}, {100 * v[2]:.1f}]" for n, v in stops.items() if v))
    lists = [("the card's list (from the pack's road users; card: 40 scenes, at most 0.30 points)", "outside_todays_picture", outside(P, twin_pick))]
    if a.far and os.path.isfile(a.far):
        F = load(a.far, "the recount of road users outside today's picture")
        m = np.isin(P["token"].astype(str), F["token"].astype(str))
        if int(m.sum()) != len(F["token"]):
            refuse("token: the recount names scenes that are not in D")
        lists.append(("the recount that also looks in the recording (cam_recount.py: 47 scenes, 0.36 points)", "outside_todays_picture_recount", m))
    say("   scenes in which " + a.twin_name + "'s pick hit or came too close to a road user outside today's picture; points of D's mean lost in them:")
    for what, key, m in lists:
        lost = {n: float(np.where(m, 100 - v["PDMS"], 0).mean()) for n, v in (("twin", vT), ("six", V["six"]), ("one", V["one"]))}
        out[key] = {"scenes": int(m.sum()), "points_lost_of_D": lost, "six_minus_twin_points_of_D": R2.boot(np.where(m, V["six"]["PDMS"] - vT["PDMS"], 0), log, NB)}
        say(f"     {what}: {int(m.sum())} scenes; {a.twin_name} {lost['twin']:.3f}, six cameras {lost['six']:.3f}, today's picture {lost['one']:.3f}; six minus twin there {f3(out[key]['six_minus_twin_points_of_D'])}")
    if a.levels_d and os.path.isfile(a.levels_d):
        o, told = levels(a, P, S, log)
        out["levels"] = o
        say("   levels against the blind table (turn command and speed, no picture), six cameras:")
        TXT.extend("   " + t for t in told.rstrip().split("\n"))
        print(told, end="")
        lc = o["lane_changes"]
        say(f"   lane changes: {lc['said_right']} of {lc['labelled']} said right (0 of 94 in Jf0); 'change' said in {lc['said_at_all']} scenes")
    else:
        say("   the levels against the blind table: no labels file, not reported")
    say("   how far behind is seen (AP of now; share of cells with a road user in brackets, the AP of a blind answer):")
    for reg in ("beside", "behind"):
        for k in (0, 1):
            row = [(b, far[f"{reg}, {b[0]:g} to {b[1]:g} m, {KINDS[k]}"]) for b in (*BANDS, FAR_BAND)]
            say(f"     {reg:7s} {KINDS[k]:18s} " + " | ".join(f"{b[0]:g} to {b[1]:g} m: " + ("no road user" if q["AP"] is None else f"{q['AP']:.3f} ({q['share_taken']:.4f}, {q['cells']:,} cells)") for b, q in row))
    say("   the four families on R1 and the rows on room to the road user ahead: READ_FAM files of the chain, not here")

    say(f"\n== every row separated worse than {a.twin_name}, every set of cameras and every term (zero = share of scenes scored 0, human_m = metres from the driver at 4 s: higher is worse)")
    for w in worse or ["none"]:
        say("   " + w)
    out["separated_worse"] = worse
    v = {"SIX CAMERAS WORK": all(verdict[k] for k in "1234"), "DOES NOT LEAN ON THE DRIVER'S ACTION": verdict["5"], "ADOPT": all(verdict[k] for k in "123")}
    out["verdict"] = {**verdict, **v}
    last = "ZZSIXREAD " + " ".join(f"{k}:{'pass' if verdict[k] else 'FAIL'}" for k in "12345") + " | " + " | ".join(f"{k}: {'YES' if x else 'NO'}" for k, x in v.items())
    say("\n" + last)
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, f"READ_SIX_{a.name}.json"), "w"), indent=1, default=float)
    open(os.path.join(a.out, f"READ_SIX_{a.name}.txt"), "w").write("\n".join(TXT) + "\n")
    return 0


def res(a):
    """The picks of one set of a ``look`` file in the form every reader of picks takes (token, res), e.g. for the families (fam2.py)."""
    S, P = load(a.look, "the reading"), load(a.pack, "the pack")
    same_scenes(S, P, "the reading")
    s, z = S[a.cameras + "_score"], R1.std64(P["key"])
    out = np.zeros((*s.shape, 3))
    ok = np.isfinite(s)
    out[..., 0][ok] = (s - np.where(np.isfinite(z), z, 0))[ok]
    if not np.array_equal(np.asarray(R1.pick(P["key"], out))[ok.any(1)], pick_of(s)[ok.any(1)]):
        refuse("res: the pick file does not repeat the picks of the reading")
    np.savez(a.file, token=S["token"], res=out)
    print("ZZSIX_RES", a.file, len(s), "scenes,", a.cameras)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sp = ap.add_subparsers(dest="cmd", required=True)
    W, I = f"{H}/work2", f"{H}/work2/infer"
    p = sp.add_parser("judge")
    p.add_argument("--name", default="Vf0")
    p.add_argument("--twin-name", default="Tf0")
    p.add_argument("--pack", default=f"{W}/pack2_d.npz")
    p.add_argument("--around", default=f"{W}/around_d.npz")
    p.add_argument("--six", default=None)
    p.add_argument("--sets", default=None)
    p.add_argument("--ego", default=None)
    p.add_argument("--twin", default=f"{I}/Tf0_d.npz")
    p.add_argument("--twin-look", default=f"{I}/Tf0_ds.npz", help="the twin read on the pictures, beside mark 1 if it is there")
    p.add_argument("--echo", default=f"{H}/p/ego/echo.npz")
    p.add_argument("--twins", default=f"{H}/p/ego/run_Tf0", help="folder with the run?.npz of card H-HACT2-22 (its scenes and twins)")
    p.add_argument("--far", default=None, help="six_ego.py far: the recount of the scenes with a road user outside today's picture, beside the card's list")
    p.add_argument("--levels-d", default=f"{W}/lev/lev_d.npz")
    p.add_argument("--levels-train", nargs=2, default=[f"{W}/pack2_train.npz={W}/lev/lev_train.npz", f"{W}/pack2_x.npz={W}/lev/lev_x.npz"])
    p.add_argument("--scenes", type=int, default=8424)
    p.add_argument("--recordings", type=int, default=75)
    p.add_argument("--ego-scenes", type=int, default=1168)
    p.add_argument("--out", default=W)
    p = sp.add_parser("res")
    p.add_argument("look")
    p.add_argument("file")
    p.add_argument("--pack", required=True)
    p.add_argument("--cameras", default="six")
    a = ap.parse_args(argv)
    if a.cmd == "res":
        return res(a)
    a.six, a.sets = a.six or f"{I}/{a.name}_d_six.npz", a.sets or f"{I}/{a.name}_d_sets.npz"
    a.ego, a.far = a.ego or f"{W}/{a.name}_ego.npz", a.far or f"{W}/far47.npz"
    TXT.clear()
    return judge(a)


if __name__ == "__main__":
    sys.exit(main())
