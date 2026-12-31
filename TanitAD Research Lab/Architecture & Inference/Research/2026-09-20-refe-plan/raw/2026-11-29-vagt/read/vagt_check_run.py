#!/usr/bin/env python3
"""vagt_check_run.py -- the READ DRIVER of the FROZEN card PREREG_VAGT_TRK.md (sha256 3379186499a17de2...1145).  B3 + the numpy half of B4.  CPU only.

Nothing here trains or loads a head.  A head enters ONLY as a dump npz (format below; B2 `vagt_dump.py` must emit exactly it).  Every stage cites its card section.

Stages (sub-commands)
  make-spec    arm spec JSON for `bits` (card §3 arm table; phase 1 = HC40 tau grid + label-side arms, phase 2 = SHUF / SHIFT3 / CV at tau*_0, navtest = VA / VA-r / VA-SHUF / VA-GT0)
  bits         sharded, resumable NC/TTC bits per proposal for each arm (§14 B3).  NAVSIM venv.  MF-T for every arm that is read (D1); map logic only for the label-side arms.
  calibrate    §6 tau rule (D5) + §7 ranking guard + §11 next-arm rule on HC40 -> CALIB.json + CALIB.sha256.  Fixes tau and the ranking BEFORE any navtest read.
  controls     §5: CTRL-ID, CTRL-GT0 (+3 m regression arm), CTRL-RL, CTRL-MONO (i)/(ii), CTRL-NOMAP (+ regression arm), CTRL-PLAN / CTRL-DET (dump), C-SHUF, C-SHIFT
  quality      §6 reported-not-deciding: veto quality on C1's picks, perception recall/precision, forecast ADE/FDE
  read         §9 navtest read (REFUSES unless CALIB.json exists and its sha256 equals the one given), bars P1 P2 M G R X, §11 outcome ladder, §10 families (PENDING if no instrument output)

Head dump npz (one row per token; Q = 64 queries, K = fut steps)
  token [N] str(16 hex) | presence_logit [N,Q] | cls_logits [N,Q,4] | box [N,Q,4] (x, y, l, w) | yaw_vec [N,Q,2] (sin, cos) | vel [N,Q,2] | fut [N,Q,K,3] (dx, dy, dyaw at 0.5 s)
  + for CTRL-PLAN: s_plan [N,64,6], props8 [N,64,8,3], k_ship [N]
  (the torch dict of agent_head.VagtHead.forward, stacked; agents_from_dump below is the numpy twin of vagt_checker.agents_from_pred and is tested against it)

Conventions: PDMS and sub-score deltas are x100.  Estimator: paired log-cluster bootstrap, 10,000 draws, seed 20260927 (Boot copied from ttcveto/ttc_analyse.py).
Rankings / pick rule copied from ttcveto/ttc_analyse.py (agg32, pdac*p_ep, pick_from); the NAVSIM loops are vagt_checker's.
"""
from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import lzma
import os
import pickle
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ART = "E:/Projects/TanitAD-artifacts/"
HERE = Path(__file__).resolve().parent
for _p in (ART + "vagt/build", ART + "agentlab/hc40", ART + "agentlab/build"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import vagt_checker as K  # noqa: E402  (numpy-only at import; NAVSIM objects are lazy)

# --------------------------------------------------------------------------------------------- paths / committed constants
CARD = ART + "vagt/card/PREREG_VAGT_TRK.md"
CARD_SHA = "3379186499a17de2f9ee1688ae93ab2f779d88f5ca09866940adbb2e3e001145"
HC40_TOKENS = ART + "vagt/card/HC40_VAGT_TOKENS.txt"
HC40_TOKENS_JSON = ART + "vagt/card/HC40_VAGT_TOKENS.json"
HC40_DUMP = "F:/vdactrk_hc40_c1/hc40_dump.npz"
HC40_LAB = "F:/vdactrk_trk_hc40/lab/"
HC40_MC = "F:/vdactrk_trk_hc40/g0mc/cache_rebuilt"
NT_MC = "F:/Archive/devbox-C/navsim/exp/w3_navtest_v1/metric_cache_navtest"
NT_PKL = "F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test/"
HC40_PKL = "F:/vdactrk_trk_hc40/navsim_logs/trainval/"
NT_PROPOSALS = "E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz"
NT_TABLES = [ART + "scorer_gym_20261107/p5c_next/propscore/full_C1_s0of2.jsonl", ART + "scorer_gym_20261107/p5c_next/propscore/full_C1_s1of2.jsonl"]
NT_TRK = ART + "trkscore/work/trk_c1/trk_c1.npz"
F2_JSON = ART + "ttcveto/mft/GATE_F2.json"
F2_MERGED = ART + "ttcveto/mft/merged/"
STORE_DB = ART + "agentlab/label_store"
STORE_PKL = ART + "agentlab/hc40/label_store"
GRID = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)       # §6 D5
MISS_TARGET, FA_CAP = Fraction(1, 4), Fraction(1, 5)                         # §6 (0.25, 0.20)
N_BOOT, SEED = 10000, 20260927
P2_BAR = 0.2316                                                              # §9 (x100)
GOAL = 94.55
C1_PDMS = 92.5548
METRICS = ("nc", "dac", "ttc", "ep", "c", "ddc", "pdms")
SUBSCORES = ("nc", "dac", "ttc", "ep", "c")
F2_STANDS = "OUTCOME 2 STANDS (map-free)"
X0, X1, Y0, Y1 = -32.0, 72.0, -32.0, 32.0                                   # head BEV range (vagt_labels.py:21)


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def need_card_frozen():
    if sha256_file(CARD) != CARD_SHA:
        raise SystemExit("REFUSED: PREREG_VAGT_TRK.md does not match its frozen sha256")


# ============================================================================================ A. analysis primitives (numpy only)
class Boot:
    """copied from ttcveto/ttc_analyse.py (= selector_lab/lab_common.py): paired log-cluster bootstrap."""

    def __init__(self, logs, n_boot=N_BOOT, seed=SEED):
        ul = sorted(set(logs))
        pos = {l: i for i, l in enumerate(ul)}
        self.li = np.array([pos[l] for l in logs])
        self.L = len(ul)
        self.n = np.bincount(self.li, minlength=self.L).astype(float)
        self.D = np.random.default_rng(seed).integers(0, self.L, (n_boot, self.L))
        self.nD = self.n[self.D].sum(1)

    def draws(self, v):
        s = np.bincount(self.li, weights=np.asarray(v, float), minlength=self.L)
        return s[self.D].sum(1) / self.nD

    def ci(self, v):
        v = np.asarray(v, float)
        m = self.draws(v)
        return {"point": float(v.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5))}


def sig(x):
    x = np.asarray(x, np.float32)
    return 1.0 / (1.0 + np.exp(-x))


def agg32(L):
    p = sig(L)
    return (p[..., 0] * p[..., 1]) * (5 * p[..., 2] + 5.0 * p[..., 3] + 2 * p[..., 4]) / (7 + 5.0)


def ranking(S, name):
    """R_A = agg32; R_P = pdac*p_ep (gate F's ranking).  Column order (nc, dac, ep, ttc, c) as ttc_analyse."""
    p = sig(S)
    if name == "agg32":
        return agg32(S)
    if name == "pdac*p_ep":
        return p[..., 1] * p[..., 2]
    raise ValueError(f"unknown ranking {name!r}")


def pick_from(ok, sc, kship):
    """ttc_analyse.pick_from: argmax of the ranking among survivors; no survivor -> C1's pick."""
    k = np.where(ok, sc, -np.inf).argmax(1)
    none = ~ok.any(1)
    k[none] = kship[none]
    return k


def survive(nc, ttc):
    return K.veto_keep(nc, ttc)


class C1Set:
    """C1's per-token planner outputs + the harness-exact tracked table `tr` (T1)."""

    def __init__(self, name, tokens, logs, S, kship, T):
        self.name, self.tokens, self.logs, self.S, self.kship, self.T = name, list(tokens), list(logs), S, kship, T
        self.N = len(self.tokens)
        self.ar = np.arange(self.N)
        self.pd_ship = T["pdms"][self.ar, kship]

    def subset(self, tokens):
        pos = {t: i for i, t in enumerate(self.tokens)}
        ix = np.array([pos[t] for t in tokens])
        return C1Set(self.name, [self.tokens[i] for i in ix], [self.logs[i] for i in ix], self.S[ix], self.kship[ix], {m: v[ix] for m, v in self.T.items()})


def load_hc40(tokens=None) -> C1Set:
    """HC40 (§6): the fixed token list (sha256 verified), C1's dump rows, the harness tracked rows tr_*."""
    want = json.load(open(HC40_TOKENS_JSON))["sha256"]
    if sha256_file(HC40_TOKENS) != want:
        raise SystemExit("REFUSED: HC40_VAGT_TOKENS.txt sha256 differs from HC40_VAGT_TOKENS.json")
    pairs = [ln.split() for ln in open(HC40_TOKENS, encoding="utf-8") if ln.strip()]
    d = np.load(HC40_DUMP, allow_pickle=True)
    dpos = {str(t): i for i, t in enumerate(d["token"])}
    lab = {}
    for lg in sorted({p[0] for p in pairs}):
        z = np.load(f"{HC40_LAB}{lg}.lab.npz", allow_pickle=True)
        for i, t in enumerate(z["token"]):
            lab[str(t)] = {m: z["tr_" + m][i].astype(np.float64) for m in METRICS}
    toks = [p[1] for p in pairs]
    logs = [p[0] for p in pairs]
    if tokens is not None:
        keep = set(tokens)
        sel = [i for i, t in enumerate(toks) if t in keep]
        toks, logs = [toks[i] for i in sel], [logs[i] for i in sel]
    ix = np.array([dpos[t] for t in toks])
    S, kship = d["s_plan"][ix].astype(np.float32), d["k_ship"][ix].astype(int)
    T = {m: np.stack([lab[t][m] for t in toks]) for m in METRICS}
    c1 = C1Set("hc40", toks, logs, S, kship, T)
    if not (agg32(S).argmax(1) == kship).all():
        raise SystemExit("REFUSED: HC40 k_ship != argmax agg32(s_plan)")
    return c1


def load_navtest(tokens=None) -> C1Set:
    """navtest (§9): banked harness-exact table + trk_c1 seam (loaders as ttc_analyse.py)."""
    rows = {}
    for f in NT_TABLES:
        for ln in open(f, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                rows[r["token"]] = r
    z = np.load(NT_TRK, allow_pickle=True)
    pos = {str(t): i for i, t in enumerate(z["token"])}
    toks = sorted(rows) if tokens is None else list(tokens)
    ix = np.array([pos[t] for t in toks])
    S, kship = z["s_plan"][ix].astype(np.float32), z["k_ship"][ix].astype(int)
    T = {m: np.array([rows[t]["tr"][m] for t in toks], np.float64) for m in METRICS}
    c1 = C1Set("navtest", toks, [rows[t]["log"] for t in toks], S, kship, T)
    if not (agg32(S).argmax(1) == kship).all():
        raise SystemExit("REFUSED: navtest k_ship != argmax agg32(s_plan)")
    return c1


def arm_eval(c1: C1Set, ok, rank_name, B: Boot) -> dict:
    """one arm under one ranking: picks, per-metric paired CI of the delta vs C1's pick (x100), switch counts, mechanism share."""
    k = pick_from(ok, ranking(c1.S, rank_name), c1.kship)
    sw = k != c1.kship
    ar = c1.ar
    d = {m: B.ci((c1.T[m][ar, k] - c1.T[m][ar, c1.kship]) * 100) for m in ("pdms",) + SUBSCORES}
    fail_pick = (c1.T["nc"][ar, k] == 0) | (c1.T["ttc"][ar, k] == 0)
    fail_ship = (c1.T["nc"][ar, c1.kship] == 0) | (c1.T["ttc"][ar, c1.kship] == 0)
    d["M_share_fail_delta"] = B.ci((fail_pick.astype(float) - fail_ship.astype(float)) * 100)
    better = c1.T["pdms"][ar, k] > c1.pd_ship
    d["n_switched"] = int(sw.sum())
    d["n_switched_better"] = int((sw & better).sum())
    d["n_switched_worse"] = int((sw & (c1.T["pdms"][ar, k] < c1.pd_ship)).sum())
    d["n_recoveries"] = int((sw & fail_ship).sum())            # C1's pick failed NC or TTC
    d["n_false_moves"] = int((sw & ~fail_ship).sum())
    d["pdms_mean_x100"] = float(c1.T["pdms"][ar, k].mean() * 100)
    d["_k"] = k
    return d


def sep_worse(ci) -> bool:
    return ci["hi"] < 0


def g_flags(ev) -> dict:
    """G (§9): True = holds (not separated worse), per sub-score."""
    return {m: not sep_worse(ev[m]) for m in SUBSCORES}


# --------------------------------------------------------------------------------------------- §6 tau rule
def tau_rule(grid, miss_cnt, n_vis, fa_cnt, n_pass, floor_fa_cnt, *, target=MISS_TARGET, cap=FA_CAP) -> dict:
    """§6 D5, exact (Fraction) arithmetic.  miss_cnt[i] = vis proposals the head's checker passes at grid[i]; fa_cnt[i] = truly-passing proposals it vetoes.
    1. tau* = LARGEST tau with miss/n_vis <= target.   2. else the SMALLEST tau with fa/n_pass <= cap + floor (TARGET_MISSED).   3. else CAL-NULL."""
    if n_vis <= 0 or n_pass <= 0:
        raise ValueError(f"tau rule needs vis and passing proposals (n_vis={n_vis}, n_pass={n_pass}): fail loud, no silent default")
    miss = [Fraction(int(m), int(n_vis)) for m in miss_cnt]
    fa = [Fraction(int(f), int(n_pass)) for f in fa_cnt]
    floor = Fraction(int(floor_fa_cnt), int(n_pass))
    ok1 = [i for i in range(len(grid)) if miss[i] <= target]
    if ok1:
        i = max(ok1, key=lambda j: grid[j])
        return {"status": "TARGET", "tau": float(grid[i]), "e_miss_vis": float(miss[i]), "e_fa": float(fa[i]), "e_fa_floor": float(floor)}
    ok2 = [i for i in range(len(grid)) if fa[i] <= cap + floor]
    if ok2:
        i = min(ok2, key=lambda j: grid[j])
        return {"status": "TARGET_MISSED", "tau": float(grid[i]), "e_miss_vis": float(miss[i]), "e_fa": float(fa[i]), "e_fa_floor": float(floor)}
    return {"status": "CAL-NULL", "tau": None, "e_miss_vis": None, "e_fa": None, "e_fa_floor": float(floor), "why": "no tau meets the miss target and none meets the false-alarm cap (§6 step 3)"}


def head_curve(c1: C1Set, bits_by_tau: dict, vis, passing, fail) -> list:
    """per-tau counts (§6 'the same over all proposals': e_miss total and vis, e_fa) for one head."""
    out = []
    for tau in sorted(bits_by_tau):
        nc, ttc = bits_by_tau[tau]
        s = survive(nc, ttc)
        out.append({"tau": tau, "miss_vis": int((s & vis).sum()), "n_vis": int(vis.sum()), "fa": int((~s & passing).sum()), "n_pass": int(passing.sum()),
                    "miss_all": int((s & fail).sum()), "n_fail": int(fail.sum()), "n_vetoed": int((~s).sum())})
    return out


def label_masks(c1: C1Set, gt0map_bits):
    """§6 definitions: fail = tr_nc == 0 or tr_ttc == 0; passing = not fail; vis = fail proposals the GT0 agents flag UNDER THE SCORER'S MAP LOGIC."""
    fail = (c1.T["nc"] == 0) | (c1.T["ttc"] == 0)
    passing = ~fail
    vis = fail & ~survive(*gt0map_bits)
    return vis, passing, fail


# --------------------------------------------------------------------------------------------- §7 guard
def ranking_guard(c1: C1Set, ok, status_g1: bool, B: Boot) -> dict:
    """§7: R* = R_P iff (g1) the target was reachable, (g2) HC40 gain R_P >= R_A (points), (g3) R_P adds no separated-worse sub-score unless R_A has it too."""
    ea, ep = arm_eval(c1, ok, "agg32", B), arm_eval(c1, ok, "pdac*p_ep", B)
    ga, gp = ea["pdms"]["point"], ep["pdms"]["point"]
    g2 = gp >= ga
    worse_a = {m: sep_worse(ea[m]) for m in SUBSCORES}
    worse_p = {m: sep_worse(ep[m]) for m in SUBSCORES}
    g3_rows = [m for m in SUBSCORES if worse_p[m] and not worse_a[m]]
    g3 = not g3_rows
    star = "pdac*p_ep" if (status_g1 and g2 and g3) else "agg32"
    for e in (ea, ep):
        e.pop("_k", None)
    return {"R_star": star, "g1": bool(status_g1), "g2": bool(g2), "g3": bool(g3), "g3_new_separated_worse": g3_rows, "gain_agg32": ga, "gain_pdac_p_ep": gp,
            "paired_RP_minus_RA_note": "reported with CI by calibrate (paired_diff)", "arm_agg32": ea, "arm_pdac_p_ep": ep}


def paired_diff(c1, ok, B):
    ka = pick_from(ok, ranking(c1.S, "agg32"), c1.kship)
    kp = pick_from(ok, ranking(c1.S, "pdac*p_ep"), c1.kship)
    return B.ci((c1.T["pdms"][c1.ar, kp] - c1.T["pdms"][c1.ar, ka]) * 100)


# --------------------------------------------------------------------------------------------- §11 ladder
def next_arm_label(va, a0, gt0):
    """§11 next-arm rule on HC40 gains (x100, under R*).  PERCEPTION-LIMITED: VA < A0; FORECAST-LIMITED: A0 <= VA < 0.5 VA-GT0; else the HC40 side is TRANSFER-LIMITED-IF-navtest-fails."""
    if va < a0:
        return "PERCEPTION-LIMITED"
    if va < 0.5 * gt0:
        return "FORECAST-LIMITED"
    return "TRANSFER-LIMITED (if navtest fails)"


def outcome_ladder(*, controls_ok, f2_stands, calib_status, va, va_r, x_meets_p1, ctrl_t_pass, families_ok) -> dict:
    """§11 in precedence order.  va / va_r = dicts {P1, P2, M, G: {sub: holds}, pdms_ci_hi}.  controls_ok: True / False / None (None = PENDING, never PASS)."""
    notes = []
    if controls_ok is None:
        notes.append("PROVISIONAL: gates/controls not supplied (absent = PENDING, never PASS)")
    G = va["G"]
    g_fail = [m for m in SUBSCORES if not G[m]]
    r_ok = va_r["P1"] and all(va_r["G"][m] for m in SUBSCORES if m != "dac")
    if controls_ok is False or x_meets_p1:
        out = "1 INVALID"
    elif not f2_stands:
        out = "2 F2-STOP"
    elif str(calib_status).startswith("CAL-NULL"):
        out = "3 CAL-NULL"
    elif va["pdms_ci_hi"] < 0 or any(m in g_fail for m in ("nc", "ttc", "ep", "c")):
        out = "4 ADVERSE"
    elif va["P1"] and va["P2"] and va["M"] and g_fail == ["dac"]:
        out = "5 TRADE-DAC (reported as NOT ADOPT; every separated-worse row to the PI)"
    elif not va["P1"] and not va["M"] and not g_fail:
        out = "6 NULL"
    elif va["M"] and (not va["P1"] or not va["P2"]) and not g_fail:
        out = "7 MECHANISM-SMALL"
    elif va["P1"] and va["P2"] and va["M"] and not g_fail and not r_ok:
        out = "8 SINGLE-SEED"
    elif va["P1"] and va["P2"] and va["M"] and not g_fail and r_ok:
        out = "10 ADOPT" if (ctrl_t_pass is True and families_ok is True) else "9 ADOPT-CANDIDATE"
    else:
        out = "UNNAMED (reported as such; VDAC A1 item 4)"
    return {"outcome": out, "notes": notes, "R_holds": bool(r_ok), "G_fail": g_fail}


# ============================================================================================ B. agent sources (numpy)
class HeadDump:
    """a head dump npz (format in the module docstring) with the numpy twin of vagt_checker.agents_from_pred."""

    def __init__(self, path):
        self.path = str(path)
        z = np.load(path, allow_pickle=True)
        self.z = {k: z[k] for k in z.files}
        self.tokens = [str(t) for t in self.z["token"]]
        self.pos = {t: i for i, t in enumerate(self.tokens)}

    def agents(self, token, tau):
        i = self.pos[token]
        p = sig(self.z["presence_logit"][i])
        keep = np.nonzero(p > tau)[0]
        box, yv, vel = self.z["box"][i], self.z["yaw_vec"][i], self.z["vel"][i]
        cls = self.z["cls_logits"][i].argmax(-1)
        fut = self.z["fut"][i] if "fut" in self.z else None
        out = []
        for q in keep:
            a = {"id": f"p{int(q):03d}", "cls": int(cls[q]), "box": (float(box[q, 0]), float(box[q, 1]), float(np.arctan2(yv[q, 0], yv[q, 1])), float(box[q, 2]), float(box[q, 3])),
                 "vel": (float(vel[q, 0]), float(vel[q, 1])), "score": float(p[q])}
            if fut is not None:
                a["fut"] = fut[q]
            out.append(a)
        return out


class LabelSource:
    """GT agents (label side).  HC40: the two label stores (pickle store first, then the DB store).  navtest: the PICKLE route on the scorer's frame sequence (D13)."""

    def __init__(self, set_name):
        self.set, self._c, self._seq = set_name, {}, {}

    def _store(self, log):
        if log not in self._c:
            for d in (STORE_PKL, STORE_DB):
                p = f"{d}/{log}.npz"
                if os.path.exists(p):
                    z = np.load(p, allow_pickle=True)
                    z = {k: z[k] for k in z.files}
                    z["_idx"] = {str(t): i for i, t in enumerate(z["tokens"])}
                    z["_store"] = d
                    self._c[log] = z
                    break
            else:
                raise FileNotFoundError(f"no label store for log {log}")
        return self._c[log]

    def raw(self, log, token) -> dict:
        if self.set == "hc40":
            z = self._store(log)
            i = z["_idx"][token]
            a, b = int(z["obj_off"][i]), int(z["obj_off"][i + 1])
            d = {k: z[k][a:b] for k in ("track", "cls", "box", "fut", "fmask", "sc_fut", "sc_mask")}
            d["seq_uniform"] = bool(z["seq_uniform"][i]) if "seq_uniform" in z else True      # DB store: true-time sampling, no flag (UNVERIFIED)
            return d
        import hc40_lib as HL
        if log not in self._seq:
            self._seq.clear()
            self._seq[log] = HL.PklSeq(NT_PKL + log + ".pkl")
        return HL.build_token(self._seq[log], token, clip=False)

    def _pk(self, log):
        import hc40_lib as HL
        if log not in self._seq:
            self._seq.clear()
            root = NT_PKL if self.set == "navtest" else HC40_PKL
            self._seq[log] = HL.PklSeq(f"{root}{log}.pkl")
        return self._seq[log]

    def agents(self, log, token) -> list:
        """GT t0-annotated agents with the SCORER-ALIGNED future, by the PICKLE route on the scorer's own frame sequence (D13), for BOTH sets.
        All NX = 10 key frames (0.5 .. 5.0 s) are kept: the metric cache holds 51 maps (0 .. 5.0 s) and the TTC loop reads up to index 49, while the label store keeps only 8 (4.0 s).
        (Found by the driver's own CTRL-GT0 on the real cache: with 8 steps the adapter drops every agent after 4.0 s and TTC mismatches.)"""
        import hc40_lib as HL
        L = HL.L
        seq = self._pk(log)
        i0 = seq.idx[token]
        ex, ey, eyaw = seq.ex[i0], seq.ey[i0], seq.eyaw[i0]
        fidx = [i0 + k if i0 + k < len(seq) else -1 for k in range(1, 11)]          # the NEXT 10 frames of the log: NAVSIM's scene loader does not stop at a scene_token boundary (token 000926dd...: hc40_lib's same-scene rule would drop every future frame the cache holds)
        futs = [seq.fr[j] if j >= 0 else None for j in fidx]
        out = []
        for t, (c, loc, glob, lwh) in seq.fr[i0].items():
            ok, ov = [0], [(loc[0], loc[1], loc[2])]
            for k, f in enumerate(futs):
                if f is not None and t in f:
                    g = f[t][2]
                    a, b = L.to_ego(g[0], g[1], ex, ey, eyaw)
                    ok.append(k + 1)
                    ov.append((a, b, L.wrap(g[2] - eyaw)))
            sf, sm = sc_view(ok, np.array(ov, np.float64), 10)
            out.append({"id": int(t).to_bytes(8, "little").hex(), "cls": int(c), "box": (float(loc[0]), float(loc[1]), float(loc[2]), float(lwh[0]), float(lwh[1]), float(lwh[2])),
                        "vel": (float(loc[3]), float(loc[4])), "sc_fut": sf, "sc_mask": sm})
        return out


def sc_view(obs_k, obs_xyyaw, nf=10):
    """agentlab/build/label_lib.sc_view with a configurable number of 0.5 s steps (the library constant is 8): NAVSIM metric-cache semantics."""
    L = __import__("label_lib")
    out, pres = np.zeros((nf, 3)), np.zeros(nf, bool)
    if len(obs_k) == 1:
        out[:] = obs_xyyaw[0]
        pres[:] = True
        return out, pres
    h = np.unwrap(obs_xyyaw[:, 2])
    ok = np.asarray(obs_k, float)
    for k in range(1, nf + 1):
        if ok[0] <= k <= ok[-1]:
            out[k - 1] = (np.interp(k, ok, obs_xyyaw[:, 0]), np.interp(k, ok, obs_xyyaw[:, 1]), L.wrap(np.interp(k, ok, h)))
            pres[k - 1] = True
    return out, pres


def bev_clip(agents):
    return [a for a in agents if X0 <= a["box"][0] < X1 and Y0 <= a["box"][1] < Y1]


def shift_agents(agents, dx=0.0, dy=0.0):
    out = []
    for a in agents:
        b = dict(a)
        b["box"] = (a["box"][0] + dx, a["box"][1] + dy) + tuple(a["box"][2:])
        if "sc_fut" in a:
            b["sc_fut"] = a["sc_fut"] + np.array([dx, dy, 0.0])
        out.append(b)
    return out


def arm_agents(arm: dict, token: str, log: str, heads: dict, labels: LabelSource) -> list:
    if arm["src"] == "head":
        ag = heads[arm["head"]].agents(token, arm["tau"])
    elif arm["src"] == "gt0":
        ag = labels.agents(log, token)
    else:
        raise ValueError(arm["src"])
    if arm.get("bev"):
        ag = bev_clip(ag)
    if arm.get("shift_y") or arm.get("shift_x"):
        ag = shift_agents(ag, arm.get("shift_x", 0.0), arm.get("shift_y", 0.0))
    return ag


# ============================================================================================ C. NAVSIM side (lazy)
class Nav:
    """per-process simulator + scorer (the block of ttc_dump_mft.py, copied)."""
    _inst = None

    def __init__(self):
        from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer, PDMScorerConfig
        from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        self.future = TrajectorySampling(num_poses=40, interval_length=0.1)
        self.model_sampling = TrajectorySampling(time_horizon=4.0, interval_length=0.5)
        self.simulator, self.scorer = PDMSimulator(self.future), PDMScorer(self.future, PDMScorerConfig())

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst


HC40_MC_ROOTS = [HC40_MC, "F:/vdactrk_trk_hc40/cache"]                       # the B2B driver DELETES a log's cache after its tracked scoring: a real HC40 sweep needs mc_build_hc40.py first


def mc_path(set_name, log, token):
    if set_name != "hc40":
        return f"{NT_MC}/{log}/unknown/{token}/metric_cache.pkl"
    roots = [r for r in os.environ.get("VAGT_HC40_MC", "").split(";") if r] + HC40_MC_ROOTS
    for r in roots:
        p = f"{r}/{log}/unknown/{token}/metric_cache.pkl"
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"HC40 metric cache missing for {log}/{token} under {roots} (rebuild with vdactrk/build/b2b/mc_build_hc40.py; set VAGT_HC40_MC)")


def hc40_cached_tokens() -> list:
    """HC40 tokens whose metric cache exists NOW (file order)."""
    out = []
    for ln in open(HC40_TOKENS, encoding="utf-8"):
        if ln.strip():
            lg, t = ln.split()
            try:
                mc_path("hc40", lg, t)
                out.append(t)
            except FileNotFoundError:
                pass
    return out


def open_token(set_name, log, token, props8, need_map: bool) -> dict:
    """simulate C1's 64 proposals with NAVSIM's tracker and reset the scorer (ttc_dump_mft.py).  `_calculate_ego_area` (the map step) runs ONLY if a map-logic arm needs it."""
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.geometry.convert import relative_to_absolute_poses
    from nuplan.planning.simulation.planner.ml_planner.transform_utils import _get_fixed_timesteps, _se2_vel_acc_to_ego_state
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array
    nv = Nav.get()
    mc = pickle.loads(lzma.decompress(open(mc_path(set_name, log, token), "rb").read()))
    ego = mc.ego_state
    timesteps = _get_fixed_timesteps(ego, nv.model_sampling.time_horizon, nv.model_sampling.interval_length)
    arrs = []
    for p in np.asarray(props8, np.float64):
        absolute = relative_to_absolute_poses(ego.rear_axle, [StateSE2.deserialize(q) for q in p])
        ags = [_se2_vel_acc_to_ego_state(s, [0.0, 0.0], [0.0, 0.0], ts, ego.car_footprint.vehicle_parameters) for s, ts in zip(absolute, timesteps)]
        arrs.append(get_trajectory_as_array(InterpolatedTrajectory([ego] + ags), nv.future, ego.time_point))
    sim = nv.simulator.simulate_proposals(np.stack(arrs), ego)
    sc = nv.scorer
    sc._reset(sim, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map)
    if need_map:
        sc._calculate_ego_area()
    assert len(mc.observation.collided_track_ids) == 0
    return {"sc": sc, "geo": K.ttc_geometry(sc), "ob": mc.observation, "ego_xyh": (ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading), "need_map": need_map}


def bits_for(ctx, agents, mode, mapfree, keep_red=False, stub=False):
    """NC / TTC scores per proposal [64] for one agent set.  An empty set is the identity (all 1.0); tests pin it against the loops."""
    if not agents:
        return np.ones(64, np.float32), np.ones(64, np.float32)
    obs = K.build_observation(ctx["ob"], ctx["ego_xyh"], agents, mode, keep_base_red_lights=keep_red)
    sc = K.forbid_map(ctx["sc"]) if stub else ctx["sc"]
    nc, _ = K.nc_run(sc, obs, mapfree=mapfree)
    ttc, _ = K.ttc_run(sc, obs, ctx["geo"], mapfree=mapfree)
    return nc.astype(np.float32), ttc.astype(np.float32)


class SetData:
    """tokens (card order), logs, C1's proposals for the metric cache simulation."""

    def __init__(self, name):
        self.name = name
        if name == "hc40":
            pairs = [ln.split() for ln in open(HC40_TOKENS, encoding="utf-8") if ln.strip()]
            d = np.load(HC40_DUMP, allow_pickle=True)
            pos = {str(t): i for i, t in enumerate(d["token"])}
            self.tokens = [p[1] for p in pairs]
            self.log = {p[1]: p[0] for p in pairs}
            self._props, self._pos = d["props8"], pos
        else:
            z = np.load(NT_PROPOSALS, allow_pickle=True)
            self._props, self._pos = z["proposals"], {str(t): i for i, t in enumerate(z["token"])}
            self.tokens = sorted(self._pos)                                         # ttc_dump: sorted by token
            self.log = {}
            for f in NT_TABLES:
                for ln in open(f, encoding="utf-8"):
                    if ln.strip():
                        r = json.loads(ln)
                        self.log[r["token"]] = r["log"]

    def props(self, token):
        return self._props[self._pos[token]]


def spec_arms(spec) -> list:
    arms = spec["arms"]
    names = [a["name"] for a in arms]
    if len(set(names)) != len(names):
        raise ValueError("duplicate arm names in the spec")
    for a in arms:
        if not isinstance(a.get("mapfree"), bool):
            raise ValueError(f"arm {a.get('name')!r}: mapfree must be an explicit bool (the build refuses a missing flag)")
        if a["src"] == "head" and a["mode"] not in ("fut", "cv_vel"):
            raise ValueError(f"head arm {a['name']!r}: mode {a['mode']!r}")
    return arms


def require_calib(calib_path, calib_sha, allow_fixture=False) -> dict:
    """THE refusal (task item 5): the navtest stage runs only if the HC40 decision JSON exists AND its sha256 equals the one the read records."""
    p = Path(calib_path) if calib_path else None
    if p is None or not p.is_file():
        raise SystemExit(f"REFUSED: HC40 decision JSON {calib_path} does not exist (§7: tau and the ranking are fixed before any navtest read)")
    got = sha256_file(p)
    if not calib_sha or got != calib_sha:
        raise SystemExit(f"REFUSED: CALIB sha256 mismatch (file {got}, recorded {calib_sha})")
    side = p.with_name("CALIB.sha256")
    if side.is_file() and side.read_text().split()[0] != got:
        raise SystemExit("REFUSED: CALIB.sha256 sidecar differs from the file")
    c = json.load(open(p))
    if c.get("card_sha256") != CARD_SHA:
        raise SystemExit("REFUSED: CALIB.json was written against a different card")
    if not c.get("full_hc40_list") and not allow_fixture:
        raise SystemExit("REFUSED: CALIB.json was calibrated on a SUBSET of the HC40 list (fixture run); only the full 3,482-token list may fix tau and the ranking")
    if not c.get("navtest_allowed"):
        raise SystemExit(f"REFUSED: CALIB status {c.get('hc40_status')} does not permit a navtest read (CAL-NULL, §11 outcome 3)")
    return c


def run_bits(set_name, spec, out, shard="0/1", limit=0, tokens_file=None, chunk=100, allow_fixture=False):
    need_card_frozen()
    arms = spec_arms(spec)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if set_name == "navtest" and any(not a.get("control") for a in arms):
        require_calib(spec.get("calib"), spec.get("calib_sha256"), allow_fixture)
    sp = out / "SPEC.json"
    blob = json.dumps(spec, sort_keys=True, indent=1)
    if sp.exists() and sp.read_text() != blob:
        raise SystemExit(f"REFUSED: {sp} exists with a different spec (a part's arm set must not change): use a new out dir")
    sp.write_text(blob)
    si, sn = map(int, shard.split("/"))
    sd = SetData(set_name)
    order = list(sd.tokens)
    if tokens_file:
        keep = {ln.split()[-1] for ln in open(tokens_file, encoding="utf-8") if ln.strip()}
        order = [t for t in order if t in keep]
    if limit:
        order = order[:limit]
    mine = [t for k, t in enumerate(order) if k % sn == si]
    heads = {h: HeadDump(h) for h in sorted({a["head"] for a in arms if a["src"] == "head"})}
    for h in heads.values():
        miss = [t for t in mine if t not in h.pos]
        if miss:
            raise SystemExit(f"head dump {h.path} lacks {len(miss)} tokens (first {miss[0]}): fail loud")
    labels = LabelSource(set_name)
    need_map = any(not a["mapfree"] for a in arms)
    t_start = time.time()
    for c0 in range(0, len(mine), chunk):
        part = out / f"bits_{si}of{sn}_part{c0 // chunk:04d}.npz"
        if part.exists():
            continue
        R = {"token": []}
        for a in arms:
            for pre in ("nc__", "ttc__", "na__"):
                R[pre + a["name"]] = []
        for t in mine[c0:c0 + chunk]:
            log = sd.log[t]
            ctx = open_token(set_name, log, t, sd.props(t), need_map)
            cache = {}
            R["token"].append(t)
            for a in arms:
                ag = arm_agents(a, t, log, heads, labels)
                key = (a["src"], a.get("head"), tuple(x["id"] for x in ag), a["mode"], a["mapfree"], bool(a.get("keep_red")), a.get("shift_y", 0.0), a.get("shift_x", 0.0), bool(a.get("bev")), bool(a.get("stub_map")))
                if key not in cache:
                    cache[key] = bits_for(ctx, ag, a["mode"], a["mapfree"], bool(a.get("keep_red")), bool(a.get("stub_map")))
                nc, ttc = cache[key]
                R["nc__" + a["name"]].append(nc)
                R["ttc__" + a["name"]].append(ttc)
                R["na__" + a["name"]].append(len(ag))
        tmp = str(part) + ".tmp.npz"
        np.savez(tmp, **{k: np.array(v) for k, v in R.items()})
        Path(tmp).replace(part)
        print(f"[{si}/{sn}] part {c0 // chunk} tokens {c0 + len(R['token'])}/{len(mine)} {time.time() - t_start:.0f}s", flush=True)
    (out / f"DONE_{si}of{sn}").write_text(f"n={len(mine)} wall={time.time() - t_start:.0f}s\n")
    return len(mine)


def load_bits(d, allow_partial=False) -> dict:
    """merged bits of a bits dir: {'tokens': [...], 'spec': spec, 'nc': {arm: [N,64]}, 'ttc': {...}, 'na': {...}}.  Fails loud on a missing shard marker, a duplicate token, an arm missing from a part."""
    d = Path(d)
    spec = json.loads((d / "SPEC.json").read_text())
    dones = sorted(d.glob("DONE_*of*"))
    if not dones and not allow_partial:
        raise SystemExit(f"INCOMPLETE: no DONE marker in {d}")
    sn = {int(p.name.split("of")[1]) for p in dones}
    if dones and (len(sn) != 1 or len(dones) != sn.copy().pop()) and not allow_partial:
        raise SystemExit(f"INCOMPLETE: {len(dones)} DONE markers for shard counts {sn}")
    parts = sorted(p for p in d.glob("bits_*_part*.npz") if not p.name.endswith(".tmp.npz"))
    names = [a["name"] for a in spec["arms"]]
    toks, nc, ttc, na = [], {n: [] for n in names}, {n: [] for n in names}, {n: [] for n in names}
    for p in parts:
        z = np.load(p, allow_pickle=True)
        toks += [str(t) for t in z["token"]]
        for n in names:
            nc[n].append(z["nc__" + n])
            ttc[n].append(z["ttc__" + n])
            na[n].append(z["na__" + n])
    if len(set(toks)) != len(toks):
        raise SystemExit("duplicate tokens across parts")
    order = np.argsort(np.array(toks))
    toks = [toks[i] for i in order]
    cat = lambda D: {n: np.concatenate(v)[order] for n, v in D.items()}
    return {"tokens": toks, "spec": spec, "nc": cat(nc), "ttc": cat(ttc), "na": cat(na)}


def align(c1: C1Set, bits: dict) -> C1Set:
    """restrict C1 to the bits' tokens and return it in the bits' (sorted) order; the bits arrays are in that order."""
    return c1.subset(bits["tokens"])


# ============================================================================================ D. calibrate (§6, §7, §11 next-arm)
def calibrate(bits_dir, out_json, *, f2_json=F2_JSON, subset_ok=False) -> dict:
    need_card_frozen()
    f2 = json.load(open(f2_json))
    if f2.get("outcome") != F2_STANDS:
        raise SystemExit(f"REFUSED: gate F2 reads {f2.get('outcome')!r}; the card applies only on {F2_STANDS!r} (§8)")
    b = load_bits(bits_dir)
    full = load_hc40()
    c1 = full.subset(b["tokens"])
    is_full = c1.N == full.N
    if not is_full and not subset_ok:
        raise SystemExit(f"REFUSED: bits cover {c1.N} of {full.N} HC40 tokens; the tau rule is committed on the full list (use --subset-ok for a FIXTURE run)")
    B = Boot(c1.logs)
    need = ["GT0-map", "VA-GT0"]
    for n in need:
        if n not in b["nc"]:
            raise SystemExit(f"bits dir lacks the label-side arm {n!r} (make-spec phase 1)")
    vis, passing, fail = label_masks(c1, (b["nc"]["GT0-map"], b["ttc"]["GT0-map"]))
    sgt = survive(b["nc"]["VA-GT0"], b["ttc"]["VA-GT0"])
    floor_cnt = int((~sgt & passing).sum())
    res = {"tool": "vagt_check_run.calibrate/1", "card": CARD, "card_sha256": CARD_SHA, "tokens": c1.N, "logs": B.L, "full_hc40_list": is_full, "tier": "T1 (HC40 tracked table; likely IN-SAMPLE for C1, D9)",
           "estimator": f"paired log-cluster bootstrap, {N_BOOT} draws, seed {SEED}, {B.L} logs", "c1_hc40_ship_pdms_x100": float(c1.pd_ship.mean() * 100),
           "n_vis": int(vis.sum()), "n_fail_proposals": int(fail.sum()), "n_passing_proposals": int(passing.sum()), "e_fa_floor_va_gt0": float(Fraction(floor_cnt, int(passing.sum()))),
           "gate_f2": {"outcome": f2["outcome"], "ranking_named_by_F2": f2.get("ranking"), "note": "reported beside R*; it does not set R*"},
           "bits_dir": str(bits_dir), "bits_spec_sha256": hashlib.sha256((Path(bits_dir) / "SPEC.json").read_bytes()).hexdigest(),
           "hc40_token_list_sha256": sha256_file(HC40_TOKENS), "heads": {}}
    heads = {"s0": "HA-s0", "s1": "HA-s1"}
    chosen = {}
    for hk, hn in heads.items():
        by = {}
        for a in b["spec"]["arms"]:
            if a["name"].startswith(hn + "@"):
                by[float(a["name"].split("@")[1])] = (b["nc"][a["name"]], b["ttc"][a["name"]])
        if hk == "s0" and not by:
            raise SystemExit("bits dir has no HA-s0 tau-grid arms")
        if not by:
            continue
        if sorted(by) != sorted(GRID):
            raise SystemExit(f"{hn}: tau grid {sorted(by)} != the committed grid {list(GRID)}")
        cur = head_curve(c1, by, vis, passing, fail)
        tr = tau_rule(GRID, [r["miss_vis"] for r in cur], cur[0]["n_vis"], [r["fa"] for r in cur], cur[0]["n_pass"], floor_cnt)
        cur_out = [{**r, "e_miss_vis": r["miss_vis"] / r["n_vis"], "e_miss_all": r["miss_all"] / r["n_fail"], "e_fa": r["fa"] / r["n_pass"]} for r in cur]
        res["heads"][hk] = {"tau_rule": tr, "curve": cur_out}
        chosen[hk] = (tr, by)
    s0, by0 = chosen["s0"]
    status = s0["status"]
    res["hc40_status"] = status
    res["R_star"] = None
    res["tau_star_0"] = s0["tau"]
    res["tau_star_1"] = chosen["s1"][0]["tau"] if "s1" in chosen else None
    res["tau_star_1_status"] = chosen["s1"][0]["status"] if "s1" in chosen else "NOT_CALIBRATED"
    res["navtest_allowed"] = False
    ranks_for_next = "agg32"
    if status != "CAL-NULL":
        ok0 = survive(*by0[s0["tau"]])
        ga = arm_eval(c1, ok0, "agg32", B)["pdms"]["point"]
        gp = arm_eval(c1, ok0, "pdac*p_ep", B)["pdms"]["point"]
        if not (ga > 1e-9 or gp > 1e-9):                                        # §6 step 4 (VDAC A1 item 5)
            status = res["hc40_status"] = "CAL-NULL (step 4: neither ranking has an HC40 PDMS gain > 1e-9 at tau*_0)"
        else:
            g = ranking_guard(c1, ok0, status == "TARGET", B)
            g["paired_RP_minus_RA"] = paired_diff(c1, ok0, B)
            res["guard"] = g
            res["R_star"] = g["R_star"]
            res["navtest_allowed"] = True
            ranks_for_next = g["R_star"]
    if "s1" in chosen and chosen["s1"][0]["status"] == "CAL-NULL":
        res["note_s1"] = "HA-s1 CAL-NULL: VA-r is not read and R fails (§6 step 5; VDAC A1 item 1)"
    # next-arm rule on HC40 (§11), under R* (or agg32 if CAL-NULL: reported, R* undefined)
    try:
        ok_va = survive(*by0[s0["tau"]]) if s0["tau"] is not None else None
        if ok_va is not None:
            gv = arm_eval(c1, ok_va, ranks_for_next, B)["pdms"]["point"]
            ga0 = arm_eval(c1, survive(b["nc"]["VA-GT0"], b["ttc"]["VA-GT0"]), ranks_for_next, B)["pdms"]["point"]
            gains = {"VA": gv, "VA-GT0": ga0, "ranking": ranks_for_next}
            if "A0-HC40" in b["nc"]:
                gains["A0-HC40"] = arm_eval(c1, survive(b["nc"]["A0-HC40"], b["ttc"]["A0-HC40"]), ranks_for_next, B)["pdms"]["point"]
                gains["next_arm_rule"] = next_arm_label(gv, gains["A0-HC40"], ga0)
            else:
                gains["next_arm_rule"] = "UNREAD: A0-HC40 arm absent from the bits dir"
            res["hc40_gains_x100"] = gains
    except KeyError as e:
        res["hc40_gains_x100"] = f"UNREAD: {e}"
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(res, sort_keys=True, indent=1)
    Path(out_json).write_text(blob, encoding="utf-8")
    sha = sha256_file(out_json)
    Path(out_json).with_name("CALIB.sha256").write_text(f"{sha} *{Path(out_json).name}\n")
    res["_sha256"] = sha
    return res


# ============================================================================================ E. controls (§5)
def ctrl_id(c1: C1Set) -> dict:
    """CTRL-ID: empty agent set + agg32 = C1's pick on every token and the mean 92.5548 (+-5e-5) [navtest only]; an all-veto set gives C1's pick under BOTH rankings, delta exactly 0.0."""
    ones = np.ones((c1.N, 64), bool)
    k = pick_from(ones, agg32(c1.S), c1.kship)
    eq = int((k == c1.kship).sum())
    mean = float(c1.pd_ship.mean() * 100)
    zero = np.zeros((c1.N, 64), bool)
    dl = {}
    for rn in ("agg32", "pdac*p_ep"):
        kz = pick_from(zero, ranking(c1.S, rn), c1.kship)
        dl[rn] = float(((c1.T["pdms"][c1.ar, kz] - c1.pd_ship) * 100).sum())
    mean_ok = abs(mean - C1_PDMS) <= 5e-5 if c1.name == "navtest" and c1.N == 12146 else None
    return {"empty_set_pick_eq_c1": f"{eq}/{c1.N}", "mean_x100": mean, "mean_ok_vs_92.5548": mean_ok, "all_veto_delta_sum": dl,
            "PASS": bool(eq == c1.N and all(v == 0.0 for v in dl.values()) and mean_ok is not False)}


def ctrl_mono_tau(nc_by_tau, ttc_by_tau) -> dict:
    """CTRL-MONO (ii): the veto set at tau_i contains the set at tau_j whenever tau_i < tau_j (HA-s0, every proposal)."""
    taus = sorted(nc_by_tau)
    viol = 0
    for i in range(len(taus) - 1):
        lo, hi = taus[i], taus[i + 1]
        v_lo, v_hi = ~survive(nc_by_tau[lo], ttc_by_tau[lo]), ~survive(nc_by_tau[hi], ttc_by_tau[hi])
        viol += int((v_hi & ~v_lo).sum())
    return {"violations": viol, "PASS": viol == 0}


def ctrl_mono_map(nc_map, ttc_map, nc_mft, ttc_mft) -> dict:
    """CTRL-MONO (i): with GT0 agents the MF-T veto set is a superset of the map-logic veto set (every proposal)."""
    v_map, v_mft = ~survive(nc_map, ttc_map), ~survive(nc_mft, ttc_mft)
    viol = int((v_map & ~v_mft).sum())
    return {"violations": viol, "n_map_vetoes": int(v_map.sum()), "n_mft_vetoes": int(v_mft.sum()), "PASS": viol == 0}


def ctrl_plan(dump: HeadDump, c1: C1Set, props_ref) -> dict:
    """CTRL-PLAN: C1's logits, proposals and pick in the dump equal the banked seam bit-for-bit."""
    ix = np.array([dump.pos[t] for t in c1.tokens])
    return {"logits_bit_equal": bool(np.array_equal(dump.z["s_plan"][ix].view(np.uint32), c1.S.view(np.uint32))), "pick_equal": bool(np.array_equal(dump.z["k_ship"][ix], c1.kship)),
            "proposals_bit_equal": bool(np.array_equal(dump.z["props8"][ix].view(np.uint32), np.asarray(props_ref, np.float32).view(np.uint32))), "n": len(ix)}


def ctrl_det(dump_a: HeadDump, dump_b: HeadDump, bits_a, bits_b, tokens, tol=1e-5) -> dict:
    """CTRL-DET: a second dump pass of the first 100 sorted navtest tokens.  Predicted agents agree within 1e-5; the checker bits are identical."""
    ia, ib = [dump_a.pos[t] for t in tokens], [dump_b.pos[t] for t in tokens]
    mx = 0.0
    for k in ("presence_logit", "cls_logits", "box", "yaw_vec", "vel", "fut"):
        if k in dump_a.z:
            mx = max(mx, float(np.abs(dump_a.z[k][ia].astype(np.float64) - dump_b.z[k][ib].astype(np.float64)).max()))
    same = all(np.array_equal(bits_a[k], bits_b[k]) for k in bits_a)
    return {"max_abs_diff": mx, "bits_identical": bool(same), "PASS": bool(mx <= tol and same)}


def vehicle_recall_2m(dump: HeadDump, tau, labels: LabelSource, toks_logs, xmax=40.0, r=2.0) -> dict:
    """C-SHUF's measure: HC40 vehicle recall at 2 m (BEV centre distance, |x| < 40 m): a GT vehicle (cls 0) counts if a predicted VEHICLE agent is within 2 m (one-to-one, greedy by distance)."""
    hit = tot = 0
    for t, lg in toks_logs:
        d = labels.raw(lg, t)
        gt = [(float(b[0]), float(b[1])) for b, c in zip(d["box"], d["cls"]) if c == 0 and abs(b[0]) < xmax]
        pr = [(a["box"][0], a["box"][1]) for a in dump.agents(t, tau) if a["cls"] == 0]
        tot += len(gt)
        used = set()
        for g in gt:
            best, bi = r, None
            for j, p in enumerate(pr):
                dd = float(np.hypot(g[0] - p[0], g[1] - p[1]))
                if j not in used and dd <= best:
                    best, bi = dd, j
            if bi is not None:
                used.add(bi)
                hit += 1
    return {"hit": hit, "gt_vehicles": tot, "recall": hit / tot if tot else float("nan")}


def c_shuf(recall_shuf, recall_s0) -> dict:
    return {"recall_shuf": recall_shuf, "recall_s0": recall_s0, "PASS": bool(recall_shuf < 0.5 * recall_s0)}


def c_shift(gain_shift, gain_va) -> dict:
    return {"gain_shift3": gain_shift, "gain_va": gain_va, "PASS": bool(gain_shift < 0.5 * gain_va)}


def run_controls_nav(out_json, *, n_gt0=300, n_nomap=100, n_mono=0):
    """the NAVSIM-side instrument controls (label side; no head).  CTRL-GT0 + regression arm, CTRL-RL on the first n_gt0 sorted navtest tokens vs ttcveto d0; CTRL-NOMAP on the first n_nomap sorted HC40 tokens;
    CTRL-MONO (i) on the first n_mono HC40 tokens (0 = skip)."""
    need_card_frozen()
    res = {"tool": "vagt_check_run.controls/1", "n_gt0": n_gt0, "n_nomap": n_nomap, "n_mono": n_mono}
    # ---- CTRL-GT0 / CTRL-RL (navtest, pickle route, D13)
    ref = {}
    for f in sorted(glob.glob(F2_MERGED + "ttc_*of*_part*.npz")):
        z = np.load(f, allow_pickle=True)
        for i, t in enumerate(z["token"]):
            ref[str(t)] = (z["nc_d0"][i], z["ttc_d0"][i])
    sd = SetData("navtest")
    labels = LabelSource("navtest")
    toks = sd.tokens[:n_gt0]
    m = {"gt0_nc": 0, "gt0_ttc": 0, "reg_nc": 0, "reg_ttc": 0, "rl_nc": 0, "rl_ttc": 0, "tot": 0}
    for t in toks:
        lg = sd.log[t]
        ctx = open_token("navtest", lg, t, sd.props(t), True)
        ag = labels.agents(lg, t)
        r_nc, r_ttc = ref[t]
        nc, ttc = bits_for(ctx, ag, "gt_sc", False, keep_red=False)
        m["gt0_nc"] += int((nc == r_nc).sum()); m["gt0_ttc"] += int((ttc == r_ttc).sum())
        nc2, ttc2 = bits_for(ctx, shift_agents(ag, 0.0, 3.0), "gt_sc", False, keep_red=False)
        m["reg_nc"] += int((nc2 == r_nc).sum()); m["reg_ttc"] += int((ttc2 == r_ttc).sum())
        nc3, ttc3 = bits_for(ctx, ag, "gt_sc", False, keep_red=True)
        m["rl_nc"] += int((nc3 == nc).sum()); m["rl_ttc"] += int((ttc3 == ttc).sum())
        m["tot"] += 64
    tot = m["tot"]
    res["CTRL-GT0"] = {"nc_equal": f"{m['gt0_nc']}/{tot}", "ttc_equal": f"{m['gt0_ttc']}/{tot}", "PASS": m["gt0_nc"] == tot and m["gt0_ttc"] == tot, "proposals": tot,
                       "regression_arm_+3m_y": {"nc_equal": f"{m['reg_nc']}/{tot}", "ttc_equal": f"{m['reg_ttc']}/{tot}", "breaks_it": bool(m["reg_nc"] + m["reg_ttc"] < m["gt0_nc"] + m["gt0_ttc"])}}
    res["CTRL-GT0"]["PASS"] = bool(res["CTRL-GT0"]["PASS"] and res["CTRL-GT0"]["regression_arm_+3m_y"]["breaks_it"])
    res["CTRL-RL"] = {"nc_equal": f"{m['rl_nc']}/{tot}", "ttc_equal": f"{m['rl_ttc']}/{tot}", "PASS": m["rl_nc"] == tot and m["rl_ttc"] == tot}
    # ---- CTRL-NOMAP / CTRL-MONO (i) (HC40)
    sh, lh = SetData("hc40"), LabelSource("hc40")
    hc_toks = hc40_cached_tokens()                      # a real sweep has every cache rebuilt (first n in list order); fixtures: whatever is cached
    eq = tot2 = raised = 0
    for t in hc_toks[:n_nomap]:
        lg = sh.log[t]
        ctx = open_token("hc40", lg, t, sh.props(t), True)
        ag = lh.agents(lg, t)
        nc, ttc = bits_for(ctx, ag, "gt_sc", True)
        nc2, ttc2 = bits_for(ctx, ag, "gt_sc", True, stub=True)
        eq += int((nc == nc2).sum() + (ttc == ttc2).sum()); tot2 += 128
        try:
            bits_for(ctx, ag, "gt_sc", False, stub=True)
        except AssertionError:
            raised += 1
    res["CTRL-NOMAP"] = {"mft_stub_equal_unstubbed": f"{eq}/{tot2}", "regression_arm_map_logic_under_stub_raised_on_tokens": raised, "PASS": bool(eq == tot2 and raised > 0)}
    if n_mono:
        viol = nm = nf = 0
        for t in hc_toks[:n_mono]:
            lg = sh.log[t]
            ctx = open_token("hc40", lg, t, sh.props(t), True)
            ag = lh.agents(lg, t)
            a = bits_for(ctx, ag, "gt_sc", False)
            b = bits_for(ctx, ag, "gt_sc", True)
            r = ctrl_mono_map(a[0][None], a[1][None], b[0][None], b[1][None])
            viol += r["violations"]; nm += r["n_map_vetoes"]; nf += r["n_mft_vetoes"]
        res["CTRL-MONO-i"] = {"violations": viol, "n_map_vetoes": nm, "n_mft_vetoes": nf, "tokens": n_mono, "PASS": viol == 0}
    res["ALL_PASS"] = all(v.get("PASS") for k, v in res.items() if isinstance(v, dict) and "PASS" in v)
    Path(out_json).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


# ============================================================================================ F. quality (§6, reported, not deciding)
def veto_quality(c1: C1Set, ok) -> dict:
    """recall of the veto on C1's picks with tr_nc == 0 / tr_ttc == 0 (split), and false flags on passing picks."""
    a = c1.ar
    sh_nc, sh_ttc = c1.T["nc"][a, c1.kship] == 0, c1.T["ttc"][a, c1.kship] == 0
    ship_ok = ok[a, c1.kship]
    nc_flag = ~ship_ok                                        # the veto flags the pick (NC and TTC bits joined: the per-component split is in the bits)
    return {"n_ship_nc0": int(sh_nc.sum()), "n_ship_ttc0": int(sh_ttc.sum()), "recall_nc0": float((nc_flag & sh_nc).sum() / max(sh_nc.sum(), 1)), "recall_ttc0": float((nc_flag & sh_ttc).sum() / max(sh_ttc.sum(), 1)),
            "false_flags_on_passing_picks": int((nc_flag & ~sh_nc & ~sh_ttc).sum()), "n_passing_picks": int((~sh_nc & ~sh_ttc).sum())}


def perception_forecast(dump: HeadDump, tau, labels: LabelSource, toks_logs, r=2.0) -> dict:
    """recall / precision at 2 m by class, bearing and range (one-to-one greedy by distance); surplus-agent drops; forecast ADE / FDE on matched TPs with valid fmask on seq_uniform tokens
    vs CV from the head's own velocity and CV from GT velocity (offsets over the 8 x 0.5 s key frames)."""
    cn = ["vehicle", "pedestrian", "bicycle", "static"]
    def cm(c): return min(int(c), 3)
    def bear(x, y):
        b = abs(np.degrees(np.arctan2(y, x)))
        return "front" if b < 45 else ("side" if b < 135 else "rear")
    def rng(x, y):
        d = float(np.hypot(x, y))
        return "0-5" if d < 5 else "5-10" if d < 10 else "10-20" if d < 20 else "20-40" if d < 40 else "40+"
    rec, pre, drops = {}, {}, 0
    ade = {"head": [], "cv_head": [], "cv_gt": []}
    fde = {"head": [], "cv_head": [], "cv_gt": []}
    def bump(D, k, hit):
        D.setdefault(k, [0, 0]); D[k][0] += int(hit); D[k][1] += 1
    for t, lg in toks_logs:
        d = labels.raw(lg, t)
        inr = [i for i, b in enumerate(d["box"]) if X0 <= b[0] < X1 and Y0 <= b[1] < Y1]
        drops += max(0, len(inr) - 64)
        pr = dump.agents(t, tau)
        used, match = set(), {}
        order = sorted(inr, key=lambda i: float(np.hypot(*d["box"][i][:2])))
        for i in order:
            g = d["box"][i]
            best, bj = r, None
            for j, a in enumerate(pr):
                dd = float(np.hypot(g[0] - a["box"][0], g[1] - a["box"][1]))
                if j not in used and dd <= best:
                    best, bj = dd, j
            if bj is not None:
                used.add(bj); match[i] = bj
            g_cls = cn[cm(d["cls"][i])]
            for key in (("class", g_cls), ("bearing", bear(g[0], g[1])), ("range", rng(g[0], g[1]))):
                bump(rec, key, bj is not None)
        for j, a in enumerate(pr):
            hit = j in used
            for key in (("class", cn[a["cls"]]), ("bearing", bear(*a["box"][:2])), ("range", rng(*a["box"][:2]))):
                bump(pre, key, hit)
        if d["seq_uniform"] and "fut" in dump.z:
            for i, j in match.items():
                fm = d["fmask"][i]
                if not fm.any():
                    continue
                g = d["box"][i]
                gt_off = d["fut"][i][:, :2] - np.array(g[:2])
                steps = (np.arange(8) + 1) * 0.5
                a = pr[j]
                for nm, off in (("head", np.asarray(a["fut"])[:, :2]), ("cv_head", np.outer(steps, a["vel"])), ("cv_gt", np.outer(steps, g[6:8]))):
                    e = np.hypot(*(off - gt_off).T)[fm]
                    ade[nm].append(float(e.mean())); fde[nm].append(float(e[-1]))
    fmt = lambda D: {f"{k[0]}:{k[1]}": {"hit": v[0], "n": v[1], "rate": v[0] / v[1]} for k, v in sorted(D.items())}
    return {"tau": tau, "recall_2m": fmt(rec), "precision_2m": fmt(pre), "surplus_agent_drops_gt_in_range_over_64": drops,
            "forecast_ade_mean": {k: (float(np.mean(v)) if v else None) for k, v in ade.items()}, "forecast_fde_mean": {k: (float(np.mean(v)) if v else None) for k, v in fde.items()},
            "forecast_n_matched": {k: len(v) for k, v in ade.items()}}


# ============================================================================================ G. read (§9, §10, §11)
def run_read(bits_dir, calib_path, calib_sha, out_json, *, controls_json=None, external_json=None, families_json=None, allow_subset=False):
    need_card_frozen()
    calib = require_calib(calib_path, calib_sha, allow_fixture=allow_subset)
    b = load_bits(bits_dir)
    spec = b["spec"]
    if spec.get("calib_sha256") != calib_sha:
        raise SystemExit("REFUSED: the bits were produced under a different CALIB sha256 than the one given to the read")
    need = ["VA", "VA-r", "VA-SHUF", "VA-GT0"]
    miss = [n for n in need if n not in b["nc"]]
    if miss:
        raise SystemExit(f"bits dir lacks arms {miss}")
    arm_by = {a["name"]: a for a in spec["arms"]}
    want_tau = {"VA": calib["tau_star_0"], "VA-SHUF": calib["tau_star_0"], "VA-r": calib["tau_star_1"]}
    for n, tau in want_tau.items():
        if arm_by[n].get("tau") != tau:
            raise SystemExit(f"REFUSED: arm {n} was built at tau {arm_by[n].get('tau')} but CALIB fixes {tau}")
        if not arm_by[n]["mapfree"]:
            raise SystemExit(f"REFUSED: arm {n} is not MF-T (D1)")
    c1 = load_navtest().subset(b["tokens"])
    full = c1.N == 12146
    if not full and not allow_subset:
        raise SystemExit(f"REFUSED: bits cover {c1.N} of 12,146 navtest tokens (use --allow-subset for a FIXTURE run)")
    B = Boot(c1.logs)
    R = calib["R_star"]
    ev, flags = {}, {}
    for n in need:
        ok = survive(b["nc"][n], b["ttc"][n])
        ev[n] = arm_eval(c1, ok, R, B)
        flags[n] = {"P1": ev[n]["pdms"]["lo"] > 0, "P2": ev[n]["pdms"]["point"] >= P2_BAR, "M": ev[n]["M_share_fail_delta"]["hi"] < 0, "G": g_flags(ev[n]), "pdms_ci_hi": ev[n]["pdms"]["hi"]}
    picks = {n: ev[n].pop("_k") for n in need}
    paired_va_vsr = B.ci((c1.T["pdms"][c1.ar, picks["VA"]] - c1.T["pdms"][c1.ar, picks["VA-r"]]) * 100)
    sep_rows = [f"{n}:{m}" for n in need for m in ("pdms",) + SUBSCORES if sep_worse(ev[n][m])]
    gva = ev["VA"]["pdms"]["point"]
    gt0 = ev["VA-GT0"]["pdms"]["point"]
    ctl = json.load(open(controls_json)) if controls_json else None
    ext = json.load(open(external_json)) if external_json else {}
    fam = json.load(open(families_json)) if families_json else None
    controls_ok = None if ctl is None else bool(ctl.get("ALL_PASS") and all(v == "PASS" for v in ext.values()) if ext else ctl.get("ALL_PASS"))
    if ext and any(v == "FAIL" for v in ext.values()):
        controls_ok = False
    ladder = outcome_ladder(controls_ok=controls_ok, f2_stands=True, calib_status=calib["hc40_status"], va=flags["VA"], va_r=flags["VA-r"], x_meets_p1=flags["VA-SHUF"]["P1"],
                            ctrl_t_pass=(ext.get("CTRL-T") == "PASS"), families_ok=(fam is not None and bool(fam.get("all_present_none_worse"))))
    res = {"tool": "vagt_check_run.read/1", "card_sha256": CARD_SHA, "calib_sha256": calib_sha, "R_star": R, "tau_star_0": calib["tau_star_0"], "tau_star_1": calib["tau_star_1"],
           "tier": "T1 open loop NAVSIM non-reactive PDMS (table lookup); the head arms stay PROVISIONAL until CTRL-T", "tokens": c1.N, "full_navtest": full, "logs": B.L,
           "estimator": f"paired log-cluster bootstrap, {N_BOOT} draws, seed {SEED}, {B.L} logs", "variance_answered": {"episodes/logs": "yes (bootstrap)", "training run": "VA-r (paired VA - VA-r below)", "inference run": "zero by construction (CTRL-DET)"},
           "c1_pdms_x100": float(c1.pd_ship.mean() * 100), "arms": {n: ev[n] for n in need}, "flags": flags, "paired_VA_minus_VAr_pdms": paired_va_vsr, "separated_worse_rows_every_arm": sep_rows,
           "capture_ratio_VA_over_VA_GT0": (gva / gt0) if gt0 else None, "goal_status": {"c1_plus_VA": C1_PDMS + gva, "goal": GOAL, "reached": bool(C1_PDMS + gva >= GOAL)},
           "reaches_gate_F_plus_0p80_scale_reported_not_deciding": bool(gva >= 0.80), "time_shifted_45_subset": "UNMEASURED: token list not supplied (work item; agentlab/LABELS_ADDENDUM_COBS2.md names 45 tokens in 4 logs)",
           "families": fam if fam is not None else "PENDING (work item): LONGITUDINAL / LATERAL / TACTICAL / STRATEGIC (in full, never PAUSED) must run on VA's and VA-r's seams via the run_fam_chain_ds.sh-style role mapping, SMOKE=50 first; export: picks_*.npz beside this JSON",
           "CTRL-T": ext.get("CTRL-T", "PENDING (absent = PENDING, never PASS)"), "controls_supplied": ctl is not None, "outcome": ladder, "next_arm_rule_hc40": calib.get("hc40_gains_x100")}
    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out.with_name("picks_navtest.npz"), tokens=np.array(c1.tokens), **{n.replace("-", "_"): picks[n] for n in need})
    out.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    return res


# ============================================================================================ H. spec builders / CLI
def make_spec(phase, set_name, *, s0=None, s1=None, shuf=None, calib=None, calib_sha=None, allow_fixture=False) -> dict:
    arms = []
    if set_name == "hc40" and phase == 1:
        arms += [{"name": "GT0-map", "src": "gt0", "mode": "gt_sc", "mapfree": False, "bev": False, "label_side": True},
                 {"name": "VA-GT0", "src": "gt0", "mode": "gt_sc", "mapfree": True, "bev": True},
                 {"name": "A0-HC40", "src": "gt0", "mode": "cv_heading", "mapfree": True, "bev": False}]
        for hn, path in (("HA-s0", s0), ("HA-s1", s1)):
            if path:
                arms += [{"name": f"{hn}@{t:.2f}", "src": "head", "head": str(path), "tau": t, "mode": "fut", "mapfree": True} for t in GRID]
        if not s0:
            raise SystemExit("phase 1 needs the HA-s0 dump")
        return {"set": "hc40", "phase": 1, "arms": arms, "card_sha256": CARD_SHA}
    if set_name == "hc40" and phase == 2:
        c = json.load(open(calib))
        t0 = c["tau_star_0"]
        if t0 is None:
            raise SystemExit("CALIB has no tau*_0 (CAL-NULL): no phase-2 arms")
        arms = [{"name": "VA", "src": "head", "head": str(s0), "tau": t0, "mode": "fut", "mapfree": True},
                {"name": "VA-SHIFT3", "src": "head", "head": str(s0), "tau": t0, "mode": "fut", "mapfree": True, "shift_y": 3.0},
                {"name": "VA-CV", "src": "head", "head": str(s0), "tau": t0, "mode": "cv_vel", "mapfree": True},
                {"name": "VA-SHUF", "src": "head", "head": str(shuf), "tau": t0, "mode": "fut", "mapfree": True}]
        if s1 and c.get("tau_star_1") is not None:
            arms.append({"name": "VA-r", "src": "head", "head": str(s1), "tau": c["tau_star_1"], "mode": "fut", "mapfree": True})
        return {"set": "hc40", "phase": 2, "arms": arms, "card_sha256": CARD_SHA}
    if set_name == "navtest":
        c = require_calib(calib, calib_sha, allow_fixture)
        arms = [{"name": "VA", "src": "head", "head": str(s0), "tau": c["tau_star_0"], "mode": "fut", "mapfree": True},
                {"name": "VA-r", "src": "head", "head": str(s1), "tau": c["tau_star_1"], "mode": "fut", "mapfree": True},
                {"name": "VA-SHUF", "src": "head", "head": str(shuf), "tau": c["tau_star_0"], "mode": "fut", "mapfree": True},
                {"name": "VA-GT0", "src": "gt0", "mode": "gt_sc", "mapfree": True, "bev": True}]
        return {"set": "navtest", "arms": arms, "calib": str(calib), "calib_sha256": calib_sha, "card_sha256": CARD_SHA}
    raise SystemExit("unknown spec request")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make-spec"); m.add_argument("--set", required=True, choices=["hc40", "navtest"]); m.add_argument("--phase", type=int, default=1)
    for k in ("s0", "s1", "shuf", "calib", "calib-sha256", "out"): m.add_argument("--" + k)
    m.add_argument("--allow-fixture-calib", action="store_true")
    b = sp.add_parser("bits"); b.add_argument("--set", required=True, choices=["hc40", "navtest"]); b.add_argument("--spec", required=True); b.add_argument("--out", required=True)
    b.add_argument("--allow-fixture-calib", action="store_true"); b.add_argument("--shard", default="0/1"); b.add_argument("--limit", type=int, default=0); b.add_argument("--tokens-file")
    c = sp.add_parser("calibrate"); c.add_argument("--bits", required=True); c.add_argument("--out", required=True); c.add_argument("--subset-ok", action="store_true"); c.add_argument("--f2", default=F2_JSON)
    k = sp.add_parser("controls"); k.add_argument("--out", required=True); k.add_argument("--n-gt0", type=int, default=300); k.add_argument("--n-nomap", type=int, default=100); k.add_argument("--n-mono", type=int, default=0)
    r = sp.add_parser("read"); r.add_argument("--bits", required=True); r.add_argument("--calib", required=True); r.add_argument("--calib-sha256", required=True); r.add_argument("--out", required=True)
    for kk in ("controls", "external", "families"): r.add_argument("--" + kk)
    r.add_argument("--allow-subset", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "make-spec":
        spec = make_spec(a.phase, a.set, s0=a.s0, s1=a.s1, shuf=a.shuf, calib=a.calib, calib_sha=a.calib_sha256, allow_fixture=a.allow_fixture_calib)
        Path(a.out).write_text(json.dumps(spec, indent=1)); print(f"{len(spec['arms'])} arms -> {a.out}")
    elif a.cmd == "bits":
        run_bits(a.set, json.load(open(a.spec)), a.out, a.shard, a.limit, a.tokens_file, allow_fixture=a.allow_fixture_calib)
    elif a.cmd == "calibrate":
        r_ = calibrate(a.bits, a.out, f2_json=a.f2, subset_ok=a.subset_ok)
        print(json.dumps({k_: r_[k_] for k_ in ("hc40_status", "tau_star_0", "tau_star_1", "R_star", "navtest_allowed", "_sha256")}))
    elif a.cmd == "controls":
        r_ = run_controls_nav(a.out, n_gt0=a.n_gt0, n_nomap=a.n_nomap, n_mono=a.n_mono); print(json.dumps({k_: v for k_, v in r_.items() if k_.startswith("CTRL") or k_ == "ALL_PASS"}, default=str))
    elif a.cmd == "read":
        r_ = run_read(a.bits, a.calib, a.calib_sha256, a.out, controls_json=a.controls, external_json=a.external, families_json=a.families, allow_subset=a.allow_subset)
        print(json.dumps(r_["outcome"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
