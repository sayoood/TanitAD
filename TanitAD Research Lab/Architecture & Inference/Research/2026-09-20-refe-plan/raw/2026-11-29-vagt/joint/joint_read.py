#!/usr/bin/env python3
"""joint_read.py -- B-J1, the JOINT READER of the FROZEN AMENDMENT_D7_JOINT.md (H-VTVA-TRK-1).  CPU only, numpy only.

Composition (AMENDMENT_D7 sec. 1, = ttc_analyse_f2.py's `dac_nc_ttc` rule):
    survivors = VT passes (HT head, veto if d_k < m*)  AND  VA passes (MF-T: NC > 0 and TTC > 0 at tau*)
    pick      = argmax of the ranking R*_J over the survivors;  no survivor => C1's pick.
Arms (sec. 4): J, J-r, J-SHUF, J-ORACLE.  Bars: P1, P2 (0.2316), G (strict on NC/DAC/TTC/EP/C), R, X.  Controls (sec. 5) are in
`joint_controls.py`-style functions below (ctrl_j_oracle / ctrl_j_reg / ctrl_j_c1 / ctrl_j_t) and are run by `test_controls.py`.

Same estimator and token set as the oracle: paired log-cluster bootstrap, 10,000 draws, seed 20260927, 136 logs, 12,146 tokens.
Alignment is BY TOKEN ID with hard asserts (set equality, proposal count 64, no duplicates, finite); never by row order alone.

COPIED CODE (provenance; sha256 of the source file at copy time):
  Boot / sig / agg32 / pick_from / the `prog` ranking  <- E:/Projects/TanitAD-artifacts/ttcveto/mft/ttc_analyse_f2.py
        sha256 6739c0aadd7afbe4098ec7684e8c19a5bdfa0df0652a11b05df41caa5955dbeb
  load_bits (VA bits dir reader), tau_rule status names, ranking-guard semantics  <- E:/Projects/TanitAD-artifacts/vagt/read/vagt_check_run.py
        sha256 a677a86b32b63a313d433d32794b74ecdcaa699f1ce96efc24a19bbb6bf561f0   (lines 686-712, 276-290)
  VT dump schema (token, s_plan, k_ship, dk_HT_s0/s1/SHUF [N,64]), veto rule `dk >= m` survives  <- E:/Projects/TanitAD-artifacts/vdactrk/build/b45/raw/2026-11-28-vdactrk/vdt_read.py
        sha256 2378e366d3a3fb0060d28692d12fd196a4d6a3aa028a27b696f18540c2b57de6   (docstring 22-31, veto_pick :148)
  CTRL-T CSV comparison (_CSV_COLS, ctrl_t_from_csv)  <- same vdt_read.py (:459-480);  seam picks.npz layout <- E:/Projects/TanitAD-artifacts/vdactrk/confirm/vdt_confirm.py
        sha256 5f262c4bfa7d653fa86faf27a40d2100099b3e120f2fbb57e27633b58659dd1a   (build_seams :81-127)
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ART = "E:/Projects/TanitAD-artifacts/"
AMENDMENT = ART + "vagt/card/AMENDMENT_D7_JOINT.md"
NT_TABLES = [ART + "scorer_gym_20261107/p5c_next/propscore/full_C1_s0of2.jsonl", ART + "scorer_gym_20261107/p5c_next/propscore/full_C1_s1of2.jsonl"]
NT_TRK = ART + "trkscore/work/trk_c1/trk_c1.npz"
F2_MERGED = ART + "ttcveto/mft/merged/"
F2_SCRIPT = ART + "ttcveto/mft/ttc_analyse_f2.py"

N_TOKENS, N_LOGS, NPROP = 12146, 136, 64
N_BOOT, SEED = 10000, 20260927
P2_BAR = 0.2316
GOAL = 94.55
C1_PDMS = 92.5548
C1_PDMS_TOL = 5e-5
REG_SEED = 20261130                                   # CTRL-J-REG permutation seed (sec. 5)
METRICS = ("nc", "dac", "ttc", "ep", "c", "ddc", "pdms")
SUBS = ("nc", "dac", "ttc", "ep", "c")                # G judges these five; DDC is reported only
RANKINGS = ("agg32", "prog")                          # R_A, R_G (sec. 2)
# sec. 0 oracle cells (dac_nc_ttc, vs C1, x100): (ranking, variant) -> (dPDMS 3dp, switched, better, worse)
SEC0 = {("agg32", "d0m"): (3.825, 708, 703, 3), ("prog", "d0m"): (4.398, 5021, 3249, 104),
        ("agg32", "a0m"): (2.349, 1334, 574, 214), ("prog", "a0m"): (2.806, 5328, 3041, 341)}


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ===================================================================================================== A. primitives (copied)
class Boot:
    """copied from ttcveto/mft/ttc_analyse_f2.py: paired log-cluster bootstrap."""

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

    def ratio(self, num, den):
        mn, md = self.draws(num), self.draws(den)
        r = mn / md
        return {"point": float(np.mean(num) / np.mean(den)), "lo": float(np.percentile(r, 2.5)), "hi": float(np.percentile(r, 97.5))}


def sig(x):
    x = np.asarray(x, np.float32)
    return 1.0 / (1.0 + np.exp(-x))


def agg32(L):
    p = sig(L)
    return (p[..., 0] * p[..., 1]) * (5 * p[..., 2] + 5.0 * p[..., 3] + 2 * p[..., 4]) / (7 + 5.0)


def rank_scores(S, name):
    """R_A = agg32; R_G = prog = (5 p_ep + 5 p_ttc + 2 p_c)/12, column order (nc, dac, ep, ttc, c), p = sigmoid of C1's logits (ttc_analyse_f2.py:101,123)."""
    if name == "agg32":
        return agg32(S)
    if name == "prog":
        p = sig(S)
        return (5 * p[..., 2] + 5 * p[..., 3] + 2 * p[..., 4]) / 12.0
    raise ValueError(f"unknown ranking {name!r} (p_ep and pdac*p_ep are excluded by sec. 2)")


def pick_from(ok, sc, kship):
    """ttc_analyse_f2.pick_from: argmax of the ranking among survivors; no survivor -> C1's pick."""
    k = np.where(ok, sc, -np.inf).argmax(1)
    none = ~ok.any(1)
    k[none] = kship[none]
    return k


# ===================================================================================================== B. the composition (sec. 1)
def compose_and(vt_ok, va_ok):
    """sec. 1: a proposal survives iff VT passes it AND VA passes it."""
    return np.asarray(vt_ok, bool) & np.asarray(va_ok, bool)


def joint_pick(c1, vt_ok, va_ok, rank, compose=compose_and):
    """the joint pick under ranking `rank` (name or a precomputed [N,64] score).  `compose` is injectable so the controls can be shown to FAIL on a wrong one."""
    ok = compose(vt_ok, va_ok)
    assert ok.shape == (c1.N, NPROP) and ok.dtype == bool, (ok.shape, ok.dtype)
    sc = rank_scores(c1.S, rank) if isinstance(rank, str) else rank
    return pick_from(ok, sc, c1.kship)


# ===================================================================================================== C. data: C1 + the banked tracked table
class C1Set:
    """C1's planned outputs + the harness-exact tracked table `tr` (T1), tokens in canonical (sorted) order."""

    def __init__(self, tokens, logs, S, kship, T, full=True):
        self.tokens, self.logs, self.S, self.kship, self.T, self.full = list(tokens), list(logs), S, np.asarray(kship).astype(int), T, full
        self.N = len(self.tokens)
        assert len(set(self.tokens)) == self.N, "duplicate tokens"
        assert S.shape == (self.N, NPROP, 6) and all(v.shape == (self.N, NPROP) for v in T.values())
        self.ar = np.arange(self.N)
        self.pd_ship = T["pdms"][self.ar, self.kship]
        self.pos = {t: i for i, t in enumerate(self.tokens)}

    def align_index(self, tokens, what, allow_subset=False):
        """index array into THIS set for `tokens` (any order); hard asserts: no duplicates, every token known, and (unless allow_subset) set equality."""
        tokens = [str(t) for t in tokens]
        if len(set(tokens)) != len(tokens):
            raise SystemExit(f"REFUSED: {what} has duplicate tokens")
        unknown = [t for t in tokens if t not in self.pos]
        if unknown:
            raise SystemExit(f"REFUSED: {what} has {len(unknown)} tokens not in the C1 table (first {unknown[0]})")
        if not allow_subset and len(tokens) != self.N:
            raise SystemExit(f"REFUSED: {what} covers {len(tokens)} of {self.N} tokens (set equality required)")
        return np.array([self.pos[t] for t in tokens])

    def reorder_to_canonical(self, tokens, arr, what, allow_subset=False):
        """rows of `arr` (in `tokens` order) -> rows in this set's canonical order.  Returns arr[canonical] (only valid for full coverage)."""
        ix = self.align_index(tokens, what, allow_subset)
        if len(ix) != self.N:
            raise SystemExit(f"REFUSED: {what} covers a subset; use align_index")
        out = np.empty_like(arr)
        out[ix] = arr
        return out

    def subset(self, tokens):
        ix = self.align_index(tokens, "subset", allow_subset=True)
        return C1Set([self.tokens[i] for i in ix], [self.logs[i] for i in ix], self.S[ix], self.kship[ix], {m: v[ix] for m, v in self.T.items()}, full=False)


def load_navtest_c1(tables=None, trk=None, allow_subset_tokens=None) -> C1Set:
    """banked table + trk_c1 seam (loader as ttc_analyse_f2.py:48-56 / vagt_check_run.load_navtest).  Asserts 12,146 tokens, 136 logs, k_ship == argmax agg32, C1 mean 92.5548."""
    rows = {}
    for f in (tables or NT_TABLES):
        for ln in open(f, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            assert "error" not in r, f"error row {r.get('token')}"
            if r["token"] in rows:
                raise SystemExit(f"REFUSED: duplicate token {r['token']} across table shards")
            rows[r["token"]] = {"log": r["log"], "tr": {m: np.asarray(r["tr"][m], np.float64) for m in METRICS}}
    toks = sorted(rows)
    z = np.load(trk or NT_TRK, allow_pickle=True)
    ttok = [str(t) for t in z["token"]]
    if len(set(ttok)) != len(ttok) or set(ttok) != set(toks):
        raise SystemExit("REFUSED: trk_c1 token set != banked table token set")
    pos = {t: i for i, t in enumerate(ttok)}
    ix = np.array([pos[t] for t in toks])
    S = z["s_plan"][ix].astype(np.float32)
    kship = z["k_ship"][ix].astype(int)
    T = {m: np.stack([rows[t]["tr"][m] for t in toks]) for m in METRICS}
    c1 = C1Set(toks, [rows[t]["log"] for t in toks], S, kship, T, full=True)
    if not (agg32(S).argmax(1) == kship).all():
        raise SystemExit("REFUSED: k_ship != argmax agg32(s_plan)")
    if c1.N != N_TOKENS or len(set(c1.logs)) != N_LOGS:
        raise SystemExit(f"REFUSED: navtest has {c1.N} tokens / {len(set(c1.logs))} logs, expected {N_TOKENS} / {N_LOGS}")
    if abs(c1.pd_ship.mean() * 100 - C1_PDMS) > C1_PDMS_TOL:
        raise SystemExit(f"REFUSED: C1 mean PDMS {c1.pd_ship.mean() * 100:.4f} != {C1_PDMS}")
    return c1


# ===================================================================================================== D. adapters: the parents' dump formats
def load_vt_dump(path, c1: C1Set, allow_subset=False, allow_extra=False):
    """VT navtest dump (vdt_dump.py --assemble -> nt.npz; vdt_read.load_dump / verify_nt.py schema): token [N] | s_plan [N,64,6] | k_ship [N] | dk_HT_{s0,s1,SHUF} [N,64].
    Returns {"dk": {head: [Nc,64] in C1's canonical order}, "tokens": [...], "index": ix}.  Hard asserts: keys, shapes, finite, unique tokens, k_ship == C1's pick."""
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    need = {"token", "s_plan", "k_ship", "dk_HT_s0", "dk_HT_s1", "dk_HT_SHUF"}
    miss = need - set(d)
    if miss:
        raise SystemExit(f"REFUSED: VT dump lacks keys {sorted(miss)} (verify_nt.py schema)")
    n = len(d["token"])
    if d["s_plan"].shape != (n, NPROP, 6) or d["k_ship"].shape != (n,) or any(d[k].shape != (n, NPROP) for k in need if k.startswith("dk_")):
        raise SystemExit("REFUSED: VT dump shapes")
    if not all(np.isfinite(d[k]).all() for k in need if k not in ("token", "k_ship")):
        raise SystemExit("REFUSED: VT dump has non-finite values")
    toks = [str(t) for t in d["token"]]
    if allow_extra:                                   # HC40: the VT dump may cover more tokens than the card list; keep only C1's rows (duplicates still refused)
        if len(set(toks)) != len(toks):
            raise SystemExit("REFUSED: VT dump has duplicate tokens")
        keep = np.array([t in c1.pos for t in toks])
        for k in list(d):
            if k not in ("token",) and d[k].shape[0] == n:
                d[k] = d[k][keep]
        toks = [t for t, kk in zip(toks, keep) if kk]
    ix = c1.align_index(toks, "VT dump", allow_subset)
    if not np.array_equal(d["k_ship"].astype(int), c1.kship[ix]):
        raise SystemExit("REFUSED: VT dump k_ship != C1's pick at the same token (CTRL-PLAN class failure)")
    dmax = float(np.abs(d["s_plan"].astype(np.float64) - c1.S[ix]).max())
    out = {"tokens": toks, "index": ix, "s_plan_max_abs_diff_vs_trk_c1": dmax, "dk": {}}
    for h in ("s0", "s1", "SHUF"):
        out["dk"][h] = d["dk_HT_" + h]
    return out


def vt_ok_from_dk(dk, m_star):
    """VT veto (vdt_read.py:148): veto k if d_k < m*; a proposal survives iff d_k >= m*."""
    if m_star is None:
        raise SystemExit("REFUSED: no margin m* (CAL-NULL head): that arm is not read")
    return np.asarray(dk) >= float(m_star)


def load_va_bits_dir(d, allow_partial=False):
    """VAGT read-driver bits dir (copy of vagt_check_run.load_bits :686): SPEC.json + DONE_*of* + bits_*_part*.npz with token | nc__<arm> | ttc__<arm> | na__<arm>.
    Returns {'tokens' (sorted), 'spec', 'nc': {arm: [N,64]}, 'ttc': {arm: [N,64]}}.  Fails loud on a missing DONE marker, duplicate tokens, an arm missing from a part."""
    d = Path(d)
    spec = json.loads((d / "SPEC.json").read_text())
    dones = sorted(d.glob("DONE_*of*"))
    if not dones and not allow_partial:
        raise SystemExit(f"INCOMPLETE: no DONE marker in {d}")
    sn = {int(p.name.split("of")[1]) for p in dones}
    if dones and (len(sn) != 1 or len(dones) != next(iter(sn))) and not allow_partial:
        raise SystemExit(f"INCOMPLETE: {len(dones)} DONE markers for shard counts {sn}")
    parts = sorted(p for p in d.glob("bits_*_part*.npz") if not p.name.endswith(".tmp.npz"))
    if not parts:
        raise SystemExit(f"INCOMPLETE: no bits parts in {d}")
    names = [a["name"] for a in spec["arms"]]
    toks, nc, ttc = [], {n: [] for n in names}, {n: [] for n in names}
    for p in parts:
        z = np.load(p, allow_pickle=True)
        toks += [str(t) for t in z["token"]]
        for n in names:
            nc[n].append(z["nc__" + n])
            ttc[n].append(z["ttc__" + n])
    if len(set(toks)) != len(toks):
        raise SystemExit("REFUSED: duplicate tokens across VA bits parts")
    order = np.argsort(np.array(toks))
    cat = lambda D: {n: np.concatenate(v)[order] for n, v in D.items()}  # noqa: E731
    return {"tokens": [toks[i] for i in order], "spec": spec, "nc": cat(nc), "ttc": cat(ttc)}


def va_ok_from_bits(b, arm, c1: C1Set, *, expect_tau=None, expect_calib_sha=None, allow_subset=False):
    """per-proposal MF-T survive bits of one VA arm, rows in C1's canonical order.  survive iff NC > 0 and TTC > 0 (vagt_checker.veto_keep :312).
    If expect_tau / expect_calib_sha are given the SPEC's arm tau / calib_sha256 must equal them (the read driver's own refusal, :1043-1050)."""
    arms = {a["name"]: a for a in b["spec"]["arms"]}
    if arm not in arms:
        raise SystemExit(f"REFUSED: VA bits dir has no arm {arm!r} (has {sorted(arms)})")
    a = arms[arm]
    if a.get("mapfree") is not True:
        raise SystemExit(f"REFUSED: VA arm {arm!r} is not MF-T (D1)")
    if expect_tau is not None and a.get("tau") != expect_tau:
        raise SystemExit(f"REFUSED: VA arm {arm!r} was built at tau {a.get('tau')} but the calibration fixes {expect_tau}")
    if expect_calib_sha is not None and b["spec"].get("calib_sha256") != expect_calib_sha:
        raise SystemExit("REFUSED: the VA bits were produced under a different CALIB sha256")
    nc, ttc = b["nc"][arm], b["ttc"][arm]
    if nc.shape != (len(b["tokens"]), NPROP) or ttc.shape != nc.shape:
        raise SystemExit(f"REFUSED: VA arm {arm!r} shapes {nc.shape}")
    ok = (np.asarray(nc) > 0.0) & (np.asarray(ttc) > 0.0)
    ix = c1.align_index(b["tokens"], f"VA bits dir ({arm})", allow_subset)
    return ok, ix


def load_oracle_bits(merged_dir, c1: C1Set, variants=("d0m", "a0m")):
    """gate-F2 merged dump (ttc_analyse_f2.py:62-68: D[k] = concat over sorted ttc_*of*_part*.npz): per-variant nc / ttc scores [N,64] in C1's canonical order, as survive bits (score > 0)."""
    D = {}
    for f in sorted(glob.glob(str(merged_dir).rstrip("/\\") + "/ttc_*of*_part*.npz")):
        if f.endswith(".tmp.npz"):
            continue
        z = np.load(f, allow_pickle=True)
        for k in ["token"] + [p + "_" + v for p in ("nc", "ttc") for v in variants]:
            D.setdefault(k, []).append(z[k])
    D = {k: np.concatenate(v) for k, v in D.items()}
    toks = [str(t) for t in D["token"]]
    ix = c1.align_index(toks, "gate-F2 merged dump")
    out = {}
    for v in variants:
        nc = np.empty((c1.N, NPROP), D["nc_" + v].dtype)
        ttc = np.empty((c1.N, NPROP), D["ttc_" + v].dtype)
        assert D["nc_" + v].shape == (c1.N, NPROP)
        nc[ix], ttc[ix] = D["nc_" + v], D["ttc_" + v]
        out[v] = (nc > 0) & (ttc > 0)
    return out


def tracked_dac_ok(c1: C1Set):
    """the VT stand-in (J-ORACLE): TRUE tracked DAC; vdt_read.dk_from_tracked_dac with m = 0 survives iff tr.dac > 0."""
    return c1.T["dac"] > 0


# ===================================================================================================== E. evaluation of one pick vector
def eval_pick(c1: C1Set, k, B: Boot) -> dict:
    """paired deltas vs C1's pick (x100) with CI for PDMS + the sub-scores; switch counts as the oracle defines them (strict PDMS comparison)."""
    ar = c1.ar
    sw = k != c1.kship
    d = {m: B.ci((c1.T[m][ar, k] - c1.T[m][ar, c1.kship]) * 100) for m in ("pdms",) + SUBS + ("ddc",)}
    d["n_switched"] = int(sw.sum())
    d["n_switched_better"] = int((sw & (c1.T["pdms"][ar, k] > c1.pd_ship)).sum())
    d["n_switched_worse"] = int((sw & (c1.T["pdms"][ar, k] < c1.pd_ship)).sum())
    d["pdms_mean_x100"] = float(c1.T["pdms"][ar, k].mean() * 100)
    return d


def gain_vec(c1: C1Set, k):
    """per-token PDMS gain x100 vs C1's pick (the oracle's `gains[...]`)."""
    return (c1.T["pdms"][c1.ar, k] - c1.pd_ship) * 100


def sep_worse(ci) -> bool:
    return ci["hi"] < 0


def bars(arms: dict) -> dict:
    """sec. 4 bars.  arms: {"J": ev, "J-r": ev|None, "J-SHUF": ev}.  G is strict on all five, no DAC exception."""
    J = arms["J"]
    out = {"P1": bool(J["pdms"]["lo"] > 0), "P2": bool(J["pdms"]["point"] >= P2_BAR), "P2_bar": P2_BAR, "J_pdms_hi": J["pdms"]["hi"]}
    out["G_separated_worse"] = [m for m in SUBS if sep_worse(J[m])]
    out["G"] = not out["G_separated_worse"]
    Jr = arms.get("J-r")
    if Jr is None:
        out.update({"R": False, "R_why": "J-r not read (HT-s1 or HA-s1 has no calibrated operating point, or no replicate supplied): R fails"})
    else:
        out["J_r_separated_worse"] = [m for m in SUBS if sep_worse(Jr[m])]
        out["R"] = bool(Jr["pdms"]["lo"] > 0 and not out["J_r_separated_worse"])
    X = arms.get("J-SHUF")
    out["X_shuf_meets_P1"] = None if X is None else bool(X["pdms"]["lo"] > 0)
    out["X"] = None if X is None else (not out["X_shuf_meets_P1"])
    return out


def separated_worse_rows(arms: dict) -> list:
    """every separated-worse row (CI-hi < 0) of every arm, PDMS and all sub-scores incl. DDC."""
    return [f"{n}:{m}" for n, ev in arms.items() if ev is not None for m in ("pdms",) + SUBS + ("ddc",) if sep_worse(ev[m])]


def outcome(b: dict, *, controls_ok, parents_blocked=(), ctrl_t=None, families=None, J_ci_hi=None, families_rows=None) -> dict:
    """sec. 6 outcomes in precedence order.  controls_ok / ctrl_t / families: True | False | None (PENDING; absent is never PASS)."""
    pend = (["CTRL-J-T"] if ctrl_t is None else []) + (["FAMILIES"] if families is None else [])
    if controls_ok is False or ctrl_t is False or b.get("X_shuf_meets_P1"):      # sec. 5: a CTRL-J-T FAIL = INVALID (D7 final fix 2026-12-01)
        why = "a sec. 5 control failed" if controls_ok is False else ("CTRL-J-T failed" if ctrl_t is False else "X: J-SHUF meets P1")
        return {"outcome": "INVALID", "why": why, "pending": pend}
    if controls_ok is None:
        pend.append("CONTROLS")
    if parents_blocked:
        return {"outcome": "BLOCKED", "why": f"parent card INVALID or CAL-NULL: {list(parents_blocked)}", "next_arm": "that card's fix", "pending": pend}
    if b["J_pdms_hi"] < 0 or not b["G"]:
        nxt = "VDAC-TRK next arm (HB LoRA trunk copy)" if b["G_separated_worse"] == ["dac"] else ("VAGT next-arm rule" if b["G_separated_worse"] else "see sec. 6 item 3")
        return {"outcome": "ADVERSE", "why": "J CI-hi < 0" if b["J_pdms_hi"] < 0 else f"G fails: {b['G_separated_worse']}", "next_arm": nxt, "pending": pend}
    if not b["P1"]:
        return {"outcome": "UNNAMED", "why": "P1 fails, J not separated worse, G holds: no sec. 6 outcome matches (reported as such, not forced into a name)", "pending": pend}
    if not b["P2"]:
        return {"outcome": "SHORT", "why": "P1 and G hold, P2 fails", "next_arm": "VAGT FORECAST-LIMITED arm (t0 and t0-0.5 s) composed with VT, own card", "pending": pend}
    if not b["R"]:
        return {"outcome": "SINGLE-SEED", "why": "P1, P2, G hold, R fails", "next_arm": "HT-s2 o HA-s2 under the same bars", "pending": pend}
    if b["X"] is not True:
        return {"outcome": "UNNAMED", "why": "X not read", "pending": pend}
    if families is False:      # no sec. 6 outcome names a family failure: the reader's UNNAMED convention (D7 final fix 2026-12-01); reached only where ADOPT / ADOPT-CANDIDATE would be
        return {"outcome": "UNNAMED", "why": "families fail (missing or separated worse on a binding component): no §6 outcome names this; reported as such",
                "pending": pend, "families_rows": list(families_rows or [])}
    if ctrl_t is True and families is True and controls_ok is True:
        return {"outcome": "ADOPT", "why": "P1, P2, G, R hold, X fails P1, CTRL-J-T PASS, four families present and none worse", "pending": [],
                "note": "J replaces an ADOPTED single only if paired J - single has CI-lo > 0 (paired_vs); deploying is the PI's call"}
    return {"outcome": "ADOPT-CANDIDATE", "why": "P1, P2, G, R hold, X fails P1; not final until the pending items pass", "pending": pend}


# ===================================================================================================== F. controls (sec. 5)
def ctrl_j_oracle(c1: C1Set, oracle_bits: dict, B: Boot, inproc: dict | None, compose=compose_and, tol=1e-9) -> dict:
    """CTRL-J-ORACLE: J-ORACLE bits (true tracked DAC o d0m / a0m agent bits) under EACH ranking must reproduce the oracle cells.
    inproc = {(ranking, variant): {"pdms_point": float, "n_switched": int, "better": int, "worse": int, "gain": [N] in C1 canonical order}} computed by ttc_analyse_f2.py's own
    functions from the same npz (see oracle_inproc.py).  Also checked against the sec. 0 literals (3 dp)."""
    vt = tracked_dac_ok(c1)
    cells, ok = {}, True
    for (rn, v), (lit, lsw, lb, lw) in SEC0.items():
        if v not in oracle_bits:
            continue
        k = joint_pick(c1, vt, oracle_bits[v], rn, compose)
        ev = eval_pick(c1, k, B)
        g = gain_vec(c1, k)
        cell = {"pdms_point": ev["pdms"]["point"], "n_switched": ev["n_switched"], "better": ev["n_switched_better"], "worse": ev["n_switched_worse"],
                "sec0_literal": lit, "sec0_literal_ok": bool(abs(round(ev["pdms"]["point"], 3) - lit) < 1e-9 and (ev["n_switched"], ev["n_switched_better"], ev["n_switched_worse"]) == (lsw, lb, lw))}
        if inproc is not None:
            ref = inproc[(rn, v)]
            cell["inproc_pdms_point"] = ref["pdms_point"]
            cell["abs_diff_point"] = abs(ev["pdms"]["point"] - ref["pdms_point"])
            cell["max_abs_diff_per_token_gain"] = float(np.abs(g - np.asarray(ref["gain"])).max())
            cell["counts_equal"] = bool((ev["n_switched"], ev["n_switched_better"], ev["n_switched_worse"]) == (ref["n_switched"], ref["better"], ref["worse"]))
            cell["pass"] = bool(cell["abs_diff_point"] <= tol and cell["max_abs_diff_per_token_gain"] <= tol and cell["counts_equal"] and cell["sec0_literal_ok"])
        else:
            cell["pass"] = None
        cells[f"{rn}|{v}"] = cell
    vals = [c["pass"] for c in cells.values()]
    ok = bool(vals) and all(v is True for v in vals)
    return {"control": "CTRL-J-ORACLE", "pass": ok if (inproc is not None) else None, "cells": cells,
            "note": "pass requires dPDMS <= 1e-9 AND per-token gains <= 1e-9 AND switched counts exactly, vs ttc_analyse_f2.py in-process, AND the sec. 0 literals"}


def ctrl_j_reg(c1: C1Set, oracle_bits: dict, B: Boot, compose=compose_and, seed=REG_SEED) -> dict:
    """CTRL-J-REG: J-ORACLE's VT bits permuted ACROSS TOKENS (row permutation, seed 20261130), VA intact.  The joint gain must fall below J-ORACLE's, and the reader reports the change."""
    vt = tracked_dac_ok(c1)
    perm = np.random.default_rng(seed).permutation(c1.N)
    vt_perm = vt[perm]
    out, ok = {}, True
    for rn in RANKINGS:
        va = oracle_bits["d0m"]
        e0 = eval_pick(c1, joint_pick(c1, vt, va, rn, compose), B)
        e1 = eval_pick(c1, joint_pick(c1, vt_perm, va, rn, compose), B)
        lower = bool(e1["pdms"]["point"] < e0["pdms"]["point"])
        out[rn] = {"gain_oracle": e0["pdms"]["point"], "gain_permuted_vt": e1["pdms"]["point"], "change": e1["pdms"]["point"] - e0["pdms"]["point"], "lower": lower,
                   "dac_oracle": e0["dac"]["point"], "dac_permuted": e1["dac"]["point"], "n_switched_oracle": e0["n_switched"], "n_switched_permuted": e1["n_switched"]}
        ok = ok and lower
    return {"control": "CTRL-J-REG", "pass": bool(ok), "seed": seed, "by_ranking": out, "reported_change": {rn: out[rn]["change"] for rn in out}}


def ctrl_j_c1(c1: C1Set, compose=compose_and, force=None) -> dict:
    """CTRL-J-C1: both checkers forced to pass every proposal => the joint returns C1's pick on 12,146 / 12,146 tokens.
    Under R_A (agg32) C1's pick IS the argmax, so this is exactly checkable and REQUIRED to pass.  Under R_G (prog) an all-pass joint is a pure RE-RANKING
    and returns prog's argmax, which differs from C1's pick: reported (n_differ), NOT silently passed -> ESCALATED in BJ1_REPORT.  The zero-survivor limit
    (CTRL-J-C1-NONE, both checkers fail everything => C1's pick) is exact under EVERY ranking."""
    force = force or (lambda shape: np.ones(shape, bool))
    allp = force((c1.N, NPROP))
    none = np.zeros((c1.N, NPROP), bool)
    res = {}
    for rn in RANKINGS:
        k_all = joint_pick(c1, allp, allp, rn, compose)
        k_none = joint_pick(c1, none, none, rn, compose)
        res[rn] = {"all_pass_equal_C1": int((k_all == c1.kship).sum()), "all_pass_n_differ": int((k_all != c1.kship).sum()),
                   "none_survive_equal_C1": int((k_none == c1.kship).sum()), "of": c1.N}
    passed = res["agg32"]["all_pass_equal_C1"] == c1.N and all(res[rn]["none_survive_equal_C1"] == c1.N for rn in RANKINGS)
    return {"control": "CTRL-J-C1", "pass": bool(passed), "by_ranking": res,
            "flag": "under R_G=prog the all-pass joint differs from C1's pick on %d tokens: the literal sec. 5 wording holds only for R_A (MM to confirm the intended reading)" % res["prog"]["all_pass_n_differ"]}


_CSV_COLS = {"score": "pdms", "no_at_fault_collisions": "nc", "drivable_area_compliance": "dac", "driving_direction_compliance": "ddc",
             "ego_progress": "ep", "time_to_collision_within_bound": "ttc", "comfortable": "c"}      # vdt_read.py:459
T_TOL = 1e-6


def ctrl_j_t(csv_path, c1: C1Set, k, tol=T_TOL) -> dict:
    """CTRL-J-T (sec. 5): the pinned harness' per-token CSV at J's seam rows must equal the banked table at J's picks to 1e-6 on EVERY token (copy of vdt_read.ctrl_t_from_csv).
    csv_path None -> PENDING (absent is never PASS)."""
    if csv_path is None:
        return {"control": "CTRL-J-T", "pass": None, "status": "PENDING (no harness CSV of J's seam rows supplied; absent = PENDING, never PASS)"}
    rows = {r["token"]: r for r in csv.DictReader(open(csv_path, encoding="utf-8")) if r.get("token") not in (None, "average")}
    mx, miss, cols = 0.0, 0, set()
    for t, kk in zip(c1.tokens, k):
        r = rows.get(t)
        if r is None:
            miss += 1
            continue
        for cn, m in _CSV_COLS.items():
            if cn in r and r[cn] not in ("", None):
                cols.add(cn)
                mx = max(mx, abs(float(r[cn]) - float(c1.T[m][c1.pos[t], int(kk)])))
    ok = bool(miss == 0 and "score" in cols and mx <= tol and c1.full)
    return {"control": "CTRL-J-T", "pass": ok, "max_abs": mx, "missing_tokens": miss, "columns_compared": sorted(cols), "tol": tol, "full_population": c1.full}


def export_seam_picks(path, c1: C1Set, picks: dict):
    """picks.npz in the layout vdt_confirm.build_seams reads (token, k_ship, VT, VT_r ...): the J arms are exported under BOTH their own names and the VT / VT_r aliases so the
    pinned seams -> run_fam_chain_ds.sh -> harness-CSV chain runs UNCHANGED on J.  picks: {"J": k, "J-r": k, ...}.  The harness CSV it yields feeds ctrl_j_t."""
    out = {"token": np.array(c1.tokens), "k_ship": c1.kship.astype(np.int64)}
    for n, k in picks.items():
        assert k.shape == (c1.N,) and k.min() >= 0 and k.max() < NPROP, n
        out[n.replace("-", "_")] = k.astype(np.int64)
    if "J" in picks:
        out["VT"] = picks["J"].astype(np.int64)
    if "J-r" in picks:
        out["VT_r"] = picks["J-r"].astype(np.int64)
    np.savez(path, **out)
    return sorted(out)


def paired_vs(c1: C1Set, k_joint, k_single, B: Boot) -> dict:
    """sec. 6 ADOPT preference: paired J - single PDMS (x100), CI.  J replaces an adopted single only if CI-lo > 0."""
    return B.ci((c1.T["pdms"][c1.ar, k_joint] - c1.T["pdms"][c1.ar, k_single]) * 100)


# ===================================================================================================== G. the read (sec. 4 + 6)
def read_joint(c1: C1Set, parts: dict, *, R_star: str, B: Boot | None = None, oracle_bits: dict | None = None, controls: dict | None = None,
               ctrl_t_pass=None, families_ok=None, parents_blocked=(), singles_picks: dict | None = None, families_rows=None) -> dict:
    """parts = {"J": (vt_ok, va_ok), "J-r": (..)|None, "J-SHUF": (..), "J-ORACLE": (..)}, each a pair of [N,64] bool survive bits in C1's canonical order.
    controls = {name: result dict with "pass"} (CTRL-J-ORACLE / REG / C1); None or a pass of None is PENDING."""
    if R_star not in RANKINGS:
        raise SystemExit(f"REFUSED: R*_J {R_star!r} not in {RANKINGS}")
    B = B or Boot(c1.logs)
    evs, picks = {}, {}
    for name in ("J", "J-r", "J-SHUF", "J-ORACLE"):
        p = parts.get(name)
        if p is None:
            evs[name] = None
            continue
        k = joint_pick(c1, p[0], p[1], R_star)
        picks[name] = k
        evs[name] = eval_pick(c1, k, B)
    b = bars({n: evs.get(n) for n in ("J", "J-r", "J-SHUF")})
    ctl = controls or {}
    cvals = [v.get("pass") for v in ctl.values()]
    controls_ok = None if (not cvals or any(v is None for v in cvals)) else all(cvals)
    if cvals and any(v is False for v in cvals):
        controls_ok = False
    gj = evs["J"]["pdms"]["point"]
    res = {"tool": "joint_read/1", "amendment": AMENDMENT, "amendment_sha256": sha256_file(AMENDMENT), "R_star_J": R_star,
           "tier": "T1 open loop NAVSIM non-reactive PDMS (table lookup); J stays PROVISIONAL until CTRL-J-T",
           "tokens": c1.N, "full_navtest": c1.full, "logs": len(set(c1.logs)), "estimator": f"paired log-cluster bootstrap, {N_BOOT} draws, seed {SEED}, {B.L} logs",
           "variance_answered": {"episodes/logs": "yes (bootstrap)", "training run": "J-r (HT-s1 o HA-s1)", "inference run": "zero by construction (deterministic heads, CTRL-DET of the parents)"},
           "c1_pdms_x100": float(c1.pd_ship.mean() * 100), "arms": {n: v for n, v in evs.items() if v is not None}, "bars": b,
           "separated_worse_rows_every_arm": separated_worse_rows(evs), "goal_status": {"c1_plus_J": C1_PDMS + gj, "goal": GOAL, "reached": bool(C1_PDMS + gj >= GOAL), "needed": GOAL - C1_PDMS},
           "controls": ctl, "controls_ok": controls_ok, "parents_blocked": list(parents_blocked), "CTRL-J-T": "PENDING (absent = PENDING, never PASS)" if ctrl_t_pass is None else ("PASS" if ctrl_t_pass else "FAIL"),
           "families": "PENDING (four families, STRATEGIC in full, via the seam chain on J's picks)" if families_ok is None else bool(families_ok)}
    if oracle_bits is not None:
        sh = {}
        for v in ("d0m", "a0m"):
            if v not in oracle_bits:
                continue
            ko = joint_pick(c1, tracked_dac_ok(c1), oracle_bits[v], R_star)
            go = gain_vec(c1, ko)
            sh[v] = {"oracle_gain_x100": float(go.mean()), "J_gain_x100": gj, "share_J_over_oracle": B.ratio(gain_vec(c1, picks["J"]), go) if go.mean() != 0 else None}
        res["share"] = sh
    if singles_picks:
        res["paired_J_minus_single"] = {n: paired_vs(c1, picks["J"], k, B) for n, k in singles_picks.items()}
    res["outcome"] = outcome(b, controls_ok=controls_ok, parents_blocked=parents_blocked, ctrl_t=ctrl_t_pass, families=families_ok, families_rows=families_rows)
    res["_picks"] = picks
    return res


# ===================================================================================================== H. CLI (navtest read; refuses unless CALIB_D7 is registered)
def require_calib_d7(path, sha) -> dict:
    """the read REFUSES unless CALIB_D7.json exists, its sha256 equals the registered one, the sidecar agrees, and it names R*_J (sec. 2: the sha is registered before the joint bits meet navtest `tr`)."""
    if not Path(path).exists():
        raise SystemExit("REFUSED: CALIB_D7.json absent (R*_J is chosen on HC40 BEFORE any navtest join)")
    if sha256_file(path) != sha:
        raise SystemExit("REFUSED: CALIB_D7.json sha256 != the registered one")
    side = Path(path).with_name("CALIB_D7.sha256")
    if not side.exists() or side.read_text().split()[0] != sha:
        raise SystemExit("REFUSED: CALIB_D7.sha256 sidecar missing or disagrees")
    c = json.loads(Path(path).read_text())
    if c.get("R_star_J") not in RANKINGS or not c.get("full_hc40_list"):
        raise SystemExit("REFUSED: CALIB_D7.json has no R*_J or was not computed on the full HC40 list")
    return c


def cmd_read(a, c1=None) -> int:
    calib = require_calib_d7(a.calib_d7, a.calib_d7_sha256)
    vt_cal = json.load(open(a.vt_cal, encoding="utf-8"))
    va_cal = json.load(open(a.va_calib, encoding="utf-8"))
    if calib["inputs"]["vt_cal_sha256"] != sha256_file(a.vt_cal) or calib["inputs"]["va_calib_sha256"] != sha256_file(a.va_calib):
        raise SystemExit("REFUSED: the VT / VA calibration records differ from the ones CALIB_D7 was computed from")
    c1 = c1 or load_navtest_c1()
    vt = load_vt_dump(a.vt_nt, c1)
    vtix = vt["index"]
    dk = {h: np.empty((c1.N, NPROP), np.float64) for h in vt["dk"]}
    for h in dk:
        dk[h][vtix] = vt["dk"][h]
    m0 = vt_cal["heads"]["HT_s0"]["m_star"]
    m1 = vt_cal["heads"].get("HT_s1", {}).get("m_star")
    bd = load_va_bits_dir(a.va_bits)
    t0, t1 = va_cal["tau_star_0"], va_cal.get("tau_star_1")
    sha = sha256_file(a.va_calib)
    if bd["spec"].get("calib_sha256") not in (None, sha):
        raise SystemExit("REFUSED: VA bits built under a different CALIB sha256 than the supplied VA CALIB")
    parts = {}

    def va(arm, tau):
        ok, ix = va_ok_from_bits(bd, arm, c1, expect_tau=tau)
        full = np.empty((c1.N, NPROP), bool)
        full[ix] = ok
        return full
    parts["J"] = (vt_ok_from_dk(dk["s0"], m0), va("VA", t0))
    parts["J-SHUF"] = (vt_ok_from_dk(dk["SHUF"], m0), va("VA-SHUF", t0))
    parts["J-r"] = (vt_ok_from_dk(dk["s1"], m1), va("VA-r", t1)) if (m1 is not None and t1 is not None) else None
    orc = load_oracle_bits(a.oracle_merged, c1) if a.oracle_merged else None
    parts["J-ORACLE"] = (tracked_dac_ok(c1), va("VA-GT0", None)) if "VA-GT0" in {x["name"] for x in bd["spec"]["arms"]} else None
    ctl = json.load(open(a.controls)) if a.controls else None
    res = read_joint(c1, parts, R_star=calib["R_star_J"], oracle_bits=orc, controls=ctl,
                     parents_blocked=[n for n, c in (("VDAC-TRK", vt_cal["heads"]["HT_s0"].get("cal_null")), ("VAGT", va_cal.get("hc40_status", "").startswith("CAL-NULL"))) if c])
    picks = res.pop("_picks")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    export_seam_picks(out / "joint_picks.npz", c1, picks)
    (out / "READ_JOINT.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    print("ZZJOINT_READ", res["outcome"]["outcome"], "J", res["arms"]["J"]["pdms"])
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("read")
    for n in ("calib-d7", "calib-d7-sha256", "vt-cal", "va-calib", "vt-nt", "va-bits", "out"):
        r.add_argument("--" + n, required=True)
    r.add_argument("--oracle-merged", default=F2_MERGED)
    r.add_argument("--controls")
    a = ap.parse_args(argv)
    return cmd_read(a)


if __name__ == "__main__":
    sys.exit(main())
