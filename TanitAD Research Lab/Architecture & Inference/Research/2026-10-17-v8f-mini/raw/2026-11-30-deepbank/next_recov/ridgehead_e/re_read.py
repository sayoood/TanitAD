"""re_read.py -- PREREG_RIDGEHEAD_E.md (H-ST-RH-4, "RE" = BS_sK's checkpoint with the readout r'''_K(h) fitted on EVERY scored call of the 141 training clips, aged and fresh, lambda 10^-2 ... 10^6, folds by clip).  CPU only.
Port of ridgehead_w/rw_read.py (COPIED where it reads module globals of its own kind: C1, C2, C3, C4, readout_on_eval, the t9r rule; blocks / pairing / bootstrap are IMPORTED from bsr/bs_read.py: BR.blk, BR.delta, SP.boot_mean;
compare_dump_dirs from ridgehead/rh_read.py).  Folder kind `RGE`; the primary's control is RW's own rollouts `RGW` (read in place, never written).
usage: python -I -X utf8 re_read.py [--c1-only]         (rc 0 read done, 1 error, 2 a control failed: name BLOCKED)
PRIMARY  D_E = mean over (seed, window) of REL_along_aged_w(RE) - REL_along_aged_w(RW)  (family `ra`), paired by (seed, window) over windows valid in both, seeds pooled; episode-cluster bootstrap over the 141 episodes, B 2000, rng 0,
         95 % percentile.  Floor F = 0.248 m.   FRESH CLAUSE D_F = RE - BS on the fresh part (family `fa`), non-inferior when its interval upper end is below +F.
BAR CLAUSE  RE - T9r on the aged part (`ra`) CLEARS when its interval upper end is below -1.0 m, its point is <= -F and both seeds' D are below 0 (the rule of PREREG_L2_BS as coded in rw_read.rw_minus_t9r).
NAMES: E-CLEARS bar clause clears AND fresh non-inferior | E-LOWERS not E-CLEARS, D_E <= -F AND interval below 0 AND both seeds < 0 AND fresh non-inferior | E-TRADES (bar clears or the D_E part of E-LOWERS holds) AND fresh not non-inferior
       | E-NO-EFFECT none of these and the whole D_E interval inside +/-F | E-RAISES D_E >= +F AND interval above 0 AND both seeds > 0 | UNRESOLVED otherwise | BLOCKED (a control failed or a primary is not computable).
CONTROLS: P0 prereg sha256 | C1 rw_roll.py's sha256 unchanged AND the identity run over the FULL aged grid of seed 0 through re_roll.py's every-call path equals BS's banked aged dumps (max abs diff 0.0) | C2 the dv_hat used at the first
scored call of every eval window, aged and fresh, both seeds, equals r'''_K(h) recomputed offline to 1e-4 m/s | C3 fit hygiene | C4 RE's window keys equal RW's and BS's | C5 RE's argv equals BS's except --tag and the paths.  A missing control = fail.
BESIDE (names nothing): RE - BS aged and fresh parts, RE - T9r on the aged part and on the excess, four families RE - BS and RE - RW (re_engine.py), fresh guard for RE - BS, the fit's lambda / out-of-fold skill by lambda / b / row counts per
form, the readout on the eval first calls (g, Pearson, skill, mean output) per form.
Evidence class: MEASURED, this script (CPU, T1-kin/hb0.2 logged frames, no T2 claim); the interval answers the EPISODE question only (H-ESTIM-SEED-1)."""
import glob
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
sys.dont_write_bytecode = True
for _p in (HERE, NR + "/ridgehead", NR + "/bsr", NR + "/statepart", NR + "/statepart2", NR + "/statepart4", NR + "/ridgehead_w"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import bs_read as BR  # noqa: E402
import fit_re as FE  # noqa: E402
import re_roll as ER  # noqa: E402  (sets rw_roll's folder kind to RGE)
import rh_read as RHR  # noqa: E402  (only compare_dump_dirs is used)

RR, SP, FIT = ER.RR, BR.SP, FE.FIT
KIND, CTL, PRIM = "RGE", "BS", "RGW"
PREREG_FILE, PREREG_SHA_FILE = HERE + "/PREREG_RIDGEHEAD_E.md", HERE + "/PREREG_RIDGEHEAD_E.sha256"
PREREG_SHA = "c8ac8c0f132e48625647dc0add6e9fc28a9603230b6888eb87125d9c1a7b411d"
F_CARD, BAR, B_BOOT = BR.F_CARD, BR.BAR, BR.B_BOOT
OUT, OUT_T1, REPLAY = HERE + "/out", ER.OUT_T1, ER.REPLAY
RW_DIR = NR + "/ridgehead_w"
RW_T1, RW_REPLAY = RW_DIR + "/out/t1", RW_DIR + "/out/replay"
FIT_ROWS = HERE + "/FIT_ROWS.json"
C2_TOL, N_WIN, N_WIN_FRESH = 1e-4, RR.N_WIN_AGED, RR.N_WIN_FRESH
C1_SUB = "/c1full"
FRESH_PAIR = "fresh:RE_minus_BS"
STATED_GUESS = "Lambda inside the grid (10^2 to 10^5); D_E -0.5 to +0.1 m; RE - T9r aged part -1.0 to -1.6 m with the interval not clearing. Name E-LOWERS or UNRESOLVED (HYPOTHESIS, PREREG_RIDGEHEAD_E)"
NAMES = ("E-CLEARS", "E-LOWERS", "E-TRADES", "E-NO-EFFECT", "E-RAISES", "UNRESOLVED", "BLOCKED")
MEANING_TABLE = [
    {"primary": "E-CLEARS", "next": "a linear readout of own-code h, fitted where it drives, clears the 1.0 m bar against T9r with no training and the fresh drive non-inferior: the card adds it as a candidate zero-training head beside option 1, and option 1 (the mask arm) gets a higher floor to beat"},
    {"primary": "E-LOWERS", "next": "every-call fitting adds to RW but does not clear the bar: option 1 stays first with RE as its floor"},
    {"primary": "E-TRADES", "next": "the gain costs the fresh drive: RW stays the floor; both on the card with these numbers"},
    {"primary": "E-NO-EFFECT", "next": "fitting on every call adds nothing to RW: RW stays the floor and option 1 stays first"},
    {"primary": "E-RAISES", "next": "fitting on every call adds nothing to RW: RW stays the floor and option 1 stays first"},
    {"primary": "UNRESOLVED", "next": "both stay with these numbers; the next CPU step is a fit-seed replicate (other fold rng), not more windows"},
    {"primary": "BLOCKED", "next": "fix the failed control and re-read; no new training"}]
REQUIRED_CONTROLS = ("P0", "C1", "C2", "C3", "C4", "C5")


def sha256_file(p):
    return BR.sha256_file(p)


# ------------------------------------------------------------------ the names
def fresh_non_inferior(DF, F=F_CARD):
    """the fresh clause: D_F's (RE - BS, fresh part) interval upper end is below +F"""
    return bool(DF is not None and DF["ci95"][1] < F)


def bar_clears(DT, F=F_CARD, bar=BAR):
    """RE - T9r on the aged part: interval upper end below -bar, point <= -F, both seeds below 0 (rw_read.rw_minus_t9r's clears_bar)"""
    return bool(DT is not None and DT["ci95"][1] < -bar and DT["D"] <= -F and all(x < 0 for x in DT["per_seed_D"]))


def lowers_part(DE, F=F_CARD):
    return bool(DE["D"] <= -F and DE["ci95"][1] < 0 and all(x < 0 for x in DE["per_seed_D"]))


def name_of(DE, DF, DT, ok, F=F_CARD):
    """the prereg's table, in its row order: BLOCKED (a control fails or a primary is missing) / E-CLEARS / E-LOWERS / E-TRADES / E-NO-EFFECT / E-RAISES / UNRESOLVED"""
    if not ok or DE is None or DF is None or DT is None:
        return "BLOCKED"
    lo, hi = DE["ci95"]
    ni, bar = fresh_non_inferior(DF, F), bar_clears(DT, F)
    low = lowers_part(DE, F)
    if bar and ni:
        return "E-CLEARS"
    if low and ni:
        return "E-LOWERS"
    if (bar or low) and not ni:
        return "E-TRADES"
    if lo > -F and hi < F:
        return "E-NO-EFFECT"
    if DE["D"] >= F and lo > 0 and all(x > 0 for x in DE["per_seed_D"]):
        return "E-RAISES"
    return "UNRESOLVED"


def controls_ok(ctl):
    return bool(all(k in ctl and isinstance(ctl[k], dict) and ctl[k].get("pass") is True for k in REQUIRED_CONTROLS))


def meaning_of(name):
    return [r["next"] for r in MEANING_TABLE if r["primary"] == name]


# ------------------------------------------------------------------ controls
def p0(prereg=None, sha_file=None, frozen=None):
    """P0: the prereg's sha256 equals the first token of PREREG_RIDGEHEAD_E.sha256 AND the value frozen in this script"""
    prereg, sha_file, frozen = prereg or PREREG_FILE, sha_file or PREREG_SHA_FILE, PREREG_SHA if frozen is None else frozen
    try:
        h = sha256_file(prereg)
        filed = open(sha_file, encoding="utf-8").read().split()[0].lower()
    except (OSError, IndexError):
        return {"pass": False, "problem": "prereg or its sha256 file unreadable"}
    return {"pass": bool(h == filed == frozen), "found": h, "sha_file_value": filed, "frozen_in_script": frozen}


def dump_dir(root, kind, age, k):
    fs = glob.glob(f"{root}/{RR.run_key(kind, age, k)}/dump_*")
    return fs[0] if len(fs) == 1 else None


def c1_identity(c1_root=None, bs_t1=None, k=0, n_clips=RR.N_EP, smoke=0, roll_file=None, roll_sha=None, n_win=None):
    """C1: (a) rw_roll.py's sha256 equals the pinned value (the RE rollouts run its child unchanged); (b) the new every-call hook was exercised in the identity run, which reproduces BS's banked aged dumps over the FULL aged grid of seed 0
    (141 clips, the banked batches), every array, max abs diff 0.0, and its re_calls.npz is complete (windows x n_ticks rows, n_bad 0)"""
    c1_root, bs_t1 = c1_root or OUT + C1_SUB, bs_t1 or RR.BS_T1
    roll_file, roll_sha, n_win = roll_file or RR.__file__, roll_sha or ER.RW_ROLL_SHA, n_win or N_WIN
    sha_ok = sha256_file(roll_file) == roll_sha
    d = dump_dir(c1_root, KIND, "aged", k)
    b = dump_dir(bs_t1, "BS", "aged", k)
    run = f"{c1_root}/{RR.run_key(KIND, 'aged', k)}"
    side = f"{run}/RW_READOUT.json"
    if d is None or b is None or not os.path.isfile(side):
        return {"pass": False, "rw_roll_sha_ok": sha_ok, "problem": f"identity dump {d} / banked dump {b} / sidecar {side} missing"}
    sc = json.load(open(side, encoding="utf-8"))
    names = sorted(os.path.basename(f) for f in glob.glob(d + "/ep*.npz"))
    cmp_ = RHR.compare_dump_dirs(d, b, names)
    try:
        c = np.load(run + "/re_calls.npz")
        calls_ok = bool(len(c["ci"]) == n_win * int(c["n_ticks"]) and int(c["n_bad"]) == 0 and str(c["mode"]) == "identity")
    except (OSError, KeyError, ValueError):
        calls_ok = False
    ok = bool(sha_ok and calls_ok and sc.get("mode") == "identity" and sc.get("smoke_clips") == smoke and len(names) == n_clips and not cmp_["problems"] and cmp_["max_abs_diff"] == 0.0 and cmp_["n_arrays"] > 0)
    return {"pass": ok, "rw_roll_sha_ok": sha_ok, "every_call_record_complete": calls_ok, "sidecar_mode": sc.get("mode"), "smoke_clips": sc.get("smoke_clips"), "seed": k, **cmp_, "identity_dump": d, "banked_dump": b, "form": "C1 full aged grid"}


def c2_first_call(t1=None, out=None, replay=None, tol=C2_TOL, n_win=None, n_win_fresh=None):
    """C2: for every eval window of both seeds, aged AND fresh, the dv_hat the rollout used at the first scored call equals r'''_K(h) recomputed from the recorded h, max abs <= 1e-4 m/s; the rows are exactly the dump's windows; the readout
    file's sha256 equals the sidecar's and the fit log's.  Aged: the dv target equals the replay record."""
    t1, out, replay = t1 or OUT_T1, out or OUT, replay or REPLAY
    n_win, n_win_fresh = n_win or N_WIN, n_win_fresh or N_WIN_FRESH
    rows, ok = {}, True
    for age, want in (("aged", n_win), ("fresh", n_win_fresh)):
        for k in (0, 1):
            try:
                rd = f"{t1}/{RR.run_key(KIND, age, k)}"
                fc = np.load(f"{rd}/rw_first_call.npz")
                z = np.load(f"{out}/readout_s{k}.npz")
                sd = json.load(open(f"{rd}/RW_READOUT.json", encoding="utf-8"))
                fit = json.load(open(f"{out}/fit_s{k}.json", encoding="utf-8"))
                sha = sha256_file(f"{out}/readout_s{k}.npz")
                off = ((fc["h"].astype(np.float64) - z["mu"]) / z["sd"]) @ z["w"] + float(z["b"])
                diff = float(np.abs(off - fc["dv_hat"]).max()) if off.size else float("inf")
                keys = {(int(c), int(t)) for c, t in zip(fc["ci"], fc["t0"])}
                dk = set(SP.keyed(SP.load_run(KIND, age, k)))
                r = {"max_abs_dv_hat_minus_offline": diff, "n_rows": int(len(fc["ci"])), "rows_equal_dump_windows": keys == dk, "n_bad": int(fc["n_bad"]), "mode": str(fc["mode"]), "readout_sha256": sha,
                     "sidecar_sha256": sd.get("readout_sha256"), "fit_log_sha256": fit.get("readout_sha256")}
                dv_ok = True
                if age == "aged":
                    rec = np.load(f"{replay}/REC_RW_s{k}.npz", allow_pickle=True)
                    rk = {(int(c), int(t)): float(d) for c, t, d in zip(rec["ci"], rec["t0"], rec["dv"])}
                    dv_ok = keys == set(rk) and all(abs(rk[(int(c), int(t))] - float(d)) <= 1e-9 for c, t, d in zip(fc["ci"], fc["t0"], fc["dv"]))
                    r["dv_target_equals_record"] = bool(dv_ok)
                r["PASS"] = bool(diff <= tol and r["n_rows"] == want and r["rows_equal_dump_windows"] and dv_ok and r["n_bad"] == 0 and r["mode"] == "readout" and sha == sd.get("readout_sha256") == fit.get("readout_sha256"))
            except Exception as e:  # noqa: BLE001
                r = {"PASS": False, "problem": repr(e)[:300]}
            rows[f"{age}_s{k}"] = r
            ok &= r["PASS"]
    return {"pass": bool(ok), "tol_m_per_s": tol, "runs": rows}


def c3_fit(out=None, fit_rows=None, n_win=None, selection=None, eval_grids=None, rw_fit_rows=None):
    """C3 recomputed from the files: training and eval clip sets disjoint, every target equals logged_v - own_v from the record (<= 1e-5, also against the record's own dv), both recordings by BS's own along_head, lambda from the grid and
    chosen on training folds only (the fit log names no eval file), a clip never split across folds, at least one training row per window of both grids (every window has all its ticks; row counts and keys of FIT_ROWS.json), the readout file
    and the calls files are the ones the fit log describes"""
    out, fit_rows = out or OUT, fit_rows or FIT_ROWS
    n_win = n_win or (FE.N_WIN_AGED, FE.N_WIN_FRESH)
    rows, ok = {}, True
    for k in (0, 1):
        try:
            txt = open(f"{out}/fit_s{k}.json", encoding="utf-8").read()
            fit = json.loads(txt)
            aged, fresh = FE.load_calls(fit["inputs"]["calls_file_aged"]), FE.load_calls(fit["inputs"]["calls_file_fresh"])
            st = FE.stack_rows(aged, fresh)
            c = FE.c3_numbers(st, aged, fresh, n_win, **({"selection": selection} if selection else {}), **({"eval_grids": eval_grids} if eval_grids else {}), rw_fit_rows=rw_fit_rows or FE.RW_FIT_ROWS, k=k)
            fo = FE.fold_of_rows(st)
            shared = all(len(set(fo[st["ci"] == c_])) == 1 for c_ in np.unique(st["ci"]))
            fr = json.load(open(fit_rows, encoding="utf-8"))[f"s{k}"]
            nt = aged["n_ticks"]
            keys_ok = bool(fr["aged"]["n"] == n_win[0] * nt and fr["fresh"]["n"] == n_win[1] * nt and fr["aged"]["n_windows"] == n_win[0] and fr["fresh"]["n_windows"] == n_win[1]
                           and fr["aged"]["sha256"] == fit["inputs"]["sha256"]["calls_aged"] and fr["fresh"]["sha256"] == fit["inputs"]["sha256"]["calls_fresh"])
            named = [n for n in FE.EVAL_NAMES if n in txt]
            sha = sha256_file(f"{out}/readout_s{k}.npz")
            r = {"disjoint": c["disjoint"], "shared": c["shared_clip_ids_with_eval"], "sign_max_abs": c["sign_max_abs_y_minus_logged_minus_own"], "sign_ok": c["sign_ok"], "sign_vs_recorded_dv": c["sign_vs_recorded_dv"],
                 "recordings_used_BS_own_head": c["recordings_used_BS_own_head"], "a_clip_is_never_split_across_folds": bool(shared), "every_window_has_a_row": c["every_window_has_a_row"], "fit_rows_ok": keys_ok,
                 "tick0_keys_equal_RW_fit_rows": c["tick0_keys_equal_RW_fit_rows"], "lambda": fit.get("lambda"), "lambda_in_grid": fit.get("lambda") in list(FE.LAMBDAS), "n_lambdas": len(fit.get("lambdas", [])),
                 "fit_log_names_eval_file": named, "eval_files_read_by_the_fit": fit.get("eval_files_read_by_the_fit"), "n_rows_by_form": fit.get("n_rows_by_form"), "readout_sha_equals_fit_log": sha == fit.get("readout_sha256"),
                 "calls_files_sha_equal_fit_log": bool(sha256_file(fit["inputs"]["calls_file_aged"]) == fit["inputs"]["sha256"]["calls_aged"] and sha256_file(fit["inputs"]["calls_file_fresh"]) == fit["inputs"]["sha256"]["calls_fresh"])}
            r["PASS"] = bool(r["disjoint"] and r["sign_ok"] and r["sign_vs_recorded_dv"] <= FE.SIGN_TOL and r["recordings_used_BS_own_head"] and r["a_clip_is_never_split_across_folds"] and r["every_window_has_a_row"] and r["fit_rows_ok"]
                             and r["tick0_keys_equal_RW_fit_rows"] is not False and r["lambda_in_grid"] and r["n_lambdas"] == 9 and not named and r["eval_files_read_by_the_fit"] == []
                             and r["n_rows_by_form"] == {"aged": n_win[0] * nt, "fresh": n_win[1] * nt} and r["readout_sha_equals_fit_log"] and r["calls_files_sha_equal_fit_log"])
        except Exception as e:  # noqa: BLE001
            r = {"PASS": False, "problem": repr(e)[:300]}
        rows[f"s{k}"] = r
        ok &= r["PASS"]
    return {"pass": bool(ok), "seeds": rows}


def c4_keys():
    """C4: RE's window keys (aged and fresh, both seeds) equal BS's AND RW's"""
    rows, ok = {}, True
    for age in ("aged", "fresh"):
        for k in (0, 1):
            try:
                a, c, r0 = BR.window_keys(KIND, age, k), BR.window_keys(CTL, age, k), BR.window_keys(PRIM, age, k)
                r = {"n_arm": len(a), "n_BS": len(c), "n_RW": len(r0), "equal_to_BS": a == c, "equal_to_RW": a == r0, "equal": a == c and a == r0, "n_only_arm": len(a - c), "n_only_BS": len(c - a)}
            except Exception as e:  # noqa: BLE001
                r = {"equal": False, "problem": repr(e)[:200]}
            rows[f"{age}_s{k}"] = r
            ok &= bool(r["equal"])
    return {"pass": bool(ok), "primary": rows}


def c5_argv():
    r = RR.c5_from_disk(OUT_T1, RR.BS_T1)
    r.setdefault("pass", False)
    return r


# ------------------------------------------------------------------ primary and beside
def register_kind():
    SP.DUMP_ROOT[KIND], SP.REC[KIND] = OUT_T1, [f"{REPLAY}/REC_RW_s{k}.npz" for k in (0, 1)]
    SP.DUMP_ROOT[PRIM], SP.REC[PRIM] = RW_T1, [f"{RW_REPLAY}/REC_RW_s{k}.npz" for k in (0, 1)]


def primary(blk_fn=None):
    """-> (D_E, D_F, D_T, blocks RE / RW / BS / T9r); every delta from the SAME blocks, pairing and bootstrap (B 2000, rng 0).  D_T = RE - T9r on the aged part"""
    blk_fn = blk_fn or BR.blk
    bE, bW, bS, bT = ([blk_fn(kd, k) for k in (0, 1)] for kd in (KIND, PRIM, CTL, "T9r"))
    return BR.delta(bE, bW, "ra"), BR.delta(bE, bS, "fa"), BR.delta(bE, bT, "ra"), (bE, bW, bS, bT)


def _fin(x):
    x = float(x)
    return x if np.isfinite(x) else None


def readout_on_eval(t1=None, out=None):
    """beside: the readout on the eval first scored calls, aged and fresh apart, vs y = -dv: slope g = (h . y) / (y . y), Pearson, smooth-L1 skill, mean dv_hat; the fit: lambda, out-of-fold skill by lambda, b, row counts per form
    (on the fresh form y is 0.0 at every first call by construction: g, Pearson, skill are then None)"""
    t1, out = t1 or OUT_T1, out or OUT
    res = {}
    sl1 = lambda x: np.where(np.abs(x) < 1, 0.5 * x * x, np.abs(x) - 0.5)  # noqa: E731
    for k in (0, 1):
        try:
            fit = json.load(open(f"{out}/fit_s{k}.json", encoding="utf-8"))
            r = {"lambda": fit.get("lambda"), "lambdas": fit.get("lambdas"), "oof_skill_by_lambda": fit.get("oof_skill_by_lambda"), "b": fit.get("b"), "train_oof_skill": fit.get("oof_skill_chosen"),
                 "train_fold_skills": fit.get("fold_skills_at_chosen_lambda"), "n_rows_by_form": fit.get("n_rows_by_form"), "train_in_sample_by_form": fit.get("in_sample_by_form")}
            for age in ("aged", "fresh"):
                fc = np.load(f"{t1}/{RR.run_key(KIND, age, k)}/rw_first_call.npz")
                y, h = -fc["dv"].astype(np.float64), fc["dv_hat"].astype(np.float64)
                yy = float((y * y).sum())
                r[age] = {"n": int(y.size), "g": _fin((h * y).sum() / yy) if yy > 0 else None, "pearson": _fin(np.corrcoef(h, y)[0, 1]) if h.std() > 0 and y.std() > 0 else None,
                          "skill": _fin(1 - sl1(h - y).mean() / sl1(y).mean()) if sl1(y).mean() > 0 else None, "median_abs_dv_hat": float(np.median(np.abs(h))), "median_abs_dv": float(np.median(np.abs(y))),
                          "mean_dv_hat": float(h.mean()), "mean_y": float(y.mean())}
            res[f"s{k}"] = r
        except Exception as e:  # noqa: BLE001
            res[f"s{k}"] = {"error": repr(e)[:300]}
    return res


def vs_t9r(bE, bT, bS):
    """beside: RE - T9r on the aged part (`ra`) and on the aged along excess (`ex_a`) against the 1.0 m bar; the additivity residual against RE - BS + BS - T9r"""
    out = {}
    for fam in ("ra", "ex_a"):
        D = BR.delta(bE, bT, fam)
        DS = BR.delta(bS, bT, fam)
        DR = BR.delta(bE, bS, fam)
        out[fam] = {"D_RT": D, "D_BS_T9r": DS, "D_RE_BS": DR, "additivity_residual_m": float(D["D"] - (DR["D"] + DS["D"])), "bar_m": BAR, "F_card_m": F_CARD, "clears_bar": bar_clears(D)}
    out["note"] = "names nothing except through the bar clause of the primary (`ra`)"
    return out


def _try(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:400]}


def read_all(save=True, out_file=None, families_file=None):
    out_file = out_file or HERE + "/RESULT_RE.json"
    t0 = time.time()
    register_kind()
    res = {"tier": "T1-kin/hb0.2, aged P30 grid_p30 + fresh RR50E1, readout K, CPU, logged frames; no T2 claim", "prereg": PREREG_FILE, "bar_m": BAR, "F_card_m": F_CARD,
           "estimator": "episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled; episode question only (H-ESTIM-SEED-1)", "evidence_class": "MEASURED, re_read.py",
           "stated_guess_before_data": STATED_GUESS}
    ctl = {"P0": p0(), "C1": _try(c1_identity), "C2": _try(c2_first_call), "C3": _try(c3_fit), "C4": _try(c4_keys), "C5": _try(c5_argv)}
    for v in ctl.values():
        v.setdefault("pass", False)
    ok = controls_ok(ctl)
    res["controls"], res["controls_all_pass"] = ctl, bool(ok)
    try:
        DE, DF, DT, (bE, bW, bS, bT) = primary()
    except Exception as e:  # noqa: BLE001
        res.update({"name": "BLOCKED", "primary_error": repr(e)[:500], "meaning_committed": MEANING_TABLE})
        if save:
            json.dump(res, open(out_file, "w", encoding="utf-8"), indent=1)
        return res, 2
    res["D_E"], res["D_F"], res["D_T"] = DE, DF, DT
    res["fresh_non_inferior"], res["bar_clears"], res["d_e_lowers_part"] = fresh_non_inferior(DF), bar_clears(DT), lowers_part(DE)
    res["name"] = name_of(DE, DF, DT, ok, F_CARD)
    res["meaning_committed"] = MEANING_TABLE
    res["meaning_of_this_name"] = meaning_of(res["name"])
    if save:
        json.dump(res, open(out_file, "w", encoding="utf-8"), indent=1)          # primary banked before the beside block
    bs = {"note": "names nothing; a failure here is recorded and never blocks the name"}
    bs["RE_minus_BS_aged_part"] = _try(lambda: BR.delta(bE, bS, "ra"))
    bs["RE_minus_BS_fresh_part"] = DF
    bs["RE_minus_BS_aged_along_excess"] = _try(lambda: BR.delta(bE, bS, "ex_a"))
    bs["RE_minus_T9r"] = _try(lambda: vs_t9r(bE, bT, bS))
    bs["RE_minus_RW_aged_along_excess"] = _try(lambda: BR.delta(bE, bW, "ex_a"))
    bs["fit_and_readout_on_eval_first_calls"] = readout_on_eval()
    ff = families_file or HERE + "/RE_BESIDE_FAMILIES.json"
    try:
        bs["four_families_RE_minus_BS_and_RE_minus_RW"] = json.load(open(ff, encoding="utf-8"))
    except (OSError, ValueError) as e:
        bs["four_families_RE_minus_BS_and_RE_minus_RW"] = {"error": repr(e)}
    BR.FRESH_PAIR = FRESH_PAIR
    fam = bs["four_families_RE_minus_BS_and_RE_minus_RW"]
    res["fresh_guard"] = _try(lambda: BR.fresh_guard(fam if isinstance(fam, dict) else None))
    res["beside_names_nothing"] = bs
    res["wall_s"] = round(time.time() - t0, 1)
    if save:
        json.dump(res, open(out_file, "w", encoding="utf-8"), indent=1)
    return res, (0 if ok else 2)


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if "--c1-only" in a:
        register_kind()
        c1 = c1_identity()
        json.dump(c1, open(HERE + "/C1_RE.json", "w", encoding="utf-8"), indent=1)
        print("C1", c1["pass"], c1.get("max_abs_diff"), "n_files", c1.get("n_files"))
        return 0 if c1["pass"] else 2
    res, rc = read_all()
    print(json.dumps({"name": res.get("name"), "controls": {c: v.get("pass") for c, v in res.get("controls", {}).items()}, "D_E": res.get("D_E"), "D_F": res.get("D_F"), "D_T": res.get("D_T")}, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
