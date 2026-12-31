"""rw_read.py -- PREREG_RIDGEHEAD_W.md (H-ST-RH-2: RW = BS_sK's checkpoint with the readout r'_K(h), fitted on aged AND fresh first calls of the 141 training clips, in place of along_head(h); control = BS's banked rollouts, REUSED).  CPU only.
Port of ridgehead/rh_read.py (its compare_dump_dirs is IMPORTED; the rest is rewritten for the RW names); blocks / pairing / bootstrap are IMPORTED from bsr/bs_read.py (BR.blk, BR.delta, SP.boot_mean); the folder kind is `RGW`.
usage: python -I -X utf8 rw_read.py [--c1-only]         (rc 0 read done, 1 error, 2 a control failed: name BLOCKED)
PRIMARY  D_A = mean over (seed, window) of REL_along_aged_w(RW) - REL_along_aged_w(BS)   (family `ra` of statepart2.decompose over knots 10-29, own-pose reference), aged P30, readout K, paired by (seed, window) over windows valid in both,
         seeds pooled; episode-cluster bootstrap over the 141 episodes, B 2000, rng 0, 95 % percentile.  Seed floor F = 0.248 m.
FRESH CLAUSE  D_F = the same for F_along_fresh (family `fa`).  The fresh drive is NON-INFERIOR when D_F's interval upper end is below +F.
NAMES: W-LOWERS D_A <= -F AND interval hi < 0 AND both seeds' D_A < 0 AND fresh non-inferior | W-TRADES the D_A part of W-LOWERS holds and the fresh drive is not non-inferior | W-NO-EFFECT the whole D_A interval inside +/-F
       | W-RAISES D_A >= +F AND interval lo > 0 AND both seeds' D_A > 0 | UNRESOLVED otherwise | BLOCKED (a control failed or a primary is not computable).
CONTROLS: P0 prereg sha256 | C1 identity over the FULL aged grid of seed 0 (141 clips, the banked batches), max abs diff 0.0 against BS's banked dumps | C2 the dv_hat the rollout used at the first scored call of every eval window, aged AND fresh,
equals r'_K(h) recomputed from the recorded h to 1e-4 m/s (both seeds) | C3 fit hygiene (disjoint clip sets, sign <= 1e-5 on both forms, fresh recording by BS's own head, lambda on training folds only, no eval file in the fit log, both forms of a clip in one fold)
| C4 RW's window keys equal BS's (aged and fresh, both seeds) | C5 RW's argv equals BS's except --tag and the paths.  A missing control = fail.
BESIDE (names nothing): H-ST-RH-1's primary (D_A - D_F = the aged along excess), four families RW - BS aged / fresh (rw_engine.py), fresh guard, RW - T9r on the aged part and on the excess against the 1.0 m bar, the readout on the eval first calls
per form (g, Pearson, skill, r, mean dv_hat), b' and the training-fold skill per seed.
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
for _p in (HERE, NR + "/ridgehead", NR + "/bsr", NR + "/statepart", NR + "/statepart2", NR + "/statepart4"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import bs_read as BR  # noqa: E402
import fit_rw as FW  # noqa: E402
import rh_read as RHR  # noqa: E402  (only compare_dump_dirs is used)
import rw_roll as RR  # noqa: E402

SP, FIT = BR.SP, FW.FIT
KIND, CTL = RR.KIND, "BS"
PREREG_FILE, PREREG_SHA_FILE = HERE + "/PREREG_RIDGEHEAD_W.md", HERE + "/PREREG_RIDGEHEAD_W.sha256"
PREREG_SHA = "6ebcd450db078737f83256c762796a0d312e7a897696bad14438f9a9cff9cb14"
F_CARD, BAR, B_BOOT = BR.F_CARD, BR.BAR, BR.B_BOOT
OUT_T1, REPLAY, OUT = RR.OUT_T1, RR.REPLAY, HERE + "/out"
FIT_ROWS = HERE + "/FIT_ROWS.json"
C2_TOL, N_WIN, N_WIN_FRESH = 1e-4, RR.N_WIN_AGED, RR.N_WIN_FRESH
C1_SUB = "/c1full"                                          # under OUT
EVAL_NAMES = FW.EVAL_NAMES
FRESH_PAIR = "fresh:RW_minus_BS"
FAMILIES_FILE = None
STATED_GUESS = "|b'| <= 0.3 m/s. Readout skill on eval aged first calls -0.05 to +0.05. D_A -0.3 to +0.3 m; D_F -0.1 to +0.4 m. Name W-NO-EFFECT or UNRESOLVED (HYPOTHESIS, PREREG_RIDGEHEAD_W)"
MEANING_TABLE = [
    {"primary": "W-LOWERS", "next": "a readout fitted where it drives lowers the aged along error with the fresh drive non-inferior, with no training: the supervision mask (card option 1) has a measured floor and goes to the PI first; if RW - T9r on the aged part also clears the 1.0 m bar, the card adds the readout itself as a candidate head"},
    {"primary": "W-TRADES", "next": "the aged gain comes with a fresh loss, so the readout acts partly as an offset: option 1 gets no floor from it; both options stay on the card with these numbers; the next CPU step is a readout fitted on every scored call, not first calls only"},
    {"primary": "W-NO-EFFECT", "next": "a linear readout of own-code h, fitted on training clips where it drives, does not lower the aged along error: the zero-training proxy gives option 1 no floor; the card moves the gap-carrying input (option 2) first, and option 1 keeps only its own argument (a head trained where it drives)"},
    {"primary": "W-RAISES", "next": "a linear readout of own-code h, fitted on training clips where it drives, does not lower the aged along error: the zero-training proxy gives option 1 no floor; the card moves the gap-carrying input (option 2) first, and option 1 keeps only its own argument (a head trained where it drives)"},
    {"primary": "UNRESOLVED", "next": "both stay on the card with these numbers; the next CPU step is a seed replicate of the fit (other fold rng), not more windows"},
    {"primary": "BLOCKED", "next": "fix the failed control and re-read; no new training"}]


def sha256_file(p):
    return BR.sha256_file(p)


# ------------------------------------------------------------------ the names
def fresh_non_inferior(DF, F=F_CARD):
    """the fresh clause: D_F's interval upper end is below +F"""
    return bool(DF is not None and DF["ci95"][1] < F)


def name_of(DA, DF, ok, F=F_CARD):
    """the prereg's table: BLOCKED (a control fails, or a primary is missing) / W-LOWERS / W-TRADES / W-RAISES / W-NO-EFFECT / UNRESOLVED"""
    if not ok or DA is None or DF is None:
        return "BLOCKED"
    lo, hi = DA["ci95"]
    per = DA["per_seed_D"]
    lowers_a = bool(DA["D"] <= -F and hi < 0 and all(x < 0 for x in per))
    if lowers_a and fresh_non_inferior(DF, F):
        return "W-LOWERS"
    if lowers_a:
        return "W-TRADES"
    if DA["D"] >= F and lo > 0 and all(x > 0 for x in per):
        return "W-RAISES"
    if lo > -F and hi < F:
        return "W-NO-EFFECT"
    return "UNRESOLVED"


REQUIRED_CONTROLS = ("P0", "C1", "C2", "C3", "C4", "C5")


def controls_ok(ctl):
    return bool(all(k in ctl and isinstance(ctl[k], dict) and ctl[k].get("pass") is True for k in REQUIRED_CONTROLS))


def meaning_of(name):
    return [r["next"] for r in MEANING_TABLE if r["primary"] == name]


# ------------------------------------------------------------------ controls
def p0(prereg=None, sha_file=None, frozen=None):
    """P0: the prereg's sha256 equals the first token of PREREG_RIDGEHEAD_W.sha256 AND the value frozen in this script"""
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


def c1_identity(c1_root=None, bs_t1=None, k=0, n_clips=RR.N_EP, smoke=0):
    """C1: the identity run of seed 0 (RW's code path, BS's own along_head at the swap point) over the FULL aged grid (all 141 clips, the banked batches) against BS's banked aged dumps, every array, max abs diff 0.0"""
    c1_root, bs_t1 = c1_root or OUT + C1_SUB, bs_t1 or RR.BS_T1
    d = dump_dir(c1_root, KIND, "aged", k)
    b = dump_dir(bs_t1, "BS", "aged", k)
    side = f"{c1_root}/{RR.run_key(KIND, 'aged', k)}/RW_READOUT.json"
    if d is None or b is None or not os.path.isfile(side):
        return {"pass": False, "problem": f"identity dump {d} / banked dump {b} / sidecar {side} missing"}
    sc = json.load(open(side, encoding="utf-8"))
    names = sorted(os.path.basename(f) for f in glob.glob(d + "/ep*.npz"))
    cmp_ = RHR.compare_dump_dirs(d, b, names)
    ok = bool(sc.get("mode") == "identity" and sc.get("smoke_clips") == smoke and len(names) == n_clips and not cmp_["problems"] and cmp_["max_abs_diff"] == 0.0 and cmp_["n_arrays"] > 0)
    return {"pass": ok, "sidecar_mode": sc.get("mode"), "smoke_clips": sc.get("smoke_clips"), "seed": k, **cmp_, "identity_dump": d, "banked_dump": b, "form": "C1 full aged grid"}


def c2_first_call(t1=None, out=None, replay=None, tol=C2_TOL, n_win=None, n_win_fresh=None):
    """C2: for every eval window of both seeds, aged AND fresh, the dv_hat the rollout used at the first scored call equals r'_K(h) recomputed from the recorded h, max abs <= 1e-4 m/s; the rows are exactly the dump's windows;
    the readout file's sha256 equals the sidecar's and the fit log's.  Aged: the dv target equals the replay record."""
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


def c3_fit(aged_dir=None, out=None, eval_grids=None, fit_rows=None, n_aged=None, n_fresh=None, selection=None):
    """C3 recomputed from the files: training and eval clip sets disjoint, the target's sign on BOTH forms (<= 1e-5), the fresh recording was BS's own head, lambda from the grid and chosen on training folds only (the fit log names no eval
    file), both forms of a clip in one fold, the row counts and keys of FIT_ROWS.json (the fresh t0s of a clip = 3..31 + its aged t0s), the readout file and h files are the ones the fit log describes"""
    aged_dir, out, fit_rows = aged_dir or FW.AGED_DIR, out or OUT, fit_rows or FIT_ROWS
    n_aged, n_fresh = n_aged or FW.N_AGED, n_fresh or FW.N_FRESH
    rows, ok = {}, True
    for k in (0, 1):
        try:
            txt = open(f"{out}/fit_s{k}.json", encoding="utf-8").read()
            fit = json.loads(txt)
            aged, fresh = FIT.load_rows(aged_dir, f"BS_s{k}"), FW.load_fresh(fit["inputs"]["h_file_fresh"])
            st = FW.stack_rows(aged, fresh)
            c = FW.c3_numbers(st, fresh, **({"selection": selection} if selection else {}), **({"eval_grids": eval_grids} if eval_grids else {}))
            fo = FW.fold_of_rows(st)
            shared_fold = all(len(set(fo[st["ci"] == c_])) == 1 for c_ in np.unique(st["ci"]))
            fr = json.load(open(fit_rows, encoding="utf-8"))[f"s{k}"]
            early = set(range(3, 32, 4))
            ag, fk = {}, {}
            for ci, t in fr["aged"]["keys"]:
                ag.setdefault(ci, set()).add(t)
            for ci, t in fr["fresh"]["keys"]:
                fk.setdefault(ci, set()).add(t)
            keys_ok = bool(set(ag) == set(fk) and all(fk[c_] == early | ag[c_] for c_ in ag) and fr["aged"]["n"] == n_aged and fr["fresh"]["n"] == n_fresh)
            named = [n for n in EVAL_NAMES if n in txt]
            sha = sha256_file(f"{out}/readout_s{k}.npz")
            r = {"disjoint": c["disjoint"], "shared": c["shared_clip_ids_with_eval"], "sign_max_abs": c["sign_max_abs_y_minus_logged_minus_own"], "sign_ok": c["sign_ok"], "fresh_recording_used_BS_own_head": c["fresh_recording_used_BS_own_head"],
                 "both_forms_share_a_fold": bool(shared_fold), "fit_rows_keys_ok": keys_ok, "lambda": fit.get("lambda"), "lambda_in_grid": fit.get("lambda") in list(FIT.LAMBDAS), "fit_log_names_eval_file": named,
                 "eval_files_read_by_the_fit": fit.get("eval_files_read_by_the_fit"), "n_rows_by_form": fit.get("n_rows_by_form"), "readout_sha_equals_fit_log": sha == fit.get("readout_sha256"),
                 "h_files_sha_equal_fit_log": bool(sha256_file(aged["files"]["h"]) == fit["inputs"]["sha256"]["h_aged"] and sha256_file(fit["inputs"]["h_file_fresh"]) == fit["inputs"]["sha256"]["h_fresh"])}
            r["PASS"] = bool(r["disjoint"] and r["sign_ok"] and r["fresh_recording_used_BS_own_head"] and r["both_forms_share_a_fold"] and r["fit_rows_keys_ok"] and r["lambda_in_grid"] and not named
                             and r["eval_files_read_by_the_fit"] == [] and r["n_rows_by_form"] == {"aged": n_aged, "fresh": n_fresh} and r["readout_sha_equals_fit_log"] and r["h_files_sha_equal_fit_log"])
        except Exception as e:  # noqa: BLE001
            r = {"PASS": False, "problem": repr(e)[:300]}
        rows[f"s{k}"] = r
        ok &= r["PASS"]
    return {"pass": bool(ok), "seeds": rows}


def c4_keys():
    return BR.c4_keys(arm_kind=KIND, ctl_kind=CTL, ref_kind=CTL, blind=False)


def c5_argv():
    r = RR.c5_from_disk(OUT_T1, RR.BS_T1)
    r.setdefault("pass", False)
    return r


# ------------------------------------------------------------------ primary and beside
def register_kind():
    SP.DUMP_ROOT[KIND] = OUT_T1
    SP.REC[KIND] = [f"{REPLAY}/REC_RW_s{k}.npz" for k in (0, 1)]


def primary(arm_kind=None, ctl_kind=None, blk_fn=None):
    """-> (D_A, D_F, arm blocks, control blocks); both from the SAME blocks, pairing and bootstrap (B 2000, rng 0)"""
    arm_kind, ctl_kind, blk_fn = arm_kind or KIND, ctl_kind or CTL, blk_fn or BR.blk
    bA, bC = [blk_fn(arm_kind, k) for k in (0, 1)], [blk_fn(ctl_kind, k) for k in (0, 1)]
    return BR.delta(bA, bC, "ra"), BR.delta(bA, bC, "fa"), bA, bC


def _fin(x):
    x = float(x)
    return x if np.isfinite(x) else None


def readout_on_eval(t1=None, out=None):
    """beside: the readout on the eval first scored calls, aged and fresh apart, vs y = -dv: slope g = (h . y) / (y . y), Pearson, smooth-L1 skill, r = median |dv_hat| / median |dv|, mean dv_hat; b' and the training-fold skill.
    (On the fresh form y is 0.0 at every row by construction: g, Pearson, skill and r are then None, the mean dv_hat is the number that carries.)"""
    t1, out = t1 or OUT_T1, out or OUT
    res = {}
    sl1 = lambda x: np.where(np.abs(x) < 1, 0.5 * x * x, np.abs(x) - 0.5)  # noqa: E731
    for k in (0, 1):
        try:
            fit = json.load(open(f"{out}/fit_s{k}.json", encoding="utf-8"))
            r = {"b_prime": fit.get("b"), "lambda": fit.get("lambda"), "train_oof_skill": fit.get("oof_skill_chosen"), "train_fold_skills": fit.get("fold_skills_at_chosen_lambda"), "train_in_sample_by_form": fit.get("in_sample_by_form")}
            for age in ("aged", "fresh"):
                fc = np.load(f"{t1}/{RR.run_key(KIND, age, k)}/rw_first_call.npz")
                y, h = -fc["dv"].astype(np.float64), fc["dv_hat"].astype(np.float64)
                yy = float((y * y).sum())
                r[age] = {"n": int(y.size), "g": _fin((h * y).sum() / yy) if yy > 0 else None, "pearson": _fin(np.corrcoef(h, y)[0, 1]) if h.std() > 0 and y.std() > 0 else None,
                          "skill": _fin(1 - sl1(h - y).mean() / sl1(y).mean()) if sl1(y).mean() > 0 else None, "r": _fin(BR.ratio_of(float(np.median(np.abs(h))), y)) if yy > 0 else None,
                          "median_abs_dv_hat": float(np.median(np.abs(h))), "median_abs_dv": float(np.median(np.abs(y))), "mean_dv_hat": float(h.mean()), "mean_y": float(y.mean())}
            res[f"s{k}"] = r
        except Exception as e:  # noqa: BLE001
            res[f"s{k}"] = {"error": repr(e)[:300]}
    return res


def rw_minus_t9r(bA=None, bB=None):
    """beside: RW - T9r on the aged part (`ra`) and on the aged along excess (`ex_a`), the latter against the 1.0 m bar of PREREG_L2_BS (= D(RW-BS) + D(BS-T9r), paired); reports the additivity residual"""
    bA = bA or [BR.blk(KIND, k) for k in (0, 1)]
    bT = [BR.blk("T9r", k) for k in (0, 1)]
    bB = bB or [BR.blk(CTL, k) for k in (0, 1)]
    out = {}
    for fam in ("ra", "ex_a"):
        D = BR.delta(bA, bT, fam)
        DS = BR.delta(bB, bT, fam)
        DR = BR.delta(bA, bB, fam)
        out[fam] = {"D_RT": D, "D_BS_T9r": DS, "D_RW_BS": DR, "additivity_residual_m": float(D["D"] - (DR["D"] + DS["D"])), "bar_m": BAR, "F_card_m": F_CARD,
                    "clears_bar": bool(D["ci95"][1] < -BAR and D["D"] < -F_CARD and all(x < 0 for x in D["per_seed_D"]))}
    out["note"] = "names nothing; the paired windows of RW-T9r are the windows valid in both, so the additivity residual is not exactly 0 where validity differs"
    return out


def _try(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:400]}


def read_all(save=True, out_file=None):
    out_file = out_file or HERE + "/RESULT_RW.json"
    t0 = time.time()
    register_kind()
    res = {"tier": "T1-kin/hb0.2, aged P30 grid_p30 + fresh RR50E1, readout K, CPU, logged frames; no T2 claim", "prereg": PREREG_FILE, "bar_m": BAR, "F_card_m": F_CARD,
           "estimator": "episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled; episode question only (H-ESTIM-SEED-1)", "evidence_class": "MEASURED, rw_read.py",
           "stated_guess_before_data": STATED_GUESS}
    ctl = {"P0": p0(), "C1": _try(c1_identity), "C2": _try(c2_first_call), "C3": _try(c3_fit), "C4": _try(c4_keys), "C5": _try(c5_argv)}
    for v in ctl.values():
        v.setdefault("pass", False)
    ok = controls_ok(ctl)
    res["controls"], res["controls_all_pass"] = ctl, bool(ok)
    try:
        DA, DF, bA, bC = primary()
        ctl["C4"]["share_beside"] = {"RW": BR.c4_share(bA), "BS": BR.c4_share(bC), "n_aged_expected": BR.N_AGED}
    except Exception as e:  # noqa: BLE001
        res.update({"name": "BLOCKED", "primary_error": repr(e)[:500], "meaning_committed": MEANING_TABLE})
        if save:
            json.dump(res, open(out_file, "w", encoding="utf-8"), indent=1)
        return res, 2
    res["D_A"], res["D_F"] = DA, DF
    res["fresh_non_inferior"] = fresh_non_inferior(DF)
    res["name"] = name_of(DA, DF, ok, F_CARD)
    res["meaning_committed"] = MEANING_TABLE
    res["meaning_of_this_name"] = meaning_of(res["name"])
    if save:
        json.dump(res, open(out_file, "w", encoding="utf-8"), indent=1)          # primary banked before the beside block
    bs = {"note": "names nothing; a failure here is recorded and never blocks the name"}
    bs["H_ST_RH_1_primary_aged_along_excess_RW_minus_BS"] = _try(lambda: BR.delta(bA, bC, "ex_a"))
    bs["readout_on_eval_first_calls"] = readout_on_eval()
    bs["RW_minus_T9r"] = _try(lambda: rw_minus_t9r(bA, bC))
    try:
        bs["four_families_RW_minus_BS"] = json.load(open(FAMILIES_FILE or HERE + "/RW_BESIDE_FAMILIES.json", encoding="utf-8"))
    except (OSError, ValueError) as e:
        bs["four_families_RW_minus_BS"] = {"error": repr(e)}
    BR.FRESH_PAIR = FRESH_PAIR
    res["fresh_guard"] = _try(lambda: BR.fresh_guard(bs["four_families_RW_minus_BS"] if isinstance(bs.get("four_families_RW_minus_BS"), dict) else None))
    res["beside_names_nothing"] = bs
    res["wall_s"] = round(time.time() - t0, 1)
    if save:
        json.dump(res, open(out_file, "w", encoding="utf-8"), indent=1)
    return res, (0 if ok else 2)


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if "--c1-only" in a:
        c1 = c1_identity()
        json.dump(c1, open(HERE + "/C1_RW.json", "w", encoding="utf-8"), indent=1)
        print("C1", c1["pass"], c1.get("max_abs_diff"), "n_files", c1.get("n_files"))
        return 0 if c1["pass"] else 2
    res, rc = read_all()
    print(json.dumps({"name": res.get("name"), "controls": {c: v.get("pass") for c, v in res.get("controls", {}).items()}, "D_A": res.get("D_A"), "D_F": res.get("D_F")}, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
