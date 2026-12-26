"""rh_read.py -- PREREG_RIDGEHEAD.md (H-ST-RH-1: RH = BS_sK's checkpoint with the ridge readout r_K(h) in place of along_head(h); control = BS's banked rollouts, REUSED), implemented as written.  CPU only.
Port of next_recov/bsr/bs_read.py: its blocks / pairing / bootstrap are IMPORTED (bs_read.blk, delta, paired, SP.boot_mean, S2.decompose), not copied; the arm kind in the folders is `RGH` (lever 3 uses the kind name RH for another arm).
usage: python -I rh_read.py [--c1-only]         (rc 0 read done, 1 error, 2 a control failed: name BLOCKED)
PRIMARY  D_R = mean_w (along_excess_w(RH) - along_excess_w(BS)), aged P30, readout K, own-pose cells (statepart2.decompose over knots 10-29: REL_along_aged - F_along_fresh), paired by (seed, window), seeds pooled;
episode-cluster bootstrap over the 141 episodes, B 2000, rng 0, 95 % percentile.  Seed floor F = 0.248 m.
NAMES: R-LOWERS D_R <= -F AND interval hi < 0 AND both seeds' D < 0 | R-RAISES D_R >= +F AND interval lo > 0 AND both seeds' D > 0 | R-NO-EFFECT the whole interval inside +/-F | UNRESOLVED otherwise | BLOCKED (a control failed).
CONTROLS: P0 prereg sha256 (and the frozen value) | C1 identity: RH code path with BS's own along_head reproduces BS's banked aged dumps of seed 0, first 10 clips, max abs diff 0.0 (recomputed here from the dumps on disk)
| C2 the dv_hat the rollout used at the first scored call of every eval aged window equals r_K(h) recomputed offline from the recorded h to 1e-4 m/s (both seeds) | C3 fit hygiene (disjoint clip sets, sign <= 1e-5, lambda on training folds only,
no eval file named in the fit log) | C4 RH's window keys equal BS's (aged and fresh, both seeds) | C5 RH's argv equals BS's except --tag and the paths.  Missing control = fail.
BESIDE (names nothing): four families RH - BS aged / fresh (rh_engine.py), fresh guard, RH - T9r aged along excess against the 1.0 m bar (= D_R + D_S), the readout on the eval first calls (slope g, Pearson, skill, r), the training-fold skill.
Evidence class: MEASURED, this script (CPU, T1-kin/hb0.2 logged frames, no T2 claim); the interval answers the EPISODE question only (H-ESTIM-SEED-1)."""
import glob
import hashlib
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
sys.dont_write_bytecode = True
for _p in (HERE, NR + "/bsr", NR + "/statepart", NR + "/statepart2", NR + "/statepart4"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import bs_read as BR  # noqa: E402
import fit_rh as FIT  # noqa: E402
import rh_roll as RR  # noqa: E402

SP = BR.SP
KIND, CTL = RR.KIND, "BS"                                   # folder kind of RH; the control kind
PREREG_FILE, PREREG_SHA_FILE = HERE + "/PREREG_RIDGEHEAD.md", HERE + "/PREREG_RIDGEHEAD.sha256"
PREREG_SHA = "21805bcbd451c9c46fb1b84cbd4f2639451bd75adbf11ba2e461ff0888dfda3b"
F_CARD, BAR, B_BOOT = BR.F_CARD, BR.BAR, BR.B_BOOT
OUT_T1, REPLAY, OUT = RR.OUT_T1, RR.REPLAY, HERE + "/out"
C1_CLIPS, C2_TOL, N_WIN = 10, 1e-4, RR.N_WIN_AGED
# AMEND_A1_RIDGEHEAD.md (frozen 2026-12-18T14:16:23Z, before any RH rollout): C1-A1 = the identity run over the FULL aged grid of seed 0
# (out/c1full, the banked run's batches) reproduces all 141 banked dumps, max abs diff 0.0; C1 as written (10-clip smoke) is recorded beside.
A1_FILE, A1_SHA_FILE = HERE + "/AMEND_A1_RIDGEHEAD.md", HERE + "/AMEND_A1_RIDGEHEAD.sha256"
A1_SHA = "3c45c78c58d6913994663d1430bd13edee411be575a2aad757faadb514011b8a"
C1_A1_SUB = "/c1full"                                       # under OUT, looked up at call time
EVAL_NAMES = ("grid_p30", "eval_grid_windows", "read_inputs", "strat1")
BS_HEAD_R_QUOTED = [0.143, 0.036]                           # PREREG_RIDGEHEAD, Beside: BS's head, r per seed as quoted there
FRESH_PAIR = "fresh:RH_minus_BS"
FAMILIES_FILE = None
STATED_GUESS = "Readout on eval: g 0.08 to 0.20, r 0.15 to 0.40. D_R -0.4 to 0.0 m. Name UNRESOLVED or R-NO-EFFECT; fresh guard: no fresh cell separated worse (HYPOTHESIS, PREREG_RIDGEHEAD)"
MEANING_TABLE = [
    {"primary": "R-LOWERS", "next": "reading more of the gap from own-code h lowers the excess with no training: the supervision mask (card option 1) has a measured floor and goes to the PI first; if RH - T9r also clears the 1.0 m bar, the card adds the readout itself as a candidate head"},
    {"primary": "R-NO-EFFECT", "next": "reading more of the gap from h at this size does not lower the excess: the card moves the gap-carrying input (option 2) first, and the mask arm keeps only its own argument (a head trained where it drives)"},
    {"primary": "R-RAISES", "next": "reading more of the gap from h at this size does not lower the excess: the card moves the gap-carrying input (option 2) first, and the mask arm keeps only its own argument (a head trained where it drives)"},
    {"primary": "UNRESOLVED", "next": "both stay on the card, with these numbers; the next CPU step is a seed replicate of the fit (other fold rng), not more windows"},
    {"primary": "BLOCKED", "next": "fix the failed control and re-read; no new training"}]


def sha256_file(p):
    return BR.sha256_file(p)


# ------------------------------------------------------------------ the names
def name_of(D, ok, F=F_CARD):
    """the prereg's table: BLOCKED (a control fails) / R-LOWERS / R-RAISES / R-NO-EFFECT / UNRESOLVED"""
    if not ok:
        return "BLOCKED"
    lo, hi = D["ci95"]
    per = D["per_seed_D"]
    if D["D"] <= -F and hi < 0 and all(x < 0 for x in per):
        return "R-LOWERS"
    if D["D"] >= F and lo > 0 and all(x > 0 for x in per):
        return "R-RAISES"
    if lo > -F and hi < F:
        return "R-NO-EFFECT"
    return "UNRESOLVED"


REQUIRED_CONTROLS = ("P0", "C1", "C2", "C3", "C4", "C5")


def controls_ok(ctl):
    return bool(all(k in ctl and isinstance(ctl[k], dict) and ctl[k].get("pass") is True for k in REQUIRED_CONTROLS))


def meaning_of(name):
    return [r["next"] for r in MEANING_TABLE if r["primary"] == name]


# ------------------------------------------------------------------ controls
def p0(prereg=None, sha_file=None, frozen=None):
    """P0: the prereg's sha256 equals the first token of PREREG_RIDGEHEAD.sha256 AND the value frozen in this script"""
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


def compare_dump_dirs(a_dir, b_dir, names):
    """max abs difference over EVERY array of the named ep files; key sets and shapes must agree; NaN equal to NaN.  -> dict"""
    worst, probs, n_arr = 0.0, [], 0
    for nm in names:
        try:
            za, zb = np.load(f"{a_dir}/{nm}", allow_pickle=True), np.load(f"{b_dir}/{nm}", allow_pickle=True)
        except OSError as e:
            probs.append(f"{nm}: {e!r}"[:160])
            continue
        if set(za.files) != set(zb.files):
            probs.append(f"{nm}: key sets differ")
            continue
        for key in za.files:
            x, y = np.asarray(za[key]), np.asarray(zb[key])
            n_arr += 1
            if x.shape != y.shape:
                probs.append(f"{nm}:{key} shape {x.shape} vs {y.shape}")
                continue
            if x.dtype.kind in "fc":
                same_nan = np.isnan(x) == np.isnan(y)
                if not same_nan.all():
                    probs.append(f"{nm}:{key} NaN pattern differs")
                    continue
                d = np.abs(np.nan_to_num(x.astype(np.float64)) - np.nan_to_num(y.astype(np.float64)))
                worst = max(worst, float(d.max()) if d.size else 0.0)
            elif not np.array_equal(x, y):
                probs.append(f"{nm}:{key} differs (non-float)")
    return {"max_abs_diff": worst, "n_files": len(names), "n_arrays": n_arr, "problems": probs}


def c1_identity(c1_root=None, bs_t1=None, k=0, n_clips=C1_CLIPS, smoke=None):
    """C1 recomputed from the files: the identity run of seed 0 (RH code path, BS's own along_head at the swap point, first 10 clips, aged) against BS's banked aged dumps, every array, max abs diff 0.0.
    smoke: the sidecar's smoke_clips value required (default n_clips; 0 for the full-grid form of AMEND A1)"""
    smoke = n_clips if smoke is None else smoke
    c1_root, bs_t1 = c1_root or OUT + "/c1", bs_t1 or RR.BS_T1
    d = dump_dir(c1_root, KIND, "aged", k)
    b = dump_dir(bs_t1, "BS", "aged", k)
    side = f"{c1_root}/{RR.run_key(KIND, 'aged', k)}/RH_READOUT.json"
    if d is None or b is None or not os.path.isfile(side):
        return {"pass": False, "problem": f"identity dump {d} / banked dump {b} / sidecar {side} missing"}
    sc = json.load(open(side, encoding="utf-8"))
    names = sorted(os.path.basename(f) for f in glob.glob(d + "/ep*.npz"))
    cmp_ = compare_dump_dirs(d, b, names)
    ok = bool(sc.get("mode") == "identity" and sc.get("smoke_clips") == smoke and len(names) == n_clips and not cmp_["problems"] and cmp_["max_abs_diff"] == 0.0 and cmp_["n_arrays"] > 0)
    return {"pass": ok, "sidecar_mode": sc.get("mode"), "smoke_clips": sc.get("smoke_clips"), "seed": k, **cmp_, "identity_dump": d, "banked_dump": b}


def a1_sha_ok(a1=None, sha_file=None, frozen=None):
    """AMEND A1's sha256 equals its .sha256 file AND the value frozen in this script"""
    a1, sha_file, frozen = a1 or A1_FILE, sha_file or A1_SHA_FILE, A1_SHA if frozen is None else frozen
    try:
        h = sha256_file(a1)
        filed = open(sha_file, encoding="utf-8").read().split()[0].lower()
    except (OSError, IndexError):
        return False
    return h == filed == frozen


def c1_a1(c1_root=None, bs_t1=None, k=0):
    """C1-A1 (AMEND_A1_RIDGEHEAD): the identity run over the FULL aged grid of seed 0 (all 141 clips, the banked batches), every array, max abs diff 0.0; also requires A1's sha"""
    r = c1_identity(c1_root or OUT + C1_A1_SUB, bs_t1, k, n_clips=RR.N_EP, smoke=0)
    r["a1_sha_ok"] = a1_sha_ok()
    r["pass"] = bool(r.get("pass") and r["a1_sha_ok"])
    r["form"] = "C1-A1 full aged grid (AMEND_A1_RIDGEHEAD.md)"
    return r


def c2_first_call(t1=None, out=None, replay=None, tol=C2_TOL, n_win=None):
    """C2: for every eval aged window of both seeds, the dv_hat the rollout used at the first scored call equals r_K(h) recomputed from the recorded h, max abs <= 1e-4 m/s; the rows are exactly the aged dump's windows;
    the readout file's sha256 equals the sidecar's and the fit log's"""
    t1, out, replay, n_win = t1 or OUT_T1, out or OUT, replay or REPLAY, n_win or N_WIN
    rows, ok = {}, True
    for k in (0, 1):
        try:
            fc = np.load(f"{t1}/{RR.run_key(KIND, 'aged', k)}/rh_first_call.npz")
            z = np.load(f"{out}/readout_s{k}.npz")
            sd = json.load(open(f"{t1}/{RR.run_key(KIND, 'aged', k)}/RH_READOUT.json", encoding="utf-8"))
            fit = json.load(open(f"{out}/fit_s{k}.json", encoding="utf-8"))
            sha = sha256_file(f"{out}/readout_s{k}.npz")
            off = ((fc["h"].astype(np.float64) - z["mu"]) / z["sd"]) @ z["w"] + float(z["b"])
            diff = float(np.abs(off - fc["dv_hat"]).max()) if off.size else float("inf")
            keys = {(int(c), int(t)) for c, t in zip(fc["ci"], fc["t0"])}
            dk = set(SP.keyed(SP.load_run(KIND, "aged", k)))
            rec = np.load(f"{replay}/REC_RH_s{k}.npz", allow_pickle=True)
            rk = {(int(c), int(t)): float(d) for c, t, d in zip(rec["ci"], rec["t0"], rec["dv"])}
            dv_ok = keys == set(rk) and all(abs(rk[(int(c), int(t))] - float(d)) <= 1e-9 for c, t, d in zip(fc["ci"], fc["t0"], fc["dv"]))
            r = {"max_abs_dv_hat_minus_offline": diff, "n_rows": int(len(fc["ci"])), "rows_equal_dump_windows": keys == dk, "dv_target_equals_record": bool(dv_ok), "n_bad": int(fc["n_bad"]), "mode": str(fc["mode"]),
                 "readout_sha256": sha, "sidecar_sha256": sd.get("readout_sha256"), "fit_log_sha256": fit.get("readout_sha256")}
            r["PASS"] = bool(diff <= tol and r["n_rows"] == n_win and r["rows_equal_dump_windows"] and dv_ok and r["n_bad"] == 0 and r["mode"] == "readout" and sha == sd.get("readout_sha256") == fit.get("readout_sha256"))
        except Exception as e:  # noqa: BLE001
            r = {"PASS": False, "problem": repr(e)[:300]}
        rows[f"s{k}"] = r
        ok &= r["PASS"]
    return {"pass": bool(ok), "tol_m_per_s": tol, "seeds": rows}


def c3_fit(rec_dir=None, out=None, eval_grids=None):
    """C3 recomputed: training and eval clip sets disjoint (0 shared ids), the target's sign equals logged minus own on every row (<= 1e-5), lambda from the grid and chosen on training folds only (the fit log names no eval file), the readout file is the one the fit log describes"""
    rec_dir, out = rec_dir or OUT + "/rec", out or OUT
    rows, ok = {}, True
    for k in (0, 1):
        try:
            txt = open(f"{out}/fit_s{k}.json", encoding="utf-8").read()
            fit = json.loads(txt)
            tr = FIT.load_rows(rec_dir, f"BS_s{k}")
            c = FIT.c3_numbers(tr, **({"eval_grids": eval_grids} if eval_grids else {}))
            named = [n for n in EVAL_NAMES if n in txt]
            sha = sha256_file(f"{out}/readout_s{k}.npz")
            r = {"disjoint": c["disjoint"], "shared": c["shared_clip_ids_with_eval"], "sign_max_abs": c["sign_max_abs_y_minus_logged_minus_own"], "sign_ok": c["sign_ok"], "lambda": fit.get("lambda"),
                 "lambda_in_grid": fit.get("lambda") in list(FIT.LAMBDAS), "fit_log_names_eval_file": named, "eval_files_read_by_the_fit": fit.get("eval_files_read_by_the_fit"), "n_rows": fit.get("n_rows"),
                 "readout_sha_equals_fit_log": sha == fit.get("readout_sha256"), "h_file_sha_equals_fit_log": sha256_file(tr["files"]["h"]) == fit["inputs"]["sha256_h_file"]}
            r["PASS"] = bool(r["disjoint"] and r["sign_ok"] and r["lambda_in_grid"] and not named and r["eval_files_read_by_the_fit"] == [] and r["n_rows"] == N_WIN and r["readout_sha_equals_fit_log"] and r["h_file_sha_equals_fit_log"])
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
    SP.REC[KIND] = [f"{REPLAY}/REC_RH_s{k}.npz" for k in (0, 1)]


def primary(arm_kind=None, ctl_kind=None, blk_fn=None):
    return BR.primary(arm_kind or KIND, ctl_kind or CTL, blk_fn)


def readout_on_eval(t1=None, replay=None, out=None):
    """beside: the readout on the eval first scored calls vs dv_tgt (y = -dv): slope g = (h . y) / (y . y), Pearson, smooth-L1 skill (the `st` of codecarry/hprobe.py), r = median |dv_hat| / median |dv| (BS's head quoted by the prereg: 0.143 / 0.036); the training-fold skill"""
    t1, out = t1 or OUT_T1, out or OUT
    res = {}
    sl1 = lambda x: np.where(np.abs(x) < 1, 0.5 * x * x, np.abs(x) - 0.5)  # noqa: E731
    for k in (0, 1):
        try:
            fc = np.load(f"{t1}/{RR.run_key(KIND, 'aged', k)}/rh_first_call.npz")
            y, h = -fc["dv"].astype(np.float64), fc["dv_hat"].astype(np.float64)
            pear = float(np.corrcoef(h, y)[0, 1]) if h.std() > 0 and y.std() > 0 else 0.0
            fit = json.load(open(f"{out}/fit_s{k}.json", encoding="utf-8"))
            res[f"s{k}"] = {"n": int(y.size), "g": float((h * y).sum() / (y * y).sum()), "pearson": pear, "skill": float(1 - sl1(h - y).mean() / sl1(y).mean()), "r": BR.ratio_of(float(np.median(np.abs(h))), y),
                            "median_abs_dv_hat": float(np.median(np.abs(h))), "median_abs_dv": float(np.median(np.abs(y))), "train_oof_skill": fit.get("oof_skill_chosen"), "train_fold_skills": fit.get("fold_skills_at_chosen_lambda"),
                            "train_in_sample_skill": fit.get("in_sample_skill"), "lambda": fit.get("lambda")}
        except Exception as e:  # noqa: BLE001
            res[f"s{k}"] = {"error": repr(e)[:300]}
    res["BS_head_r_quoted_by_prereg"] = BS_HEAD_R_QUOTED
    return res


def rh_minus_t9r(D_R, bA=None):
    """beside: RH - T9r aged along excess against the 1.0 m bar of PREREG_L2_BS (= D_R + D_S, paired, the same episode resamples: rng 0 over the same 141 episodes); reports the additivity residual"""
    bA = bA or [BR.blk(KIND, k) for k in (0, 1)]
    bT = [BR.blk("T9r", k) for k in (0, 1)]
    D = BR.delta(bA, bT, "ex_a")
    bB = [BR.blk(CTL, k) for k in (0, 1)]
    DS = BR.delta(bB, bT, "ex_a")
    return {"D_RT": D, "D_S": DS, "D_R_plus_D_S": D_R["D"] + DS["D"], "additivity_residual_m": float(D["D"] - (D_R["D"] + DS["D"])), "bar_m": BAR, "F_card_m": F_CARD,
            "name_vs_bar_under_the_L2_BS_rule": BR.name_of(D, True, F_CARD), "clears_bar": bool(D["ci95"][1] < -BAR and D["D"] < -F_CARD and all(x < 0 for x in D["per_seed_D"])),
            "note": "names nothing; the paired windows of RH-T9r are the windows valid in both, so the additivity residual is not exactly 0 where validity differs"}


def _try(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:400]}


def read_all(save=True, out_file=None):
    out_file = out_file or HERE + "/RESULT_RH.json"
    t0 = time.time()
    register_kind()
    res = {"tier": "T1-kin/hb0.2, aged P30 grid_p30, readout K, CPU, logged frames; no T2 claim", "prereg": PREREG_FILE, "bar_m": BAR, "F_card_m": F_CARD,
           "estimator": "episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled; episode question only (H-ESTIM-SEED-1)", "evidence_class": "MEASURED, rh_read.py",
           "stated_guess_before_data": STATED_GUESS}
    ctl = {"P0": p0()}
    ctl["C1"] = _try(c1_a1)                                                  # AMEND A1: the full-grid form is the required control
    res["amendment"] = {"file": A1_FILE, "sha256": A1_SHA, "read_under": "A1", "C1_as_written_10_clip_smoke": _try(c1_identity)}
    ctl["C2"] = _try(c2_first_call)
    ctl["C3"] = _try(c3_fit)
    ctl["C4"] = _try(c4_keys)
    ctl["C5"] = _try(c5_argv)
    for v in ctl.values():
        v.setdefault("pass", False)
    ok = controls_ok(ctl)
    res["controls"], res["controls_all_pass"] = ctl, bool(ok)
    try:
        D, bA, bC = primary()
        ctl["C4"]["share_beside"] = {"RH": BR.c4_share(bA), "BS": BR.c4_share(bC), "n_aged_expected": BR.N_AGED}
    except Exception as e:  # noqa: BLE001
        res.update({"name": "BLOCKED", "primary_error": repr(e)[:500], "meaning_committed": MEANING_TABLE})
        if save:
            json.dump(res, open(out_file, "w", encoding="utf-8"), indent=1)
        return res, 2
    res["D_R"] = D
    res["name"] = name_of(D, ok, F_CARD)
    res["meaning_committed"] = MEANING_TABLE
    res["meaning_of_this_name"] = meaning_of(res["name"])
    if save:
        json.dump(res, open(out_file, "w", encoding="utf-8"), indent=1)          # primary banked before the beside block
    bs = {"note": "names nothing; a failure here is recorded and never blocks the name"}
    bs["readout_on_eval_first_calls"] = readout_on_eval()
    bs["RH_minus_T9r_aged_along_excess"] = _try(lambda: rh_minus_t9r(D, bA))
    bs["cross_track_delta_RH_minus_BS"] = _try(lambda: BR.delta(bA, bC, "ex_c"))
    try:
        bs["four_families_RH_minus_BS"] = json.load(open(FAMILIES_FILE or HERE + "/RH_BESIDE_FAMILIES.json", encoding="utf-8"))
    except (OSError, ValueError) as e:
        bs["four_families_RH_minus_BS"] = {"error": repr(e)}
    BR.FRESH_PAIR = FRESH_PAIR
    res["fresh_guard"] = _try(lambda: BR.fresh_guard(bs["four_families_RH_minus_BS"] if isinstance(bs.get("four_families_RH_minus_BS"), dict) else None))
    res["beside_names_nothing"] = bs
    res["wall_s"] = round(time.time() - t0, 1)
    if save:
        json.dump(res, open(out_file, "w", encoding="utf-8"), indent=1)
    return res, (0 if ok else 2)


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if "--c1-only" in a:
        c1 = c1_identity()
        json.dump(c1, open(HERE + "/C1_RH.json", "w", encoding="utf-8"), indent=1)
        print("C1", c1["pass"], c1.get("max_abs_diff"))
        return 0 if c1["pass"] else 2
    if "--c1-full" in a:
        c1 = c1_a1()
        json.dump(c1, open(HERE + "/C1A1_RH.json", "w", encoding="utf-8"), indent=1)
        print("C1A1", c1["pass"], c1.get("max_abs_diff"), "n_files", c1.get("n_files"), "a1_sha_ok", c1.get("a1_sha_ok"))
        return 0 if c1["pass"] else 2
    res, rc = read_all()
    print(json.dumps({"name": res.get("name"), "controls": {c: v.get("pass") for c, v in res.get("controls", {}).items()}, "D_R": res.get("D_R")}, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
