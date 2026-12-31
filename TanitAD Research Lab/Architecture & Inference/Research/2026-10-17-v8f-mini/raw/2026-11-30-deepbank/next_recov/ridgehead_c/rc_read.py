"""rc_read.py -- PREREG_RIDGEHEAD_C.md (H-ST-RH-3): RC = BS_sK's checkpoint with along_head(h) replaced by the CONSTANT c_K = b'_K (RW's readout with w = 0); control of the primary = RW's rollouts, REUSED.  CPU only.
Blocks / pairing / bootstrap are IMPORTED from bsr/bs_read.py (BR.blk, BR.delta, SP.boot_mean) exactly as ridgehead_w/rw_read.py does; folder kinds: RC `RGC`, RW `RGW`, BS `BS`.
usage: python -I -X utf8 rc_read.py            (rc 0 read done, 2 a control failed: name BLOCKED, 1 error)
PRIMARY  D_H = mean over (seed, window) of REL_along_aged_w(RW) - REL_along_aged_w(RC)   (family `ra` of statepart2.decompose, the aged part of H-ST-RH-2), paired by (seed, window) over windows valid in both, seeds pooled;
         episode-cluster bootstrap over the 141 episodes, B 2000, rng 0, 95 % percentile.  Floor F = 0.248 m.  D_H < 0: the h-dependent part of the readout lowers the aged error beyond its constant.
NAMES    H-READS D_H <= -F AND interval hi < 0 AND both seeds' D_H < 0 | H-OFFSET the whole D_H interval inside +/-F | H-HURTS D_H >= +F AND interval lo > 0 AND both seeds' D_H > 0 | UNRESOLVED otherwise | BLOCKED (a control failed or D_H not computable)
CONTROLS P0 prereg sha256 | C1 sha256 of ridgehead_w/rw_roll.py | C2 dv_hat used at the first scored call of every window (aged AND fresh, both seeds) equals c_K to 1e-6 m/s | C3 RC readout == RW's in mu, sd, b exactly, w all zero, RW's file sha256
equals the prereg's | C4 RC's window keys equal RW's (aged and fresh, both seeds) | C5 RC's argv equals RW's except --tag and the paths.  A missing control = fail.
BESIDE (names nothing): D_C = RC - BS aged and D_H + D_C = RW - BS (additivity residual); the fresh parts RW - RC and RC - BS; four families RC - BS and RW - RC aged and fresh (rc_engine.py); the fresh guard for RC - BS.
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
for _p in (HERE, NR + "/ridgehead_w", NR + "/ridgehead", NR + "/bsr", NR + "/statepart", NR + "/statepart2", NR + "/statepart4"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import bs_read as BR  # noqa: E402
import rw_roll as RR  # noqa: E402  (only run_key / diff_tokens / read_argv_file / constants are used; RR.KIND is never read here)

SP = BR.SP
KIND, RW_KIND, CTL = "RGC", "RGW", "BS"
PREREG_FILE, PREREG_SHA_FILE = HERE + "/PREREG_RIDGEHEAD_C.md", HERE + "/PREREG_RIDGEHEAD_C.sha256"
PREREG_SHA = "fe1cf224a188f10fc93b6998a36e2732f18f45a8a3f89e1a227eff80dfc022de"
RW_ROLL_FILE = NR + "/ridgehead_w/rw_roll.py"
RW_ROLL_SHA = "bfa944b8379e1e9386f90eb719a687b1616537ec7f63006ecfc57a22d911a338"
RW_READOUT_SHA = {0: "3b4e9fa989e5156d682b8614d4a0b9b05a56849a11c8d7950c06e5e9a3ec3650", 1: "217fc5af9e51313efd464eeb3280c79c974471556c200cfc204eab0a2cc07547"}
F_CARD, BAR, B_BOOT = BR.F_CARD, BR.BAR, BR.B_BOOT
OUT = HERE + "/out"
OUT_T1, REPLAY = OUT + "/t1", OUT + "/replay"                         # RC's rollouts and record
RW_OUT = NR + "/ridgehead_w/out"
RW_T1, RW_REPLAY = RW_OUT + "/t1", RW_OUT + "/replay"                 # RW's rollouts and record (read only)
BS_T1 = RR.BS_T1
C2_TOL, N_WIN, N_WIN_FRESH = 1e-6, RR.N_WIN_AGED, RR.N_WIN_FRESH
FRESH_PAIR = "fresh:RC_minus_BS"
FAMILIES_FILE = None
PATH_FLAGS_OK = RR.OK_FLAGS
STATED_GUESS = "D_C -0.4 to -0.8 m; D_H -0.3 to +0.2 m. Name H-OFFSET or UNRESOLVED (HYPOTHESIS, PREREG_RIDGEHEAD_C)"
MEANING_TABLE = [
    {"primary": "H-READS", "next": "RW's aged gain needs the readout's h-dependent part, not only its constant: the mask arm (card option 1) is buying a head that reads the gap, and it stays first on the card"},
    {"primary": "H-OFFSET", "next": "a constant speed offset of about b' m/s gives the same aged gain as RW: the measured floor is a bias, not gap reading; the card adds a bias-only lever beside option 1 (a constant at inference, or a bias trained "
                                    "only on own-code rows), and option 1 keeps its own argument (a head trained where it drives would also learn that bias)"},
    {"primary": "H-HURTS", "next": "the h-dependent part costs: the constant alone does better, and the card puts the bias-only lever first"},
    {"primary": "UNRESOLVED", "next": "both stay on the card with these numbers; the next CPU step is a fit-seed replicate of RW (other fold rng), not more windows"},
    {"primary": "BLOCKED", "next": "fix the failed control and re-read; no new training"}]
REQUIRED_CONTROLS = ("P0", "C1", "C2", "C3", "C4", "C5")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ the names
def name_of(DH, ok, F=F_CARD):
    """the prereg's table: BLOCKED (a control fails, or D_H is missing) / H-READS / H-HURTS / H-OFFSET / UNRESOLVED"""
    if not ok or DH is None:
        return "BLOCKED"
    lo, hi = DH["ci95"]
    per = DH["per_seed_D"]
    if DH["D"] <= -F and hi < 0 and all(x < 0 for x in per):
        return "H-READS"
    if DH["D"] >= F and lo > 0 and all(x > 0 for x in per):
        return "H-HURTS"
    if lo > -F and hi < F:
        return "H-OFFSET"
    return "UNRESOLVED"


def controls_ok(ctl):
    return bool(all(k in ctl and isinstance(ctl[k], dict) and ctl[k].get("pass") is True for k in REQUIRED_CONTROLS))


def meaning_of(name):
    return [r["next"] for r in MEANING_TABLE if r["primary"] == name]


# ------------------------------------------------------------------ controls
def p0(prereg=None, sha_file=None, frozen=None):
    """P0: the prereg's sha256 equals the first token of PREREG_RIDGEHEAD_C.sha256 AND the value frozen in this script"""
    prereg, sha_file, frozen = prereg or PREREG_FILE, sha_file or PREREG_SHA_FILE, PREREG_SHA if frozen is None else frozen
    try:
        h = sha256_file(prereg)
        filed = open(sha_file, encoding="utf-8").read().split()[0].lower()
    except (OSError, IndexError):
        return {"pass": False, "problem": "prereg or its sha256 file unreadable"}
    return {"pass": bool(h == filed == frozen), "found": h, "sha_file_value": filed, "frozen_in_script": frozen}


def c1_code_path(path=None, expected=None):
    """C1: ridgehead_w/rw_roll.py (the code that rolled RC, imported unchanged) has the sha256 the prereg names"""
    path, expected = path or RW_ROLL_FILE, expected or RW_ROLL_SHA
    try:
        h = sha256_file(path)
    except OSError as e:
        return {"pass": False, "problem": repr(e)[:200]}
    return {"pass": bool(h == expected), "found": h, "expected": expected, "file": path}


def readout_c(k, out=None):
    z = np.load(f"{out or OUT}/readout_s{k}.npz")
    return float(z["b"])


def c2_constant(t1=None, out=None, n_win=None, n_win_fresh=None, tol=C2_TOL):
    """C2: for every eval window of both seeds, aged AND fresh, the dv_hat the rollout used at the first scored call equals c_K (the b of RC's readout file) to 1e-6 m/s; one row per window of the dump (n rows, keys = the dump's
    windows), no unconsumed record (n_bad 0), mode `readout`; the readout file's sha256 equals the sidecar's"""
    t1, out = t1 or OUT_T1, out or OUT
    n_win, n_win_fresh = n_win or N_WIN, n_win_fresh or N_WIN_FRESH
    rows, ok = {}, True
    for age, want in (("aged", n_win), ("fresh", n_win_fresh)):
        for k in (0, 1):
            try:
                rd = f"{t1}/{RR.run_key(KIND, age, k)}"
                fc = np.load(f"{rd}/rw_first_call.npz")
                z = np.load(f"{out}/readout_s{k}.npz")
                sd = json.load(open(f"{rd}/RW_READOUT.json", encoding="utf-8"))
                sha = sha256_file(f"{out}/readout_s{k}.npz")
                c = float(z["b"])
                diff = float(np.abs(fc["dv_hat"].astype(np.float64) - c).max()) if fc["dv_hat"].size else float("inf")
                keys = {(int(a), int(t)) for a, t in zip(fc["ci"], fc["t0"])}
                dk = set(SP.keyed(SP.load_run(KIND, age, k)))
                r = {"c_K": c, "max_abs_dv_hat_minus_c_K": diff, "n_rows": int(len(fc["ci"])), "rows_equal_dump_windows": keys == dk, "n_bad": int(fc["n_bad"]), "mode": str(fc["mode"]), "readout_sha256": sha,
                     "sidecar_sha256": sd.get("readout_sha256"), "sidecar_mode": sd.get("mode")}
                r["PASS"] = bool(diff <= tol and r["n_rows"] == want and r["rows_equal_dump_windows"] and r["n_bad"] == 0 and r["mode"] == "readout" and sd.get("mode") == "readout" and sha == sd.get("readout_sha256")
                                 and float(np.abs(z["w"]).max()) == 0.0)
            except Exception as e:  # noqa: BLE001
                r = {"PASS": False, "problem": repr(e)[:300]}
            rows[f"{age}_s{k}"] = r
            ok &= r["PASS"]
    return {"pass": bool(ok), "tol_m_per_s": tol, "runs": rows}


def c3_readout(out=None, rw_out=None, rw_sha=None):
    """C3: RC's readout file equals RW's in mu, sd and b EXACTLY (and in every other key), w is all zero, and RW's file sha256 equals the values in the prereg"""
    out, rw_out, rw_sha = out or OUT, rw_out or RW_OUT, rw_sha or RW_READOUT_SHA
    rows, ok = {}, True
    for k in (0, 1):
        try:
            rp, wp = f"{out}/readout_s{k}.npz", f"{rw_out}/readout_s{k}.npz"
            a, b = np.load(rp, allow_pickle=False), np.load(wp, allow_pickle=False)
            same_keys = sorted(a.files) == sorted(b.files)
            eq = {n: bool(n in a.files and n in b.files and np.array_equal(a[n], b[n]) and a[n].dtype == b[n].dtype) for n in ("mu", "sd", "b")}
            other = {n: bool(np.array_equal(a[n], b[n])) for n in b.files if n not in ("mu", "sd", "b", "w") and n in a.files}
            w_zero = bool(a["w"].shape == b["w"].shape and a["w"].dtype == b["w"].dtype and not np.any(a["w"]))
            sha_rw = sha256_file(wp)
            r = {"same_keys": same_keys, "equal_exactly": eq, "other_keys_equal": other, "w_all_zero": w_zero, "n_w": int(a["w"].size), "rw_sha256": sha_rw, "rw_sha256_prereg": rw_sha[k], "rc_sha256": sha256_file(rp)}
            r["PASS"] = bool(same_keys and all(eq.values()) and all(other.values()) and w_zero and sha_rw == rw_sha[k])
        except Exception as e:  # noqa: BLE001
            r = {"PASS": False, "problem": repr(e)[:300]}
        rows[f"s{k}"] = r
        ok &= r["PASS"]
    return {"pass": bool(ok), "seeds": rows}


def c4_keys():
    """C4: RC's window keys equal RW's, aged and fresh, both seeds (also reported: equal to BS's)"""
    rows, ok = {}, True
    for age in ("aged", "fresh"):
        for k in (0, 1):
            try:
                a, w = BR.window_keys(KIND, age, k), BR.window_keys(RW_KIND, age, k)
                r = {"n_RC": len(a), "n_RW": len(w), "equal": a == w, "n_only_RC": len(a - w), "n_only_RW": len(w - a)}
                try:
                    r["equal_to_BS_reported"] = a == BR.window_keys(CTL, age, k)
                except Exception as e:  # noqa: BLE001
                    r["equal_to_BS_reported"] = None
            except Exception as e:  # noqa: BLE001
                r = {"equal": False, "problem": repr(e)[:200]}
            rows[f"{age}_s{k}"] = r
            ok &= bool(r["equal"])
    return {"pass": bool(ok), "primary": rows}


def c5_argv(rc_t1=None, rw_t1=None):
    """C5: RC's argv.txt on disk equals RW's (same seed and form) except --tag and the four path flags, AND those flags carry RC's kind and RC's folder (never RW's, never ridgehead_w/)"""
    rc_t1, rw_t1 = rc_t1 or OUT_T1, rw_t1 or RW_T1
    rows, ok = {}, True
    for k in (0, 1):
        for age in ("aged", "fresh"):
            try:
                r_ = RR.read_argv_file(f"{rc_t1}/{RR.run_key(KIND, age, k)}/argv.txt")
                w_ = RR.read_argv_file(f"{rw_t1}/{RR.run_key(RW_KIND, age, k)}/argv.txt")
                d, v = RR.diff_tokens(r_, w_)
                for flag in RR.OK_FLAGS:                                     # the changed tokens must be exactly RW's with the kind and the folder renamed
                    i, j = r_.index(flag), w_.index(flag)
                    want = w_[j + 1].replace(f"I10{RW_KIND}_", f"I10{KIND}_").replace(rw_t1, rc_t1)
                    if r_[i + 1] != want:
                        v.append(f"{flag}: {r_[i + 1]} != {want}")
                    if "ridgehead_w" in r_[i + 1].replace("\\", "/") and rw_t1 != rc_t1 and "ridgehead_w" not in rc_t1:
                        v.append(f"{flag} points into ridgehead_w")
                r = {"diffs": d, "violations": v, "PASS": not v}
            except Exception as e:  # noqa: BLE001
                r = {"PASS": False, "violations": [repr(e)[:300]]}
            rows[f"{age}_s{k}"] = r
            ok &= r["PASS"]
    return {"pass": bool(ok), "rollouts": rows}


# ------------------------------------------------------------------ primary and beside
def register_kind():
    SP.DUMP_ROOT[KIND] = OUT_T1
    SP.REC[KIND] = [f"{REPLAY}/REC_RW_s{k}.npz" for k in (0, 1)]
    SP.DUMP_ROOT[RW_KIND] = RW_T1
    SP.REC[RW_KIND] = [f"{RW_REPLAY}/REC_RW_s{k}.npz" for k in (0, 1)]


def primary(arm_kind=None, ctl_kind=None, blk_fn=None):
    """-> (D_H, arm blocks (RW), control blocks (RC)); D_H = RW - RC on the aged part (`ra`)"""
    arm_kind, ctl_kind, blk_fn = arm_kind or RW_KIND, ctl_kind or KIND, blk_fn or BR.blk
    bA, bC = [blk_fn(arm_kind, k) for k in (0, 1)], [blk_fn(ctl_kind, k) for k in (0, 1)]
    return BR.delta(bA, bC, "ra"), bA, bC


def _try(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:400]}


def beside(bW, bC):
    """names nothing: D_C = RC - BS aged, D_H + D_C against RW - BS (additivity residual), the fresh parts RW - RC and RC - BS"""
    bB = [BR.blk(CTL, k) for k in (0, 1)]
    DH, DC, DW = BR.delta(bW, bC, "ra"), BR.delta(bC, bB, "ra"), BR.delta(bW, bB, "ra")
    return {"D_C_RC_minus_BS_aged": DC, "D_H_RW_minus_RC_aged": DH, "D_RW_minus_BS_aged": DW, "additivity_residual_m": float(DH["D"] + DC["D"] - DW["D"]),
            "fresh_part_RW_minus_RC": BR.delta(bW, bC, "fa"), "fresh_part_RC_minus_BS": BR.delta(bC, bB, "fa"), "fresh_part_RW_minus_BS": BR.delta(bW, bB, "fa"),
            "aged_excess_RW_minus_RC": BR.delta(bW, bC, "ex_a"), "aged_excess_RC_minus_BS": BR.delta(bC, bB, "ex_a"),
            "note": "names nothing; the additivity residual is not exactly 0 where window validity differs between the three arms"}


def read_all(save=True, out_file=None):
    out_file = out_file or HERE + "/RESULT_RC.json"
    t0 = time.time()
    register_kind()
    res = {"tier": "T1-kin/hb0.2, aged P30 grid_p30 + fresh RR50E1, constant readout c_K, CPU, logged frames; no T2 claim", "prereg": PREREG_FILE, "bar_m": BAR, "F_card_m": F_CARD,
           "estimator": "episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled; episode question only (H-ESTIM-SEED-1)", "evidence_class": "MEASURED, rc_read.py",
           "stated_guess_before_data": STATED_GUESS}
    ctl = {"P0": p0(), "C1": _try(c1_code_path), "C2": _try(c2_constant), "C3": _try(c3_readout), "C4": _try(c4_keys), "C5": _try(c5_argv)}
    for v in ctl.values():
        v.setdefault("pass", False)
    ok = controls_ok(ctl)
    res["controls"], res["controls_all_pass"] = ctl, bool(ok)
    try:
        DH, bW, bC = primary()
        ctl["C4"]["share_beside"] = {"RW": BR.c4_share(bW), "RC": BR.c4_share(bC), "n_aged_expected": BR.N_AGED}
    except Exception as e:  # noqa: BLE001
        res.update({"name": "BLOCKED", "primary_error": repr(e)[:500], "meaning_committed": MEANING_TABLE})
        if save:
            json.dump(res, open(out_file, "w", encoding="utf-8"), indent=1)
        return res, 2
    res["D_H"] = DH
    res["c_K_m_per_s"] = _try(lambda: [readout_c(k) for k in (0, 1)])
    res["name"] = name_of(DH, ok, F_CARD)
    res["meaning_committed"] = MEANING_TABLE
    res["meaning_of_this_name"] = meaning_of(res["name"])
    if save:
        json.dump(res, open(out_file, "w", encoding="utf-8"), indent=1)          # primary banked before the beside block
    bs = {"note": "names nothing; a failure here is recorded and never blocks the name"}
    bs["parts"] = _try(lambda: beside(bW, bC))
    try:
        bs["four_families"] = json.load(open(FAMILIES_FILE or HERE + "/RC_BESIDE_FAMILIES.json", encoding="utf-8"))
    except (OSError, ValueError) as e:
        bs["four_families"] = {"error": repr(e)}
    BR.FRESH_PAIR = FRESH_PAIR
    res["fresh_guard_RC_minus_BS"] = _try(lambda: BR.fresh_guard(bs["four_families"] if isinstance(bs.get("four_families"), dict) else None))
    res["beside_names_nothing"] = bs
    res["wall_s"] = round(time.time() - t0, 1)
    if save:
        json.dump(res, open(out_file, "w", encoding="utf-8"), indent=1)
    return res, (0 if ok else 2)


def main(argv=None):
    res, rc = read_all()
    print(json.dumps({"name": res.get("name"), "controls": {c: v.get("pass") for c, v in res.get("controls", {}).items()}, "D_H": res.get("D_H")}, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
