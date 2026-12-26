"""fs1_read.py -- PREREG_RE_FITSEED.md, FIT-MOVES branch (MM, 2026-12-20): the replicate read under PREREG_RIDGEHEAD_E.md's rules and names.

RE' = seed 0 rolled out with the fold-rng-1 readout (out/fs1/t1, record out/fs1/replay/REC_RW_s0.npz) + RE's own seed-1 arm (out/t1; its
lambda did not move at rng 1, so its readout and rollouts are RE's by construction).  Primary, fresh clause, bar clause, names and estimator are
re_read.py's own functions (B 2000, rng 0, episode-cluster bootstrap over the 141 episodes, seeds pooled) with the seed-0 arm's dump root
switched; nothing in re_read.py is edited.  Controls for the new seed-0 arm: P0 (this prereg), C1 (rw_roll.py sha256), C2, C3, C4, C5 (seed-0
rows); seed 1's controls are RESULT_RE.json's.  Writes out/fs1/RESULT_RE_FS1.json.  RE's own name is not changed."""
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import re_read as RD  # noqa: E402  (imported, not edited)

BR, SP, RR, ER, FE = RD.BR, RD.SP, RD.RR, RD.ER, RD.FE
FS1 = HERE + "/out/fs1"
FS1_T1, FS1_REPLAY = FS1 + "/t1", FS1 + "/replay"
PREREG = HERE + "/PREREG_RE_FITSEED.md"
PREREG_SHA = "cc7c3373976c7650ec01724c84b9d30fd751f516fa94a162f45792d49da42ecc"
OUT_FILE = FS1 + "/RESULT_RE_FS1.json"
KIND = RD.KIND


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def use_seed0_replicate():
    RD.register_kind()
    SP.DUMP_ROOT[KIND] = FS1_T1
    SP.REC[KIND] = [f"{FS1_REPLAY}/REC_RW_s0.npz", f"{RD.REPLAY}/REC_RW_s1.npz"]


def blk_fn(kd, k):
    """re_read.primary's block builder with RE's seed-0 arm replaced by the replicate"""
    try:
        if kd == KIND and k == 0:
            use_seed0_replicate()
        else:
            RD.register_kind()
        return BR.blk(kd, k)
    finally:
        RD.register_kind()


def controls():
    c = {"P0": {"pass": sha(PREREG) == PREREG_SHA}}
    try:
        ER.check_code_path()
        c["C1"] = {"pass": True, "rw_roll_sha_ok": True, "note": "same child code path as RE (rw_roll.py sha256 unchanged); RE's full-grid identity run (C1 of RESULT_RE.json) covers it"}
    except SystemExit as e:
        c["C1"] = {"pass": False, "problem": str(e)}
    try:
        use_seed0_replicate()                       # c2_first_call loads the dump keys through SP.DUMP_ROOT[KIND] (first read: KeyError('RGE'), the kind was not registered)
        r = RD.c2_first_call(t1=FS1_T1, out=FS1, replay=FS1_REPLAY)["runs"]
        rows = {n: r[n] for n in ("aged_s0", "fresh_s0")}
        c["C2"] = {"pass": all(bool(v.get("PASS")) for v in rows.values()), "runs": rows}
    except Exception as e:  # noqa: BLE001
        c["C2"] = {"pass": False, "problem": repr(e)[:400]}
    finally:
        RD.register_kind()
    try:
        js = json.load(open(FS1 + "/fit_s0.json", encoding="utf-8"))
        c["C3"] = {"pass": bool(FE.fit_good(js) and js["fold_rng"] == 1 and not js.get("problems") and js["readout_sha256"] == sha(FS1 + "/readout_s0.npz")),
                   "lambda": js["lambda"], "fold_rng": js["fold_rng"], "C3_fit": js["C3"], "vs_RE_readout": js.get("vs_RE_readout")}
    except Exception as e:  # noqa: BLE001
        c["C3"] = {"pass": False, "problem": repr(e)[:400]}
    try:
        rows, ok = {}, True
        for age in ("aged", "fresh"):
            use_seed0_replicate()
            a = BR.window_keys(KIND, age, 0)
            RD.register_kind()
            b, w = BR.window_keys(RD.CTL, age, 0), BR.window_keys(RD.PRIM, age, 0)
            rows[f"{age}_s0"] = {"n_arm": len(a), "equal_to_BS": a == b, "equal_to_RW": a == w}
            ok &= a == b and a == w
        c["C4"] = {"pass": bool(ok), "primary": rows}
    except Exception as e:  # noqa: BLE001
        c["C4"] = {"pass": False, "problem": repr(e)[:400]}
    finally:
        RD.register_kind()
    try:
        r = RR.c5_from_disk(FS1_T1, RR.BS_T1)["rollouts"]
        rows = {n: r[n] for n in ("aged_s0", "fresh_s0")}
        c["C5"] = {"pass": all(bool(v.get("PASS")) for v in rows.values()), "rollouts": rows}
    except Exception as e:  # noqa: BLE001
        c["C5"] = {"pass": False, "problem": repr(e)[:400]}
    return c


def main():
    t0 = time.time()
    re_res = json.load(open(HERE + "/RESULT_RE.json", encoding="utf-8"))
    res = {"tier": re_res["tier"], "prereg": PREREG, "rules_and_names": "PREREG_RIDGEHEAD_E.md (re_read.py functions, unedited)", "bar_m": RD.BAR, "F_card_m": RD.F_CARD,
           "estimator": re_res["estimator"], "evidence_class": "MEASURED, fs1_read.py", "arm": "RE' = seed 0 at fold rng 1 (out/fs1) + RE's seed 1 (out/t1)",
           "seed1_controls_from": "RESULT_RE.json (all pass)", "RE_name_unchanged": re_res["name"]}
    ctl = controls()
    ok = all(v["pass"] for v in ctl.values()) and re_res.get("controls_all_pass", all(v.get("pass") for v in re_res["controls"].values()))
    res["controls"], res["controls_all_pass"] = ctl, bool(ok)
    DE, DF, DT, (bE, bW, bS, bT) = RD.primary(blk_fn)
    res["D_E"], res["D_F"], res["D_T"] = DE, DF, DT
    res["fresh_non_inferior"], res["bar_clears"], res["d_e_lowers_part"] = RD.fresh_non_inferior(DF), RD.bar_clears(DT), RD.lowers_part(DE)
    res["name"] = RD.name_of(DE, DF, DT, ok, RD.F_CARD)
    res["meaning_committed"] = "PREREG_RE_FITSEED.md: reported beside RE; RE's own name stays as read"
    json.dump(res, open(OUT_FILE, "w", encoding="utf-8"), indent=1)
    bs = {"note": "names nothing"}
    RD.register_kind()
    bRE = RD._try(lambda: [BR.blk(KIND, k) for k in (0, 1)])                    # RE's own arms (RE's dump roots)
    bs["RE1_minus_RE_aged_part"] = RD._try(lambda: BR.delta(bE, bRE, "ra")) if isinstance(bRE, list) else bRE
    bs["RE1_minus_RE_fresh_part"] = RD._try(lambda: BR.delta(bE, bRE, "fa")) if isinstance(bRE, list) else bRE
    bs["RE1_minus_BS_aged_part"] = RD._try(lambda: BR.delta(bE, bS, "ra"))
    bs["RE1_minus_BS_aged_along_excess"] = RD._try(lambda: BR.delta(bE, bS, "ex_a"))
    bs["RE1_minus_T9r"] = RD._try(lambda: RD.vs_t9r(bE, bT, bS))
    bs["RE1_minus_RW_aged_along_excess"] = RD._try(lambda: BR.delta(bE, bW, "ex_a"))
    bs["readout_on_eval_first_calls_s0"] = RD._try(lambda: RD.readout_on_eval(t1=FS1_T1, out=FS1).get("s0"))
    try:
        fam = json.load(open(FS1 + "/FS1_BESIDE_FAMILIES.json", encoding="utf-8"))
    except (OSError, ValueError) as e:
        fam = {"error": repr(e)}
    bs["four_families_RE1_minus_BS_and_RE1_minus_RW"] = fam
    BR.FRESH_PAIR = RD.FRESH_PAIR
    res["fresh_guard"] = RD._try(lambda: BR.fresh_guard(fam if isinstance(fam, dict) else None))
    res["beside_names_nothing"] = bs
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT_FILE, "w", encoding="utf-8"), indent=1)
    print("ZZ RE FS1 READ", res["name"], "D_E", round(DE["D"], 4), DE["ci95"], "per seed", DE["per_seed_D"], "controls", {k: v["pass"] for k, v in ctl.items()}, flush=True)
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
