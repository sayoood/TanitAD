"""edit_r3.py -- hand edit 3 of bsm_read.py: headfit_beside (own-code and teacher-forced rows apart, BS / BS4 files read in place), along_sup_n / along_sup_tf per arm, g_head (secondary 2), and main()."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed  # noqa: E402

P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/bsm_read.py"

s = ed.read(P)
i, j = s.index("def headfit_beside("), s.index("def _try(fn):")
NEW = '''HEADFIT_KEYS = ("n", "g_fit", "pearson", "skill", "mean_abs_dv_tgt", "median_abs_dv_tgt", "median_abs_dv_hat", "rows_sha256", "controls", "pass", "n_base_windows", "own_code_rows", "teacher_forced_rows", "split")


def headfit_beside(d=None, arms=("BS_s0", "BS_s1", "BS4_s0", "BS4_s1", "BSM_s0", "BSM_s1"), fallback=None):
    """beside: the head fit on training rows (headfit.py -> HEADFIT_<arm>.json): n, g_fit, Pearson, skill per arm, the two controls, the OWN-CODE rows and the TEACHER-FORCED rows of the BSM arms reported apart (`own_code_rows`, `teacher_forced_rows`),
    and whether BS and BSM of one seed were fitted on the SAME rows (rows_sha256); the BS and BS4 files are read in place from next_recov/bs4r (`fallback`, used when `d` is not given); the aged-window form is reported as not computed with its reason"""
    fallback = (BS4_DIR if d is None else None) if fallback is None else fallback
    d = d or HERE
    rows = {}
    for a in arms:
        rows[a] = None
        for dd in (d, fallback):
            if dd is None:
                continue
            try:
                r = json.load(open(f"{dd}/HEADFIT_{a}.json", encoding="utf-8"))
                rows[a] = {k: r.get(k) for k in HEADFIT_KEYS}
                rows[a]["source"] = f"{dd}/HEADFIT_{a}.json"
                break
            except (OSError, ValueError) as e:
                err = repr(e)[:200]
        if rows[a] is None:
            rows[a] = {"not_read": err}
    same = {}
    for k in (0, 1):
        a, b = rows.get(f"BS_s{k}") or {}, rows.get(f"BSM_s{k}") or {}
        if a.get("rows_sha256") and b.get("rows_sha256"):
            same[f"s{k}"] = {"same_rows": bool(a["rows_sha256"] == b["rows_sha256"]), "n_BS": a.get("n"), "n_BSM": b.get("n")}
        else:
            same[f"s{k}"] = {"same_rows": None, "why": "both arms' head fits are needed"}
    return {"arms": rows, "same_rows_BS_vs_BSM": same, "aged_windows": {"status": "not computed", "reason": AGED_HEADFIT_NOT_COMPUTED},
            "note": "training rows = the arm's own loader, every row swapped (dagger p 1.0), the checkpoint in eval mode, CPU, no optimiser step; names nothing; the BSM rows are split into rows where O read T's own code and rows where O read the label code"}


def _log_rows(path):
    rows = []
    for ln in open(path, encoding="utf-8", errors="replace"):
        ln = ln.strip()
        if ln.startswith("{"):
            try:
                rows.append(json.loads(ln))
            except ValueError:
                pass
    return rows


def along_sup_counts(runs=RUNS, arms=("BS_s0", "BS_s1", "BSM_s0", "BSM_s1")):
    """beside: `along_sup_n` (swapped rows the term saw) and `along_sup_tf` (swapped rows the mask removed) per arm from train_log.jsonl: log lines, mean and sum per line, lines with a positive value; and BSM's along_sup_n against BS's per seed
    (the prereg's stated guess: about 20 % below).  An unreadable log is `not_read`, never an empty pass."""
    out = {"arms": {}, "note": "names nothing; BS's log has no `along_sup_tf` key (the mask does not exist there)"}
    for a in arms:
        try:
            rows = _log_rows(f"{runs}/{a}/train/train_log.jsonl")
            n = [r["along_sup_n"] for r in rows if _num(r.get("along_sup_n"))]
            tf = [r["along_sup_tf"] for r in rows if _num(r.get("along_sup_tf"))]
            out["arms"][a] = {"n_log_lines": len(rows), "along_sup_n_lines": len(n), "along_sup_n_mean": float(np.mean(n)) if n else None, "along_sup_n_sum": float(np.sum(n)) if n else None,
                              "along_sup_tf_lines": len(tf), "along_sup_tf_positive_lines": int(sum(1 for x in tf if x > 0)), "along_sup_tf_mean": float(np.mean(tf)) if tf else None, "along_sup_tf_sum": float(np.sum(tf)) if tf else None}
        except OSError as e:
            out["arms"][a] = {"not_read": repr(e)[:200]}
    for k in (0, 1):
        a, b = out["arms"].get(f"BS_s{k}") or {}, out["arms"].get(f"BSM_s{k}") or {}
        if a.get("along_sup_n_mean") and b.get("along_sup_n_mean") is not None:
            out[f"BSM_vs_BS_along_sup_n_mean_ratio_s{k}"] = b["along_sup_n_mean"] / a["along_sup_n_mean"]
    return out


def g_head_read(path=None, arms=("BSM_s0", "BSM_s1")):
    """SECONDARY 2 from RESULT_CODECARRY_BSM.json (bsm_codecarry.py: codecarry_read.read_arm on the BSM aged replays): g_head per seed = conditions.OWN.g (slope through the origin of dv_hat on -dv, first scored calls under T's own code),
    the name HEAD-READS / HEAD-FLAT / HEAD-PARTIAL, Pearson and skill beside.  The codecarry controls C0..C3 of both arms must pass (else NOT-READ with the reason); a missing file is NOT-READ, never a pass."""
    path = path or CODECARRY_RESULT
    try:
        r = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError) as e:
        return {"head_name": "NOT-READ", "why": f"{path} unreadable: {e!r}"[:300]}
    g, rows, why = [], {}, []
    ctl = r.get("controls") or {}
    if ctl.get("P0") is not True:
        why.append("codecarry P0 (PREREG_CODECARRY.md sha256) does not pass")
    for a in arms:
        c = (((r.get("arms") or {}).get(a) or {}).get("conditions") or {}).get("OWN")
        cc = ctl.get(a) or {}
        if not isinstance(c, dict) or not _num(c.get("g")):
            g.append(float("nan"))
            why.append(f"{a}: no OWN condition g in {path}")
            continue
        bad_c = [k for k in ("C0", "C1", "C2", "C3") if cc.get(k) is not True]
        if bad_c:
            why.append(f"{a}: codecarry controls {bad_c} do not pass")
        g.append(float(c["g"]) if not bad_c else float("nan"))
        rows[a] = {"g_head": c["g"], "g_ci95": c.get("g_ci95"), "pearson": c.get("pearson"), "pearson_ci95": c.get("pearson_ci95"), "skill": c.get("skill"), "skill_ci95": c.get("skill_ci95"),
                   "median_abs_dv_hat": c.get("median_abs_dv_hat"), "n_windows": ((r.get("arms") or {}).get(a) or {}).get("n_windows"), "controls": cc}
    return {"head_name": head_g_name(g) if not why else "NOT-READ", "g_head": g, "arms": rows, "problems": why, "source": path,
            "bars": {"HEAD-READS": f"g_head >= {HEAD_READS} on both seeds", "HEAD-FLAT": f"g_head < {HEAD_FLAT} on both seeds", "HEAD-PARTIAL": "otherwise"},
            "BS_reference_g_head": [0.0363, "s1 0.032 (PREREG_L2_BSM: the same path read BS at 0.036 / 0.032)"], "tier": "T1-kin aged P30 replay, first scored call, the OWN condition (T's own code)"}


'''
ed.write(P, s[:i] + NEW + s[j:])

# ---------------------------------------------------------------- main
s = ed.read(P)
i, j = s.index("def main(argv=None):"), s.index('if __name__ == "__main__":')
MAIN = '''def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if "--bs-check-only" in a:                      # the BS block check: record whether the B-s rollout files are the frozen ones (a control of C1, and the gate of every beside read of the B-s files)
        rec = bs_block_check()
        print("BS block check equal", rec.get("equal"), rec.get("stdout_tail"))
        return 0
    runs = a[a.index("--runs") + 1] if "--runs" in a else RUNS
    t0 = time.time()
    free = SP.wait_commit()
    print("free commit GiB", round(free, 2), flush=True)
    try:
        c1 = c1_t9r()
    except Exception as e:  # noqa: BLE001
        c1 = {"pass": False, "problem": repr(e)[:400]}
    json.dump(c1, open(HERE + "/C1_BSM.json", "w", encoding="utf-8"), indent=1)
    print("C1", c1["pass"], flush=True)
    if "--c1-only" in a:
        return 0 if c1["pass"] else 2
    res = {"tier": "T1-kin/hb0.2, aged P30 grid_p30, readout K, CPU, logged frames; no T2 claim", "prereg": list(PREREG), "bar_m": BAR,
           "estimator": "episode-cluster bootstrap over episodes (clip_index), B 2000, rng seed 0, 95 % percentile, seeds pooled, same resampling of episodes for both seeds; episode question only (H-ESTIM-SEED-1)",
           "evidence_class": "MEASURED, bsm_read.py"}
    ctl = {"P0": prereg_pins(), "C1": c1}
    import bsm_roll as RL
    ctl["C2"] = c2_check(runs)
    ctl["C3"] = c3_check(runs)
    ctl["C4"] = c4_keys()
    ctl["C5"] = _try(RL.c5_from_disk)
    ctl["C5"].setdefault("pass", False)
    ok = controls_ok(ctl)
    res["controls"], res["controls_all_pass"] = ctl, bool(ok)
    res["C6_launch_gate"] = "not read here: a training-side control (the PASS token minted for tree_bsm and each arm's argv); the MM records it"
    res["F_card_m"] = F_CARD
    res["stated_guess_before_data"] = STATED_GUESS
    try:
        D, bB, bC = primary()
        DF = delta(bB, bC, "fa")
        ctl["C4"]["share_beside"] = {"BSM": c4_share(bB), "T9r": c4_share(bC), "n_aged_expected": N_AGED}
    except Exception as e:  # noqa: BLE001
        res.update({"name": "BLOCKED", "primary_error": repr(e)[:500], "meaning_committed": MEANING_TABLE, "meaning_footnotes": MEANING_FOOTNOTES})
        json.dump(res, open(HERE + "/RESULT_BSM.json", "w", encoding="utf-8"), indent=1)
        print("BLOCKED: the primary could not be computed", repr(e)[:300])
        return 2
    res["D_M"], res["D_MF"] = D, DF
    res["fresh_clause"] = {"non_inferior": fresh_non_inferior(DF), "D_MF_upper_ci": DF["ci95"][1], "bound_m": F_CARD, "rule": "NON-INFERIOR when D_MF's interval upper end is below +F (PREREG_L2_BSM)"}
    res["name"] = name_of(D, ok, F_CARD, DF)
    res["meaning_committed"], res["meaning_footnotes"] = MEANING_TABLE, MEANING_FOOTNOTES
    json.dump(res, open(HERE + "/RESULT_BSM.json", "w", encoding="utf-8"), indent=1)         # primary banked before the secondaries, the blind reads and the beside block
    if not os.path.isfile(BS_CHECK_FILE):
        _try(bs_block_check)
    bs_ok = bs_block_equal()
    no_bs = {"name": "NOT-READ", "not_read": "bs_block_manifest.py check did not print EQUAL (BS_BLOCK_CHECK.json): the B-s files are not the frozen ones; recorded, never blocks the name"}

    def _sec1():
        bBS = [blk("BS", k) for k in (0, 1)]
        DMA, DMAF = delta(bB, bBS, "ra"), delta(bB, bBS, "fa")
        return {"D_MA": DMA, "D_MAF": DMAF, "name": mask_name(DMA, DMAF), "pair": "BSM - BS (BS files read in place, block EQUAL)", "part": "D_MA the aged part ra (REL_along_aged), D_MAF the fresh part fa (F_along_fresh)"}
    res["secondary_1"] = _try(_sec1) if bs_ok else no_bs
    res["mask_name"] = res["secondary_1"].get("name") if isinstance(res["secondary_1"], dict) and res["secondary_1"].get("name") else "NOT-READ"
    res["secondary_2"] = _try(g_head_read)
    res["head_name"] = res["secondary_2"].get("head_name", "NOT-READ")
    res["meaning_of_this_name"] = meaning_of(res["name"], res["mask_name"], res["head_name"])
    json.dump(res, open(HERE + "/RESULT_BSM.json", "w", encoding="utf-8"), indent=1)
    res["blind_reads"], res["wording"] = blind_section(res["name"], bB, bC, ctl["C4"].get("blind_reported", {}))
    json.dump(res, open(HERE + "/RESULT_BSM.json", "w", encoding="utf-8"), indent=1)
    bs = {"note": "names nothing; a failure here is recorded and never blocks the name"}
    bs["cross_track_delta_BSM_minus_T9r"] = _try(lambda: delta(bB, bC, "ex_c"))
    bs["along_parts_BSM_minus_T9r"] = _try(lambda: {"aged_part_ra": delta(bB, bC, "ra"), "fresh_part_fa": delta(bB, bC, "fa")})
    bs["BSM_minus_T6_along_excess"] = _try(lambda: delta(bB, [blk("T6", k) for k in (0, 1)], "ex_a"))
    bs["BSM_minus_BHD_along_excess"] = _try(lambda: delta(bB, [blk("BHD", k) for k in (0, 1)], "ex_a"))
    bs["BSM_minus_BS4_along_excess"] = _try(lambda: delta(bB, [blk("BS4", k) for k in (0, 1)], "ex_a"))          # the BS4 files of next_recov/bs4r, read in place
    bs["RW_minus_BSM_aged_part"] = _try(lambda: {"aged_part_ra": delta([blk("RGW", k) for k in (0, 1)], bB, "ra"), "fresh_part_fa": delta([blk("RGW", k) for k in (0, 1)], bB, "fa"),
                                                 "along_excess": delta([blk("RGW", k) for k in (0, 1)], bB, "ex_a"), "note": "RW = the ridge readout of h fitted on training rows (zero training; next_recov/ridgehead_w read in place): does training beat the zero-training readout?"})
    bs["trunk_cost_BSM_vs_BHD"] = _try(lambda: trunk_cost(runs))
    bs["along_sup_n_and_tf_per_arm"] = _try(lambda: along_sup_counts(runs))
    bs["T9r_seed_spread"] = _try(lambda: t9r_seed_spread(bC, c1.get("D_T9r")))
    bs["bs_block_manifest_check"] = _try(lambda: json.load(open(BS_CHECK_FILE, encoding="utf-8")))
    bs["BSM_minus_BS_along_excess"] = _try(lambda: delta(bB, [blk("BS", k) for k in (0, 1)], "ex_a")) if bs_ok else no_bs
    bs["BSM_minus_BS_cross_track"] = _try(lambda: delta(bB, [blk("BS", k) for k in (0, 1)], "ex_c")) if bs_ok else no_bs
    bs["head_fit_on_training_rows"] = _try(headfit_beside)
    sec = _try(secondary_read)
    bs["r_K_ratio_dv_hat_replay"] = sec
    bs["dv_hat_sign_vs_minus_dv"] = _try(lambda: dvhat_sign_beside(sec))

    def _beta():
        import statepart4 as SP4
        return {kd: SP4.beta([SP4.block(kd, k) for k in (0, 1)]) for kd in ("BSM", "T9r", "BHD", "L2B")}
    bs["beta_on_dv_times_t_k"] = _try(_beta)
    bs["replay_fidelity_beside_not_a_control"] = {f"{kd}_s{k}": _try(lambda kd=kd, k=k: replay_fidelity(f"{OUT_T1}/I10{kd}_{SP.FORM['aged']}_s{k}", f"{REPLAY}/REC_{kd}_s{k}.npz")) for kd in ("T9r", "BSM") for k in (0, 1)}
    try:
        bs["four_families_BSM_minus_T9r"] = json.load(open(HERE + "/BESIDE_FAMILIES.json", encoding="utf-8"))
    except (OSError, ValueError) as e:
        bs["four_families_BSM_minus_T9r"] = {"error": repr(e)}
    bs["four_families_BSM_minus_BS"] = _try(lambda: families_view(bs["four_families_BSM_minus_T9r"], "BSM_minus_BS")) if bs_ok else no_bs
    res["beside_names_nothing"] = bs
    res["fresh_bar_note"] = FRESH_BAR_NOTE
    fam = bs["four_families_BSM_minus_T9r"] if isinstance(bs.get("four_families_BSM_minus_T9r"), dict) else None
    res["fresh_guard"] = _try(lambda: fresh_guard(fam))
    res["fresh_guard_vs_BS"] = _try(lambda: fresh_guard(fam, FRESH_PAIR_BS)) if bs_ok and fam is not None else no_bs
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(HERE + "/RESULT_BSM.json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({"name": res["name"], "mask_name": res["mask_name"], "head_name": res["head_name"], "controls": {c: ctl[c]["pass"] for c in ctl}, "D_M": D, "D_MF": DF, "wording": res["wording"]}, indent=1))
    return 0 if ok else 2


'''
ed.write(P, s[:i] + MAIN + s[j:])
print("edit_r3 done")
