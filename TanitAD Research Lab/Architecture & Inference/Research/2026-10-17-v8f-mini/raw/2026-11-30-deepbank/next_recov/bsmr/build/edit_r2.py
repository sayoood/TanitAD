"""edit_r2.py -- hand edit 2 of bsm_read.py: name_of with the fresh clause, mask_name (secondary 1), head_g_name (secondary 2), C1 with BS's block, C2 with the along_sup_code probe, C3 with along_sup_tf and the code lever."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed  # noqa: E402

P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/bsm_read.py"

# ---------------------------------------------------------------- the three name tables
s = ed.read(P)
i, j = s.index("def name_of(D, ok, F=F_CARD):"), s.index("def head_name(r):")
NEW = '''def fresh_non_inferior(DF, F=F_CARD):
    """the fresh clause of PREREG_L2_BSM: the fresh drive is NON-INFERIOR when D_MF's interval upper end is below +F (D_MF = BSM - T9r on the fresh part `fa`, same pairing and bootstrap)"""
    return bool(DF["ci95"][1] < F)


def name_of(D, ok, F=F_CARD, DF=None):
    """the prereg's table, in its order: BLOCKED (a control fails) / M-CLEARS / M-TRADES / M-NO-EFFECT / M-RAISES / UNRESOLVED.  M-CLEARS and M-TRADES share their first three conditions (upper CI < -1.0 m, D_M < -F, both per-seed D_M
    below 0) and differ in the fresh clause: a read that reaches them without DF (= D_MF) raises, a missing clause is never read as non-inferior."""
    if not ok:
        return "BLOCKED"
    lo, hi = D["ci95"]
    if hi < -BAR and D["D"] < -F and all(x < 0 for x in D["per_seed_D"]):
        if not (isinstance(DF, dict) and "ci95" in DF):
            raise ValueError("the fresh clause D_MF is missing: M-CLEARS and M-TRADES cannot be told apart")
        return "M-CLEARS" if fresh_non_inferior(DF, F) else "M-TRADES"
    if lo > BAR:
        return "M-RAISES"
    if lo > -BAR and hi < BAR:
        return "M-NO-EFFECT"
    return "UNRESOLVED"


def mask_name(DMA, DMAF, F=MASK_F):
    """SECONDARY 1 (BSM - BS: the mask's own effect), the prereg's table in its order.  DMA = the aged part (`ra`), DMAF = the fresh part (`fa`), both delta() dicts.
    MASK-HELPS: D_MA <= -F AND its interval below 0 AND both seeds' D_MA below 0 AND D_MAF's upper end below +F.  MASK-TRADES: the D_MA part of MASK-HELPS holds AND D_MAF's upper end is not below +F.
    MASK-NONE: the whole D_MA interval inside +/- F (strict).  MASK-HURTS: D_MA >= +F AND its interval above 0 AND both seeds' D_MA above 0.  UNRESOLVED otherwise."""
    if not (isinstance(DMA, dict) and isinstance(DMAF, dict) and "ci95" in DMA and "ci95" in DMAF):
        raise ValueError("secondary 1 needs both D_MA and D_MAF")
    lo, hi = DMA["ci95"]
    if DMA["D"] <= -F and hi < 0 and all(x < 0 for x in DMA["per_seed_D"]):
        return "MASK-HELPS" if DMAF["ci95"][1] < F else "MASK-TRADES"
    if lo > -F and hi < F:
        return "MASK-NONE"
    if DMA["D"] >= F and lo > 0 and all(x > 0 for x in DMA["per_seed_D"]):
        return "MASK-HURTS"
    return "UNRESOLVED"


def head_g_name(g):
    """SECONDARY 2: g = [g_head_s0, g_head_s1] (the OWN condition's slope of dv_hat on -dv): HEAD-READS g >= 0.10 on both seeds, HEAD-FLAT g < 0.06 on both, else HEAD-PARTIAL; anything unreadable is NOT-READ"""
    if len(g) != 2 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in g):
        return "NOT-READ"
    if all(x >= HEAD_READS for x in g):
        return "HEAD-READS"
    if all(x < HEAD_FLAT for x in g):
        return "HEAD-FLAT"
    return "HEAD-PARTIAL"


'''
ed.write(P, s[:i] + NEW + s[j:])

# the r_K name of the old secondary is beside here
ed.sub(P, 'def head_name(r):\n    """the secondary\'s table: r = [r_s0, r_s1]', 'def head_name(r):\n    """the r_K ratio\'s table (BESIDE in the BSM read; it was the BS4 secondary): r = [r_s0, r_s1]')

# ---------------------------------------------------------------- C1 with BS's block EQUAL
ed.sub(P, 'def c1_eval(D, ref, man, tol=C1_TOL, prereg_ps=None, prereg_D=C1_PRE_D):', 'def c1_eval(D, ref, man, tol=C1_TOL, prereg_ps=None, prereg_D=C1_PRE_D, bs=None):')
ed.sub(P, '    man_ok = bool((man or {}).get("pass") is True)\n    return {"pass": bool(man_ok and reproduced and pre_ok and ref_pass), "manifest": man, "manifest_equal": man_ok,',
       '    man_ok = bool((man or {}).get("pass") is True)\n    bs_ok = bool((bs or {}).get("equal") is True)                                  # PREREG_L2_BSM C1: BS\'s block is EQUAL to l2/BS_BLOCK_MANIFEST.json as well\n'
       '    return {"pass": bool(man_ok and bs_ok and reproduced and pre_ok and ref_pass), "manifest": man, "manifest_equal": man_ok, "bs_block": bs, "bs_block_equal": bs_ok,')
ed.sub(P, 'def c1_t9r(tol=C1_TOL, ref_file=None, kind="T9r", ctl_kind="T6", blk_fn=None, man=None):', 'def c1_t9r(tol=C1_TOL, ref_file=None, kind="T9r", ctl_kind="T6", blk_fn=None, man=None, bs=None):')
ed.sub(P, '    return c1_eval(D, ref, man if man is not None else manifest_check(), tol)', '    return c1_eval(D, ref, man if man is not None else manifest_check(), tol, bs=bs if bs is not None else bs_block_check())')

# ---------------------------------------------------------------- C2: the along_sup_code probe
ed.sub(P, 'def selfcheck_path(arm, runs=RUNS):', '''VERDICT_KEYS = ("pass", "passed", "ok")
CODE_PROBE_MIN_KEYS = {"n_own_rows": ("n_own_rows", "n_own"), "n_label_rows": ("n_label_rows", "n_gt_rows", "n_label", "n_teacher_forced_rows")}
CODE_PROBE_ZERO_KEYS = ("n_neither_rows", "n_neither", "n_other_rows", "n_mixed_rows")
CODE_PROBE_TOL_KEYS = ("term_hand_abs_diff", "masked_mean_abs_diff", "hand_abs_diff", "term_vs_hand_abs_diff")
CODE_PROBE_TRUE_KEYS = ("mask_is_own_or_unlabelled", "mask_matches", "mask_ok")


def code_probe_problems(sc):
    """C2 (c): the selfcheck's `along_sup_code_probe` (PREREG_L2_BSM C2: a teacher-forced forward of a COPY of the built model at p_gt 0.5; every labelled row reads exactly T's own code or exactly the label code; the mask is True exactly on the
    own rows and the unlabelled rows; at least one row of each kind; the masked term equals the hand-recomputed masked mean to 1e-6).  The key is read TOLERANTLY (the names in CODE_PROBE_KEYS, top level or under `probes`); an ABSENT probe FAILS.
    The record's schema is not known when this is written (UNVERIFIED): its verdict key (pass / passed / ok) must be exactly True, and every recognised numeric field it carries is recomputed here (rows of each kind > 0, no row of neither kind,
    the hand difference <= 1e-6, the mask flag True).  [] = pass."""
    if not isinstance(sc, dict):
        return ["selfcheck is not a record"]
    p = None
    for holder in (sc, sc.get("probes") if isinstance(sc.get("probes"), dict) else {}):
        for k in CODE_PROBE_KEYS:
            if isinstance(holder.get(k), dict):
                p = holder[k]
                break
        if p is not None:
            break
    if p is None:
        return [f"no along_sup_code probe in the selfcheck (looked for {', '.join(CODE_PROBE_KEYS)}): the mask has not been measured on the real argv for this arm"]
    bad = []
    verdicts = [p[k] for k in VERDICT_KEYS if k in p]
    if not verdicts:
        bad.append("the along_sup_code probe record has no verdict key (pass / passed / ok)")
    elif not all(v is True for v in verdicts):
        bad.append(f"the along_sup_code probe's own verdict reads {verdicts!r}")
    for name, aliases in CODE_PROBE_MIN_KEYS.items():
        for k in aliases:
            if k in p and not (_num(p[k]) and p[k] > 0):
                bad.append(f"along_sup_code probe: {k} reads {p[k]!r} (at least one row of each kind required)")
    for k in CODE_PROBE_ZERO_KEYS:
        if k in p and not (_num(p[k]) and p[k] == 0):
            bad.append(f"along_sup_code probe: {k} reads {p[k]!r} (every labelled row must read exactly one of the two codes)")
    for k in CODE_PROBE_TOL_KEYS:
        if k in p and not (_num(p[k]) and abs(p[k]) <= 1e-6):
            bad.append(f"along_sup_code probe: {k} reads {p[k]!r} (the masked term must equal the hand-recomputed masked mean to 1e-6)")
    for k in CODE_PROBE_TRUE_KEYS:
        if k in p and p[k] is not True:
            bad.append(f"along_sup_code probe: {k} reads {p[k]!r}")
    return bad


def selfcheck_path(arm, runs=RUNS):''')
ed.sub(P, '            r = c2_probe(json.load(open(p, encoding="utf-8")))\n', '            sc = json.load(open(p, encoding="utf-8"))\n            r = c2_probe(sc)\n')
ed.sub(P, '            r["asup_problems"], r["asup_path"] = ap, ap_path\n            r["pass"] = bool(r["pass"] and not ap)\n            if ap:\n                r["problems"] = list(r["problems"]) + ["along_sup probe: " + x for x in ap]\n',
       '            r["asup_problems"], r["asup_path"] = ap, ap_path\n            cp = code_probe_problems(sc)\n            r["code_probe_problems"] = cp\n            r["pass"] = bool(r["pass"] and not ap and not cp)\n'
       '            if ap:\n                r["problems"] = list(r["problems"]) + ["along_sup probe: " + x for x in ap]\n            if cp:\n                r["problems"] = list(r["problems"]) + ["along_sup_code probe: " + x for x in cp]\n')

# ---------------------------------------------------------------- C3: along_sup_tf on at least 50 of 60 lines, and the code lever
ed.sub(P, '    bad, n_val, n_rows, n_lines = [], 0, 0, 0\n', '    bad, n_val, n_rows, n_lines, n_tf = [], 0, 0, 0, 0\n')
ed.sub(P, '        n_lines += 1\n        has_n = r.get("along_sup_n")\n', '        n_lines += 1\n        if _num(r.get("along_sup_tf")) and r["along_sup_tf"] > 0:\n            n_tf += 1\n        has_n = r.get("along_sup_n")\n')
ed.sub(P, '    if n_val == 0:\n        bad.append("train_log carries no `along_sup` value: the term never reached the loss")\n',
       '    if n_tf < MIN_TF_LINES:\n        bad.append(f"train_log: `along_sup_tf` > 0 on {n_tf} of {n_lines} lines (at least {MIN_TF_LINES} of the {N_LOG_LINES} log lines required): the mask removed no teacher-forced rows on enough lines")\n'
       '    if n_val == 0:\n        bad.append("train_log carries no `along_sup` value: the term never reached the loss")\n')
ed.sub(P, '    A run without the keys (B-hd\'s) fails here.  [] = pass."""', '    NEW in PREREG_L2_BSM: `along_sup_tf` (swapped rows the mask removed in the log interval) > 0 on at least 50 of the 60 log lines.  A run without the keys (B-hd\'s, BS\'s) fails here.  [] = pass."""')
ed.sub(P, 'def along_sup_lever_problems(summary_path, w=BSM_W, k=BSM_K):', 'def along_sup_lever_problems(summary_path, w=BSM_W, k=BSM_K, code=BSM_CODE):')
ed.sub(P, '`levers.along_sup` (the BUILT stage\'s levers) equals the argv\'s: {w_along_sup: 4.0, along_sup_windows: swap}.  [] = pass."""', '`levers.along_sup` (the BUILT stage\'s levers) equals the argv\'s: {w_along_sup: 1.0, along_sup_windows: swap, along_sup_code: own}.  [] = pass."""')
ed.sub(P, '    want = {"w_along_sup": float(w), "along_sup_windows": k}\n', '    want = {"w_along_sup": float(w), "along_sup_windows": k, "along_sup_code": code}\n')
print("edit_r2 done")
