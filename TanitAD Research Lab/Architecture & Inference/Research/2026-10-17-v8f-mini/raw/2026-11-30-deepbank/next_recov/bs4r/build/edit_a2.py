"""edit_a2.py -- hand edits on bs4_read.py: fresh_guard(pair), BS block check, BS4 - BS beside, head-fit beside, D_S4 key. Each replacement asserted once."""
P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/bs4_read.py"
s = open(P, encoding="utf-8", newline="").read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:90])
    s = s.replace(old, new)


# ---- fresh_guard takes the pair
i0 = s.index("def fresh_guard(beside):")
i1 = s.index("# ------------------------------------------------------------------ secondary: does the head speak")
body = s[i0:i1]
body = body.replace("def fresh_guard(beside):", "def fresh_guard(beside, pair=None):")
body = body.replace('    """every FRESH', '    """(pair: the fresh pair name, default BS4 - T9r; the beside BS4 - BS reads the same rule on its own pair)  every FRESH', 1)
body = body.replace("    if not isinstance(beside, dict) or not isinstance(beside.get(\"frozen_decide\"), dict) or FRESH_PAIR not in", "    pair = pair or FRESH_PAIR\n    if not isinstance(beside, dict) or not isinstance(beside.get(\"frozen_decide\"), dict) or pair not in")
body = body.replace('"BESIDE_FAMILIES.json has no frozen_decide for " + FRESH_PAIR', '"BESIDE_FAMILIES.json has no frozen_decide for " + pair')
body = body.replace('beside["frozen_decide"][FRESH_PAIR]', 'beside["frozen_decide"][pair]')
body = body.replace(".get(FRESH_PAIR)", ".get(pair)")
body = body.replace('"pair": FRESH_PAIR', '"pair": pair')
assert "FRESH_PAIR" not in body.replace("pair = pair or FRESH_PAIR", "").replace("default BS4 - T9r", ""), body.count("FRESH_PAIR")
s = s[:i0] + body + s[i1:]

# ---- new beside helpers, before _try
NEWF = '''AGED_HEADFIT_NOT_COMPUTED = ("not computed: dvhat_replay.py stores 36 batched model calls per arm (30 values each, pre-roll and rollout ticks mixed) with no window key, and `_along_shift(h)` is handed h only; pairing a dv_hat with its window's dv "
                             "needs a keyed record of the final pre-roll re-base call, i.e. a change to the shared offset_replay.py path (sha-pinned, not changed here)")


def bs_block_check(path=None, script=None, runner=None):
    """the beside gate for every read of the B-s files: mm_bs/bs_block_manifest.py check as a SUBPROCESS (rc 0 and stdout starting EQUAL).  The record is written to BS_BLOCK_CHECK.json.  runner(cmd) -> (rc, stdout) is a test seam.
    A refused / crashed run is `equal` False, never a pass."""
    path, script = path or BS_CHECK_FILE, script or BS_MANIFEST_SCRIPT
    cmd = [PY, "-I", script, "check"]
    try:
        if runner is not None:
            rc, out = runner(cmd)
        else:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
            rc, out = r.returncode, r.stdout
        rec = {"equal": bool(rc == 0 and str(out).strip().startswith("EQUAL")), "rc": rc, "stdout_tail": str(out).strip()[-300:], "cmd": cmd}
    except Exception as e:  # noqa: BLE001
        rec = {"equal": False, "rc": None, "problem": repr(e)[:300], "cmd": cmd}
    rec["utc"] = time.strftime("%FT%TZ", time.gmtime())
    json.dump(rec, open(path, "w", encoding="utf-8"), indent=1)
    return rec


def bs_block_equal(path=None):
    """True only when the record written by bs_block_check says equal (a missing or unreadable record is False)"""
    try:
        return json.load(open(path or BS_CHECK_FILE, encoding="utf-8")).get("equal") is True
    except (OSError, ValueError, AttributeError):
        return False


def families_view(beside, suffix="BS4_minus_BS"):
    """the part of BESIDE_FAMILIES.json (bs4_engine.py) that belongs to one pair: every entry whose pair name ends with `suffix` (aged cells, STRATEGIC, the frozen headway / q3 decisions).  An absent pair is `not_read`, never an empty pass."""
    if not isinstance(beside, dict):
        return {"not_read": "BESIDE_FAMILIES.json unreadable"}
    ae = beside.get("aged_engine") if isinstance(beside.get("aged_engine"), dict) else {}
    pick = lambda d: {k: v for k, v in d.items() if str(k).endswith(suffix)} if isinstance(d, dict) else None  # noqa: E731
    out = {"aged_pairs": pick(ae.get("pairs")), "fresh_strategic_families": pick(ae.get("fresh_strategic_families")), "fresh_strategic_cells": pick(ae.get("fresh_strategic_cells")),
           "frozen_decide": pick(beside.get("frozen_decide"))}
    if not any(out.values()):
        return {"not_read": f"BESIDE_FAMILIES.json holds no pair ending {suffix} (the BS pair was not read, or the engine failed)", "engine_error": ae.get("error")}
    out["floor"] = "spread of T9r over seeds 0, 1 (the same floor as BS4 - T9r)"
    return out


def headfit_beside(d=None, arms=("BS_s0", "BS_s1", "BS4_s0", "BS4_s1")):
    """beside: the head fit on training rows (headfit.py -> HEADFIT_<arm>.json): n, g_fit, Pearson, skill per arm, the two controls, and whether BS and BS4 of one seed were fitted on the SAME rows (rows_sha256); the aged-window form is reported as not computed with its reason"""
    d = d or HERE
    rows = {}
    for a in arms:
        try:
            r = json.load(open(f"{d}/HEADFIT_{a}.json", encoding="utf-8"))
            rows[a] = {k: r.get(k) for k in ("n", "g_fit", "pearson", "skill", "mean_abs_dv_tgt", "median_abs_dv_tgt", "median_abs_dv_hat", "rows_sha256", "controls", "pass", "n_base_windows")}
        except (OSError, ValueError) as e:
            rows[a] = {"not_read": repr(e)[:200]}
    same = {}
    for k in (0, 1):
        a, b = rows.get(f"BS_s{k}") or {}, rows.get(f"BS4_s{k}") or {}
        if a.get("rows_sha256") and b.get("rows_sha256"):
            same[f"s{k}"] = {"same_rows": bool(a["rows_sha256"] == b["rows_sha256"]), "n_BS": a.get("n"), "n_BS4": b.get("n")}
        else:
            same[f"s{k}"] = {"same_rows": None, "why": "both arms' head fits are needed"}
    return {"arms": rows, "same_rows_BS_vs_BS4": same, "aged_windows": {"status": "not computed", "reason": AGED_HEADFIT_NOT_COMPUTED},
            "note": "training rows = the arm's own loader, every row swapped (dagger p 1.0), the checkpoint in eval mode, CPU, no optimiser step; names nothing"}


def _try(fn):'''
rep("def _try(fn):", NEWF)

# ---- main: D_S4, beside reads
rep('    res["D_S"] = D\n', '    res["D_S4"] = D\n')
rep('"D_S": D, "wording"', '"D_S4": D, "wording"')
rep('    bs["T9r_seed_spread"] = _try(lambda: t9r_seed_spread(bC, c1.get("D_T9r")))\n',
    '''    bs["T9r_seed_spread"] = _try(lambda: t9r_seed_spread(bC, c1.get("D_T9r")))
    if not os.path.isfile(BS_CHECK_FILE):
        _try(bs_block_check)
    bs_ok = bs_block_equal()
    bs["bs_block_manifest_check"] = _try(lambda: json.load(open(BS_CHECK_FILE, encoding="utf-8")))
    no_bs = {"not_read": "bs_block_manifest.py check did not print EQUAL (BS_BLOCK_CHECK.json): the B-s files are not the frozen ones; recorded, never blocks the name"}
    bs["BS4_minus_BS_along_excess"] = _try(lambda: delta(bB, [blk("BS", k) for k in (0, 1)], "ex_a")) if bs_ok else no_bs
    bs["BS4_minus_BS_cross_track"] = _try(lambda: delta(bB, [blk("BS", k) for k in (0, 1)], "ex_c")) if bs_ok else no_bs
    bs["head_fit_on_training_rows"] = _try(headfit_beside)
''')
rep('    res["beside_names_nothing"] = bs\n',
    '''    bs["four_families_BS4_minus_BS"] = _try(lambda: families_view(bs["four_families_BS4_minus_T9r"], "BS4_minus_BS")) if bs_ok else no_bs
    res["beside_names_nothing"] = bs
    res["fresh_bar_note"] = FRESH_BAR_NOTE
''')
rep('    res["fresh_guard"] = _try(lambda: fresh_guard(bs["four_families_BS4_minus_T9r"] if isinstance(bs.get("four_families_BS4_minus_T9r"), dict) else None))\n',
    '''    res["fresh_guard"] = _try(lambda: fresh_guard(bs["four_families_BS4_minus_T9r"] if isinstance(bs.get("four_families_BS4_minus_T9r"), dict) else None))
    res["fresh_guard_vs_BS"] = _try(lambda: fresh_guard(bs["four_families_BS4_minus_T9r"], "fresh:BS4_minus_BS")) if bs_ok and isinstance(bs.get("four_families_BS4_minus_T9r"), dict) else no_bs
''')
open(P, "w", encoding="utf-8", newline="").write(s)
print("ok")
