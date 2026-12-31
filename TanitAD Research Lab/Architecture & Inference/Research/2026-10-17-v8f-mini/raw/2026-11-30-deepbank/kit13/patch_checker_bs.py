#!/usr/bin/env python3
"""patch_checker_bs.py -- builds kit13/dscale10k_check_bs.py from kit11/dscale10k_check_bhd.py (read only) by exact string replacements, each asserted to apply the expected number of times.
WHY the BHD checker is the template: B-s = B-hd's argv (T9_sK + --along-head on) plus two appended flags, so the BS kind is the BHD block with (a) its names renamed, (b) `--w-along-sup` / `--along-sup-windows` pinned
(values from env BS_W / BS_K, default 1.0 / swap; the chain sets them from the PI go record), (c) the tree pins of tree_bs (trainer 53c953b9..., new test 9be49cfa..., model and the along-head test unchanged),
(d) G-DVB of both new flags read from the BUILT run's selfcheck levers (levers.along_sup), (e) the along_sup_probe record (asup_bs.json, schema bs-asup-v1, bound to the selfcheck by sha256 and RECOMPUTED here).
G-HYG is BHD's, unchanged: the loss adds no parameters (bs_hyg_problems = the BHD rule renamed: T9's six groups + ALONG 262,657, 7,477,152 trainable), and the smoke MEASURES it.
The BHD / L2B / T9 kinds stay in the derived file unchanged (kit11's / kit10's gate tests are run against it by the chain). usage: patch_checker_bs.py"""
import hashlib, json, os, sys

KIT13 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
SRC = "F:/TanitAD-scratch/rollhist/deepbank/kit11/dscale10k_check_bhd.py"
DST = KIT13 + "/dscale10k_check_bs.py"
DIFF_JSON = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs/TREE_BS_DIFF.json"
src = open(SRC, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in src else "\n"
s = src.replace("\r\n", "\n")
n_done = []
_d = {f["path"]: f["after"] for f in json.load(open(DIFF_JSON, encoding="utf-8"))["files"]}
SHA_TRAINER, SHA_NEWTEST = _d["stack/scripts/v8f_mini_train.py"], _d["stack/tests/test_v8f_along_sup.py"]
SHA_MODEL, SHA_ALONG_TEST = _d["stack/tanitad/models/v8f_mini.py"], _d["stack/tests/test_v8f_along_head.py"]
assert SHA_TRAINER.startswith("53c953b9") and SHA_NEWTEST.startswith("9be49cfa") and len(SHA_MODEL) == 64 and len(SHA_ALONG_TEST) == 64


def rep_in(text, old, new, count=1):
    c = text.count(old)
    assert c == count, f"expected {count} occurrence(s), found {c}: {old[:100]!r}"
    n_done.append(old[:40])
    return text.replace(old, new)


def rep(old, new, count=1):
    global s
    s = rep_in(s, old, new, count)


# ---- the BHD block, renamed to BS (extracted BEFORE any insertion)
i0 = s.index("# ------------------------------------------------------------------------------------------------ BHD: the checker pins of PREREG_L2_BHD")
j0 = s.index("\nT6_TICKS = [1, 2, 3]\n")
assert s.count("\nT6_TICKS = [1, 2, 3]\n") == 1 and i0 < j0
blk = s[i0:j0 + 1]
blk = blk.replace("BHD", "BS").replace("bhd", "bs").replace("B-hd", "B-s")
assert "BHD" not in blk and "bhd" not in blk
n_done.append("block renamed BHD->BS")

blk = blk.replace("BS_s{seed}", "BS4_s{seed}")                        # kit13 (PREREG_L2_BS4): the arms are BS4_s0 / BS4_s1, the checker kind stays BS
blk = rep_in(blk, "BS: the checker pins of PREREG_L2_BS: T9_sK + `--along-head on`", "BS: the checker pins of PREREG_L2_BS4: T9_sK + `--along-head on --w-along-sup W --along-sup-windows K`")
blk = rep_in(blk, 'BS_C5_SCHEMA = "bs-c5-v1"\n', '''BS_C5_SCHEMA = "bs-c5-v1"
BS_W = os.environ.get("BS_W", "4.0")                  # the weight, as str(float): the chain sets it from the PI go record; the argv must carry exactly this token
BS_K = os.environ.get("BS_K", "swap")                 # the window kind: swap (default) | all (option 2 of the card)
BS_WINDOWS = ("swap", "all")
BS_NEW_FLAGS = ("--along-head", "--along-sup-windows", "--w-along-sup")        # sorted: the arm's flags beyond its T9 pair
BS_TREE_BASENAME = "tree_bs"
BS_TREE_PINS = {"stack/scripts/v8f_mini_train.py": "@@TRAINER@@",             # tree_bs = tree_l2b + the patched trainer + one new test file (next_recov/bs/TREE_BS_DIFF.json), FULL sha256
                "stack/tests/test_v8f_along_sup.py": "@@NEWTEST@@",
                "stack/tanitad/models/v8f_mini.py": "@@MODEL@@",                # unchanged from tree_l2b (the loss adds no parameter and no model code)
                "stack/tests/test_v8f_along_head.py": "@@ALONGTEST@@"}
BS_ASUP_FILE = "asup_bs.json"                          # the along_sup_probe on the real argv (kit13/bs_sc.py), next to the selfcheck, bound to it by sha256
BS_ASUP_SCHEMA = "bs-asup-v1"
BS_LABEL_TOL = 1e-5                                    # real-bank label check: max |dv_tgt - (logged v - bank record's own v)| <= 1e-5 m/s
''')
blk = blk.replace("@@TRAINER@@", SHA_TRAINER).replace("@@NEWTEST@@", SHA_NEWTEST).replace("@@MODEL@@", SHA_MODEL).replace("@@ALONGTEST@@", SHA_ALONG_TEST)

# argv pins: both new flags, exactly one value, the declared W / K
blk = rep_in(blk, "    for f in BS_NO_FLAGS:\n        if f in a:", '''    try:
        _w = float(BS_W)
    except ValueError:
        _w = float("nan")
    if not (math.isfinite(_w) and _w > 0.0):
        bad.append(f"BS: the declared weight BS_W {BS_W!r} is not a finite number > 0")
    if BS_K not in BS_WINDOWS:
        bad.append(f"BS: the declared window kind BS_K {BS_K!r} is not one of {BS_WINDOWS}")
    if a.get("--w-along-sup") != [BS_W]:
        bad.append(f"BS --w-along-sup reads {a.get('--w-along-sup')}, the arm's only value is [{BS_W!r}] (absent = a default of 0.0 = B-hd under this name)")
    if a.get("--along-sup-windows") != [BS_K]:
        bad.append(f"BS --along-sup-windows reads {a.get('--along-sup-windows')}, the arm's only value is [{BS_K!r}] (absent = the default `swap`)")
    for f in BS_NO_FLAGS:
        if f in a:''')
# the pair: its flag set is the T9 pair's + the three flags
blk = rep_in(blk, 'if only_a != ["--along-head"] or only_b:', "if only_a != sorted(BS_NEW_FLAGS) or only_b:")
blk = rep_in(blk, "(the arm's flag set is the pair's + --along-head and nothing else)", "(the arm's flag set is the pair's + --along-head --w-along-sup --along-sup-windows and nothing else)")
blk = rep_in(blk, "(the pair differs in --out and --along-head only)", "(the pair differs in --out and the three appended flags only)")
blk = rep_in(blk, '    if "--along-head" in b:\n        bad.append("the T9 pair carries --along-head")\n',
             '    for _f in BS_NEW_FLAGS:\n        if _f in b:\n            bad.append(f"the T9 pair carries {_f}")\n')
# the tree
blk = rep_in(blk, '!= L2B_TREE_BASENAME:', '!= BS_TREE_BASENAME:')
blk = rep_in(blk, "is not {L2B_TREE_BASENAME} (tree_recov's trainer under the BS name is refused)", "is not {BS_TREE_BASENAME} (tree_l2b / tree_recov's trainer under the BS name is refused)")
blk = rep_in(blk, "for rel, full in L2B_TREE_PINS.items():", "for rel, full in BS_TREE_PINS.items():")
blk = rep_in(blk, "the trainer and tree are tree_l2b (root basename), its three patched files hash to the card's full sha256", "the trainer and tree are tree_bs (root basename), its four pinned files hash to the full sha256 of TREE_BS_DIFF.json")
# selfcheck: G-DVB of the two flags from the BUILT levers
NEWFUNCS = '''def bs_along_sup_lever_problems(sc) -> list:
    """G-DVB, the built side: levers.along_sup (the BUILT stage's own record, summary.json carries the same) must read exactly {w_along_sup: float(BS_W), along_sup_windows: BS_K}; absent = the stage was not built."""
    lev = sc.get("levers", {}) if isinstance(sc, dict) else {}
    asl = lev.get("along_sup")
    if not isinstance(asl, dict):
        return ["levers.along_sup is absent: the stage the term runs through was not built (a flag at its default 0.0 reads exactly like this)"]
    bad = []
    if sorted(asl) != ["along_sup_windows", "w_along_sup"]:
        bad.append(f"levers.along_sup keys {sorted(asl)}, expected ['along_sup_windows', 'w_along_sup']")
    w = asl.get("w_along_sup")
    if not (_l2b_num(w) and math.isfinite(w) and w == float(BS_W)):
        bad.append(f"levers.along_sup.w_along_sup reads {w!r}, expected {float(BS_W)}")
    if asl.get("along_sup_windows") != BS_K:
        bad.append(f"levers.along_sup.along_sup_windows reads {asl.get('along_sup_windows')!r}, expected {BS_K!r}")
    return bad


def bs_dvb_problems(a: dict, sc) -> list:
    """G-DVB for BOTH new flags: each is NAMED in the argv exactly once, and its argv value equals the value the BUILT run reports (selfcheck levers.along_sup), never the argv alone."""
    bad = []
    lev = (sc.get("levers", {}) if isinstance(sc, dict) else {}).get("along_sup")
    for fl, key, conv in (("--w-along-sup", "w_along_sup", float), ("--along-sup-windows", "along_sup_windows", str)):
        v = a.get(fl)
        if not (isinstance(v, list) and len(v) == 1):
            bad.append(f"G-DVB: {fl} is not named exactly once in the argv ({v})")
            continue
        if not isinstance(lev, dict) or key not in lev:
            bad.append(f"G-DVB: the built run reports no levers.along_sup.{key} to compare {fl} {v[0]!r} with")
            continue
        try:
            same = conv(v[0]) == lev[key]
        except ValueError:
            same = False
        if not same:
            bad.append(f"G-DVB: argv {fl} {v[0]!r} != the built run's levers.along_sup.{key} {lev[key]!r}")
    return bad


def bs_asup_problems(rec, arm: str, sc_sha: str | None) -> list:
    """The along_sup_probe on the real argv (kit13/bs_sc.py), every bar RECOMPUTED from the numbers: the term is finite, > 0 and LOGGED (the `along_sup` key of the loss terms); total moves by exactly w x term; on swapped rows the
    label is non-zero; the head's gradient from the term alone is > 0 while two parameters it cannot reach (prior.*, head_o.2.*) read EXACTLY 0.0; an all-false mask gives term 0.0 and head gradient EXACTLY 0.0; and the
    REAL-BANK label check: dv_tgt == logged speed - the bank record's own speed, recomputed from the bank's own arrays, max abs difference <= 1e-5 over n > 0 swapped rows (n, mean, median |dv_tgt| recorded)."""
    if not isinstance(rec, dict):
        return [f"no along_sup probe record ({BS_ASUP_FILE} next to the selfcheck): the term has not been measured on the real argv for this arm"]
    bad = []
    if rec.get("schema") != BS_ASUP_SCHEMA:
        bad.append(f"asup schema reads {rec.get('schema')!r}, expected {BS_ASUP_SCHEMA!r}")
    if rec.get("arm") != arm:
        bad.append(f"asup record names arm {rec.get('arm')!r}, not {arm!r}")
    if not sc_sha or rec.get("selfcheck_sha256") != sc_sha:
        bad.append(f"asup record's selfcheck_sha256 {str(rec.get('selfcheck_sha256'))[:12]} is not this selfcheck's {str(sc_sha)[:12]}")
    if rec.get("mode") != "real":
        bad.append(f"asup record mode {rec.get('mode')!r}, expected 'real' (the real argv on the real bank)")
    if not (_l2b_num(rec.get("w")) and rec.get("w") == float(BS_W)) or rec.get("windows") != BS_K:
        bad.append(f"asup record's (w, windows) = ({rec.get('w')!r}, {rec.get('windows')!r}), expected ({float(BS_W)}, {BS_K!r})")
    p = rec.get("probe")
    if not isinstance(p, dict):
        return bad + ["asup record has no probe block"]
    num = lambda k: p.get(k) if _l2b_num(p.get(k)) else None
    ns, nr, nok = p.get("n_swapped"), p.get("n_rows"), p.get("n_ok_rows")
    if not (isinstance(ns, int) and not isinstance(ns, bool) and ns > 0):
        bad.append(f"asup: n_swapped reads {ns!r} (> 0 required: the probe swapped no row)")
    if not (isinstance(nr, int) and isinstance(nok, int) and nr > 0):
        bad.append(f"asup: n_rows {nr!r} / n_ok_rows {nok!r}")
    elif BS_K == "swap" and nok != ns:
        bad.append(f"asup: windows swap but n_ok_rows {nok} != n_swapped {ns} (the mask must be the swapped rows only)")
    t = num("term")
    if not (t is not None and math.isfinite(t) and t > 0.0):
        bad.append(f"asup: the term reads {p.get('term')!r} (finite and > 0 required on swapped rows)")
    if p.get("term_logged") is not True:
        bad.append("asup: the term is not under the loss terms' `along_sup` key (not logged)")
    nz = p.get("n_swapped_dv_tgt_nonzero")
    if not (isinstance(nz, int) and not isinstance(nz, bool) and nz > 0):
        bad.append(f"asup: dv_tgt is non-zero on {nz!r} swapped rows (> 0 required)")
    d = num("total_minus_total_without")
    if t is not None and not (d is not None and abs(d - float(BS_W) * t) <= 1e-4 * (1.0 + abs(float(BS_W) * t))):
        bad.append(f"asup: total with the term minus total without reads {p.get('total_minus_total_without')!r}, expected w x term = {float(BS_W) * t}")
    g = num("head_grad_term_only")
    if not (g is not None and g > 0.0):
        bad.append(f"asup: the head's gradient from the term alone reads {p.get('head_grad_term_only')!r} (> 0 required)")
    z = p.get("n_head_params_zero_grad")
    if z != 0:
        bad.append(f"asup: {z!r} along_head.* parameters got no gradient from the term (expected 0: every layer is reachable once the head is woken)")
    for k in ("control_prior_grad", "control_head_o2_grad", "zero_mask_term", "zero_mask_head_grad"):
        v = p.get(k)
        if not (_l2b_num(v) and v == 0.0):
            bad.append(f"asup: control {k} reads {v!r}, expected exactly 0.0")
    lc = rec.get("label_check")
    if not isinstance(lc, dict):
        return bad + ["asup: no real-bank label_check block"]
    n = lc.get("n")
    if not (isinstance(n, int) and not isinstance(n, bool) and n > 0):
        bad.append(f"asup label_check: n reads {n!r} (> 0 swapped rows required)")
    m = lc.get("max_abs_diff")
    if not (_l2b_num(m) and m <= BS_LABEL_TOL):
        bad.append(f"asup label_check: max |dv_tgt - (logged v - bank own v)| reads {m!r}, expected <= {BS_LABEL_TOL}")
    for k in ("mean_dv_tgt", "median_abs_dv_tgt"):
        if not (_l2b_num(lc.get(k)) and math.isfinite(lc.get(k))):
            bad.append(f"asup label_check: {k} reads {lc.get(k)!r}")
    if lc.get("source") != "bank arrays (bank.a['kin3'][record_idx, 0]) vs logged kin3[:, 0] of the probe batch":
        bad.append(f"asup label_check: source reads {lc.get('source')!r}")
    return bad


'''
blk = rep_in(blk, "def bs_selfcheck_problems(sc) -> list:", NEWFUNCS + "def bs_selfcheck_problems(sc) -> list:")
blk = rep_in(blk, "    if isinstance(sc, dict):\n        bad += bs_label_problems(sc)\n    return bad", "    if isinstance(sc, dict):\n        bad += bs_label_problems(sc)\n    bad += bs_along_sup_lever_problems(sc)\n    return bad")
blk = rep_in(blk, "arm: str, c5=None, sc_sha: str | None = None) -> list:\n    \"\"\"C-BS-PINS:", "arm: str, c5=None, sc_sha: str | None = None, asup=None) -> list:\n    \"\"\"C-BS-PINS:")
blk = rep_in(blk, "    bad += bs_argv_pins(a, seed)\n", "    bad += bs_argv_pins(a, seed)\n    bad += bs_dvb_problems(a, sc)\n")
blk = rep_in(blk, "    bad += bs_c5_problems(c5, arm, sc_sha)\n    return bad", "    bad += bs_c5_problems(c5, arm, sc_sha)\n    bad += bs_asup_problems(asup, arm, sc_sha)\n    return bad")
blk = rep_in(blk, "      * the selfcheck (bs_selfcheck_problems) and the per-tick label-reach record (bs_c5_problems)", "      * the selfcheck (bs_selfcheck_problems, incl. levers.along_sup), G-DVB of both new flags (bs_dvb_problems), the per-tick label-reach record (bs_c5_problems) and the along_sup probe (bs_asup_problems)")

# ---- the patch of the rest of the file
rep('"""[BHD build:', '"""[BS build: dscale10k_check_bs.py = dscale10k_check_bhd.py + the BS kind (patch_checker_bs.py; PREREG_L2_BS4): BS4_sK = T9_sK + --along-head on --w-along-sup W --along-sup-windows K]\n[BHD build:')
rep('"L2B", "BHD")                      # DEEPBANK', '"L2B", "BHD", "BS")                      # DEEPBANK')
rep('"L2B": 3000, "BHD": 3000}', '"L2B": 3000, "BHD": 3000, "BS": 3000}')
rep('"BHD_s0": ("BHD", 0), "BHD_s1": ("BHD", 1)}', '"BHD_s0": ("BHD", 0), "BHD_s1": ("BHD", 1), "BS4_s0": ("BS", 0), "BS4_s1": ("BS", 1)}')
rep('({"--dagger-label"} if kind in ("RL", "RK", "T7", "T8", "T9", "BHD") else set()) | ({"--along-head"} if kind in ("L2B", "BHD") else set())',
    '({"--dagger-label"} if kind in ("RL", "RK", "T7", "T8", "T9", "BHD", "BS") else set()) | ({"--along-head"} if kind in ("L2B", "BHD", "BS") else set()) | ({"--w-along-sup", "--along-sup-windows"} if kind == "BS" else set())')
rep('({"--dagger-p"} if kind in ("RHp3", "T9", "BHD") else set())', '({"--dagger-p"} if kind in ("RHp3", "T9", "BHD", "BS") else set())')
rep('(kind in ("T6", "T7", "T8", "T9", "L2B", "BHD") and not bk3.endswith(f"/deepbank/bank/s{seed}"))', '(kind in ("T6", "T7", "T8", "T9", "L2B", "BHD", "BS") and not bk3.endswith(f"/deepbank/bank/s{seed}"))')
rep('    if kind not in ("T6", "T7", "T8", "T9", "L2B", "BHD"):\n        return []\n    if b is None:', '    if kind not in ("T6", "T7", "T8", "T9", "L2B", "BHD", "BS"):\n        return []\n    if b is None:')
rep('        if kind == "BHD":\n            bad += bhd_argv_pins(a, seed)\n        if kind in ("T9", "BHD"):\n            pass ', '        if kind == "BHD":\n            bad += bhd_argv_pins(a, seed)\n        if kind == "BS":\n            bad += bs_argv_pins(a, seed)\n        if kind in ("T9", "BHD", "BS"):\n            pass ')
rep('\nT6_TICKS = [1, 2, 3]\n', "\n" + blk + "T6_TICKS = [1, 2, 3]\n")
rep('        return bhd_pair_problems(toks, pair_toks, arm, token)\n', '        return bhd_pair_problems(toks, pair_toks, arm, token)\n    if arm in RH_ARMS and RH_ARMS[arm][0] == "BS":                                       # BS: the BS <-> T9 pair\n        return bs_pair_problems(toks, pair_toks, arm, token)\n')
rep('REQUIRED_BHD = ("C-BHD-PINS",)\n', 'REQUIRED_BHD = ("C-BHD-PINS",)\nREQUIRED_BS = ("C-BS-PINS",)\n')
rep('(REQUIRED_BHD if RH_ARMS[arm][0] == "BHD" else ())', '(REQUIRED_BHD if RH_ARMS[arm][0] == "BHD" else ()) + (REQUIRED_BS if RH_ARMS[arm][0] == "BS" else ())')
rep('        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"',
    '        if kind == "BS":\n'
    '            _c5p = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), BS_C5_FILE) if getattr(a, "selfcheck", "") else ""\n'
    '            _c5 = json.load(open(_c5p, encoding="utf-8")) if _c5p and os.path.isfile(_c5p) else None\n'
    '            _asp = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), BS_ASUP_FILE) if getattr(a, "selfcheck", "") else ""\n'
    '            _as = json.load(open(_asp, encoding="utf-8")) if _asp and os.path.isfile(_asp) else None\n'
    '            put("C-BS-PINS", bs_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None, _as) if pair is not None else ["no --pair-argv (the T9 pair)"], tree_root=a.root,\n'
    '                c5_record_sha256=sha_file(_c5p) if _c5 is not None else None, asup_record_sha256=sha_file(_asp) if _as is not None else None)\n'
    '        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"')

out = s.replace("\n", nl) if nl == "\r\n" else s
open(DST, "w", encoding="utf-8", newline="").write(out)
print("wrote", DST, len(n_done), "replacements; sha256", hashlib.sha256(out.encode("utf-8")).hexdigest())
