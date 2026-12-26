#!/usr/bin/env python3
"""patch_checker_bhd.py -- builds kit11/dscale10k_check_bhd.py from kit10/dscale10k_check_l2b.py (read only) by exact string replacements, each asserted to apply the expected number of times.
WHY the L2B checker is the template and not the T9 one: kit10's checker IS the T9 checker plus the L2B kind (13 replacements), and BHD needs both halves (T9's label + dose 0.5 + the label-reach record, and L2B's head,
tree_l2b and probe pins). From the T9 checker this patch would have to redo all 13 L2B replacements and add the BHD ones; from the L2B checker it adds the BHD ones only (below: 16 asserted replacements, vs 13 + the BHD ones from the T9 checker). The L2B and T9
kinds stay in the derived file unchanged (the T9 / L2B gate tests are run against it by the chain).
The BHD kind (PREREG_L2_BHD): BHD_sK = T9_sK's argv of record with EXACTLY --out -> runs/BHD_sK/train and `--along-head on` appended. It rides the L3 / T9 machinery (L3_KINDS, RH_LIKE: template, bank, steps, init, tree-name checks;
the dose is pinned literally 0.5; the label --dagger-label speed_v1 is an allowed template addition) with: the pair T9_sK (flag set = T9's + --along-head, values equal except --out); required check C-BHD-PINS:
  argv pins (--along-head [on], dose [0.5], --dagger-label [speed_v1], no label-cache / mode / base / kin-tb flag); T6's bank by literal path + sha256 (and bank.json hashes to it, ticks [1,2,3]); tree named tree_l2b with the 3 patched
  files at FULL sha256 and the 2 untouched data files at T7_TREE_PINS prefixes; the selfcheck: declared_vs_built PASS, levers.along_head on, along_zero_init, the along_head_probe numbers RECOMPUTED (identity_max_abs == 0.0, bias_x_err <= 1e-4,
  loss_grad_last_layer > 0, control_y_head_grad == 0.0, control_prior_grad == 0.0), G-HYG MEASURED (params == T9's six groups + ALONG 262,657; n_params_trainable == 7,477,152), the label build as T9's (speed_v1, no cache, eligibility
  unchanged, dagger_probe pass and rl_label_rows_changed > 0) and the per-tick label-reach record (C5, schema bhd-c5-v1, recomputed from the counts, bound to the selfcheck by sha256).
PREREG_L2_BHD has no C5 line of its own; the per-tick label reach and the post-training share rule of kit9 are KEPT (the label at dose 0.5 is the part of this arm that kit10 did not have, and "built and tested but
unreachable" is the programme's standing launch-blocker class). usage: patch_checker_bhd.py"""
import hashlib, os, sys

KIT11 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
SRC = "F:/TanitAD-scratch/rollhist/deepbank/kit10/dscale10k_check_l2b.py"
DST = KIT11 + "/dscale10k_check_bhd.py"
src = open(SRC, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in src else "\n"
s = src.replace("\r\n", "\n")
n_done = []


def rep(old, new, count=1):
    global s
    c = s.count(old)
    assert c == count, f"expected {count} occurrence(s), found {c}: {old[:100]!r}"
    s = s.replace(old, new)
    n_done.append(old[:40])


rep('"""[L2B build:', '"""[BHD build: dscale10k_check_bhd.py = dscale10k_check_l2b.py + the BHD kind (patch_checker_bhd.py; PREREG_L2_BHD): BHD_sK = T9_sK + --along-head on]\n[L2B build:')
# 1. kinds / arms / steps
rep('L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9", "L2B")', 'L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9", "L2B", "BHD")')
rep('"T9": 3000, "L2B": 3000}', '"T9": 3000, "L2B": 3000, "BHD": 3000}')
rep('"L2B_s0": ("L2B", 0), "L2B_s1": ("L2B", 1)}', '"L2B_s0": ("L2B", 0), "L2B_s1": ("L2B", 1), "BHD_s0": ("BHD", 0), "BHD_s1": ("BHD", 1)}')
# 2. the template check: the label and the head are allowed additions of BHD, the dose is its own; bank path as T6's; ticks as T6's
rep('({"--dagger-label"} if kind in ("RL", "RK", "T7", "T8", "T9") else set()) | ({"--along-head"} if kind == "L2B" else set())',
    '({"--dagger-label"} if kind in ("RL", "RK", "T7", "T8", "T9", "BHD") else set()) | ({"--along-head"} if kind in ("L2B", "BHD") else set())')
rep('({"--dagger-p"} if kind in ("RHp3", "T9") else set())', '({"--dagger-p"} if kind in ("RHp3", "T9", "BHD") else set())')
rep('(kind in ("T6", "T7", "T8", "T9", "L2B") and not bk3.endswith(f"/deepbank/bank/s{seed}"))', '(kind in ("T6", "T7", "T8", "T9", "L2B", "BHD") and not bk3.endswith(f"/deepbank/bank/s{seed}"))')
rep('    if kind not in ("T6", "T7", "T8", "T9", "L2B"):\n        return []\n    if b is None:', '    if kind not in ("T6", "T7", "T8", "T9", "L2B", "BHD"):\n        return []\n    if b is None:')
rep('        if kind == "L2B":\n            bad += l2b_argv_pins(a, seed)\n        if kind == "T9":\n            pass ', '        if kind == "L2B":\n            bad += l2b_argv_pins(a, seed)\n        if kind == "BHD":\n            bad += bhd_argv_pins(a, seed)\n        if kind in ("T9", "BHD"):\n            pass ')

# 3. L2B's selfcheck rule takes the label and the hygiene rule as parameters (defaults = L2B's behaviour, unchanged)
rep('def l2b_selfcheck_problems(sc) -> list:', 'def l2b_selfcheck_problems(sc, allow_label=None, hyg=None) -> list:')
rep('    if lab - {"human"}:\n        bad.append(f"the built levers carry dagger_label {sorted(lab)}: the L2B arm trains with the default label")\n    bad += l2b_hyg_problems(sc)\n',
    '    if lab - ({"human"} if allow_label is None else {allow_label}):\n        bad.append(f"the built levers carry dagger_label {sorted(lab)}: the arm trains with {allow_label or \'the default label\'}")\n    bad += (hyg or l2b_hyg_problems)(sc)\n')

# 4. the BHD block (before T6_TICKS, after the L2B block)
BLOCK = '''# ------------------------------------------------------------------------------------------------ BHD: the checker pins of PREREG_L2_BHD: T9_sK + `--along-head on`
BHD_LABEL = "speed_v1"
BHD_P = "0.5"
BHD_SHARE_MIN = 0.30             # kit9's C5 post-training share (dagger_label_replaced / dagger_rows >= 0.30), KEPT: the label at dose 0.5 must reach the batches (used by bhd_arm_run)
BHD_C5_TICKS = (1, 2, 3)
BHD_C5_FILE = "c5_bhd.json"      # written by kit11/bhd_sc.py next to the selfcheck it ran (same process), read here
BHD_C5_SCHEMA = "bhd-c5-v1"
BHD_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb")
# T9's own groups, MEASURED: C:/Users/Admin/lever3/runs/T9_s0/selfcheck/selfcheck.json and T9_s1 (levers.params, levers.n_params_trainable 7,214,495 on both); the head adds ALONG 262,657
BHD_BASE_GROUPS = {"adapter": 275712, "cond": 25088, "S": 1321737, "T": 1463868, "O": 2120216, "WM": 2007874}
BHD_BASE_N_TRAINABLE = 7214495
BHD_N_TRAINABLE = BHD_BASE_N_TRAINABLE + L2B_ALONG_PARAMS
assert sum(BHD_BASE_GROUPS.values()) == BHD_BASE_N_TRAINABLE, "BHD_BASE_GROUPS must sum to T9's n_params_trainable"


def bhd_argv_pins(a: dict, seed) -> list:
    """`--along-head` exactly [on]; dose exactly [0.5]; `--dagger-label` exactly [speed_v1]; NO label-cache / mode / base / kin-tb flag (T9's argv + the head and nothing else). ``a`` = parse_argv(toks)."""
    bad = []
    if a.get("--along-head") != ["on"]:
        bad.append(f"BHD --along-head reads {a.get('--along-head')}, the arm's only value is ['on'] (absent / off = T9 under this name)")
    if a.get("--dagger-p") != [BHD_P]:
        bad.append(f"BHD --dagger-p reads {a.get('--dagger-p')}, the card's only dose is [{BHD_P!r}]")
    if a.get("--dagger-label") != [BHD_LABEL]:
        bad.append(f"BHD --dagger-label reads {a.get('--dagger-label')}, the arm's only label is [{BHD_LABEL!r}] (absent = the trainer's default `human`)")
    for f in BHD_NO_FLAGS:
        if f in a:
            bad.append(f"BHD names {f} {a[f]}: the arm is T9's argv + --along-head on and nothing else (speed_v1 needs no cache)")
    return bad


def bhd_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of a BHD arm: its pair is T9 of the SAME seed (its argv of record). The arm's flag set is the pair's PLUS --along-head (['on']); every other flag equal, EXCEPT --out (each its own, naming its arm).
    Bank, bank sha256, init, seed, steps, dose, label, readout token and kappa are therefore T9's."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "BHD":
        return [f"{arm!r} is not a BHD arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a != ["--along-head"] or only_b:
        bad.append(f"flags only on the BHD side: {only_a}; only on the T9 pair's side: {only_b} (the arm's flag set is the pair's + --along-head and nothing else)")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f != "--out":
            bad.append(f"flag {f}: {a[f]} differs from the T9 pair's {b[f]} (the pair differs in --out and --along-head only)")
    if "--along-head" in b:
        bad.append("the T9 pair carries --along-head")
    if b.get("--dagger-p") != [BHD_P]:
        bad.append(f"the T9 pair's --dagger-p reads {b.get('--dagger-p')}, expected [{BHD_P!r}]")
    if b.get("--dagger-label") != [BHD_LABEL]:
        bad.append(f"the T9 pair's --dagger-label reads {b.get('--dagger-label')}, expected [{BHD_LABEL!r}]")
    if f"/T9_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /T9_s{seed}/")
    if f"/BHD_s{seed}/" not in _norm_path(" ".join(a.get("--out") or []) + "/"):
        bad.append(f"the arm's --out {a.get('--out')} does not name /BHD_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def bhd_hyg_problems(sc) -> list:
    """G-HYG of a BHD arm, MEASURED from its own selfcheck (the real argv, the real built model), recomputed from the numbers: levers.params == T9's six groups unchanged + ALONG 262,657 (no other group, none missing),
    and levers.n_params_trainable == the sum == BHD_N_TRAINABLE (T9's 7,214,495 + the head). T9's groups are the ones in T9's own selfcheck records (BHD_BASE_GROUPS note)."""
    bad = []
    lev = sc.get("levers", {}) if isinstance(sc, dict) else {}
    pa = lev.get("params")
    if not isinstance(pa, dict):
        return ["levers.params is absent: the arm's parameter groups are not measured"]
    want = dict(BHD_BASE_GROUPS, ALONG=L2B_ALONG_PARAMS)
    for g in sorted(set(want) | set(pa)):
        v = pa.get(g)
        if g not in want:
            bad.append(f"levers.params carries an unexpected group {g!r} = {v!r}")
        elif not (isinstance(v, int) and not isinstance(v, bool) and v == want[g]):
            bad.append(f"levers.params[{g!r}] reads {v!r}, expected {want[g]}")
    n = lev.get("n_params_trainable")
    if not (isinstance(n, int) and not isinstance(n, bool) and n == BHD_N_TRAINABLE):
        bad.append(f"levers.n_params_trainable reads {n!r}, expected {BHD_N_TRAINABLE} (= {BHD_BASE_N_TRAINABLE} + {L2B_ALONG_PARAMS})")
    if all(isinstance(v, int) for v in pa.values()) and isinstance(n, int) and sum(pa.values()) != n:
        bad.append(f"levers.params sums to {sum(pa.values())}, n_params_trainable reads {n}")
    return bad


def bhd_label_problems(sc) -> list:
    """the label build of the arm's selfcheck (T9's rules): dagger_label speed_v1 on every built lever, no label cache, the speed_label record (label speed_v1, no cache block, eligibility UNCHANGED, labels emitted),
    the DAgger probe passed with rl_label_rows_changed > 0 (the label reaches the batch)."""
    bad = []
    lev = sc.get("levers", {}) if isinstance(sc, dict) else {}
    lab = {str(x) for x in _find_key(lev, "dagger_label")}
    if lab != {BHD_LABEL}:
        bad.append(f"the built levers carry dagger_label {sorted(lab)}, expected [{BHD_LABEL!r}]")
    for key in ("dagger_label_cache", "dagger_label_cache_sha256"):
        vals = {str(x) for x in _find_key(lev, key) if x not in (None, "")}
        if vals:
            bad.append(f"the built levers carry {key} {sorted(vals)}: BHD builds with no label cache")
    sl = (((sc.get("info") or {}).get("dagger") or {}).get("speed_label")) or {}
    if sl.get("label") != BHD_LABEL:
        bad.append(f"the selfcheck's label record reads {sl.get('label')!r}, expected {BHD_LABEL!r}")
    if "label_cache" in sl:
        bad.append("the selfcheck's label record carries a label_cache block: BHD builds with no cache")
    ne, na = sl.get("n_eligible"), sl.get("n_eligible_after")
    if not (isinstance(ne, int) and isinstance(na, int) and ne > 0 and na == ne):
        bad.append(f"eligibility is not unchanged: n_eligible {ne!r}, n_eligible_after {na!r}")
    ne_ = sl.get("n_emitted")
    if not (isinstance(ne_, int) and ne_ > 0):
        bad.append(f"the labeller emitted {ne_!r} labels (> 0 required)")
    dp = sc.get("dagger_probe") or {}
    if dp.get("pass") is not True:
        bad.append("the selfcheck's dagger_probe does not read pass")
    rc = dp.get("rl_label_rows_changed")
    if not (isinstance(rc, int) and rc > 0):
        bad.append(f"dagger_probe.rl_label_rows_changed reads {rc!r}: the label does not reach the batch (> 0 required)")
    return bad


def bhd_selfcheck_problems(sc) -> list:
    """The trainer's --selfcheck-only record of the BHD argv (PREREG R7 / C2), every bar RECOMPUTED from the numbers: L2B's head rules (declared_vs_built PASS, along_head on, along_zero_init, the along_head_probe numbers) with
    the label speed_v1 allowed, the BHD hygiene (T9's groups + ALONG), and T9's label-build rules."""
    bad = l2b_selfcheck_problems(sc, allow_label=BHD_LABEL, hyg=bhd_hyg_problems)
    if isinstance(sc, dict):
        bad += bhd_label_problems(sc)
    return bad


def bhd_c5_problems(c5, arm: str, sc_sha: str | None) -> list:
    """C5, the per-tick label reach of THIS arm's selfcheck (kit11/bhd_sc.py, the kit9 recorder pattern). Recomputed from the counts here, never read from the record's own verdict: the record binds the selfcheck file by
    sha256; speed_v1 replaced > 0 rows at EACH of ticks 1, 2 and 3 in the probe; the per-tick replaced counts add up to the swap's own n_label_replaced counter."""
    if not isinstance(c5, dict):
        return [f"no C5 record ({BHD_C5_FILE} next to the selfcheck): the per-tick reachability of the label has not been measured for this arm"]
    bad = []
    if c5.get("schema") != BHD_C5_SCHEMA:
        bad.append(f"C5 schema reads {c5.get('schema')!r}, expected {BHD_C5_SCHEMA!r}")
    if c5.get("arm") != arm:
        bad.append(f"C5 record names arm {c5.get('arm')!r}, not {arm!r}")
    if c5.get("label") != BHD_LABEL:
        bad.append(f"C5 record's label reads {c5.get('label')!r}, expected {BHD_LABEL!r}")
    if not sc_sha or c5.get("selfcheck_sha256") != sc_sha:
        bad.append(f"C5 record's selfcheck_sha256 {str(c5.get('selfcheck_sha256'))[:12]} is not this selfcheck's {str(sc_sha)[:12]}")
    pr = c5.get("probe") or {}
    rep_t = {str(k): v for k, v in (pr.get("replaced_by_tick") or {}).items()}
    for t in BHD_C5_TICKS:
        v = rep_t.get(str(t))
        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            bad.append(f"C5: speed_v1 replaced {v!r} rows at tick {t} (> 0 required at each of ticks {list(BHD_C5_TICKS)})")
    if not (isinstance(pr.get("steps"), int) and pr["steps"] > 0 and pr.get("p") == 1.0):
        bad.append(f"C5 probe ran {pr.get('steps')!r} steps at p {pr.get('p')!r}: expected > 0 steps at p 1.0")
    cons = c5.get("consistency") or {}
    if cons.get("sum_replaced_by_tick") != cons.get("sum_n_label_replaced") or not isinstance(cons.get("sum_n_label_replaced"), int) or cons["sum_n_label_replaced"] <= 0:
        bad.append(f"C5 per-tick replaced sum {cons.get('sum_replaced_by_tick')!r} != the swap's own n_label_replaced sum {cons.get('sum_n_label_replaced')!r} (or zero)")
    if c5.get("selfcheck_ok") is not True:
        bad.append("C5: the trainer's own selfcheck inside the recorder did not pass")
    return bad


def bhd_share_problems(summary) -> list:
    """C5, post-training half (kit9's share rule, kept): the run record's dagger_label_replaced / dagger_rows >= 0.30 (the label at dose 0.5 reached the batches). Pure; used by bhd_arm_run."""
    if not isinstance(summary, dict):
        return ["no run record"]
    r, n = summary.get("dagger_label_replaced"), summary.get("dagger_rows")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (r, n)) or n <= 0:
        return [f"dagger_label_replaced {r!r} / dagger_rows {n!r}: no share can be computed"]
    if r / n < BHD_SHARE_MIN:
        return [f"C5 share: dagger_label_replaced / dagger_rows = {r}/{n} = {r / n:.4f} < {BHD_SHARE_MIN} (the label did not reach the batches)"]
    return []


def bhd_pins_problems(toks, pair_toks, root: str, sc: dict | None, arm: str, c5=None, sc_sha: str | None = None) -> list:
    """C-BHD-PINS: everything the card pins for a BHD arm that is not an argv-flag comparison.
      * argv pins (--along-head on, dose 0.5, --dagger-label speed_v1, no cache / mode / base / kin-tb flag)
      * T6's bank: the arm's and the pair's --dagger-bank are the literal path of T6 for the seed and its sha256 is the literal one (and bank.json hashes to it); bank.json ticks [1, 2, 3]
      * the trainer and tree are tree_l2b (root basename), its three patched files hash to the card's full sha256 and the two untouched data files to T7_TREE_PINS' prefixes
      * the selfcheck (bhd_selfcheck_problems) and the per-tick label-reach record (bhd_c5_problems)
    """
    kind, seed = RH_ARMS[arm]
    bad = []
    a, b = parse_argv(toks), parse_argv(pair_toks)
    bad += bhd_argv_pins(a, seed)
    bk, bkp = (a.get("--dagger-bank") or [""])[0], (b.get("--dagger-bank") or [""])[0]
    want_bk, want_sha = L2B_BANK[seed]
    if _norm_path(bk) != want_bk or _norm_path(bkp) != want_bk:
        bad.append(f"BHD --dagger-bank {bk!r} / the pair's {bkp!r} is not T6's {want_bk!r}")
    shd, shp = (a.get("--dagger-bank-sha256") or [""])[0], (b.get("--dagger-bank-sha256") or [""])[0]
    if shd != want_sha or shp != want_sha:
        bad.append(f"--dagger-bank-sha256 {shd[:12]!r} / the pair's {shp[:12]!r} is not T6's {want_sha[:12]!r}")
    bj = os.path.join(bk, "bank.json")
    if not os.path.isfile(bj) or sha_file(bj) != shd:
        bad.append("the bank's manifest bank.json does not hash to --dagger-bank-sha256")
    elif json.load(open(bj, encoding="utf-8")).get("common", {}).get("ticks") != L2B_TICKS:
        bad.append(f"the bank's ticks do not read {L2B_TICKS}")
    if os.path.basename(root.rstrip("/\\\\")) != L2B_TREE_BASENAME:
        bad.append(f"the trainer tree {root!r} is not {L2B_TREE_BASENAME} (tree_recov's trainer under the BHD name is refused)")
    for rel, full in L2B_TREE_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or sha_file(fp) != full:
            bad.append(f"{rel} under the tree does not hash to the card's {full[:12]}...")
    for rel, pre in L2B_TREE_PREFIX_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or not sha_file(fp).startswith(pre):
            bad.append(f"{rel} under the tree does not hash to {pre}...")
    bad += bhd_selfcheck_problems(sc)
    bad += bhd_c5_problems(c5, arm, sc_sha)
    return bad


'''
rep('\nT6_TICKS = [1, 2, 3]\n', '\n' + BLOCK + 'T6_TICKS = [1, 2, 3]\n')
# 5. pair dispatch, required checks, mint
rep('        return l2b_pair_problems(toks, pair_toks, arm, token)\n', '        return l2b_pair_problems(toks, pair_toks, arm, token)\n    if arm in RH_ARMS and RH_ARMS[arm][0] == "BHD":                                      # BHD: the BHD <-> T9 pair\n        return bhd_pair_problems(toks, pair_toks, arm, token)\n')
rep('REQUIRED_L2B = ("C-L2B-PINS",)\n', 'REQUIRED_L2B = ("C-L2B-PINS",)\nREQUIRED_BHD = ("C-BHD-PINS",)\n')
rep('(REQUIRED_L2B if RH_ARMS[arm][0] == "L2B" else ())', '(REQUIRED_L2B if RH_ARMS[arm][0] == "L2B" else ()) + (REQUIRED_BHD if RH_ARMS[arm][0] == "BHD" else ())')
rep('        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"',
    '        if kind == "BHD":\n'
    '            _c5p = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), BHD_C5_FILE) if getattr(a, "selfcheck", "") else ""\n'
    '            _c5 = json.load(open(_c5p, encoding="utf-8")) if _c5p and os.path.isfile(_c5p) else None\n'
    '            put("C-BHD-PINS", bhd_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None) if pair is not None else ["no --pair-argv (the T9 pair)"], tree_root=a.root,\n'
    '                c5_record_sha256=sha_file(_c5p) if _c5 is not None else None)\n'
    '        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"')

out = s.replace("\n", nl) if nl == "\r\n" else s
open(DST, "w", encoding="utf-8", newline="").write(out)
print("wrote", DST, len(n_done), "replacements; sha256", hashlib.sha256(out.encode("utf-8")).hexdigest())
