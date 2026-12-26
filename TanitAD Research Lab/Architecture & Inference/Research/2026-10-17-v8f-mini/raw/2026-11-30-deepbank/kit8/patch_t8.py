#!/usr/bin/env python3
"""patch_t8.py -- builds kit8/dscale10k_check_t8.py from kit7/dscale10k_check_t7.py (the RECOV_V1 checker, which is T6's checker + the T7 kind) by exact string replacements, each asserted to apply
once (the same style as kit7/patch_t7.py). kit7's files and every other kit file stay untouched. The T8 kind (PREREG_SPEEDDB): T8_s0 / T8_s1 = T6_sK + --dagger-label speed_v1 and NOTHING else
(no label cache, no mode, no base), the T6 bank, the dose 0.1, the tree_recov trainer, a selfcheck that carries speed_v1 with eligibility UNCHANGED, and the per-tick reachability record C5.
usage: patch_t8.py"""
import hashlib, os, sys

KIT8 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
SRC = "F:/TanitAD-scratch/rollhist/deepbank/kit7/dscale10k_check_t7.py"
DST = KIT8 + "/dscale10k_check_t8.py"
src = open(SRC, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in src else "\n"
s = src.replace("\r\n", "\n")
n_done = []


def rep(old, new, count=1):
    global s
    c = s.count(old)
    assert c == count, f"expected {count} occurrence(s), found {c}: {old[:90]!r}"
    s = s.replace(old, new)
    n_done.append(old[:50])


rep('"""[RECOV_V1 build:', '"""[SPEEDDB build: dscale10k_check_t8.py = dscale10k_check_t7.py (RECOV_V1) + the T8 kind: T8_s0 / T8_s1 = T6_sK + --dagger-label speed_v1, no cache flag (patch_t8.py); PREREG_SPEEDDB + BUILDCHECK_T8]\n[RECOV_V1 build:')

# 1. the kind
rep('L3_KINDS = ("D3K", "D9K", "T6", "T7")', 'L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8")')
rep('L3_STEPS = {"D3K": 3000, "D9K": 9000, "T6": 3000, "T7": 3000}', 'L3_STEPS = {"D3K": 3000, "D9K": 9000, "T6": 3000, "T7": 3000, "T8": 3000}')
rep('"T7_s0": ("T7", 0), "T7_s1": ("T7", 1)}', '"T7_s0": ("T7", 0), "T7_s1": ("T7", 1), "T8_s0": ("T8", 0), "T8_s1": ("T8", 1)}')

# 2. the allowed additions of the argv rule: the label flag for T8; the cache flag stays T7's / RK's only (a cache flag on T8 is "not an allowed addition")
rep('({"--dagger-label"} if kind in ("RL", "RK", "T7") else set())', '({"--dagger-label"} if kind in ("RL", "RK", "T7", "T8") else set())')

# 3. the bank pin and the ticks pin extend to T8 (the T6 bank, deepbank/bank/sK)
rep('(kind in ("T6", "T7") and not bk3.endswith(f"/deepbank/bank/s{seed}"))', '(kind in ("T6", "T7", "T8") and not bk3.endswith(f"/deepbank/bank/s{seed}"))')
rep('    if kind not in ("T6", "T7"):\n        return []\n    if b is None:', '    if kind not in ("T6", "T7", "T8"):\n        return []\n    if b is None:')

# 4. the literal T8 pins inside the argv rule
rep('        if kind == "T7":\n            bad += t7_argv_pins(a, seed)\n', '        if kind == "T7":\n            bad += t7_argv_pins(a, seed)\n        if kind == "T8":\n            bad += t8_argv_pins(a, seed)\n')

# 5. the helpers: argv pins, pair, pins + the C5 record, inserted before T6_TICKS
HELPERS = '''
# ------------------------------------------------------------------------------------------------ SPEEDDB (T8): the checker pins of PREREG_SPEEDDB + BUILDCHECK_T8
T8_LABEL = "speed_v1"
T8_P = "0.1"
T8_C5_TICKS = (1, 2, 3)
T8_C5_FILE = "c5_t8.json"          # written by kit8/t8_c5.py next to the selfcheck it ran (same process), read here
T8_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb")


def t8_argv_pins(a: dict, seed) -> list:
    """label = speed_v1 present and exact (one token); dose exactly 0.1; NO label-cache / mode / base / kin-tb flag. ``a`` = parse_argv(toks)."""
    bad = []
    if a.get("--dagger-label") != [T8_LABEL]:
        bad.append(f"T8 --dagger-label reads {a.get('--dagger-label')}, the arm's only label is [{T8_LABEL!r}] (absent = the trainer's default `human` runs T6 under this name)")
    if a.get("--dagger-p") != [T8_P]:
        bad.append(f"T8 --dagger-p reads {a.get('--dagger-p')}, the card's only dose is [{T8_P!r}]")
    for f in T8_NO_FLAGS:
        if f in a:
            bad.append(f"T8 names {f} {a[f]}: the arm is T6's argv + --dagger-label speed_v1 and nothing else (speed_v1 needs no cache; BUILDCHECK_T8 task 3)")
    return bad


def t8_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of a T8 arm: its pair is T6 of the SAME seed. The flag sets differ in exactly --dagger-label (T8 only); every shared flag is equal EXCEPT --out (each its own, naming its arm). Bank, bank
    sha256, init, dose, seed, steps, readout token and kappa are therefore the same."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "T8":
        return [f"{arm!r} is not a T8 arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a != ["--dagger-label"]:
        bad.append(f"flags only on the T8 side: {only_a}, expected exactly ['--dagger-label']")
    if only_b:
        bad.append(f"flags only on the T6 pair's side: {only_b}")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f != "--out":
            bad.append(f"flag {f}: {a[f]} differs from the T6 pair's {b[f]} (the pair differs in --out and --dagger-label only)")
    if f"/T6_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /T6_s{seed}/")
    if f"/T8_s{seed}/" not in _norm_path(" ".join(a.get("--out") or []) + "/"):
        bad.append(f"the arm's --out {a.get('--out')} does not name /T8_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def t8_c5_problems(c5, arm: str, sc_sha: str | None) -> list:
    """C5 (PREREG_SPEEDDB controls): the per-tick reachability record of THIS arm's selfcheck (kit8/t8_c5.py). Recomputed from the counts here, never read from the record's own verdict:
    the record binds the selfcheck file by sha256; speed_v1 replaced > 0 rows at EACH of ticks 1, 2 and 3 in the probe; the per-tick replaced counts add up to the swap's own n_label_replaced counter."""
    if not isinstance(c5, dict):
        return [f"no C5 record ({T8_C5_FILE} next to the selfcheck): the per-tick reachability of the label has not been measured for this arm"]
    bad = []
    if c5.get("schema") != "t8-c5-v1":
        bad.append(f"C5 schema reads {c5.get('schema')!r}")
    if c5.get("arm") != arm:
        bad.append(f"C5 record names arm {c5.get('arm')!r}, not {arm!r}")
    if c5.get("label") != T8_LABEL:
        bad.append(f"C5 record's label reads {c5.get('label')!r}, expected {T8_LABEL!r}")
    if not sc_sha or c5.get("selfcheck_sha256") != sc_sha:
        bad.append(f"C5 record's selfcheck_sha256 {str(c5.get('selfcheck_sha256'))[:12]} is not this selfcheck's {str(sc_sha)[:12]}")
    pr = c5.get("probe") or {}
    rep_t = {str(k): v for k, v in (pr.get("replaced_by_tick") or {}).items()}
    for t in T8_C5_TICKS:
        v = rep_t.get(str(t))
        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            bad.append(f"C5: speed_v1 replaced {v!r} rows at tick {t} (> 0 required at each of ticks {list(T8_C5_TICKS)})")
    if not (isinstance(pr.get("steps"), int) and pr["steps"] > 0 and pr.get("p") == 1.0):
        bad.append(f"C5 probe ran {pr.get('steps')!r} steps at p {pr.get('p')!r}: expected > 0 steps at p 1.0")
    cons = c5.get("consistency") or {}
    if cons.get("sum_replaced_by_tick") != cons.get("sum_n_label_replaced") or not isinstance(cons.get("sum_n_label_replaced"), int) or cons["sum_n_label_replaced"] <= 0:
        bad.append(f"C5 per-tick replaced sum {cons.get('sum_replaced_by_tick')!r} != the swap's own n_label_replaced sum {cons.get('sum_n_label_replaced')!r} (or zero)")
    if c5.get("selfcheck_ok") is not True:
        bad.append("C5: the trainer's own selfcheck inside the recorder did not pass")
    return bad


def t8_pins_problems(toks, pair_toks, root: str, sc: dict | None, arm: str, c5=None, sc_sha: str | None = None) -> list:
    """C-T8-PINS: everything the card pins for a T8 arm that is not an argv-flag comparison.
      * argv pins (label speed_v1, dose 0.1, no cache / mode / base flag); the bank is the T6 pair's, same path and sha256 (and the file hashes to it)
      * the trainer and tree are tree_recov's (root basename; the three code files' sha256 prefixes = T7_TREE_PINS)
      * the selfcheck's build: label speed_v1, NO cache (levers and record), eligibility UNCHANGED (n_eligible_after == n_eligible), the DAgger probe passed and its rl_label_rows_changed > 0
      * C5: the per-tick reachability record (t8_c5_problems)
    """
    kind, seed = RH_ARMS[arm]
    bad = []
    a, b = parse_argv(toks), parse_argv(pair_toks)
    bad += t8_argv_pins(a, seed)
    bk, bkp = (a.get("--dagger-bank") or [""])[0], (b.get("--dagger-bank") or [""])[0]
    if _norm_path(bk) != _norm_path(bkp) or not _norm_path(bk).endswith(f"/deepbank/bank/s{seed}"):
        bad.append(f"T8 --dagger-bank {bk!r} is not the T6 pair's {bkp!r} (.../deepbank/bank/s{seed})")
    shd, shp = (a.get("--dagger-bank-sha256") or [""])[0], (b.get("--dagger-bank-sha256") or [""])[0]
    bj = os.path.join(bk, "bank.json")
    if shd != shp:
        bad.append("--dagger-bank-sha256 differs from the T6 pair's")
    if not os.path.isfile(bj) or sha_file(bj) != shd:
        bad.append("the bank's manifest bank.json does not hash to --dagger-bank-sha256")
    if os.path.basename(root.rstrip("/\\\\")) != T7_TREE_BASENAME:
        bad.append(f"the trainer tree {root!r} is not tree_recov (tree_db's trainer under the T8 name is refused)")
    for rel, pre in T7_TREE_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or not sha_file(fp).startswith(pre):
            bad.append(f"{rel} under the tree does not hash to the card's {pre}...")
    if sc is None:
        return bad + ["no selfcheck: the trainer's --selfcheck-only record of THIS T8 argv"]
    lev = sc.get("levers", {})
    lab = {str(x) for x in _find_key(lev, "dagger_label")}
    if lab != {T8_LABEL}:
        bad.append(f"the built levers carry dagger_label {sorted(lab)}, expected [{T8_LABEL!r}]")
    for key in ("dagger_label_cache", "dagger_label_cache_sha256"):
        vals = {str(x) for x in _find_key(lev, key) if x not in (None, "")}
        if vals:
            bad.append(f"the built levers carry {key} {sorted(vals)}: T8 builds with no label cache")
    sl = (((sc.get("info") or {}).get("dagger") or {}).get("speed_label")) or {}
    if sl.get("label") != T8_LABEL:
        bad.append(f"the selfcheck's label record reads {sl.get('label')!r}, expected {T8_LABEL!r}")
    if "label_cache" in sl:
        bad.append("the selfcheck's label record carries a label_cache block: T8 builds with no cache")
    ne, na = sl.get("n_eligible"), sl.get("n_eligible_after")
    if not (isinstance(ne, int) and isinstance(na, int) and ne > 0 and na == ne):
        bad.append(f"eligibility is not unchanged: n_eligible {ne!r}, n_eligible_after {na!r} (speed_v1 leaves the eligible index as it is)")
    ne_ = sl.get("n_emitted")
    if not (isinstance(ne_, int) and ne_ > 0):
        bad.append(f"the labeller emitted {ne_!r} labels (> 0 required)")
    dp = sc.get("dagger_probe") or {}
    if dp.get("pass") is not True:
        bad.append("the selfcheck's dagger_probe does not read pass")
    rc = dp.get("rl_label_rows_changed")
    if not (isinstance(rc, int) and rc > 0):
        bad.append(f"dagger_probe.rl_label_rows_changed reads {rc!r}: the label does not reach the batch (> 0 required)")
    bad += t8_c5_problems(c5, arm, sc_sha)
    return bad


T6_TICKS = [1, 2, 3]
'''
rep('\nT6_TICKS = [1, 2, 3]\n', HELPERS)

# 6. pair dispatch
rep('    if arm in RH_ARMS and RH_ARMS[arm][0] == "T7":                                       # RECOV_V1: the T7 <-> T6 pair\n        return t7_pair_problems(toks, pair_toks, arm, token)\n',
    '    if arm in RH_ARMS and RH_ARMS[arm][0] == "T7":                                       # RECOV_V1: the T7 <-> T6 pair\n        return t7_pair_problems(toks, pair_toks, arm, token)\n'
    '    if arm in RH_ARMS and RH_ARMS[arm][0] == "T8":                                       # SPEEDDB: the T8 <-> T6 pair\n        return t8_pair_problems(toks, pair_toks, arm, token)\n')

# 7. required checks + the mint's new check
rep('REQUIRED_T7 = ("C-T7-PINS",)\n', 'REQUIRED_T7 = ("C-T7-PINS",)\nREQUIRED_T8 = ("C-T8-PINS",)\n')
rep('(REQUIRED_T7 if RH_ARMS[arm][0] == "T7" else ())', '(REQUIRED_T7 if RH_ARMS[arm][0] == "T7" else ()) + (REQUIRED_T8 if RH_ARMS[arm][0] == "T8" else ())')
rep('        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"',
    '        if kind == "T8":\n'
    '            _c5p = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), T8_C5_FILE) if getattr(a, "selfcheck", "") else ""\n'
    '            _c5 = json.load(open(_c5p, encoding="utf-8")) if _c5p and os.path.isfile(_c5p) else None\n'
    '            put("C-T8-PINS", t8_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None) if pair is not None else ["no --pair-argv (the T6 pair)"], tree_root=a.root,\n'
    '                c5_record_sha256=sha_file(_c5p) if _c5 is not None else None)\n'
    '        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"')

out = s.replace("\n", nl) if nl == "\r\n" else s
open(DST, "w", encoding="utf-8", newline="").write(out)
print("wrote", DST, len(n_done), "replacements; sha256", hashlib.sha256(out.encode("utf-8")).hexdigest())
