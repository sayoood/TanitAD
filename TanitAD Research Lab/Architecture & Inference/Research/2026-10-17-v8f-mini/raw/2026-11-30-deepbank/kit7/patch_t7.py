#!/usr/bin/env python3
"""patch_t7.py -- builds kit7/dscale10k_check_t7.py from kit2/dscale10k_check_db.py (the DEEPBANK checker, T6) by exact string replacements, each asserted to apply once
(the DRAFT_GDVB_recov_v1.md checker pins). T6's checker and every other kit file stay untouched.  usage: patch_t7.py"""
import hashlib, os, sys

KIT7 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
SRC = "F:/TanitAD-scratch/rollhist/deepbank/kit2/dscale10k_check_db.py"
DST = KIT7 + "/dscale10k_check_t7.py"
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


rep('"""[DEEPBANK build:', '"""[RECOV_V1 build: dscale10k_check_t7.py = dscale10k_check_db.py (DEEPBANK, T6) + the T7 kind: T7_s0 / T7_s1 = T6_sK + --dagger-label recov_v1 + --dagger-label-cache (patch_t7.py); PREREG_RECOV_V1 + AM1]\n[DEEPBANK build:')

# 1. the kind
rep('L3_KINDS = ("D3K", "D9K", "T6")', 'L3_KINDS = ("D3K", "D9K", "T6", "T7")')
rep('L3_STEPS = {"D3K": 3000, "D9K": 9000, "T6": 3000}', 'L3_STEPS = {"D3K": 3000, "D9K": 9000, "T6": 3000, "T7": 3000}')
rep('"T6_s0": ("T6", 0), "T6_s1": ("T6", 1)}', '"T6_s0": ("T6", 0), "T6_s1": ("T6", 1), "T7_s0": ("T7", 0), "T7_s1": ("T7", 1)}')

# 2. the allowed additions of the argv rule: exactly the two label flags, for T7 only
rep('({"--dagger-label"} if kind in ("RL", "RK") else set()) | ({RK_CACHE_FLAG} if kind == "RK" else set())',
    '({"--dagger-label"} if kind in ("RL", "RK", "T7") else set()) | ({RK_CACHE_FLAG} if kind in ("RK", "T7") else set())')

# 3. the bank pin and the ticks pin extend to T7 (the T6 bank, deepbank/bank/sK)
rep('(kind == "T6" and not bk3.endswith(f"/deepbank/bank/s{seed}"))', '(kind in ("T6", "T7") and not bk3.endswith(f"/deepbank/bank/s{seed}"))')
rep('    if kind != "T6":\n        return []\n    if b is None:', '    if kind not in ("T6", "T7"):\n        return []\n    if b is None:')

# 4. the literal T7 pins inside the argv rule (before the generic dose check of the L3 kinds)
rep('        if kind == "RH" or kind in L3_KINDS:\n            if a.get("--dagger-p")',
    '        if kind == "T7":\n            bad += t7_argv_pins(a, seed)\n        if kind == "RH" or kind in L3_KINDS:\n            if a.get("--dagger-p")')

# 5. the helper functions: pins, pair, selfcheck pins. Inserted before rh_argv_problems' neighbour `T6_TICKS`.
HELPERS = '''
# ------------------------------------------------------------------------------------------------ RECOV_V1 (T7): the checker pins of DRAFT_GDVB_recov_v1.md section 2
T7_LABEL = "recov_v1"
T7_P = "0.1"
T7_CACHE_DIR = "C:/Users/Admin/deepbank/recov_cache"
T7_TREE_PINS = {"stack/scripts/v8f_mini_train.py": "bc0847b6", "stack/tanitad/data/v8f_dagger.py": "8d5d3217", "stack/tanitad/data/v8f_recovery.py": "af0add3f"}   # card PREREG_RECOV_V1: tree_recov's three code files (sha256 prefixes)
T7_TREE_BASENAME = "tree_recov"


def t7_cache_path(seed) -> str:
    return f"{T7_CACHE_DIR}/s{seed}_{T7_LABEL}.npz"


def t7_argv_pins(a: dict, seed) -> list:
    """label = recov_v1 present and exact (one token); dose exactly 0.1; the cache path is this seed's; the bank is the T6 bank path of this seed. ``a`` = parse_argv(toks)."""
    bad = []
    if a.get("--dagger-label") != [T7_LABEL]:
        bad.append(f"T7 --dagger-label reads {a.get('--dagger-label')}, the arm's only label is [{T7_LABEL!r}] (absent = the trainer's default `human` runs T6 under this name)")
    if a.get("--dagger-p") != [T7_P]:
        bad.append(f"T7 --dagger-p reads {a.get('--dagger-p')}, the card's only dose is [{T7_P!r}]")
    kc = [_norm_path(x) for x in (a.get(RK_CACHE_FLAG) or [])]
    if kc != [t7_cache_path(seed)]:
        bad.append(f"T7 {RK_CACHE_FLAG} reads {kc}, the only cache for this arm is [{t7_cache_path(seed)!r}]")
    return bad


def t7_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of a T7 arm: its pair is T6 of the SAME seed. The flag sets differ in exactly --dagger-label and --dagger-label-cache (T7 only); every shared flag is equal EXCEPT --out (each its own,
    naming its arm). Bank, bank sha256, init, dose, seed, steps, readout token and kappa are therefore the same."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "T7":
        return [f"{arm!r} is not a T7 arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a != ["--dagger-label", RK_CACHE_FLAG]:
        bad.append(f"flags only on the T7 side: {only_a}, expected exactly ['--dagger-label', {RK_CACHE_FLAG!r}]")
    if only_b:
        bad.append(f"flags only on the T6 pair's side: {only_b}")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f != "--out":
            bad.append(f"flag {f}: {a[f]} differs from the T6 pair's {b[f]} (the pair differs in --out, --dagger-label and --dagger-label-cache only)")
    if f"/T6_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /T6_s{seed}/")
    if f"/T7_s{seed}/" not in _norm_path(" ".join(a.get("--out") or []) + "/"):
        bad.append(f"the arm's --out {a.get('--out')} does not name /T7_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def t7_pins_problems(toks, pair_toks, root: str, sc: dict | None, arm: str) -> list:
    """C-T7-PINS: everything the card pins for a T7 arm that is not an argv-flag comparison.
      * argv pins (label, dose, cache path); the bank is the T6 pair's, same path and sha256 (and the file hashes to it)
      * the cache file exists and its sha256 equals ``levers.dagger.dagger_label_cache_sha256`` of the trainer's selfcheck and the sha256 the selfcheck's load read
      * the trainer and tree are tree_recov's (root basename; the three code files' sha256 prefixes) and the cache header names this tree's labeller and dagger module
      * the selfcheck's build: label recov_v1, cache READ (the labeller did not run), eligibility widened, the DAgger probe passed
    """
    kind, seed = RH_ARMS[arm]
    bad = []
    a, b = parse_argv(toks), parse_argv(pair_toks)
    bad += t7_argv_pins(a, seed)
    bk, bkp = (a.get("--dagger-bank") or [""])[0], (b.get("--dagger-bank") or [""])[0]
    if _norm_path(bk) != _norm_path(bkp) or not _norm_path(bk).endswith(f"/deepbank/bank/s{seed}"):
        bad.append(f"T7 --dagger-bank {bk!r} is not the T6 pair's {bkp!r} (.../deepbank/bank/s{seed})")
    shd, shp = (a.get("--dagger-bank-sha256") or [""])[0], (b.get("--dagger-bank-sha256") or [""])[0]
    bj = os.path.join(bk, "bank.json")
    if shd != shp:
        bad.append("--dagger-bank-sha256 differs from the T6 pair's")
    if not os.path.isfile(bj) or sha_file(bj) != shd:
        bad.append("the bank's manifest bank.json does not hash to --dagger-bank-sha256")
    if os.path.basename(root.rstrip("/\\\\")) != T7_TREE_BASENAME:
        bad.append(f"the trainer tree {root!r} is not tree_recov (tree_db's trainer under the T7 name is refused)")
    for rel, pre in T7_TREE_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or not sha_file(fp).startswith(pre):
            bad.append(f"{rel} under the tree does not hash to the card's {pre}...")
    cp = (a.get(RK_CACHE_FLAG) or [""])[0]
    csha = sha_file(cp) if os.path.isfile(cp) else None
    if csha is None:
        bad.append(f"the cache file {cp!r} does not exist")
    if sc is None:
        return bad + ["no selfcheck: the trainer's --selfcheck-only record of THIS T7 argv"]
    lab = {str(x) for x in _find_key(sc.get("levers", {}), "dagger_label")}
    if lab != {T7_LABEL}:
        bad.append(f"the built levers carry dagger_label {sorted(lab)}, expected [{T7_LABEL!r}]")
    cs = {str(x) for x in _find_key(sc.get("levers", {}), "dagger_label_cache_sha256")}
    if csha is None or cs != {csha}:
        bad.append(f"levers.dagger.dagger_label_cache_sha256 reads {sorted(cs)}, the cache file hashes to {csha!r}")
    cpath = {_norm_path(str(x)) for x in _find_key(sc.get("levers", {}), "dagger_label_cache")}
    if cpath != {_norm_path(cp)}:
        bad.append(f"levers.dagger.dagger_label_cache reads {sorted(cpath)}, the argv names {_norm_path(cp)!r}")
    sl = (((sc.get("info") or {}).get("dagger") or {}).get("speed_label")) or {}
    if sl.get("label") != T7_LABEL:
        bad.append(f"the selfcheck's label record reads {sl.get('label')!r}")
    lc = sl.get("label_cache") or {}
    if lc.get("read") is not True:
        bad.append("the selfcheck did not READ the cache (the labeller ran inside the gate): the cache must exist before the smoke")
    if lc.get("sha256") != csha:
        bad.append(f"the selfcheck's cache sha256 {str(lc.get('sha256'))[:12]} != the file's {str(csha)[:12]}")
    hd = lc.get("header") or {}
    for key, rel in (("labeller_sha256", "stack/tanitad/data/v8f_recovery.py"), ("dagger_sha256", "stack/tanitad/data/v8f_dagger.py")):
        fp = os.path.join(root, *rel.split("/"))
        if os.path.isfile(fp) and hd.get(key) != sha_file(fp):
            bad.append(f"the cache header's {key} is not this tree's {rel}")
    ne, na = sl.get("n_eligible"), sl.get("n_eligible_after")
    if not (isinstance(ne, int) and isinstance(na, int) and na > ne):
        bad.append(f"eligibility did not widen: n_eligible {ne!r}, n_eligible_after {na!r}")
    if not ((sc.get("dagger_probe") or {}).get("pass") is True):
        bad.append("the selfcheck's dagger_probe does not read pass")
    return bad


T6_TICKS = [1, 2, 3]
'''
rep('\nT6_TICKS = [1, 2, 3]\n', HELPERS)

# 6. pair dispatch
rep('    if arm in RH_ARMS and RH_ARMS[arm][0] == "T6":                                       # DEEPBANK: the T6 <-> D3K pair\n        return t6_pair_problems(toks, pair_toks, arm, token)\n',
    '    if arm in RH_ARMS and RH_ARMS[arm][0] == "T6":                                       # DEEPBANK: the T6 <-> D3K pair\n        return t6_pair_problems(toks, pair_toks, arm, token)\n'
    '    if arm in RH_ARMS and RH_ARMS[arm][0] == "T7":                                       # RECOV_V1: the T7 <-> T6 pair\n        return t7_pair_problems(toks, pair_toks, arm, token)\n')

# 7. required checks + the mint's new check
rep('REQUIRED_RH_B0 = ("C-RH-PAIR", "G-DAGGER-B0")', 'REQUIRED_T7 = ("C-T7-PINS",)\nREQUIRED_RH_B0 = ("C-RH-PAIR", "G-DAGGER-B0")')
rep('(REQUIRED_RH_RH if RH_ARMS[arm][0] in RH_LIKE else REQUIRED_RH_B0)', '(REQUIRED_RH_RH if RH_ARMS[arm][0] in RH_LIKE else REQUIRED_RH_B0) + (REQUIRED_T7 if RH_ARMS[arm][0] == "T7" else ())')
rep('        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"',
    '        if kind == "T7":\n            put("C-T7-PINS", t7_pins_problems(toks, pair, a.root, sc, arm) if pair is not None else ["no --pair-argv (the T6 pair)"], tree_root=a.root,\n                cache_sha256=sha_file((parse_argv(toks).get(RK_CACHE_FLAG) or [""])[0]) if os.path.isfile((parse_argv(toks).get(RK_CACHE_FLAG) or [""])[0]) else None)\n'
    '        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"')

# 8. the cache file is a bound data file (the token refuses a changed cache at run time)
rep('DATA_BIND_FLAGS = ("--v9-train", "--lead-train", "--speed-train", "--tracks", "--join-train", "--p10", "--init-ckpt", "--tac-src-clips")',
    'DATA_BIND_FLAGS = ("--v9-train", "--lead-train", "--speed-train", "--tracks", "--join-train", "--p10", "--init-ckpt", "--tac-src-clips", "--dagger-label-cache")')

out = s.replace("\n", nl) if nl == "\r\n" else s
open(DST, "w", encoding="utf-8", newline="").write(out)
print("wrote", DST, len(n_done), "replacements; sha256", hashlib.sha256(out.encode("utf-8")).hexdigest())
