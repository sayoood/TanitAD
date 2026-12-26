#!/usr/bin/env python3
"""patch_checker_l2b.py -- builds kit10/dscale10k_check_l2b.py from kit9/dscale10k_check_t9.py (read only) by exact string replacements, each asserted to apply the expected number of times.
The L2B kind (PREREG_L2_B + AM1): L2B_sK = T6_sK's argv of record with EXACTLY --out -> runs/L2B_sK/train and `--along-head on` appended. It rides the L3 / T6 machinery (L3_KINDS, RH_LIKE: the template, bank, steps, init,
tree-name checks of T6) with these differences: the template check allows the one added flag --along-head; the pair is T6_sK (flag set = T6's + --along-head, values equal except --out); required check C-L2B-PINS
(argv pins, T6's bank by literal path and sha256, ticks [1,2,3], tree_l2b by name with the three patched code files' full sha256 and the two untouched data files' prefixes, the selfcheck's levers and along_head_probe numbers
RECOMPUTED here, no C5 record). T6 / T7 / T8 / T9 behaviour is unchanged.  usage: patch_checker_l2b.py"""
import hashlib, os, sys

KIT10 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
SRC = "F:/TanitAD-scratch/rollhist/deepbank/kit9/dscale10k_check_t9.py"
DST = KIT10 + "/dscale10k_check_l2b.py"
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


rep('"""[DOSE build:', '"""[L2B build: dscale10k_check_l2b.py = dscale10k_check_t9.py + the L2B kind (patch_checker_l2b.py; PREREG_L2_B + AM1): L2B_sK = T6_sK + --along-head on]\n[DOSE build:')
# 1. kinds / arms / steps
rep('L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9")', 'L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9", "L2B")')
rep('"T9": 3000}', '"T9": 3000, "L2B": 3000}')
rep('"T9_s0": ("T9", 0), "T9_s1": ("T9", 1)}', '"T9_s0": ("T9", 0), "T9_s1": ("T9", 1), "L2B_s0": ("L2B", 0), "L2B_s1": ("L2B", 1)}')
# 2. the template check: the one added flag; bank path as T6's; ticks as T6's
rep('({"--dagger-label"} if kind in ("RL", "RK", "T7", "T8", "T9") else set())', '({"--dagger-label"} if kind in ("RL", "RK", "T7", "T8", "T9") else set()) | ({"--along-head"} if kind == "L2B" else set())')
rep('(kind in ("T6", "T7", "T8", "T9") and not bk3.endswith(f"/deepbank/bank/s{seed}"))', '(kind in ("T6", "T7", "T8", "T9", "L2B") and not bk3.endswith(f"/deepbank/bank/s{seed}"))')
rep('    if kind not in ("T6", "T7", "T8", "T9"):\n        return []\n    if b is None:', '    if kind not in ("T6", "T7", "T8", "T9", "L2B"):\n        return []\n    if b is None:')
rep('        if kind == "T9":\n            bad += t9_argv_pins(a, seed)\n', '        if kind == "T9":\n            bad += t9_argv_pins(a, seed)\n        if kind == "L2B":\n            bad += l2b_argv_pins(a, seed)\n')

# 3. the L2B block (before T6_TICKS)
BLOCK = '''# ------------------------------------------------------------------------------------------------ L2B: the checker pins of PREREG_L2_B (+ AM1): T6_sK + `--along-head on`
L2B_TREE_BASENAME = "tree_l2b"
L2B_TREE_PINS = {"stack/scripts/v8f_mini_train.py": "1a815f2250c316d06e85003d1de8c98170710b5b07d046c57fbaff39e575e4e5",       # the three patched files (patch_l2b.py), FULL sha256
                 "stack/tanitad/models/v8f_mini.py": "976803aeb83fd8957e5fe83da087b72001779f5741ee8f2faea76009db88e25a",
                 "stack/tests/test_v8f_along_head.py": "917eb2274005808eb830aa0184e6567317b726a44e5fadd67ee9bc5ec7da5336"}
L2B_TREE_PREFIX_PINS = {k: v for k, v in T7_TREE_PINS.items() if k != "stack/scripts/v8f_mini_train.py"}         # the two untouched data files of tree_recov
L2B_BANK = {0: ("C:/Users/Admin/deepbank/bank/s0", "416b873352777ad365ece33ad91fecd9902fb73a5e9f05c61e9e64e2ba3ab082"),
            1: ("C:/Users/Admin/deepbank/bank/s1", "1b37729304fd046deab79be219a5268bcf70f51ab1b8503cd386dfe7a5cbe302")}     # T6's banks (path and sha256 of bank.json)
L2B_P = "0.1"
L2B_TICKS = [1, 2, 3]
L2B_ID_MAX = 0.0                 # PREREG C2: identity_max_abs == 0.0 (the zero-initialised head is the identity)
L2B_BIAS_X_TOL = 1e-4            # bias_x_err <= 1e-4
L2B_NO_FLAGS = (RK_CACHE_FLAG, "--dagger-mode", "--dagger-base", "--dagger-kin-tb", "--dagger-label")
L2B_BASE_GROUPS = {"adapter": 275712, "cond": 25088, "S": 1321737, "T": 1463868, "O": 2120216, "WM": 2007874}   # T6_s0 / T6_s1 selfcheck levers.params (MEASURED)
L2B_ALONG_PARAMS = 262657        # MLP(fl = n_q*d = 4*256 = 1024, d = 256, 1): 1024*256 + 256 + 256 + 1
L2B_N_TRAINABLE = BASE_PARAMS + L2B_ALONG_PARAMS
assert sum(L2B_BASE_GROUPS.values()) == BASE_PARAMS, "L2B_BASE_GROUPS must sum to BASE_PARAMS"
assert L2B_ALONG_PARAMS == 4 * 256 * 256 + 256 + 256 + 1


def _l2b_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x == x


def l2b_argv_pins(a: dict, seed) -> list:
    """`--along-head` exactly [on] (one flag, one token); dose exactly [0.1]; NO label / cache / mode / base / kin-tb flag (T6's argv + the head and nothing else). ``a`` = parse_argv(toks)."""
    bad = []
    if a.get("--along-head") != ["on"]:
        bad.append(f"L2B --along-head reads {a.get('--along-head')}, the arm's only value is ['on'] (absent / off = T6 under this name)")
    if a.get("--dagger-p") != [L2B_P]:
        bad.append(f"L2B --dagger-p reads {a.get('--dagger-p')}, the card's only dose is [{L2B_P!r}]")
    for f in L2B_NO_FLAGS:
        if f in a:
            bad.append(f"L2B names {f} {a[f]}: the arm is T6's argv + --along-head on and nothing else")
    return bad


def l2b_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of an L2B arm: its pair is T6 of the SAME seed (its argv of record). The arm's flag set is the pair's PLUS --along-head (['on']); every other flag equal, EXCEPT --out (each its own, naming its arm).
    Bank, bank sha256, init, seed, steps, dose, readout token and kappa are therefore T6's."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "L2B":
        return [f"{arm!r} is not an L2B arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a != ["--along-head"] or only_b:
        bad.append(f"flags only on the L2B side: {only_a}; only on the T6 pair's side: {only_b} (the arm's flag set is the pair's + --along-head and nothing else)")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f != "--out":
            bad.append(f"flag {f}: {a[f]} differs from the T6 pair's {b[f]} (the pair differs in --out and --along-head only)")
    if "--along-head" in b:
        bad.append("the T6 pair carries --along-head")
    if b.get("--dagger-p") != [L2B_P]:
        bad.append(f"the T6 pair's --dagger-p reads {b.get('--dagger-p')}, expected [{L2B_P!r}]")
    if "--dagger-label" in b:
        bad.append(f"the T6 pair carries --dagger-label {b.get('--dagger-label')}")
    if f"/T6_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /T6_s{seed}/")
    if f"/L2B_s{seed}/" not in _norm_path(" ".join(a.get("--out") or []) + "/"):
        bad.append(f"the arm's --out {a.get('--out')} does not name /L2B_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def l2b_hyg_problems(sc) -> list:
    """G-HYG of an L2B arm, MEASURED from its own selfcheck (the real argv, the real built model), recomputed from the numbers: levers.params == the six T6 groups unchanged + ALONG 262,657 (no other group, none missing),
    and levers.n_params_trainable == the sum == L2B_N_TRAINABLE (B_s0's 7,214,495 + the head). The inherited B_s0 equality does not hold for this arm and is not what this checks."""
    bad = []
    lev = sc.get("levers", {}) if isinstance(sc, dict) else {}
    pa = lev.get("params")
    if not isinstance(pa, dict):
        return ["levers.params is absent: the arm's parameter groups are not measured"]
    want = dict(L2B_BASE_GROUPS, ALONG=L2B_ALONG_PARAMS)
    for g in sorted(set(want) | set(pa)):
        v = pa.get(g)
        if g not in want:
            bad.append(f"levers.params carries an unexpected group {g!r} = {v!r}")
        elif not (isinstance(v, int) and not isinstance(v, bool) and v == want[g]):
            bad.append(f"levers.params[{g!r}] reads {v!r}, expected {want[g]}")
    n = lev.get("n_params_trainable")
    if not (isinstance(n, int) and not isinstance(n, bool) and n == L2B_N_TRAINABLE):
        bad.append(f"levers.n_params_trainable reads {n!r}, expected {L2B_N_TRAINABLE} (= {BASE_PARAMS} + {L2B_ALONG_PARAMS})")
    if all(isinstance(v, int) for v in pa.values()) and isinstance(n, int) and sum(pa.values()) != n:
        bad.append(f"levers.params sums to {sum(pa.values())}, n_params_trainable reads {n}")
    return bad


def l2b_selfcheck_problems(sc) -> list:
    """The trainer's --selfcheck-only record of the L2B argv (PREREG C2), every bar RECOMPUTED from the numbers: declared_vs_built PASS; levers.along_head == on, levers.along_zero_init true; along_head_probe: pass,
    zero_init, identity_max_abs == 0.0, bias_x_err <= 1e-4, loss_grad_last_layer > 0, control_y_head_grad == 0.0, control_prior_grad == 0.0 (a record's own ``pass`` is never taken for the numbers)."""
    if not isinstance(sc, dict):
        return ["no selfcheck: the trainer's --selfcheck-only record of THIS L2B argv"]
    bad = []
    if sc.get("declared_vs_built") != "PASS":
        bad.append(f"declared_vs_built reads {sc.get('declared_vs_built')!r}")
    lev = sc.get("levers", {})
    ah = list(_find_key(lev, "along_head"))
    if not ah or any(x != "on" for x in ah):
        bad.append(f"levers.along_head reads {ah}, expected ['on']")
    az = list(_find_key(lev, "along_zero_init"))
    if not az or any(x is not True for x in az):
        bad.append(f"levers.along_zero_init reads {az}, expected [True]")
    lab = {str(x) for x in _find_key(lev, "dagger_label") if x not in (None, "")}
    if lab - {"human"}:
        bad.append(f"the built levers carry dagger_label {sorted(lab)}: the L2B arm trains with the default label")
    bad += l2b_hyg_problems(sc)
    pr = sc.get("along_head_probe")
    if not isinstance(pr, dict):
        return bad + ["the selfcheck carries no along_head_probe (the head is not G-LIVE-checked)"]
    if pr.get("pass") is not True:
        bad.append("along_head_probe does not read pass")
    if pr.get("zero_init") is not True:
        bad.append(f"along_head_probe.zero_init reads {pr.get('zero_init')!r}")
    v = pr.get("identity_max_abs")
    if not (_l2b_num(v) and v == L2B_ID_MAX):
        bad.append(f"along_head_probe.identity_max_abs reads {v!r}, expected exactly {L2B_ID_MAX}")
    v = pr.get("bias_x_err")
    if not (_l2b_num(v) and v <= L2B_BIAS_X_TOL):
        bad.append(f"along_head_probe.bias_x_err reads {v!r}, expected <= {L2B_BIAS_X_TOL}")
    v = pr.get("loss_grad_last_layer")
    if not (_l2b_num(v) and v > 0.0):
        bad.append(f"along_head_probe.loss_grad_last_layer reads {v!r}, expected > 0")
    for k in ("control_y_head_grad", "control_prior_grad"):
        v = pr.get(k)
        if not (_l2b_num(v) and v == 0.0):
            bad.append(f"along_head_probe.{k} reads {v!r}, expected exactly 0.0")
    return bad


def l2b_pins_problems(toks, pair_toks, root: str, sc: dict | None, arm: str, c5=None, sc_sha: str | None = None) -> list:
    """C-L2B-PINS: everything the card pins for an L2B arm that is not an argv-flag comparison.
      * argv pins (--along-head on, dose 0.1, no label / cache / mode / base flag); no C5 record (``c5`` must be None)
      * T6's bank: the arm's and the pair's --dagger-bank are the literal path of T6 for the seed and its sha256 is the literal one (and bank.json hashes to it); bank.json ticks [1, 2, 3]
      * the trainer and tree are tree_l2b (root basename), its three patched files hash to the card's full sha256 and the two untouched data files to T7_TREE_PINS' prefixes
      * the selfcheck (l2b_selfcheck_problems)
    """
    kind, seed = RH_ARMS[arm]
    bad = []
    a, b = parse_argv(toks), parse_argv(pair_toks)
    bad += l2b_argv_pins(a, seed)
    bk, bkp = (a.get("--dagger-bank") or [""])[0], (b.get("--dagger-bank") or [""])[0]
    want_bk, want_sha = L2B_BANK[seed]
    if _norm_path(bk) != want_bk or _norm_path(bkp) != want_bk:
        bad.append(f"L2B --dagger-bank {bk!r} / the pair's {bkp!r} is not T6's {want_bk!r}")
    shd, shp = (a.get("--dagger-bank-sha256") or [""])[0], (b.get("--dagger-bank-sha256") or [""])[0]
    if shd != want_sha or shp != want_sha:
        bad.append(f"--dagger-bank-sha256 {shd[:12]!r} / the pair's {shp[:12]!r} is not T6's {want_sha[:12]!r}")
    bj = os.path.join(bk, "bank.json")
    if not os.path.isfile(bj) or sha_file(bj) != shd:
        bad.append("the bank's manifest bank.json does not hash to --dagger-bank-sha256")
    elif json.load(open(bj, encoding="utf-8")).get("common", {}).get("ticks") != L2B_TICKS:
        bad.append(f"the bank's ticks do not read {L2B_TICKS}")
    if os.path.basename(root.rstrip("/\\\\")) != L2B_TREE_BASENAME:
        bad.append(f"the trainer tree {root!r} is not {L2B_TREE_BASENAME} (tree_recov's trainer under the L2B name is refused)")
    for rel, full in L2B_TREE_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or sha_file(fp) != full:
            bad.append(f"{rel} under the tree does not hash to the card's {full[:12]}...")
    for rel, pre in L2B_TREE_PREFIX_PINS.items():
        fp = os.path.join(root, *rel.split("/"))
        if not os.path.isfile(fp) or not sha_file(fp).startswith(pre):
            bad.append(f"{rel} under the tree does not hash to {pre}...")
    if c5 is not None:
        bad.append("an L2B arm carries no C5 record (the label-reach record belongs to the label arms)")
    bad += l2b_selfcheck_problems(sc)
    return bad


'''
rep('\nT6_TICKS = [1, 2, 3]\n', '\n' + BLOCK + 'T6_TICKS = [1, 2, 3]\n')
# 4. pair dispatch, required checks, mint
rep('    if arm in RH_ARMS and RH_ARMS[arm][0] == "T9":                                       # DOSE: the T9 <-> T8 pair\n        return t9_pair_problems(toks, pair_toks, arm, token)\n',
    '    if arm in RH_ARMS and RH_ARMS[arm][0] == "T9":                                       # DOSE: the T9 <-> T8 pair\n        return t9_pair_problems(toks, pair_toks, arm, token)\n'
    '    if arm in RH_ARMS and RH_ARMS[arm][0] == "L2B":                                      # L2B: the L2B <-> T6 pair\n        return l2b_pair_problems(toks, pair_toks, arm, token)\n')
rep('REQUIRED_T9 = ("C-T9-PINS",)\n', 'REQUIRED_T9 = ("C-T9-PINS",)\nREQUIRED_L2B = ("C-L2B-PINS",)\n')
rep('(REQUIRED_T9 if RH_ARMS[arm][0] == "T9" else ())', '(REQUIRED_T9 if RH_ARMS[arm][0] == "T9" else ()) + (REQUIRED_L2B if RH_ARMS[arm][0] == "L2B" else ())')
rep('        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"',
    '        if kind == "L2B":\n'
    '            _c5p = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), "c5_t9.json") if getattr(a, "selfcheck", "") else ""\n'
    '            _c5 = json.load(open(_c5p, encoding="utf-8")) if _c5p and os.path.isfile(_c5p) else None\n'
    '            put("C-L2B-PINS", l2b_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None) if pair is not None else ["no --pair-argv (the T6 pair)"], tree_root=a.root)\n'
    '        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"')

out = s.replace("\n", nl) if nl == "\r\n" else s
open(DST, "w", encoding="utf-8", newline="").write(out)
print("wrote", DST, len(n_done), "replacements; sha256", hashlib.sha256(out.encode("utf-8")).hexdigest())
