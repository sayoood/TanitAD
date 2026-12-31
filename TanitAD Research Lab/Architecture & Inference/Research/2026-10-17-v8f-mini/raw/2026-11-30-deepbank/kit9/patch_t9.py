#!/usr/bin/env python3
"""patch_t9.py -- builds kit9/dscale10k_check_t9.py from kit8/dscale10k_check_t8.py (read only; the T8 checker, itself kit7's T7 checker + the T8 kind) by exact string replacements, each asserted to apply the expected number
of times. T8's pins are carried over unchanged (T8 keeps dose 0.1). The T9 kind (PREREG_DOSE): T9_sK = T8_sK's argv with exactly --out and --dagger-p 0.5; everything else T8's: the T8 pair (the pair argv IS T8_sK's argv of
record), the T6 bank (path and sha256 equal the pair's), tree_recov's three code files, the selfcheck with speed_v1 and eligibility unchanged, and the per-tick C5 record (c5_t9.json, schema t9-c5-v1).
The T9 helper block is DERIVED from the T8 block of the source by text substitution (T8 -> T9, t8 -> t9) so every T8 pin has its T9 analogue by construction; the places that must differ are replaced explicitly:
the dose literal (0.5), the pair function (T8 <-> T9: --out and --dagger-p only), and the pair pin wording.  usage: patch_t9.py"""
import hashlib, os, sys

KIT9 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
SRC = "F:/TanitAD-scratch/rollhist/deepbank/kit8/dscale10k_check_t8.py"
DST = KIT9 + "/dscale10k_check_t9.py"
src = open(SRC, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in src else "\n"
s = src.replace("\r\n", "\n")
n_done = []


def rep(old, new, count=1, text=None):
    global s
    t = s if text is None else text
    c = t.count(old)
    assert c == count, f"expected {count} occurrence(s), found {c}: {old[:90]!r}"
    t = t.replace(old, new)
    n_done.append(old[:50])
    if text is None:
        s = t
    return t


rep('"""[SPEEDDB build:', '"""[DOSE build: dscale10k_check_t9.py = dscale10k_check_t8.py (SPEEDDB) + the T9 kind: T9_s0 / T9_s1 = T8_sK + --dagger-p 0.5 (patch_t9.py); PREREG_DOSE]\n[SPEEDDB build:')

# 1. the kind
rep('L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8")', 'L3_KINDS = ("D3K", "D9K", "T6", "T7", "T8", "T9")')
rep('"T7": 3000, "T8": 3000}', '"T7": 3000, "T8": 3000, "T9": 3000}')
rep('"T8_s0": ("T8", 0), "T8_s1": ("T8", 1)}', '"T8_s0": ("T8", 0), "T8_s1": ("T8", 1), "T9_s0": ("T9", 0), "T9_s1": ("T9", 1)}')

# 2. argv rule: the label flag is an allowed addition; --dagger-p is an own flag of T9 (its value is pinned literally below, not compared with the template's 0.1)
rep('({"--dagger-label"} if kind in ("RL", "RK", "T7", "T8") else set())', '({"--dagger-label"} if kind in ("RL", "RK", "T7", "T8", "T9") else set())')
rep('({"--dagger-p"} if kind == "RHp3" else set())', '({"--dagger-p"} if kind in ("RHp3", "T9") else set())')

# 3. bank pin and ticks pin extend to T9
rep('(kind in ("T6", "T7", "T8") and not bk3.endswith(f"/deepbank/bank/s{seed}"))', '(kind in ("T6", "T7", "T8", "T9") and not bk3.endswith(f"/deepbank/bank/s{seed}"))')
rep('    if kind not in ("T6", "T7", "T8"):\n        return []\n    if b is None:', '    if kind not in ("T6", "T7", "T8", "T9"):\n        return []\n    if b is None:')

# 4. the argv rule: T9 pins; the template-dose comparison does not apply to T9 (the template's dose is T6's 0.1; T9's literal 0.5 is pinned by t9_argv_pins)
rep('        if kind == "T8":\n            bad += t8_argv_pins(a, seed)\n', '        if kind == "T8":\n            bad += t8_argv_pins(a, seed)\n        if kind == "T9":\n            bad += t9_argv_pins(a, seed)\n')
rep('        if kind == "RH" or kind in L3_KINDS:\n            if a.get("--dagger-p") != t.get("--dagger-p")',
    '        if kind == "T9":\n            pass                                    # DOSE: the dose is pinned literally to 0.5 in t9_argv_pins (the template carries 0.1)\n'
    '        elif kind == "RH" or kind in L3_KINDS:\n            if a.get("--dagger-p") != t.get("--dagger-p")')

# 5. the T9 helper block, derived from the T8 block
i0 = s.index("# ------------------------------------------------------------------------------------------------ SPEEDDB (T8)")
i1 = s.index("\nT6_TICKS = [1, 2, 3]\n")
blk = s[i0:i1 + 1]
blk = blk.replace("T8", "T9").replace("t8", "t9")
blk = blk.replace("SPEEDDB (T9): the checker pins of PREREG_SPEEDDB + BUILDCHECK_T9", "DOSE (T9): the checker pins of PREREG_DOSE (T8's pins carried over, the dose literal 0.5, the share rule)")
blk = rep('T9_P = "0.1"', 'T9_P = "0.5"\nT9_SHARE_MIN = 0.30             # PREREG_DOSE C5 (post-training): dagger_label_replaced / dagger_rows >= 0.30 (the dose reached the batches)', text=blk)
blk = blk.replace("the T6 pair", "the T8 pair").replace("T6 pair", "T8 pair")
# the pair function: T9 <-> T8
j0, j1 = blk.index("def t9_pair_problems"), blk.index("def t9_c5_problems")
PAIR = '''def t9_pair_problems(toks, pair_toks, arm: str, token: str | None) -> list:
    """C-RH-PAIR of a T9 arm: its pair is T8 of the SAME seed (its argv of record). Same flag set (nothing added, nothing removed) and equal values EXCEPT --out (each its own, naming its arm) and --dagger-p (the arm 0.5,
    the pair 0.1). Label, bank, bank sha256, init, seed, steps, readout token and kappa are therefore T8's."""
    if arm not in RH_ARMS or RH_ARMS[arm][0] != "T9":
        return [f"{arm!r} is not a T9 arm"]
    kind, seed = RH_ARMS[arm]
    try:
        a, b = parse_argv(toks), parse_argv(pair_toks)
    except ValueError as e:
        return [f"pair argv does not parse: {e}"]
    bad = []
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    if only_a or only_b:
        bad.append(f"flags only on the T9 side: {only_a}; only on the T8 pair's side: {only_b} (the flag sets must be equal)")
    for f in sorted(set(a) & set(b)):
        if a[f] != b[f] and f not in ("--out", "--dagger-p"):
            bad.append(f"flag {f}: {a[f]} differs from the T8 pair's {b[f]} (the pair differs in --out and --dagger-p only)")
    if a.get("--dagger-p") == b.get("--dagger-p"):
        bad.append(f"the pair has the same --dagger-p {b.get('--dagger-p')} as the arm (the lever is the dose)")
    if b.get("--dagger-p") != ["0.1"]:
        bad.append(f"the T8 pair's --dagger-p reads {b.get('--dagger-p')}, expected ['0.1']")
    if b.get("--dagger-label") != [T9_LABEL]:
        bad.append(f"the T8 pair's --dagger-label reads {b.get('--dagger-label')}, expected [{T9_LABEL!r}]")
    if f"/T8_s{seed}/" not in _norm_path(" ".join(b.get("--out") or []) + "/"):
        bad.append(f"the pair's --out {b.get('--out')} does not name /T8_s{seed}/")
    if f"/T9_s{seed}/" not in _norm_path(" ".join(a.get("--out") or []) + "/"):
        bad.append(f"the arm's --out {a.get('--out')} does not name /T9_s{seed}/")
    if a.get("--out") == b.get("--out"):
        bad.append("the pair has the same --out as the arm")
    if token is not None and (b.get("--dagger-bank-readout") or [""])[0] != token:
        bad.append(f"the pair's --dagger-bank-readout {b.get('--dagger-bank-readout')} is not the declared token {token!r}")
    return bad


def t9_share_problems(summary) -> list:
    """C5, post-training half (PREREG_DOSE): the run record's dagger_label_replaced / dagger_rows >= 0.30 (the dose reached the batches). Pure; used by t9_arm_run."""
    if not isinstance(summary, dict):
        return ["no run record"]
    r, n = summary.get("dagger_label_replaced"), summary.get("dagger_rows")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (r, n)) or n <= 0:
        return [f"dagger_label_replaced {r!r} / dagger_rows {n!r}: no share can be computed"]
    if r / n < T9_SHARE_MIN:
        return [f"C5 share: dagger_label_replaced / dagger_rows = {r}/{n} = {r / n:.4f} < {T9_SHARE_MIN} (the dose did not reach the batches)"]
    return []


'''
blk = blk[:j0] + PAIR + blk[j1:]
s = s[:i1 + 1] + "\n" + blk + s[i1 + 1:]
n_done.append("T9 block")

# 6. pair dispatch
rep('    if arm in RH_ARMS and RH_ARMS[arm][0] == "T8":                                       # SPEEDDB: the T8 <-> T6 pair\n        return t8_pair_problems(toks, pair_toks, arm, token)\n',
    '    if arm in RH_ARMS and RH_ARMS[arm][0] == "T8":                                       # SPEEDDB: the T8 <-> T6 pair\n        return t8_pair_problems(toks, pair_toks, arm, token)\n'
    '    if arm in RH_ARMS and RH_ARMS[arm][0] == "T9":                                       # DOSE: the T9 <-> T8 pair\n        return t9_pair_problems(toks, pair_toks, arm, token)\n')

# 7. required checks + the mint's new check
rep('REQUIRED_T8 = ("C-T8-PINS",)\n', 'REQUIRED_T8 = ("C-T8-PINS",)\nREQUIRED_T9 = ("C-T9-PINS",)\n')
rep('(REQUIRED_T8 if RH_ARMS[arm][0] == "T8" else ())', '(REQUIRED_T8 if RH_ARMS[arm][0] == "T8" else ()) + (REQUIRED_T9 if RH_ARMS[arm][0] == "T9" else ())')
rep('        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"',
    '        if kind == "T9":\n'
    '            _c5p = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), T9_C5_FILE) if getattr(a, "selfcheck", "") else ""\n'
    '            _c5 = json.load(open(_c5p, encoding="utf-8")) if _c5p and os.path.isfile(_c5p) else None\n'
    '            put("C-T9-PINS", t9_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None) if pair is not None else ["no --pair-argv (the T8 pair)"], tree_root=a.root,\n'
    '                c5_record_sha256=sha_file(_c5p) if _c5 is not None else None)\n'
    '        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"')

out = s.replace("\n", nl) if nl == "\r\n" else s
open(DST, "w", encoding="utf-8", newline="").write(out)
print("wrote", DST, len(n_done), "replacements; sha256", hashlib.sha256(out.encode("utf-8")).hexdigest())
