#!/usr/bin/env python3
"""patch_checker_bsm.py -- builds kit14/dscale10k_check_bsm.py from kit13/dscale10k_check_bs.py (read only) by exact string replacements, each asserted to apply the expected number of times.
The BSM kind is derived from the BS block the way kit12 derived BS from BHD (kit12/patch_checker_bs.py): the BS block (kind "BS", arms BS4_sK, BS_W default 4.0) is EXTRACTED, copied and RENAMED (BS -> BSM, bs_ -> bsm_), then edited:
  (a) the weight default is B-s's own 1.0 (env BSM_W / BSM_K, set by the chain from the PI go record next_recov/bsm/records/PI_GO_BSM.json);
  (b) `--along-sup-code` is pinned: exactly [own], NAMED in the argv (BSM_CODE_FLAG); the arm's flag set is the T9 pair's + four flags;
  (c) the tree pins are tree_bsm's (trainer bc3376ac..., the new test test_v8f_along_sup_code.py 0e92a13f..., test_v8f_along_sup.py / the model / the along-head test unchanged), read from next_recov/bsm/TREE_BSM_DIFF.json;
  (d) G-DVB reads THREE flags back from the BUILT run's levers.along_sup (w_along_sup, along_sup_windows, along_sup_code); the checker REFUSES a BSM argv whose flag has no G-DVB entry (bsm_dvb_problems iterates BSM_DVB_FLAGS and
      bsm_dvb_table_problems() refuses a flag of BSM_NEW_FLAGS that is not in it);
  (e) the selfcheck must carry `along_sup_code_probe` with n_own_rows >= 1 and n_label_rows >= 1 (and its hand-recomputed term difference within tol).
The BS block, and the BHD / L2B / T9 / T8 / T7 blocks, stay in the derived file BYTE-FOR-BYTE (a test compares them with kit13's). The wiring of the new kind (kind lists, arms, argv-pin dispatch, pair, required checks, mint) is added next to the BS wiring.
usage: patch_checker_bsm.py [OUT_PATH]"""
import hashlib, json, os, re, sys

KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
SRC = "F:/TanitAD-scratch/rollhist/deepbank/kit13/dscale10k_check_bs.py"
DST = sys.argv[1].replace("\\", "/") if len(sys.argv) > 1 else KIT14 + "/dscale10k_check_bsm.py"
DIFF_JSON = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsm/TREE_BSM_DIFF.json"
src = open(SRC, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in src else "\n"
s = src.replace("\r\n", "\n")
n_done = []
_d = {f["path"]: f["after"] for f in json.load(open(DIFF_JSON, encoding="utf-8"))["files"]}
SHA_TRAINER, SHA_CODETEST = _d["stack/scripts/v8f_mini_train.py"], _d["stack/tests/test_v8f_along_sup_code.py"]
SHA_MODEL, SHA_ASUP_TEST, SHA_ALONG_TEST = _d["stack/tanitad/models/v8f_mini.py"], _d["stack/tests/test_v8f_along_sup.py"], _d["stack/tests/test_v8f_along_head.py"]
assert SHA_TRAINER.startswith("bc3376ac") and SHA_CODETEST.startswith("0e92a13f") and SHA_ASUP_TEST.startswith("9be49cfa") and SHA_MODEL.startswith("976803ae") and len(SHA_ALONG_TEST) == 64


def rep_in(text, old, new, count=1):
    c = text.count(old)
    assert c == count, f"expected {count} occurrence(s), found {c}: {old[:110]!r}"
    n_done.append(old[:40])
    return text.replace(old, new)


def rep(old, new, count=1):
    global s
    s = rep_in(s, old, new, count)


# ---- the BS block, extracted BEFORE any insertion, copied and renamed to BSM
i0 = s.index("# ------------------------------------------------------------------------------------------------ BS: the checker pins of PREREG_L2_BS4")
j0 = s.index("\nT6_TICKS = [1, 2, 3]\n")
assert s.count("\nT6_TICKS = [1, 2, 3]\n") == 1 and i0 < j0
bs_block = s[i0:j0 + 1]
blk = bs_block
for a, b in ((r"PREREG_L2_BS4", "PREREG_L2_BSM"), (r"BS4", "BSM"), (r"bs4", "bsm"), (r"TREE_BS_DIFF", "TREE_BSM_DIFF"), (r"next_recov/bs/", "next_recov/bsm/"), (r"kit11/bs_sc\.py", "kit14/bsm_sc.py"), (r"kit13", "kit14"),
             (r"(?<![A-Za-z0-9])bs_(?=[a-z])", "bsm_"), (r"(?<![A-Za-z0-9])BS_(?=[A-Z])", "BSM_"), (r"tree_bs(?![A-Za-z0-9_])", "tree_bsm"), (r"(?<=_)bs\.json", "bsm.json"), (r"(?<![A-Za-z0-9])bs-(?=[a-z])", "bsm-"),
             (r"C-BS-", "C-BSM-"), (r"(?<![A-Za-z0-9_-])BS(?![A-Za-z0-9_])", "BSM")):
    blk = re.sub(a, b, blk)
assert not re.search(r"(?<![A-Za-z0-9])(?:BS|bs_|BS_)(?![A-Za-z0-9])|(?<![A-Za-z0-9])bs_|(?<![A-Za-z0-9])BS_", blk), "BS residue in the renamed block"
n_done.append("block renamed BS->BSM")

blk = rep_in(blk, "# ------------------------------------------------------------------------------------------------ BSM: the checker pins of PREREG_L2_BSM: T9_sK + `--along-head on --w-along-sup W --along-sup-windows K`",
             "# ------------------------------------------------------------------------------------------------ BSM: the checker pins of PREREG_L2_BSM: T9_sK + `--along-head on --w-along-sup W --along-sup-windows K --along-sup-code own` (= BS_sK + the mask)")
blk = rep_in(blk, 'BSM_W = os.environ.get("BSM_W", "4.0")', 'BSM_W = os.environ.get("BSM_W", "1.0")')
blk = rep_in(blk, 'BSM_NEW_FLAGS = ("--along-head", "--along-sup-windows", "--w-along-sup")        # sorted: the arm\'s flags beyond its T9 pair\n', '''BSM_CODE_FLAG, BSM_CODE = "--along-sup-code", "own"   # PREREG_L2_BSM: the supervision mask; the default `any` is B-s under this name, so the flag is NAMED and its only value is `own`
BSM_NEW_FLAGS = ("--along-head", "--along-sup-code", "--along-sup-windows", "--w-along-sup")        # sorted: the arm's flags beyond its T9 pair
BSM_DVB_FLAGS = (("--w-along-sup", "w_along_sup", float), ("--along-sup-windows", "along_sup_windows", str), ("--along-sup-code", "along_sup_code", str))     # G-DVB: argv flag -> the key of the BUILT run's levers.along_sup
BSM_DVB_FLAGS_NOT_READ_BACK = ("--along-head",)        # read back by the selfcheck's own along_head rules (l2b_selfcheck_problems: along_head on, along_zero_init), not by levers.along_sup
BSM_LEVER_KEYS = ["along_sup_code", "along_sup_windows", "w_along_sup"]
BSM_PROBE_FILE_KEY = "along_sup_code_probe"            # the selfcheck.json key the trainer writes at `own` only (PREREG C2)
''')
# the tree pins: tree_bsm = tree_bs + the patched trainer + one new test (TREE_BSM_DIFF.json), FULL sha256
m = re.search(r'BSM_TREE_PINS = \{.*?\}\n', blk, re.S)
assert m and blk.count("BSM_TREE_PINS = {") == 1
blk = blk[:m.start()] + f'''BSM_TREE_PINS = {{"stack/scripts/v8f_mini_train.py": "{SHA_TRAINER}",             # tree_bsm = tree_bs + the patched trainer + one new test file (next_recov/bsm/TREE_BSM_DIFF.json), FULL sha256
                "stack/tests/test_v8f_along_sup_code.py": "{SHA_CODETEST}",
                "stack/tests/test_v8f_along_sup.py": "{SHA_ASUP_TEST}",        # unchanged from tree_bs
                "stack/tanitad/models/v8f_mini.py": "{SHA_MODEL}",                # unchanged from tree_l2b (the mask adds no parameter and no model code)
                "stack/tests/test_v8f_along_head.py": "{SHA_ALONG_TEST}"}}
''' + blk[m.end():]
n_done.append("BSM_TREE_PINS rebuilt")
blk = rep_in(blk, "tree_l2b / tree_recov's trainer under the BSM name is refused", "tree_bs / tree_l2b / tree_recov's trainer under the BSM name is refused")
blk = rep_in(blk, "its four pinned files hash to the full sha256 of TREE_BSM_DIFF.json", "its five pinned files hash to the full sha256 of TREE_BSM_DIFF.json")

# argv pins: the code flag exactly [own]
blk = rep_in(blk, '    for f in BSM_NO_FLAGS:\n        if f in a:', '''    if a.get(BSM_CODE_FLAG) != [BSM_CODE]:
        bad.append(f"BSM {BSM_CODE_FLAG} reads {a.get(BSM_CODE_FLAG)}, the arm's only value is [{BSM_CODE!r}] (absent = the default `any` = B-s under this name)")
    for f in BSM_NO_FLAGS:
        if f in a:''')
blk = rep_in(blk, "(the arm's flag set is the pair's + --along-head --w-along-sup --along-sup-windows and nothing else)", "(the arm's flag set is the pair's + --along-head --w-along-sup --along-sup-windows --along-sup-code and nothing else)")
blk = rep_in(blk, "(the pair differs in --out and the three appended flags only)", "(the pair differs in --out and the four appended flags only)")

# G-DVB: levers.along_sup carries the code at own; three flags are read back
blk = rep_in(blk, '''    if sorted(asl) != ["along_sup_windows", "w_along_sup"]:
        bad.append(f"levers.along_sup keys {sorted(asl)}, expected ['along_sup_windows', 'w_along_sup']")''', '''    if sorted(asl) != BSM_LEVER_KEYS:
        bad.append(f"levers.along_sup keys {sorted(asl)}, expected {BSM_LEVER_KEYS}")
    if asl.get("along_sup_code") != BSM_CODE:
        bad.append(f"levers.along_sup.along_sup_code reads {asl.get('along_sup_code')!r}, expected {BSM_CODE!r} (absent / any = the mask was not built)")''')
blk = rep_in(blk, '''must read exactly {w_along_sup: float(BSM_W), along_sup_windows: BSM_K}; absent''', '''must read exactly {w_along_sup: float(BSM_W), along_sup_windows: BSM_K, along_sup_code: "own"}; absent''')
blk = rep_in(blk, '''    for fl, key, conv in (("--w-along-sup", "w_along_sup", float), ("--along-sup-windows", "along_sup_windows", str)):''', '''    bad += bsm_dvb_table_problems()
    for fl, key, conv in BSM_DVB_FLAGS:''')
blk = rep_in(blk, '''G-DVB for BOTH new flags: each is NAMED''', '''G-DVB for the THREE flags the built run reports (w, windows, code): each is NAMED''')
NEW_DVB_TABLE = '''def bsm_dvb_table_problems(table=None, new_flags=None) -> list:
    """The checker's own rule: a flag of BSM_NEW_FLAGS that has no G-DVB entry (BSM_DVB_FLAGS, or the one flag deliberately read back elsewhere) is REFUSED, so a lever added to the argv cannot run unchecked. ``table`` / ``new_flags``
    default to the module's; tests pass a table with an entry removed."""
    table = BSM_DVB_FLAGS if table is None else table
    new_flags = BSM_NEW_FLAGS if new_flags is None else new_flags
    have = {t[0] for t in table} | set(BSM_DVB_FLAGS_NOT_READ_BACK)
    return [f"G-DVB: the new flag {f} has no read-back entry (BSM_DVB_FLAGS): a lever named in the argv that is never compared with the built run" for f in sorted(set(new_flags) - have)]


def bsm_code_probe_problems(sc) -> list:
    """PREREG_L2_BSM C2 (R7): the trainer's own `along_sup_code_probe` in the selfcheck (written at `own` only), every bar RECOMPUTED from the numbers: n_own_rows >= 1 and n_label_rows >= 1 (a labelled row of each kind was seen: the mask
    removed some rows and kept others), n_labelled >= 1, and the masked term equals the hand recomputation to its own tol (max_abs_term_diff <= tol <= 1e-5)."""
    p = sc.get(BSM_PROBE_FILE_KEY) if isinstance(sc, dict) else None
    if not isinstance(p, dict):
        return [f"the selfcheck has no {BSM_PROBE_FILE_KEY}: the supervision mask was never probed on the built model (it is written at --along-sup-code own only)"]
    bad = []
    for k in ("n_own_rows", "n_label_rows", "n_labelled"):
        v = p.get(k)
        if not (isinstance(v, int) and not isinstance(v, bool) and v >= 1):
            bad.append(f"{BSM_PROBE_FILE_KEY}.{k} reads {v!r} (>= 1 required: a labelled row of each kind)")
    d, tol = p.get("max_abs_term_diff"), p.get("tol")
    if not (_l2b_num(d) and math.isfinite(d) and _l2b_num(tol) and math.isfinite(tol) and 0.0 < tol <= 1e-5 and 0.0 <= d <= tol):
        bad.append(f"{BSM_PROBE_FILE_KEY}: max_abs_term_diff {d!r} / tol {tol!r}: the masked term does not equal the hand recomputation within a tol <= 1e-5")
    pg = p.get("p_gt")
    if not (_l2b_num(pg) and 0.0 < pg < 1.0):
        bad.append(f"{BSM_PROBE_FILE_KEY}.p_gt reads {pg!r}, expected a teacher-forcing probability in (0, 1)")
    return bad


'''
blk = rep_in(blk, "def bsm_dvb_problems(a: dict, sc) -> list:", NEW_DVB_TABLE + "def bsm_dvb_problems(a: dict, sc) -> list:")
blk = rep_in(blk, "    bad += bsm_along_sup_lever_problems(sc)\n    return bad", "    bad += bsm_along_sup_lever_problems(sc)\n    bad += bsm_code_probe_problems(sc)\n    return bad")
blk = rep_in(blk, "the BSM hygiene (T9's groups + ALONG), and T9's label-build rules.", "the BSM hygiene (T9's groups + ALONG), T9's label-build rules, levers.along_sup (w, windows, code) and the along_sup_code_probe.")
blk = rep_in(blk, "      * the selfcheck (bsm_selfcheck_problems, incl. levers.along_sup), G-DVB of both new flags", "      * the selfcheck (bsm_selfcheck_problems, incl. levers.along_sup and the along_sup_code_probe), G-DVB of the three flags (w, windows, code)")
assert "BSM_NEW_FLAGS" in blk and blk.count("bsm_code_probe_problems") >= 2

# ---- the wiring of the new kind, next to the BS wiring (the BS wiring itself is untouched)
rep('"""[BS build:', '"""[BSM build: dscale10k_check_bsm.py = dscale10k_check_bs.py (kit13) + the BSM kind (patch_checker_bsm.py; PREREG_L2_BSM): BSM_sK = T9_sK + --along-head on --w-along-sup W --along-sup-windows K --along-sup-code own]\n[BS build:')
rep('"BHD", "BS")', '"BHD", "BS", "BSM")', 7)                       # L3_KINDS, the dagger-label / along-head / dagger-p tuples (898 x3), the bank tuple (941), the argv-pin dispatch (957), t6_ticks (2157)
rep('"BHD": 3000, "BS": 3000}', '"BHD": 3000, "BS": 3000, "BSM": 3000}')
rep('"BS4_s0": ("BS", 0), "BS4_s1": ("BS", 1)}', '"BS4_s0": ("BS", 0), "BS4_s1": ("BS", 1), "BSM_s0": ("BSM", 0), "BSM_s1": ("BSM", 1)}')
rep('({"--w-along-sup", "--along-sup-windows"} if kind == "BS" else set())', '({"--w-along-sup", "--along-sup-windows"} if kind in ("BS", "BSM") else set()) | ({"--along-sup-code"} if kind == "BSM" else set())')
rep('        if kind == "BS":\n            bad += bs_argv_pins(a, seed)\n', '        if kind == "BS":\n            bad += bs_argv_pins(a, seed)\n        if kind == "BSM":\n            bad += bsm_argv_pins(a, seed)\n')
rep('        return bs_pair_problems(toks, pair_toks, arm, token)\n', '        return bs_pair_problems(toks, pair_toks, arm, token)\n    if arm in RH_ARMS and RH_ARMS[arm][0] == "BSM":                                      # BSM: the BSM <-> T9 pair\n        return bsm_pair_problems(toks, pair_toks, arm, token)\n')
rep('REQUIRED_BS = ("C-BS-PINS",)\n', 'REQUIRED_BS = ("C-BS-PINS",)\nREQUIRED_BSM = ("C-BSM-PINS",)\n')
rep('(REQUIRED_BS if RH_ARMS[arm][0] == "BS" else ())', '(REQUIRED_BS if RH_ARMS[arm][0] == "BS" else ()) + (REQUIRED_BSM if RH_ARMS[arm][0] == "BSM" else ())')
rep('        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"',
    '        if kind == "BSM":\n'
    '            _c5p = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), BSM_C5_FILE) if getattr(a, "selfcheck", "") else ""\n'
    '            _c5 = json.load(open(_c5p, encoding="utf-8")) if _c5p and os.path.isfile(_c5p) else None\n'
    '            _asp = os.path.join(os.path.dirname(os.path.abspath(a.selfcheck)), BSM_ASUP_FILE) if getattr(a, "selfcheck", "") else ""\n'
    '            _as = json.load(open(_asp, encoding="utf-8")) if _asp and os.path.isfile(_asp) else None\n'
    '            put("C-BSM-PINS", bsm_pins_problems(toks, pair, a.root, sc, arm, _c5, sha_file(a.selfcheck) if sc else None, _as) if pair is not None else ["no --pair-argv (the T9 pair)"], tree_root=a.root,\n'
    '                c5_record_sha256=sha_file(_c5p) if _c5 is not None else None, asup_record_sha256=sha_file(_asp) if _as is not None else None)\n'
    '        if kind in RH_LIKE:\n            put("C-RH-BANKGEN"')
rep('\nT6_TICKS = [1, 2, 3]\n', "\n" + blk + "T6_TICKS = [1, 2, 3]\n")
# the BS block is untouched: it is still in the output byte for byte
assert bs_block in s

out = s.replace("\n", nl) if nl == "\r\n" else s
os.makedirs(os.path.dirname(DST), exist_ok=True)
open(DST, "w", encoding="utf-8", newline="").write(out)
print("wrote", DST, len(n_done), "replacements; sha256", hashlib.sha256(out.encode("utf-8")).hexdigest())
