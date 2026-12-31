"""edit_t1.py -- hand edit of test_bsm_read.py (the counted port of test_bs4_read.py): the tests that read the BS4-specific names, numbers and levers are changed to PREREG_L2_BSM's, the new tests (build/tail_tests.txt) are appended."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed  # noqa: E402

P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/test_bsm_read.py"
SHA_OLD = "56b77cac325b22361678737acac7e4d935506a98c86a7ec682af9c425a1d16da"
SHA_NEW = "8d24c57c06650a5724f262bca35fca5575d417220282527b91c17d1d8187417f"

# ---- the helpers every ported test shares
ed.sub(P, 'def D(d, lo, hi, per):\n    return {"D": d, "ci95": [lo, hi], "per_seed_D": per}\n', '''def D(d, lo, hi, per):
    return {"D": d, "ci95": [lo, hi], "per_seed_D": per}


DF_OK = {"D": 0.0, "ci95": [-0.2, 0.2], "per_seed_D": [0.0, 0.0]}      # a fresh clause that is non-inferior (upper end below +F = 0.248)
BS_OK = {"equal": True}                                                  # BS's block check, EQUAL
GOOD_LEVERS = {"w_along_sup": 1.0, "along_sup_windows": "swap", "along_sup_code": "own"}


def NAME(d, ok, **kw):
    """R.name_of with a non-inferior fresh clause unless the test passes its own: the ported tests of the three aged conditions read M-CLEARS / M-NO-EFFECT / M-RAISES as S-LOWERS / S-NO-EFFECT / S-RAISES"""
    kw.setdefault("DF", DF_OK)
    return R.name_of(d, ok, **kw)


def GOOD_LOG(n=60, tf=4):
    """a train log of n lines with the mask counter positive on every line (3,000 steps, one line per 50)"""
    return [{"step": 50 * (i + 1), "ade": 3.0, "along_sup": 0.5, "along_sup_n": 20, "along_sup_tf": tf} for i in range(n)]
''')

s = ed.read(P)
assert "R.name_of(" in s
s = s.replace("R.name_of(", "NAME(")
s = s.replace("    n = NAME\n", "    n = NAME\n") if "    n = NAME\n" in s else s.replace("    n = R.name_of\n", "    n = NAME\n")
assert "    n = NAME\n" in s, "the first test's alias"
s = s.replace(SHA_OLD, SHA_NEW).replace("56b77cac", "8d24c57c")
ed.write(P, s)

# ---- the old meaning-table test is replaced by the BSM one (tail)
ed.between(P, "def test_meaning_table_is_the_prereg_table():", "# ------------------------------------------------------------------ P0", "")

# ---- C1: BS's block is part of it
s = ed.read(P)
i, j = s.index("def test_c1_eval_pass_and_fail():"), s.index("def test_c1_t9r_uses_the_read_code_path_with_T9r_against_T6(tmp_path):")
seg = s[i:j]
n0 = seg.count(", MAN_OK)") + seg.count(", MAN_BAD)") + seg.count("REF, None)")
seg = seg.replace(", MAN_OK)", ", MAN_OK, bs=BS_OK)").replace(", MAN_BAD)", ", MAN_BAD, bs=BS_OK)").replace("REF, None)", "REF, None, bs=BS_OK)")
assert n0 >= 12, n0
s = s[:i] + seg + s[j:]
assert s.count("man=MAN_OK)") >= 2 and s.count("man=MAN_BAD)") >= 1
s = s.replace("man=MAN_OK)", "man=MAN_OK, bs=BS_OK)").replace("man=MAN_BAD)", "man=MAN_BAD, bs=BS_OK)")
ed.write(P, s)
ed.sub(P, '    monkeypatch.setattr(R, "primary", lambda *a, **k: (Dref, None, None))\n    asked = []\n    monkeypatch.setattr(R, "manifest_check"',
       '    monkeypatch.setattr(R, "primary", lambda *a, **k: (Dref, None, None))\n    monkeypatch.setattr(R, "bs_block_check", lambda *a, **k: {"equal": True})\n    asked = []\n    monkeypatch.setattr(R, "manifest_check"')

# ---- the port checks on the B-s files read the S-names of that read
ed.sub(P, 'assert NAME(d, True) == full["name"] == "M-NO-EFFECT"', 'assert NAME(d, True) == "M-NO-EFFECT" and full["name"] == "S-NO-EFFECT"')          # RESULT_BS.json is the B-s read's own file: its name vocabulary was S-*

# ---- C2: W 1.0 and the code probe
ed.sub(P, '"mode": "real", "w": 4.0, "windows": "swap",', '"mode": "real", "w": 1.0, "windows": "swap",')
ed.sub(P, '"total_minus_total_without": 3.6,', '"total_minus_total_without": 0.9,')
ed.sub(P, 'assert (R.BSM_W, R.BSM_K, R.ASUP_LABEL_TOL) == (4.0, "swap", 1e-5)', 'assert (R.BSM_W, R.BSM_K, R.BSM_CODE, R.ASUP_LABEL_TOL) == (1.0, "swap", "own", 1e-5)')
ed.sub(P, 'assert R.asup_problems(dict(good_asup(), w=1.0), "BSM_s0", "abc123")', 'assert R.asup_problems(dict(good_asup(), w=4.0), "BSM_s0", "abc123")')
ed.sub(P, '(d / "selfcheck.json").write_text(json.dumps({"along_head_probe": GOOD_PROBE}))', '(d / "selfcheck.json").write_text(json.dumps(GOOD_SC))')
ed.sub(P, '{"along_head_probe": dict(GOOD_PROBE, control_prior_grad=0.1)}', 'dict(GOOD_SC, along_head_probe=dict(GOOD_PROBE, control_prior_grad=0.1))')
ed.sub(P, '{"along_head_probe": GOOD_PROBE, "rewritten": 1}', 'dict(GOOD_SC, rewritten=1)')

# ---- C3: the mask counter and the code lever
ed.sub(P, 'good = [{"step": s, "ade": 3.0, "along_sup": 0.5, "along_sup_n": 20} for s in (50, 100, 150)]', 'good = GOOD_LOG()')
ed.between(P, "def test_c3_along_sup_lever_rule(tmp_path):", "def test_c3_run_green_on_a_synthetic_arm_and_red_on_each_missing_piece(tmp_path):", "")
ed.sub(P, 'write_log(str(runs / a / "train" / "train_log.jsonl"), [{"step": 50, "along_sup": 0.5, "along_sup_n": 20}])', 'write_log(str(runs / a / "train" / "train_log.jsonl"), GOOD_LOG())')
ed.sub(P, 'open(runs / a / "train" / "summary.json", "w").write(json.dumps({"levers": {"along_sup": {"w_along_sup": 4.0, "along_sup_windows": "swap"}}}))', 'open(runs / a / "train" / "summary.json", "w").write(json.dumps({"levers": {"along_sup": GOOD_LEVERS}}))')
ed.sub(P, 'write_log(str(runs / "BSM_s0" / "train" / "train_log.jsonl"), [{"step": 50, "along_sup": 0.5, "along_sup_n": 20}])', 'write_log(str(runs / "BSM_s0" / "train" / "train_log.jsonl"), GOOD_LOG())')

# ---- the prereg numbers of the three tables
ed.between(P, "def test_the_prereg_numbers_are_the_code_numbers():", "def test_driver_stops_when_c1_fails_and_never_waits_for_the_arms(tmp_path, monkeypatch):", '''def test_the_prereg_numbers_are_the_code_numbers():
    txt = open(R.PREREG_FILE, encoding="utf-8").read()
    base = open(R.PREREG_BASE_FILE, encoding="utf-8").read()                       # PREREG_L2_BSM refers to its base for everything it does not list
    assert "upper CI < -1.0 m, AND D_M < -F" in txt and "Floor F = 0.248 m" in txt and "B 2000, rng 0" in txt and "141" in txt and "1.0 m" in txt
    assert "upper CI < -1.0 m, AND D_S < -F" in base and "F = 0.248 m" in base and "r >= 0.25 on both seeds" in base and "r < 0.05 on both seeds" in base and "--max-windows 20" in base
    assert "to 4 decimals" in base and "-0.5472 / -0.5363" in base and "-0.5418" in base
    assert (R.BAR, R.F_CARD, R.SPEAKS, R.SILENT, R.B_BOOT) == (1.0, 0.248, 0.25, 0.05, 2000)
    assert R.PREREG[R.PREREG_FILE] == "%s"


''' % SHA_NEW)

# ---- the driver
ed.sub(P, "assert 'default=11.0' in src and", "assert 'default=None' in src and")
ed.sub(P, '"replays(ARMS)", "dvhat_{arm}", \'/bsm_engine.py"\'', '"replays(ARMS)", "dvhat_{arm}", \'run("codecarry_read"\', \'/bsm_engine.py"\'')
ed.sub(P, 'RUN.HEADFIT_ARMS == ["BS_s0", "BS_s1", "BSM_s0", "BSM_s1"]', 'RUN.HEADFIT_ARMS == ["BSM_s0", "BSM_s1"]')
ed.sub(P, "and \"if bs_ok and isinstance\" in src", "and \"if bs_ok and fam is not None\" in src")
ed.sub(P, "src.index('res[\"name\"] = name_of(D, ok, F_CARD)')", "src.index('res[\"name\"] = name_of(D, ok, F_CARD, DF)')")

# ---- the new tests
tail = ed.read("F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/build/tail_tests.txt")
s = ed.read(P)
assert "def test_primary_names_with_the_fresh_clause" not in s
ed.write(P, s.rstrip("\n") + "\n" + tail)
left = [m.start() for m in re.finditer(r"S-LOWERS|S-RAISES|BS4_|D_S4|HEAD-SPEAKS \(", ed.read(P))]
print("edit_t1 done; residual S-/BS4_ marks:", len(left))
