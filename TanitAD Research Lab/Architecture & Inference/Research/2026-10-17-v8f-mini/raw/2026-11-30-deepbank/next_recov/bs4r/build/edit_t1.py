"""edit_t1.py -- hand edits on test_bs4_read.py: W 4.0, three-file P0, the BS4 prereg text, the engine test."""
P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/test_bs4_read.py"
s = open(P, encoding="utf-8", newline="").read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


rep('"mode": "real", "w": 1.0, "windows": "swap",', '"mode": "real", "w": 4.0, "windows": "swap",')
rep('assert (R.BS4_W, R.BS4_K, R.ASUP_LABEL_TOL) == (1.0, "swap", 1e-5)', 'assert (R.BS4_W, R.BS4_K, R.ASUP_LABEL_TOL) == (4.0, "swap", 1e-5)\n    assert R.asup_problems(dict(good_asup(), w=1.0), "BS4_s0", "abc123")                 # an arm probed at W 1.0 (B-s) is not a BS4 arm')
rep('ok = {"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap"}}}', 'ok = {"levers": {"along_sup": {"w_along_sup": 4.0, "along_sup_windows": "swap"}}}')
rep('for bad in ({"levers": {"along_sup": {"w_along_sup": 0.5, "along_sup_windows": "swap"}}}, {"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "all"}}},',
    'for bad in ({"levers": {"along_sup": {"w_along_sup": 0.5, "along_sup_windows": "swap"}}}, {"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap"}}}, {"levers": {"along_sup": {"w_along_sup": 4.0, "along_sup_windows": "all"}}},')
rep('summary.json", "w").write(json.dumps({"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap"}}}))', 'summary.json", "w").write(json.dumps({"levers": {"along_sup": {"w_along_sup": 4.0, "along_sup_windows": "swap"}}}))')
# stated guess
rep('''    assert R.STATED_GUESS.startswith("HEAD-PARTIAL") and "S-NO-EFFECT is the most likely name" in flat and "D_S between -0.3 and +0.1 m" in flat and "D_S between -0.3 and +0.1 m" in R.STATED_GUESS''',
    '''    assert R.STATED_GUESS.startswith("HEAD-PARTIAL") and "S-NO-EFFECT is the most likely name" in flat and "D_S4 between -0.9 and -0.3 m" in flat and "D_S4 between -0.9 and -0.3 m" in R.STATED_GUESS
    assert "r 0.1 to 0.3 on s0, below 0.25 on s1" in R.STATED_GUESS and "skill below 0.3" in R.STATED_GUESS''')
# P0
rep('''    assert p["files"][R.PREREG_FILE]["found"].startswith("da9f8c0d") and p["files"][R.PREREG_FILE]["sha_file_value"] == p["files"][R.PREREG_FILE]["found"]
    ok, h, filed = RUN.p0()
    assert ok is True and h == filed and h.startswith("da9f8c0d")''',
    '''    assert p["files"][R.PREREG_FILE]["found"].startswith("56b77cac") and p["files"][R.PREREG_FILE]["sha_file_value"] == p["files"][R.PREREG_FILE]["found"]
    ok, h, filed = RUN.p0()
    assert ok is True and h == filed and h.startswith("56b77cac")''')
rep('''p["pass"] is True and len(p["files"]) == 2 and p["files"][R.PREREG_AM1_FILE]["found"].startswith("22fa0c27")''',
    '''p["pass"] is True and len(p["files"]) == 3 and p["files"][R.PREREG_AM1_FILE]["found"].startswith("22fa0c27") and p["files"][R.PREREG_BASE_FILE]["found"].startswith("da9f8c0d")''')
rep('''def test_p0_sha_file_mismatch(tmp_path):''', '''def test_p0_base_design_is_pinned_too():
    """PREREG_L2_BS4 changes nothing it does not list: the base file (da9f8c0d...) is pinned beside it, in the library and in the driver"""
    assert R.PREREG[R.PREREG_BASE_FILE] == "da9f8c0d5c5e46ad48cca512edff9fbe3849c0947b6d3c7f4153baf43a73652b" and R.PREREG[R.PREREG_FILE] == "56b77cac325b22361678737acac7e4d935506a98c86a7ec682af9c425a1d16da"
    assert R.PREREG_BASE_FILE.endswith("/l2/PREREG_L2_BS.md") and R.PREREG_FILE.endswith("/l2/PREREG_L2_BS4.md") and set(R.PREREG_SHA_FILES) == set(R.PREREG)
    assert R.prereg_pins({R.PREREG_FILE: R.PREREG[R.PREREG_FILE], R.PREREG_BASE_FILE: "0" * 64, R.PREREG_AM1_FILE: R.PREREG[R.PREREG_AM1_FILE]})["pass"] is False      # the base's frozen value changed
    bad_sf = dict(R.PREREG_SHA_FILES, **{R.PREREG_BASE_FILE: HERE + "/absent.sha256"})
    assert R.prereg_pins(pins=dict(R.PREREG), sha_files=bad_sf)["pass"] is False                                                 # the base's .sha256 is missing
    assert RUN.p0(base_want="0" * 64)[0] is False and RUN.p0(base_sha_file=HERE + "/absent.sha256")[0] is False and RUN.p0(base=HERE + "/absent.md")[0] is False
    assert RUN.BASE_SHA == R.PREREG[R.PREREG_BASE_FILE] and RUN.PREREG_SHA == R.PREREG[R.PREREG_FILE] and RUN.AM1_SHA == R.PREREG[R.PREREG_AM1_FILE]
    assert "da9f8c0d" in open(R.PREREG_FILE, encoding="utf-8").read() and "22fa0c27" in open(R.PREREG_FILE, encoding="utf-8").read()


def test_p0_sha_file_mismatch(tmp_path):''')
rep('''    f.write_text("0" * 64 + " *PREREG_L2_BS4.md\\n")''', '''    f.write_text("0" * 64 + " *PREREG_L2_BS4.md\\n")''')
# prereg numbers
rep('''    assert "upper CI < -1.0 m, AND D_S < -F" in txt and "F = 0.248 m" in txt and "r >= 0.25 on both seeds" in txt and "r < 0.05 on both seeds" in txt and "--max-windows 20" in txt
    assert "to 4 decimals" in txt and "-0.5472 / -0.5363" in txt and "-0.5418" in txt and "B 2000, rng 0" in txt and "141" in txt and "1.0 m" in txt''',
    '''    base = open(R.PREREG_BASE_FILE, encoding="utf-8").read()                       # PREREG_L2_BS4 refers to its base for everything it does not list
    assert "upper CI < -1.0 m, AND D_S4 < -F" in txt and "F 0.248 m" in txt and "HEAD-SPEAKS (>= 0.25 both)" in txt and "HEAD-SILENT (< 0.05 both)" in txt and "B 2000, rng 0" in txt and "141" in txt and "1.0 m" in txt
    assert "upper CI < -1.0 m, AND D_S < -F" in base and "F = 0.248 m" in base and "r >= 0.25 on both seeds" in base and "r < 0.05 on both seeds" in base and "--max-windows 20" in base
    assert "to 4 decimals" in base and "-0.5472 / -0.5363" in base and "-0.5418" in base''')
rep('''    assert R.PREREG[R.PREREG_FILE] == "da9f8c0d5c5e46ad48cca512edff9fbe3849c0947b6d3c7f4153baf43a73652b"
    assert "`--along-head on --w-along-sup 1.0 --along-sup-windows swap`" in txt.replace("--along-head on --w-along-sup 1.0 --along-sup-windows swap", "`--along-head on --w-along-sup 1.0 --along-sup-windows swap`") or "--w-along-sup 1.0 --along-sup-windows swap" in txt''',
    '''    assert R.PREREG[R.PREREG_FILE] == "56b77cac325b22361678737acac7e4d935506a98c86a7ec682af9c425a1d16da"
    assert "`--w-along-sup 1.0` -> `--w-along-sup 4.0`" in txt and R.BS4_W == 4.0 and R.BS4_K == "swap"''')
# engine test
rep('''def test_engine_is_the_bhd_engine_with_the_arm_renamed():
    a = open(R.NR + "/bhd/bhd_engine.py", encoding="utf-8").read().splitlines()
    b = open(HERE + "/bs4_engine.py", encoding="utf-8").read().replace("BS4", "BHD").replace("bs4_engine", "bhd_engine").splitlines()
    assert len(a) == len(b)
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    for x, y in diff:                                                              # every difference is documentation or the one path line
        assert x.startswith("T9r (re-rolled control)") or "ROOT = {" in x or "junctions (no copies)" in x or x.startswith("NR = "), (x, y)
    assert len(diff) <= 4, diff
    src = open(HERE + "/bs4_engine.py", encoding="utf-8").read()
    assert 'KINDS = ("T9r", "BS4")' in src and 'f"{age}:BS4_minus_T9r", LR.run("BS4", age), LR.run("T9r", age)' in src
    assert "sp = f\\"I10{LR.run('T9r', age)}\\"" in src and 'ROOT = {"T9r": NR + "/bhd/out/t1", "BS4": HERE + "/out/t1"}' in src and 'C.ARMS = ("T9r_s0", "T9r_s1", "BS4_s0", "BS4_s1")' in src''',
    '''def test_engine_is_the_bhd_engine_with_the_arm_renamed_and_the_bs_pair_added():
    """the BS4 - T9r part is the B-hd engine with the arm renamed; the BS4 - BS pair is the only addition and is read only on an EQUAL block check"""
    src = open(HERE + "/bs4_engine.py", encoding="utf-8").read()
    assert 'KINDS = ("T9r", "BS4") + (("BS",) if BS_ON else ())' in src and 'f"{age}:BS4_minus_T9r", LR.run("BS4", age), LR.run("T9r", age)' in src
    assert 'f"{age}:BS4_minus_BS", LR.run("BS4", age), LR.run("BS", age)' in src and "if BS_ON:" in src
    assert "sp = f\\"I10{LR.run('T9r', age)}\\"" in src and 'ROOT = {"T9r": NR + "/bhd/out/t1", "BS4": HERE + "/out/t1", "BS": NR + "/bsr/out/t1"}' in src
    assert 'C.ARMS = ("T9r_s0", "T9r_s1", "BS4_s0", "BS4_s1") + (("BS_s0", "BS_s1") if BS_ON else ())' in src
    a = open(R.NR + "/bhd/bhd_engine.py", encoding="utf-8").read().splitlines()                 # every line of the B-hd engine survives with the arm renamed, or is one of the listed lines
    b = set(src.replace("BS4", "BHD").replace("bs4_engine", "bhd_engine").splitlines())
    gone = [x for x in a if x not in b]
    for x in gone:
        assert x.startswith(("T9r (re-rolled control)", "usage:", "KINDS = ", "C.ARMS = ", "ROOT = {", "NR = ", '    return [(f"{age}:BHD_minus_T9r"', "                        pa = {", "        pa = {", "        pf = {", "    out = {\\"start_utc\\"")) or "junctions (no copies)" in x, x
    assert len(gone) <= 14, gone


def test_engine_reads_the_bs_pair_only_when_the_block_check_is_equal(tmp_path):
    import importlib.util
    f = tmp_path / "BS_BLOCK_CHECK.json"
    spec = importlib.util.spec_from_file_location("bs4_engine_t", HERE + "/bs4_engine.py")
    src = open(HERE + "/bs4_engine.py", encoding="utf-8").read()
    ns = {}
    exec(compile(src[src.index("def bs_pair_on"):src.index("BS_ON = ")], "bs_pair_on", "exec"), {"json": json, "HERE": str(tmp_path)}, ns)
    on = ns["bs_pair_on"]
    assert on(str(f)) is False                                                                  # no record = off
    f.write_text(json.dumps({"equal": False}))
    assert on(str(f)) is False
    f.write_text("{not json")
    assert on(str(f)) is False
    f.write_text(json.dumps({"equal": "EQUAL"}))
    assert on(str(f)) is False                                                                  # only the boolean True
    f.write_text(json.dumps({"equal": True}))
    assert on(str(f)) is True
    assert spec is not None''')
open(P, "w", encoding="utf-8", newline="").write(s)
print("ok")
