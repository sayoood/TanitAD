

# ------------------------------------------------------------------------------------------------ MM 2026-12-10: the seven mutants the first full 101-mutant run left GREEN
# (N10, N22, N27, A16, R01, R02, R04; kit12/MUTANTS_RESULT_BS.txt 94 of 101). Each test below asserts the SPECIFIC message its check
# emits, never only "something was refused": a neighbouring check covers the same failure, so a refusal alone did not tell a removed
# check from a present one. R01 / R02 / R04 no longer depend on whether the real prereg or go record exist (the older test asserted the
# refusal only while they were absent, so writing the go record at the PI's go silently disarmed it).
def test_mm_lever_windows_value_is_its_own_check():                                   # N10
    ck = _load("chk_mm_n10", CHECKER_PATH)
    k_other = "all" if ck.BS_K == "swap" else "swap"
    sc = {"levers": {"along_sup": {"w_along_sup": float(ck.BS_W), "along_sup_windows": k_other}}}
    bad = ck.bs_along_sup_lever_problems(sc)
    assert any("levers.along_sup.along_sup_windows reads" in x for x in bad), bad
    assert ck.bs_along_sup_lever_problems({"levers": {"along_sup": {"w_along_sup": float(ck.BS_W), "along_sup_windows": ck.BS_K}}}) == []


def test_mm_asup_zero_swapped_rows_is_its_own_check():                                # N22
    ck = _load("chk_mm_n22", CHECKER_PATH)
    rec = {"schema": ck.BS_ASUP_SCHEMA, "arm": "BS_s0", "selfcheck_sha256": "a" * 64, "mode": "real", "w": float(ck.BS_W), "windows": ck.BS_K,
           "probe": {"n_rows": 64, "n_swapped": 0, "n_ok_rows": 0, "term": 1.31, "term_logged": True}}
    bad = ck.bs_asup_problems(rec, "BS_s0", "a" * 64)
    assert any("n_swapped reads 0" in x for x in bad), bad


def test_mm_mint_hands_the_asup_record_it_read_to_the_pins_check():                   # N27
    src = open(CHECKER_PATH, encoding="utf-8").read()
    i = src.index('        if kind == "BS":')
    blk = src[i:src.index('put("C-BS-PINS"', i) + 400]
    assert '_as = json.load(open(_asp, encoding="utf-8")) if _asp and os.path.isfile(_asp) else None' in blk, "the mint does not read asup_bs.json next to the selfcheck"
    assert "sha_file(a.selfcheck) if sc else None, _as)" in blk, "the mint does not hand the asup record it read to bs_pins_problems"


def test_mm_arm_run_names_a_log_without_the_term(tmp_path):                           # A16
    ar = _load("arm_mm_a16", ARM_RUN_PATH)
    log = tmp_path / "train_log.jsonl"
    log.write_text("\n".join(json.dumps({"step": s, "total": 1.0, "along_sup_n": 5}) for s in (50, 100)) + "\n", encoding="utf-8")
    summ = {"levers": {"along_sup": {"w_along_sup": 1.0, "along_sup_windows": "swap"}}}
    bad = ar.along_sup_problems(summ, str(log), 1.0, "swap")
    assert any("carries no `along_sup` value" in x for x in bad), bad


def test_mm_records_gate_checks_prereg_and_go_on_given_paths(tmp_path):               # R01, R02
    RG = _load("rg_mm_r01", RG_PATH)
    msha = RG.EXPECT_PREFIX + "0" * (64 - len(RG.EXPECT_PREFIX))
    bad = RG.problems(rec_dir=str(tmp_path), msha=msha, tree_ok=None, prereg=(str(tmp_path / "no_prereg.md"), str(tmp_path / "no_prereg.sha256")),
                      go=str(tmp_path / "no_go.json"), argv_dir=str(tmp_path))
    assert any(x.startswith("no prereg ") for x in bad), bad
    assert any(x.startswith("no PI-go record ") for x in bad), bad


def test_mm_records_gate_refuses_another_manifest_prefix(tmp_path):                   # R04
    RG = _load("rg_mm_r04", RG_PATH)
    bad = RG.problems(rec_dir=str(tmp_path), msha="0" * 64, tree_ok=None, go_checks=False)
    assert any(f"not {RG.EXPECT_PREFIX}" in x for x in bad), bad
    good = RG.problems(rec_dir=str(tmp_path), msha=RG.EXPECT_PREFIX + "0" * 56, tree_ok=None, go_checks=False)
    assert not any(f"not {RG.EXPECT_PREFIX}" in x for x in good), good
