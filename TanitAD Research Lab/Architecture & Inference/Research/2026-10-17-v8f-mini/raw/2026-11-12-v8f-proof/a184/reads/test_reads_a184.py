"""synthetic checks of the ADD184 read-stack copies (names, pairs, pseudo seeds, reused ceilings); no data read."""
import importlib.util, os, re
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name[:-3], os.path.join(HERE, name))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_driver_registry_and_pseudo_seeds():
    t = open(os.path.join(HERE, "ac_reads_driver_a184.py"), encoding="utf-8").read()
    i0 = t.index("RUNLIST = ["); i1 = t.index("LANES = ")
    ns = {}
    exec(t[i0:i1].replace("os.environ", "{}"), ns)
    assert ns["RUNLIST"] == ["V2T_s0", "V2Tb_s0"] and ns["LEVEL"] == {"V2T_s0": 2, "V2Tb_s0": 2}
    assert ns["SEED"]("A184_V2T_s0") == 9040 and ns["SEED"]("A184_V2Tb_s0") == 9041
    assert ns["SEED"]("A182_U2D10_s0") == 9038 and ns["SEED"]("A182_U2D30_s0") == 9039 and ns["SEED"]("A157_C0R0_s0") == 9019 and ns["SEED"]("A157_C0R0b_s0") == 9027
    assert ns["REUSED"] == {"A157_C0R0_s0": 9019, "A157_C0R0b_s0": 9027}                      # C0R0b_s0's L2 reader ceiling is computed here (only L1 k10 is banked)
    assert ns["ORDER"] == ["A184_V2T_s0", "A184_V2Tb_s0"]


def test_family_reader_pairs_each_arm_against_its_own_seed_control():
    m = load("read_acfam_a184.py")
    assert m.LEVER_PAIRS == {"V2T-C0R0": ("V2T", "C0R0"), "V2Tb-C0R0b": ("V2Tb", "C0R0b")}
    assert m.BASE0_PAIRS == {"FLOOR C0R0b-C0R0": ("C0R0b", "C0R0")} and set(m.SEEDS_ALL) == {"C0R0", "V2T", "V2Tb", "C0R0b"} and m.SPREAD == "C0R0"
    assert set(m.ROLE) == set(m.LEVER_PAIRS) | set(m.BASE0_PAIRS)


def test_other_files_name_the_new_arms_only():
    for f, must in (("box2_a184_queue.py", 'ARMS = ("V2T", "V2Tb")'), ("mk_a184_sha.py", 'NAMES = ("V2T_s0", "V2Tb_s0")'), ("pull_a184.sh", 'RUNS="V2T_s0 V2Tb_s0"')):
        t = open(os.path.join(HERE, f), encoding="utf-8").read()
        assert must in t, (f, must)
        assert not re.search(r"U2D(10|30)", t), f
    t = open(os.path.join(HERE, "run_assemble_a184.sh"), encoding="utf-8").read()
    assert "AC_V2T:AC_C0R0,AC_V2Tb:AC_C0R0b " in t and "--spread-arm AC_C0R0 " in t
    t = open(os.path.join(HERE, "adam_sat184.py"), encoding="utf-8").read()
    assert '("A184_V2T_s0", W_V), ("A184_V2Tb_s0", W_V)' in t and "mechanism_prediction_beside" in t
