"""synthetic checks of the ADD185 read-stack copies (names, pairs, pseudo seeds, reused ceilings); no data read."""
import importlib.util, os, re
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name[:-3], os.path.join(HERE, name))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_driver_registry_and_pseudo_seeds():
    t = open(os.path.join(HERE, "ac_reads_driver_a185.py"), encoding="utf-8").read()
    i0 = t.index("RUNLIST = ["); i1 = t.index("LANES = ")
    ns = {}
    exec(t[i0:i1].replace("os.environ", "{}"), ns)
    assert ns["RUNLIST"] == ["V2D_s0", "V2Db_s0"] and ns["LEVEL"] == {"V2D_s0": 2, "V2Db_s0": 2}
    assert ns["SEED"]("A185_V2D_s0") == 9042 and ns["SEED"]("A185_V2Db_s0") == 9043
    assert ns["SEED"]("A184_V2T_s0") == 9040 and ns["SEED"]("A184_V2Tb_s0") == 9041
    assert ns["SEED"]("A182_U2D10_s0") == 9038 and ns["SEED"]("A182_U2D30_s0") == 9039 and ns["SEED"]("A157_C0R0_s0") == 9019 and ns["SEED"]("A157_C0R0b_s0") == 9027
    assert ns["REUSED"] == {"A157_C0R0_s0": 9019, "A157_C0R0b_s0": 9027}                      # C0R0b_s0's L2 reader ceiling is computed here (only L1 k10 is banked)
    assert ns["ORDER"] == ["A185_V2D_s0", "A185_V2Db_s0"] and ns["A184_RUNLIST"] == ["V2T_s0", "V2Tb_s0"]


def test_family_reader_pairs_each_arm_against_its_own_seed_control():
    m = load("read_acfam_a185.py")
    assert m.LEVER_PAIRS == {"V2D-C0R0": ("V2D", "C0R0"), "V2Db-C0R0b": ("V2Db", "C0R0b")}
    assert m.BASE0_PAIRS == {"FLOOR C0R0b-C0R0": ("C0R0b", "C0R0")} and set(m.SEEDS_ALL) == {"C0R0", "V2D", "V2Db", "C0R0b", "V2T", "V2Tb", "U2D10"} and m.SPREAD == "C0R0"
    assert m.BESIDE_PAIRS == {"V2D-V2T": ("V2D", "V2T"), "V2Db-V2Tb": ("V2Db", "V2Tb"), "V2D-U2D10": ("V2D", "U2D10")}      # beside only: bar 3 reads LEVER_PAIRS
    assert set(m.ROLE) == set(m.LEVER_PAIRS) | set(m.BASE0_PAIRS) | set(m.BESIDE_PAIRS)


def test_other_files_name_the_new_arms_only():
    for f, must in (("box2_a185_queue.py", 'ARMS = ("V2D", "V2Db")'), ("mk_a185_sha.py", 'NAMES = ("V2D_s0", "V2Db_s0")'), ("pull_a185.sh", 'RUNS="V2D_s0 V2Db_s0"')):
        t = open(os.path.join(HERE, f), encoding="utf-8").read()
        assert must in t, (f, must)
        assert not re.search(r"U2D(10|30)", t) and "V2T" not in t, f
    t = open(os.path.join(HERE, "run_assemble_a185.sh"), encoding="utf-8").read()
    assert "AC_V2D:AC_C0R0,AC_V2Db:AC_C0R0b,AC_V2D:AC_V2T,AC_V2Db:AC_V2Tb,AC_V2D:AC_U2D10 " in t and "--spread-arm AC_C0R0 " in t
    t = open(os.path.join(HERE, "adam_sat185.py"), encoding="utf-8").read()
    assert '("A185_V2D_s0", W_V), ("A185_V2Db_s0", W_V)' in t and "mechanism_prediction_beside" in t
