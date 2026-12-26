"""test_db_gate.py -- CPU, synthetic only: the DEEPBANK launch-gate kit (db_argv, patch_db, the derived checker, db_chk, db_arm_run).
Env DB_CHECKER_PATH points the checker tests at another copy of the derived checker (the mutant run)."""
import importlib.util
import json
import os
import py_compile
import subprocess
import sys

import pytest

sys.dont_write_bytecode = True
KIT2 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
L3_CHECKER = L3KIT + "/dscale10k_check_l3.py"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
sys.path.insert(0, KIT2)
import db_argv as DBA  # noqa: E402
import l3_argv as L3A  # noqa: E402

SHA_T6, SHA_D3K = "ab" * 32, "cd" * 32


def _load(name, path):
    for p in (os.path.dirname(path), L3KIT):
        if p not in sys.path:
            sys.path.append(p)
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


CHECKER_PATH = os.environ.get("DB_CHECKER_PATH", KIT2 + "/dscale10k_check_db.py")


@pytest.fixture(scope="module")
def db():
    return _load("chk_db", CHECKER_PATH)


@pytest.fixture(scope="module")
def l3():
    return _load("chk_l3", L3_CHECKER)


def test_db_argv_selftest(capsys):
    assert DBA.cmd_selftest() == 0
    out = capsys.readouterr().out
    assert "mut_bank_is_lever3_refused\": true" in out and "ZZ DB ARGV SELFTEST PASS" in out


def test_db_argv_rules():
    for arm in DBA.ARMS:
        good = DBA.render(arm, SHA_T6)
        assert DBA.verify_one(arm, good, bank_sha=SHA_T6) == []
        assert DBA.verify_one(arm, good, bank_sha="00" * 32)            # wrong bank sha refused
        k = arm.split("_s")[1]
        d3k = L3A.render(f"D3K_s{k}", SHA_D3K)
        assert DBA.pair_diff_problems(arm, good, d3k) == []              # T6 vs D3K: --out, bank, sha only


def test_patch_applies_and_imports(tmp_path):
    out = tmp_path / "dscale10k_check_db.py"
    r = subprocess.run([PY, KIT2 + "/patch_db.py", L3_CHECKER, str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "patched 9 anchors" in r.stdout
    py_compile.compile(str(out), cfile=str(tmp_path / "x.pyc"), doraise=True)
    m = _load("chk_db_fresh", str(out))
    assert m.RH_ARMS["T6_s0"] == ("T6", 0) and m.RH_ARMS["T6_s1"] == ("T6", 1)
    assert "T6" in m.RH_LIKE and "T6" in m.L3_KINDS and m.L3_STEPS["T6"] == 3000
    # the committed derived file is what the patch makes today
    assert open(out, encoding="utf-8", newline="").read() == open(KIT2 + "/dscale10k_check_db.py", encoding="utf-8", newline="").read()
    # a changed anchor stops the patch
    bad_src = tmp_path / "l3_changed.py"
    bad_src.write_text(open(L3_CHECKER, encoding="utf-8", newline="").read().replace('L3_STEPS = {"D3K": 3000, "D9K": 9000}', "L3_STEPS = {}"), encoding="utf-8", newline="")
    r = subprocess.run([PY, KIT2 + "/patch_db.py", str(bad_src), str(tmp_path / "o.py")], capture_output=True, text=True)
    assert r.returncode != 0 and "anchor" in r.stderr


def test_ticks_check_refuses_and_accepts(db):
    assert db.t6_ticks_problems("x", "T6", {"common": {"generator": {}}})                 # no ticks key (lever 3's bank)
    assert db.t6_ticks_problems("x", "T6", {"common": {"ticks": [1, 2]}})                 # 2-tick bank
    assert db.t6_ticks_problems("x", "T6", {"common": {"ticks": [1, 2, 3, 4]}})
    assert db.t6_ticks_problems("x", "T6", {"common": {"ticks": [3, 2, 1]}})
    assert db.t6_ticks_problems("x", "T6", {"common": {"ticks": [True, 2, 3]}})
    assert db.t6_ticks_problems("x", "T6", {"common": {"ticks": "1,2,3"}})
    assert db.t6_ticks_problems("x", "T6", {})
    assert db.t6_ticks_problems("x", "T6", {"common": {"ticks": [1, 2, 3]}}) == []


def test_ticks_check_reads_the_file_and_skips_other_kinds(db, tmp_path):
    (tmp_path / "bank.json").write_text(json.dumps({"common": {"ticks": [1, 2]}}))
    assert db.t6_ticks_problems(str(tmp_path), "T6")
    (tmp_path / "bank.json").write_text(json.dumps({"common": {"ticks": [1, 2, 3]}}))
    assert db.t6_ticks_problems(str(tmp_path), "T6") == []
    assert db.t6_ticks_problems(str(tmp_path / "nope"), "T6")                              # no bank.json
    for kind in ("D3K", "D9K", "RH"):                                                      # not applied to the lever-3 kinds
        assert db.t6_ticks_problems("x", kind, {"common": {}}) == []
        assert db.t6_ticks_problems("x", kind, {"common": {"ticks": [1, 2]}}) == []


def test_ticks_check_is_wired_into_cbank():
    src = open(CHECKER_PATH, encoding="utf-8").read()
    assert 'put("C-BANK", bank_problems(bank_dir, init, dry) + t6_ticks_problems(bank_dir, kind), n_shards=BANK_SHARDS)' in src


def _argv_problems(m, toks, arm):
    import l3_chk
    base, tmpl = l3_chk.mapped_base("C:/Users/Admin/lever3"), l3_chk.mapped_u_template(arm.split("_s")[1], "C:/Users/Admin/lever3")
    return m.rh_argv_problems(base, tmpl, toks, arm, "causal_g1x")


def test_t6_argv_rules_in_checker(db):
    for arm in ("T6_s0", "T6_s1"):
        good = DBA.render(arm, SHA_T6)
        assert _argv_problems(db, good, arm) == []
        lever3_bank = list(good); lever3_bank[lever3_bank.index("--dagger-bank") + 1] = f"C:/Users/Admin/lever3/bank/s{arm[-1]}"
        assert _argv_problems(db, lever3_bank, arm)                                        # T6 on lever 3's bank refused
        s9 = list(good); s9[s9.index("--steps") + 1] = "9000"
        assert _argv_problems(db, s9, arm)
        w = list(good); w[w.index("--warmup") + 1] = "300"
        assert _argv_problems(db, w, arm)
        i = list(good); i[i.index("--init-ckpt") + 1] = f"C:/Users/Admin/lever3/runs/UE_s{arm[-1]}/A/ckpt_last.pt"
        assert _argv_problems(db, i, arm)                                                  # the L3 init rule applies to T6


def test_lever3_kinds_unchanged(db, l3):
    for k in (0, 1):
        for arm, sha in ((f"D3K_s{k}", SHA_D3K), (f"D9K_s{k}", SHA_D3K)):
            g = L3A.render(arm, sha)
            assert _argv_problems(db, g, arm) == _argv_problems(l3, g, arm) == []
            oth = f"{'D9K' if arm.startswith('D3K') else 'D3K'}_s{k}"
            p = L3A.render(oth, sha)
            assert db.l3_pair_problems(g, p, arm, "causal_g1x") == l3.l3_pair_problems(g, p, arm, "causal_g1x") == []
            bad = list(p); bad[bad.index("--lr") + 1] = "9e-4"
            assert db.l3_pair_problems(g, bad, arm, "causal_g1x") == l3.l3_pair_problems(g, bad, arm, "causal_g1x") != []
        d = L3A.render(f"D3K_s{k}", SHA_D3K)                                               # D3K still accepts a bank that has no ticks / is lever 3's
        assert _argv_problems(db, d, f"D3K_s{k}") == []


def test_t6_pair(db):
    for k in (0, 1):
        t6, d3k = DBA.render(f"T6_s{k}", SHA_T6), L3A.render(f"D3K_s{k}", SHA_D3K)
        assert db.l3_pair_problems(t6, d3k, f"T6_s{k}", "causal_g1x") == []
        m = list(d3k); m[m.index("--lr") + 1] = "9e-4"
        assert db.l3_pair_problems(t6, m, f"T6_s{k}", "causal_g1x")
        same = DBA.render(f"T6_s{k}", SHA_D3K)                                             # same bank sha on both sides
        assert db.l3_pair_problems(same, d3k, f"T6_s{k}", "causal_g1x")
        s9 = list(d3k); s9[s9.index("--steps") + 1] = "9000"
        assert db.l3_pair_problems(t6, s9, f"T6_s{k}", "causal_g1x")
        assert db.l3_pair_problems(t6, L3A.render(f"D3K_s{1 - k}", SHA_D3K), f"T6_s{k}", "causal_g1x")   # pair of the other seed
        assert db.l3_pair_problems(t6, t6, f"T6_s{k}", "causal_g1x")                        # pair is itself


def test_chk_and_arm_run_wiring():
    for f in ("db_chk.py", "db_arm_run.py", "db_argv.py", "patch_db.py"):
        py_compile.compile(f"{KIT2}/{f}", cfile=os.path.join(os.environ.get("TEMP", "."), f + "c"), doraise=True)
    import db_chk
    assert db_chk.L.pair_of("T6_s1") == "D3K_s1" and db_chk.L.CHECKER == KIT2 + "/dscale10k_check_db.py"
    assert db_chk.L.A is DBA and db_chk.L.A.ARMS == ("T6_s0", "T6_s1")
    assert db_chk.L.COMMIT == "97fe0a56767320dbc5f4b823d67fb07a3209a745"
    r = subprocess.run([PY, KIT2 + "/db_chk.py", "mint", "D3K_s0"], capture_output=True, text=True)
    assert r.returncode != 0                                                                 # D3K is not a db_chk arm (argparse choices)
    spec = importlib.util.spec_from_file_location("db_arm_run_probe", KIT2 + "/db_arm_run.py")      # import only (no main): no lock, no run
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.CHECKER == KIT2 + "/dscale10k_check_db.py"
