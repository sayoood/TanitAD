"""test_t7_gate.py -- CPU, synthetic only (no GPU, no training): the recov_v1 (T7) launch-gate kit (t7_argv, patch_t7 -> dscale10k_check_t7, t7_chk, t7_evidence, t7_arm_run, t7_buildcheck, t7_suite).
Run as a WHOLE FILE.  Env T7_CHECKER_PATH points the checker tests at another copy of the derived checker (the mutant run: run_t7_mutants.py).
Every mutant is compared with a green control computed in the same breath: the control must read [] and the mutant must not."""
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile

import pytest

sys.dont_write_bytecode = True
KIT7 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT2 = "F:/TanitAD-scratch/rollhist/deepbank/kit2"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
L3 = "C:/Users/Admin/lever3"
TREE_RECOV = "C:/Users/Admin/deepbank/tree_recov"
TREE_DB = "C:/Users/Admin/deepbank/tree_db"
for p in (KIT7, KIT2, L3KIT):
    if p not in sys.path:
        sys.path.append(p)
import t7_argv as TA  # noqa: E402

CHECKER_PATH = os.environ.get("T7_CHECKER_PATH", KIT7 + "/dscale10k_check_t7.py")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def ck():
    return _load("chk_t7_test", CHECKER_PATH)


@pytest.fixture(scope="module")
def l3chk():
    import l3_chk
    return l3_chk


def argv_of(arm):
    return json.load(open(f"{L3}/runs/{arm}/argv.json"))["argv"]


def setf(t, f, v):
    t = list(t)
    t[t.index(f) + 1] = v
    return t


@pytest.fixture()
def world(ck, tmp_path):
    """a T7_s0 world whose cache lives in tmp_path (the checker's cache dir is monkeypatched), with a consistent synthetic selfcheck; everything else is the real argv / bank / tree"""
    old = ck.T7_CACHE_DIR
    ck.T7_CACHE_DIR = str(tmp_path).replace("\\", "/")
    cache = f"{ck.T7_CACHE_DIR}/s0_recov_v1.npz"
    open(cache, "wb").write(b"synthetic cache bytes " * 100)
    csha = hashlib.sha256(open(cache, "rb").read()).hexdigest()
    toks = argv_of("T7_s0")
    toks = setf(toks, "--dagger-label-cache", cache)
    pair = argv_of("T6_s0")
    sc = json.load(open(f"{L3}/runs/T6_s0/selfcheck/selfcheck.json"))
    sc = copy.deepcopy(sc)
    sc["levers"]["dagger"].update({"dagger_label": "recov_v1", "dagger_label_cache": cache, "dagger_label_cache_sha256": csha})
    sc["info"]["dagger"]["speed_label"] = {"label": "recov_v1", "n_eligible": 1948062, "n_eligible_after": 2100000,
                                           "label_cache": {"path": cache, "sha256": csha, "read": True, "header": {
                                               "labeller_sha256": ck.sha_file(f"{TREE_RECOV}/stack/tanitad/data/v8f_recovery.py"), "dagger_sha256": ck.sha_file(f"{TREE_RECOV}/stack/tanitad/data/v8f_dagger.py")}}}
    yield {"ck": ck, "toks": toks, "pair": pair, "sc": sc, "cache": cache, "csha": csha}
    ck.T7_CACHE_DIR = old


def pins(w, toks=None, pair=None, root=TREE_RECOV, sc="default"):
    return w["ck"].t7_pins_problems(toks or w["toks"], pair or w["pair"], root, w["sc"] if sc == "default" else sc, "T7_s0")


# ------------------------------------------------------------------------------------------------ argv
def test_t7_argv_selftest(capsys):
    assert TA.cmd_selftest() == 0
    out = capsys.readouterr().out
    assert '"T7_s0:mut_t6_argv_under_t7_name_refused": true' in out and "ZZ T7 ARGV SELFTEST PASS" in out


def test_t7_argv_files_on_disk_verify():
    for arm in TA.ARMS:
        assert TA.verify_one(arm, argv_of(arm), L3) == []


def test_checker_registers_t7_and_requires_its_pins(ck):
    assert ck.RH_ARMS["T7_s0"] == ("T7", 0) and ck.RH_ARMS["T7_s1"] == ("T7", 1)
    assert "C-T7-PINS" in ck.required_checks("T7_s0", "B") and "C-T7-PINS" in ck.required_checks("T7_s1", "B")
    assert "C-T7-PINS" not in ck.required_checks("T6_s0", "B")               # T6's own gate does not move
    assert "T7" in ck.L3_KINDS and ck.L3_STEPS["T7"] == 3000
    assert "--dagger-label-cache" in ck.DATA_BIND_FLAGS


def test_c_argv_green_and_mutants(ck, l3chk, world):
    seed = 0
    base, tmpl = l3chk.mapped_base(L3), l3chk.mapped_u_template(seed, L3)
    w = world
    green = ck.rh_argv_problems(base, tmpl, w["toks"], "T7_s0", "causal_g1x")
    assert green == [], green
    muts = {
        "t6_argv_under_t7_name": w["pair"],                                    # the label defaults to `human`
        "label_human": setf(w["toks"], "--dagger-label", "human"),
        "second_changed_flag": setf(w["toks"], "--lr", "2e-4"),
        "dose_0.3": setf(w["toks"], "--dagger-p", "0.3"),
        "steps": setf(w["toks"], "--steps", "9000"),
        "cache_of_other_seed": setf(w["toks"], "--dagger-label-cache", ck.t7_cache_path(1)),
        "no_cache_flag": [x for i, x in enumerate(w["toks"]) if i < w["toks"].index("--dagger-label-cache") or i > w["toks"].index("--dagger-label-cache") + 1],
        "lever3_bank": setf(w["toks"], "--dagger-bank", f"{L3}/bank/s0"),
        "out_is_t6": setf(w["toks"], "--out", f"{L3}/runs/T6_s0/train"),
    }
    for k, m in muts.items():
        assert ck.rh_argv_problems(base, tmpl, m, "T7_s0", "causal_g1x"), f"mutant {k} was not refused by C-ARGV"


def test_c_rh_pair_green_and_mutants(ck, world):
    w = world
    assert ck.l3_pair_problems(w["toks"], w["pair"], "T7_s0", "causal_g1x") == []
    muts = {
        "pair_is_itself": w["toks"],
        "second_flag_differs": (setf(w["pair"], "--lr", "2e-4")),
        "pair_is_d3k": argv_of("D3K_s0"),
        "pair_other_seed": argv_of("T6_s1"),
        "pair_already_names_the_label": list(w["pair"]) + ["--dagger-label", "recov_v1"],
    }
    for k, m in muts.items():
        assert ck.l3_pair_problems(w["toks"], m, "T7_s0", "causal_g1x"), f"pair mutant {k} was not refused"
    # the arm side too: a T7 arm whose own extra flag differs from the card
    bad_arm = setf(w["toks"], "--seed", "9")
    assert ck.l3_pair_problems(bad_arm, w["pair"], "T7_s0", "causal_g1x")


# ------------------------------------------------------------------------------------------------ C-T7-PINS
def test_pins_green(world):
    assert pins(world) == []


def test_pins_mutants(ck, world):
    w = world
    assert pins(w) == []                                                       # the same-breath green control
    # T6's argv under the T7 name: label absent
    assert pins(w, toks=w["pair"]), "T6's argv under the T7 name was not refused"
    # a cache whose sha differs from the one the selfcheck / levers read
    sc = copy.deepcopy(w["sc"])
    sc["levers"]["dagger"]["dagger_label_cache_sha256"] = "0" * 64
    assert pins(w, sc=sc)
    sc = copy.deepcopy(w["sc"])
    sc["info"]["dagger"]["speed_label"]["label_cache"]["sha256"] = "1" * 64
    assert pins(w, sc=sc)
    # the cache file edited after the selfcheck
    open(w["cache"], "ab").write(b"x")
    assert pins(w), "a cache edited after the selfcheck was not refused"
    open(w["cache"], "wb").write(b"synthetic cache bytes " * 100)
    assert pins(w) == []
    # a second changed flag is C-ARGV's / the pair's; here: dose and label
    assert pins(w, toks=setf(w["toks"], "--dagger-p", "0.3"))
    assert pins(w, toks=setf(w["toks"], "--dagger-label", "human"))
    assert pins(w, toks=setf(w["toks"], "--dagger-label", "kin_v1"))
    # tree_db's trainer under the T7 name
    assert pins(w, root=TREE_DB), "tree_db's trainer under the T7 name was not refused"
    # a tree named tree_recov but holding another trainer
    td = tempfile.mkdtemp(dir=w["cache"].rsplit("/", 1)[0])
    fake = td.replace("\\", "/") + "/tree_recov"
    for rel in ck.T7_TREE_PINS:
        os.makedirs(os.path.dirname(f"{fake}/{rel}"), exist_ok=True)
        shutil.copy(f"{TREE_DB}/{rel}", f"{fake}/{rel}") if os.path.isfile(f"{TREE_DB}/{rel}") else open(f"{fake}/{rel}", "w").write("x")
    assert pins(w, root=fake)
    # a missing cache
    os.remove(w["cache"])
    assert pins(w), "a missing cache was not refused"
    # no selfcheck
    open(w["cache"], "wb").write(b"synthetic cache bytes " * 100)
    assert pins(w, sc=None)
    # selfcheck that did not widen / read / probe
    for edit in (lambda s: s["info"]["dagger"]["speed_label"].update(n_eligible_after=s["info"]["dagger"]["speed_label"]["n_eligible"]),
                 lambda s: s["info"]["dagger"]["speed_label"]["label_cache"].update(read=False),
                 lambda s: s["levers"]["dagger"].update(dagger_label="human"),
                 lambda s: s["dagger_probe"].update(pass_=False) or s["dagger_probe"].update({"pass": False}),
                 lambda s: s["info"]["dagger"]["speed_label"]["label_cache"]["header"].update(labeller_sha256="2" * 64)):
        sc = copy.deepcopy(w["sc"])
        edit(sc)
        assert pins(w, sc=sc)


def test_pins_tree_basename_isolated(ck, world):
    """MM 2026-12-04: mutant M4 (root-basename check removed) passed every other test, because each tree mutant above also fails the code-file
    sha pins. Here tree_recov's three pinned files sit under another tree name, so ONLY the basename check can refuse it."""
    w = world
    assert pins(w) == []                                                       # the same-breath green control
    td = tempfile.mkdtemp(dir=w["cache"].rsplit("/", 1)[0])
    other = td.replace("\\", "/") + "/tree_other"
    for rel in ck.T7_TREE_PINS:
        os.makedirs(os.path.dirname(f"{other}/{rel}"), exist_ok=True)
        shutil.copy(f"{TREE_RECOV}/{rel}", f"{other}/{rel}")
    p = pins(w, root=other)
    assert p, "tree_recov's code under another tree name was not refused"
    assert all("is not tree_recov" in x for x in p), p                         # the basename check alone refuses it


def test_bank_must_be_the_t6_bank(ck, world):
    w = world
    t = setf(w["toks"], "--dagger-bank", f"{L3}/bank/s0")
    assert pins(w, toks=t)
    t = setf(w["toks"], "--dagger-bank-sha256", "ab" * 32)
    assert pins(w, toks=t)


# ------------------------------------------------------------------------------------------------ token binding
def test_cache_is_a_bound_data_file(ck, world):
    w = world
    d, bad = ck.data_binding(w["toks"])
    assert "--dagger-label-cache" in d and not [b for b in bad if "label-cache" in b]
    sha0 = d["--dagger-label-cache"]["sha256"]
    open(w["cache"], "ab").write(b"y")
    d2, _ = ck.data_binding(w["toks"])
    assert d2["--dagger-label-cache"]["sha256"] != sha0                         # the token would refuse a changed cache at run time
    os.remove(w["cache"])
    _, bad = ck.data_binding(w["toks"])
    assert any("label-cache" in b for b in bad), "a missing cache is not a binding problem"


def test_token_refuses_a_changed_cache_end_to_end(ck, world, tmp_path):
    """write a token by hand-built binding (the checker's write_token needs every required check; here only the binding is exercised) and refuse after the cache changes"""
    w = world
    b, bad = ck.binding("T7_s0", "B", w["toks"], TREE_RECOV, "TREE_RECOV@4097a89e+recov_v1", {})
    assert not bad
    checks = {c: {"pass": True} for c in ck.required_checks("T7_s0", "B")}
    path = str(tmp_path / "gate_gatetok.json")
    ck.write_token(path, b, checks, "T7_s0")
    assert ck.token_problems(path, "T7_s0", "B", w["toks"], TREE_RECOV, "TREE_RECOV@4097a89e+recov_v1") == []
    open(w["cache"], "ab").write(b"z")
    assert ck.token_problems(path, "T7_s0", "B", w["toks"], TREE_RECOV, "TREE_RECOV@4097a89e+recov_v1")
    open(w["cache"], "wb").write(b"synthetic cache bytes " * 100)
    assert ck.token_problems(path, "T7_s0", "B", w["toks"], TREE_RECOV, "TREE_RECOV@4097a89e+recov_v1") == []
    # a token minted for tree_db's trainer does not verify for tree_recov (the tree manifest and trainer sha are bound)
    assert ck.token_problems(path, "T7_s0", "B", w["toks"], TREE_DB, "TREE_RECOV@4097a89e+recov_v1")
    # and a token with a check missing is refused at write time
    with pytest.raises(ValueError):
        ck.write_token(str(tmp_path / "t2.json"), b, {k: v for k, v in checks.items() if k != "C-T7-PINS"}, "T7_s0")


# ------------------------------------------------------------------------------------------------ run-record check
def test_run_record_check(tmp_path):
    import t7_arm_run as AR
    root = str(tmp_path).replace("\\", "/")
    d = f"{root}/runs/T7_s0/train"
    os.makedirs(d)
    good = {"done": True, "steps": 3000, "dagger_label_replaced": 15000, "dagger_n": 15500,
            "selfcheck": {"info": {"dagger": {"speed_label": {"label": "recov_v1", "n_eligible": 100, "n_eligible_after": 120}}}}}
    json.dump(good, open(f"{d}/summary.json", "w"))
    assert AR.run_record_problems("T7_s0", root) == []
    for k, v in (("dagger_label_replaced", 0), ("dagger_label_replaced", None), ("dagger_n", 0), ("steps", 2999), ("done", False)):
        m = copy.deepcopy(good)
        m[k] = v
        json.dump(m, open(f"{d}/summary.json", "w"))
        assert AR.run_record_problems("T7_s0", root), f"run record with {k}={v!r} was not a FAIL"
    m = copy.deepcopy(good)
    m["selfcheck"]["info"]["dagger"]["speed_label"]["n_eligible_after"] = 100            # not widened
    json.dump(m, open(f"{d}/summary.json", "w"))
    assert AR.run_record_problems("T7_s0", root)
    m = copy.deepcopy(good)
    del m["dagger_label_replaced"]
    json.dump(m, open(f"{d}/summary.json", "w"))
    assert AR.run_record_problems("T7_s0", root)
    os.remove(f"{d}/summary.json")
    assert AR.run_record_problems("T7_s0", root)                                          # no record is a FAIL


# ------------------------------------------------------------------------------------------------ evidence, build check, suite
def test_evidence_refuses_stale_or_missing_records(tmp_path):
    import subprocess
    py = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
    recs = tmp_path / "recs"
    recs.mkdir()
    ue = f"{L3KIT}/inputs/records/dscale10k/gate/evidence_UE_s0.json"
    out = tmp_path / "ev.json"
    cmd = [py, "-I", KIT7 + "/t7_evidence.py", "--arm", "T7_s0", "--tree", TREE_RECOV, "--ue-evidence", ue, "--out", str(out), "--records", str(recs)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 1 and "no fresh G-SUITE record" in r.stdout and not out.exists()
    for n in ("geval_t7", "gckpt_t7", "gsuite_t7"):                                        # a record of ANOTHER tree is refused
        json.dump({"pass": True, "tree_manifest_sha256": "0" * 64, "new_tree_manifest_sha256": "0" * 64, "n_regressions": 0}, open(recs / f"{n}.json", "w"))
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 1 and "names tree manifest" in r.stdout and not out.exists()


def test_buildcheck_selftest(capsys):
    import t7_buildcheck as BC
    assert BC.cmd_selftest() == 0


def test_suite_compare_rule():
    import t7_suite as S
    base = {"a::t1": "pass", "a::t2": "pass", "a::t3": "fail", "a::t4": "skip"}
    new = {"a::t1": "pass", "a::t2": "fail", "a::t3": "fail", "a::t4": "skip", "a::t5": "error", "a::t6": "pass"}
    c = S.compare_maps(base, new)
    assert c["regressions"] == ["a::t2"] and c["new_test_failures"] == ["a::t5"] and c["fail_on_both"] == ["a::t3"] and c["missing_in_new"] == []
    assert S.compare_maps(base, {k: v for k, v in new.items() if k != "a::t1"})["missing_in_new"] == ["a::t1"]
    assert S.compare_maps(base, dict(base))["regressions"] == []


def test_patched_checker_differs_from_t6_only_where_declared():
    """the T7 checker is the T6 checker plus patch_t7.py: re-running the patcher reproduces it byte for byte"""
    import subprocess
    out = tempfile.mkdtemp()
    src = open(KIT7 + "/patch_t7.py", encoding="utf-8").read().replace('DST = KIT7 + "/dscale10k_check_t7.py"', f'DST = {out.replace(chr(92), "/")!r} + "/x.py"')
    p = out + "/p.py"
    open(p, "w", encoding="utf-8").write(src)
    r = subprocess.run(["C:/Users/Admin/venvs/tanitad/Scripts/python.exe", p], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    if CHECKER_PATH == KIT7 + "/dscale10k_check_t7.py":
        assert open(out + "/x.py", "rb").read() == open(CHECKER_PATH, "rb").read()
