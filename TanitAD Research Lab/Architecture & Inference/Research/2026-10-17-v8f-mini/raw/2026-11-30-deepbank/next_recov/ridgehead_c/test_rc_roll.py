"""tests of make_rc_readout.py, rc_roll.py and the driver's pieces: the readout is RW's with w = 0, the kind is RGC, every write target is guarded (a path into ridgehead_w/ or ridgehead/ is refused before anything runs), the argv rule holds
against BS's and RW's argv on disk, RW's files stay byte-identical.  No rollout is started.
run: python -I -X utf8 -m pytest -q test_rc_roll.py --basetemp C:/Users/Admin/deepbank/rc_bt -p no:cacheprovider"""
import glob
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import make_rc_readout as MK  # noqa: E402
import rc_roll as RL  # noqa: E402
import rw_roll as RR  # noqa: E402

NR = RL.NR
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ------------------------------------------------------------------ the readout
def test_make_readout_zeroes_w_and_copies_everything_else(tmp_path):
    out = tmp_path / "out"
    r = MK.make(0, out=str(out))
    z, rw = np.load(out / "readout_s0.npz"), np.load(f"{MK.RW_OUT}/readout_s0.npz")
    assert sorted(z.files) == sorted(rw.files) and not np.any(z["w"]) and z["w"].shape == rw["w"].shape == (1024,)
    for n in rw.files:
        if n != "w":
            assert np.array_equal(z[n], rw[n]) and z[n].dtype == rw[n].dtype, n
    assert r["rw_sha256"] == MK.RW_SHA[0] and r["c_K_m_per_s"] == float(rw["b"]) and r["max_abs_w"] == 0.0


def test_make_readout_refuses_a_wrong_sha_and_a_target_in_ridgehead_w(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="sha256"):
        MK.make(1, out=str(tmp_path / "o"), rw_sha={0: "0" * 64, 1: "0" * 64})
    with pytest.raises(SystemExit, match="REFUSED"):
        MK.make(0, out=MK.RW_OUT)
    with pytest.raises(SystemExit, match="REFUSED"):
        MK.make(0, out=NR + "/ridgehead_w/out/sub")
    assert sha(f"{MK.RW_OUT}/readout_s0.npz") == MK.RW_SHA[0] and sha(f"{MK.RW_OUT}/readout_s1.npz") == MK.RW_SHA[1]


# ------------------------------------------------------------------ the kind and the paths
def test_kind_is_RGC_and_unused_elsewhere():
    assert RL.KIND == "RGC" and RR.KIND == "RGC" and RR.run_key(RL.KIND, "aged", 0) == "I10RGC_RR50E1P30_s0" and RR.run_key(RL.KIND, "fresh", 1) == "I10RGC_RR50E1_s1"
    hits = []
    for d in ("statepart", "statepart2", "statepart4", "bsr", "ridgehead", "ridgehead_w", "bhd"):
        for f in glob.glob(f"{NR}/{d}/*.py"):
            if "RGC" in open(f, encoding="utf-8", errors="replace").read():
                hits.append(f)
    sp = NR + "/statepart/statepart.py"
    assert not hits and "RGC" not in open(sp, encoding="utf-8").read(), hits


def test_argv_tags_and_folders_become_RGC_and_never_point_into_ridgehead_w():
    for k in (0, 1):
        for age in ("aged", "fresh"):
            a = RL.rc_argv(age, k)
            assert not any("RGW" in t for t in a)
            for flag in RR.OK_FLAGS:
                v = a[a.index(flag) + 1]
                assert f"I10RGC_{RR.FORM[age]}_s{k}" in v and "ridgehead_w" not in v, (flag, v)
                if flag != "--tag":
                    assert v.replace("\\", "/").startswith(RL.OUT_T1), v


def test_argv_rule_holds_against_BS_and_RW_on_disk_real():
    res = RL.verify()
    assert len(res) == 4 and all(v["PASS"] for v in res.values()), res
    for v in res.values():
        assert v["vs_RW"]["violations"] == [] and {d["flag"] for d in v["vs_RW"]["diffs"]} <= set(RR.OK_FLAGS)


def test_paths_cannot_point_into_ridgehead_w_out():
    assert RL.OUT_T1.startswith(HERE + "/out") and RL.REPLAY.startswith(HERE + "/out") and RL.OUT_T1 != RL.RW_OUT_T1
    for bad in (NR + "/ridgehead_w/out/t1", NR + "/ridgehead_w/out/replay", NR + "/ridgehead_w/out", NR + "/ridgehead_w", NR + "/ridgehead/out/t1", NR + "/ridgehead_w/out/../out/t1", RL.RW_OUT_T1, HERE + "/out/../../ridgehead_w/out/t1", NR + "/bsr/out/t1", "C:/Users/Admin/x"):
        with pytest.raises(SystemExit, match="REFUSED"):
            RL.guard(bad)
        with pytest.raises(SystemExit, match="REFUSED"):
            RL.run(0, "aged", out_root=bad)
        with pytest.raises(SystemExit, match="REFUSED"):
            RL.run(0, "aged", rec_dir=bad)
    assert RL.guard(HERE + "/out/t1") and RL.guard(HERE + "/out/replay") and RL.guard(HERE + "/out/smoke/t1")
    with pytest.raises(SystemExit, match="REFUSED"):
        RL.run(0, "aged", out_root=HERE + "/out/t1", rec_dir=RL.RW_OUT_T1.replace("/t1", "/replay"))


def test_run_refuses_before_spawning_when_the_code_path_changed_or_the_form_is_not_rolled(tmp_path, monkeypatch):
    spawned = []
    monkeypatch.setattr(RR.subprocess, "run", lambda *a, **k: spawned.append(a))
    monkeypatch.setattr(RL, "RW_ROLL_SHA", "0" * 64)
    with pytest.raises(SystemExit, match="C1"):
        RL.run(0, "aged", out_root=HERE + "/out/t1", rec_dir=HERE + "/out/replay")
    monkeypatch.setattr(RL, "RW_ROLL_SHA", sha(RL.RR.__file__))
    for age in ("fresh_train", "x"):
        with pytest.raises(SystemExit, match="REFUSED"):
            RL.run(0, age)
    assert spawned == [] and not os.path.exists(HERE + "/out/t1/I10RGC_RR50E1P30_s0")


def test_run_calls_rw_roll_with_rc_s_readout_kind_and_folders(monkeypatch):
    seen = {}
    monkeypatch.setattr(RR, "run", lambda *a, **k: seen.update(a=a, k=k) or 0)
    assert RL.run(1, "fresh") == 0
    k, age, ident, smoke, out_root, readout, rec_dir = seen["a"]
    assert (k, age, ident, smoke) == (1, "fresh", False, 0) and out_root == RL.OUT_T1 and rec_dir == RL.REPLAY and readout == HERE + "/out/readout_s1.npz" and RR.KIND == "RGC" and RR.HERE == HERE


def test_rw_files_are_byte_identical_and_the_code_path_pin_holds():
    assert sha(RR.__file__) == RL.RW_ROLL_SHA == "bfa944b8379e1e9386f90eb719a687b1616537ec7f63006ecfc57a22d911a338"
    for k in (0, 1):
        assert sha(f"{MK.RW_OUT}/readout_s{k}.npz") == MK.RW_SHA[k]
    assert not glob.glob(NR + "/ridgehead_w/out/**/*RGC*", recursive=True) and not glob.glob(NR + "/ridgehead_w/**/I10RGC*", recursive=True)


# ------------------------------------------------------------------ the driver
def test_driver_files_compile_and_the_engine_dry_run_lists_both_pairs():
    for f in ("run_rc.py", "rc_engine.py", "rc_roll.py", "rc_read.py", "make_rc_readout.py"):
        compile(open(f"{HERE}/{f}", encoding="utf-8").read(), f, "exec")
    r = subprocess.run([PY, "-I", "-X", "utf8", HERE + "/rc_engine.py", "--dry"], capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL, cwd=NR, env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
    assert r.returncode == 0, r.stderr[-800:]
    for nm in ("aged:RC_minus_BS", "aged:RW_minus_RC", "fresh:RC_minus_BS", "fresh:RW_minus_RC"):
        assert nm in r.stdout
    assert "RGC_RR50E1P30" in r.stdout and "RGW_RR50E1" in r.stdout


def test_driver_refuses_without_rw_inputs_and_checks_the_cmd(tmp_path):
    import run_rc as DR
    assert DR.PREREG_SHA == "fe1cf224a188f10fc93b6998a36e2732f18f45a8a3f89e1a227eff80dfc022de" and DR.START_GIB == 10.2 and DR.KILL_GIB == 6.0
    assert DR.rw_inputs_ok(), "RW's four rollouts and two readouts must exist"
    assert not DR.rw_inputs_ok(rw_t1=str(tmp_path))
    cmd = open(HERE + "/run_rc.cmd").read()
    assert "run_rc.py" in cmd and "run_rc.cmd.rc" in cmd and "CUDA_VISIBLE_DEVICES=-1" in cmd and "< NUL" in cmd and "ridgehead_w" not in cmd
