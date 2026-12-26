"""synthetic checks of the ADD185 AM2 read-stack copies (names, pairs, pseudo seeds, reused ceilings, queue, sha table, scripts); no data read, nothing launched."""
import hashlib, importlib.util, json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
KIT = "F:/TanitAD-scratch/v8proof/rhacc10k/kit"
GIT_BASH = "C:/Program Files/Git/bin/bash.exe"
RUNMAP = ["C0R0B_s0", "V2DB_s0", "C0R0Bb_s0", "V2DBb_s0", "V2TB_s0"]


def load(name, path=None):
    spec = importlib.util.spec_from_file_location(name[:-3], path or os.path.join(HERE, name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def text(f):
    return open(os.path.join(HERE, f), encoding="utf-8", newline="").read()


def test_driver_registry_and_pseudo_seeds():
    t = text("ac_reads_driver_b2.py")
    i0 = t.index("RUNLIST = ["); i1 = t.index("LANES = ")
    ns = {}
    exec(t[i0:i1].replace("os.environ", "{}"), ns)
    assert ns["RUNLIST"] == RUNMAP and ns["LEVEL"] == {r: 2 for r in RUNMAP}
    seeds = {"V2DB_s0": 9042, "V2DBb_s0": 9043, "C0R0B_s0": 9047, "C0R0Bb_s0": 9048, "V2TB_s0": 9049}                       # the amendment's run map
    assert {r: ns["SEED"]("A185B2_" + r) for r in RUNMAP} == seeds
    assert ns["SEED"]("A184_V2T_s0") == 9040 and ns["SEED"]("A184_V2Tb_s0") == 9041 and ns["SEED"]("A182_U2D10_s0") == 9038 and ns["SEED"]("A182_U2D30_s0") == 9039
    assert ns["SEED"]("A157_C0R0_s0") == 9019 and ns["SEED"]("A157_C0R0b_s0") == 9027
    assert ns["REUSED"] == {"A157_C0R0_s0": 9019, "A157_C0R0b_s0": 9027}                      # the POD controls' L2 reader ceilings (c* 0.169 / 0.170): reader controls, unchanged
    assert ns["ORDER"] == ["A185B2_" + r for r in RUNMAP] or ns["ORDER"] == ["A185B2_V2DB_s0", "A185B2_V2DBb_s0", "A185B2_C0R0B_s0", "A185B2_C0R0Bb_s0", "A185B2_V2TB_s0"]
    assert sorted(ns["ORDER"]) == sorted("A185B2_" + r for r in RUNMAP) and not any(x.startswith("RSV_") for x in ns["ORDER"])
    assert [ns["SEED"](s) for s in ("RSV_9044", "RSV_9045", "RSV_9046")] == [9044, 9045, 9046]
    d = text("ac_reads_driver_b2.py")
    assert "A185B2_READS_DONE.txt" in d and 'v8proof_reads_a185b2' in d and "wua_b2.py" in d and "b2_cfg_export.py" in d


def test_wua_label_slots_match_the_driver():
    t = text("wua_b2.py")
    assert 'SLOTS = ("A185B2_V2DB_s0", "A185B2_V2DBb_s0", "RSV_9044", "RSV_9045", "RSV_9046", "A185B2_C0R0B_s0", "A185B2_C0R0Bb_s0", "A185B2_V2TB_s0")' in t
    assert "import wua_a184 as X" in t and "wua_a185" not in t.replace("wua_a185.py is NOT imported", "")
    d = text("ac_reads_driver_b2.py")
    assert 'SLOTS = ["A185B2_V2DB_s0", "A185B2_V2DBb_s0", "RSV_9044", "RSV_9045", "RSV_9046", "A185B2_C0R0B_s0", "A185B2_C0R0Bb_s0", "A185B2_V2TB_s0"]' in d
    if os.path.exists("F:/TanitAD-scratch/v8proof/anticopy/b2/read/wua_a184.py"):                  # the registered chain, if the install tree is there
        old = sys.path[:]
        sys.path.insert(0, "F:/TanitAD-scratch/v8proof/anticopy/b2/read")
        try:
            m = load("wua_b2.py")
        finally:
            sys.path[:] = old
        o = m.N.P.ORDER
        assert [o.index("A185B2_" + r) + 9000 for r in RUNMAP] == [9047, 9042, 9048, 9043, 9049]


def test_family_reader_pairs_each_arm_against_its_own_box2_control():
    m = load("read_acfam_b2.py")
    assert m.LEVER_PAIRS == {"V2DB-C0R0B": ("V2DB", "C0R0B"), "V2DBb-C0R0Bb": ("V2DBb", "C0R0Bb")}
    assert m.BASE0_PAIRS == {"FLOOR C0R0Bb-C0R0B": ("C0R0Bb", "C0R0B")} and m.SPREAD == "C0R0B"
    assert m.MACHINE_PAIRS == {"MACH C0R0B-C0R0": ("C0R0B", "C0R0"), "MACH C0R0Bb-C0R0b": ("C0R0Bb", "C0R0b"), "MACH V2TB-V2T": ("V2TB", "V2T")}
    assert m.BESIDE_PAIRS == {"V2DB-V2TB": ("V2DB", "V2TB"), "V2DB-U2D10": ("V2DB", "U2D10")}
    assert set(m.SEEDS_ALL) == {"C0R0B", "V2DB", "C0R0Bb", "V2DBb", "V2TB", "C0R0", "C0R0b", "V2T", "U2D10"}
    assert set(m.ROLE) == set(m.LEVER_PAIRS) | set(m.BASE0_PAIRS) | set(m.MACHINE_PAIRS) | set(m.BESIDE_PAIRS)
    for nm, (a, b) in m.LEVER_PAIRS.items():                                                   # a pod arm is never in a lever pair (bar 3)
        assert a in ("V2DB", "V2DBb") and b in ("C0R0B", "C0R0Bb")
    src = text("read_acfam_b2.py")
    assert 'for grp, sd, sub in ((LEVER_PAIRS, seeds, "q3"), (BASE0_PAIRS, (0,), "q3_base0"), (MACHINE_PAIRS, (0,), "q3_machine"), (BESIDE_PAIRS, (0,), "q3_beside")):' in src
    assert 'res["bar3"]["ADD185"]' in src          # the assembler reads this key
    # the assembler's family-pair keys are the reader's
    a = load("assemble_b2.py")
    assert set(a.PAIR.values()) == set(m.LEVER_PAIRS) and set(a.MACH_FAM.values()) == set(m.MACHINE_PAIRS)


def test_queue_lists_five_runs_and_reads_the_checkpoints_in_place(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    kit.mkdir()
    shutil.copy(os.path.join(HERE, "box2_b2_queue.py"), kit / "box2_b2_queue.py")
    json.dump({"ACX_" + r: "00" * 32 for r in RUNMAP}, open(kit / "A185B2_SHA.json", "w"))
    run_dir = tmp_path / "run_a185b2"
    for r in RUNMAP:
        p = run_dir / "runs" / r / "train"
        p.mkdir(parents=True)
        (p / "ckpt_last.pt").write_bytes(b"x")
    monkeypatch.setenv("ACFAM_KIT", KIT)
    monkeypatch.setenv("A185B2_RUN_DIR", str(run_dir).replace("\\", "/"))
    m = load("box2_b2_queue.py", str(kit / "box2_b2_queue.py"))
    runs = m.runs_of(m.Q.ROOT)
    assert [r["arm"] for r in runs] == ["AC_" + r for r in RUNMAP]                           # the chain's training order, base 0 only
    for r in runs:
        ck = r["argv"][r["argv"].index("--ckpt") + 1]
        assert ck == "%s/runs/%s/train/ckpt_last.pt" % (str(run_dir).replace("\\", "/"), r["arm"][3:])              # IN PLACE: nothing is shipped or copied
        assert "inputs/" not in ck
    out = subprocess.run([sys.executable, "-I", str(kit / "box2_b2_queue.py"), "--dry"], capture_output=True, text=True, env=dict(os.environ, ACFAM_KIT=KIT, A185B2_RUN_DIR=str(run_dir).replace("\\", "/"), PYTHONDONTWRITEBYTECODE="1"))
    assert out.returncode == 0, out.stderr[-400:]
    assert "DRY: 5 runs listed, nothing executed; checkpoints missing: 0" in out.stdout
    os.remove(run_dir / "runs" / "V2TB_s0" / "train" / "ckpt_last.pt")
    out = subprocess.run([sys.executable, "-I", str(kit / "box2_b2_queue.py"), "--dry"], capture_output=True, text=True, env=dict(os.environ, ACFAM_KIT=KIT, A185B2_RUN_DIR=str(run_dir).replace("\\", "/"), PYTHONDONTWRITEBYTECODE="1"))
    assert "checkpoints missing: 1" in out.stdout


def test_sha_table_writer_refuses_a_mismatch(tmp_path):
    d = tmp_path / "mk"
    d.mkdir()
    shutil.copy(os.path.join(HERE, "mk_b2_sha.py"), d / "mk_b2_sha.py")
    runs = tmp_path / "runs"
    for r in RUNMAP:
        p = runs / ("A185B2_" + r)
        (p / "train").mkdir(parents=True)
        (p / "train" / "ckpt_last.pt").write_bytes(r.encode())
        json.dump({"ckpt_sha256": hashlib.sha256(r.encode()).hexdigest()}, open(p / "RUN_RECORD.json", "w"))
    env = dict(os.environ, A185B2_RUNS=str(runs), PYTHONDONTWRITEBYTECODE="1")
    run = lambda *a: subprocess.run([sys.executable, "-I", str(d / "mk_b2_sha.py")] + list(a), capture_output=True, text=True, env=env)       # noqa: E731
    assert run().stdout.strip() == "NO-TABLE"
    assert run("--write").returncode == 0 and run().stdout.strip() == "OK 5"
    tab = json.load(open(d / "A185B2_SHA.json"))
    assert sorted(tab) == sorted("ACX_" + r for r in RUNMAP)
    (runs / "A185B2_V2DB_s0" / "train" / "ckpt_last.pt").write_bytes(b"changed")
    assert run().returncode == 2 and "MISMATCH" in run().stdout
    shutil.rmtree(d)


def test_other_files_name_the_box2_runs():
    for f, must in (("box2_b2_queue.py", 'ARMS = ("C0R0B", "V2DB", "C0R0Bb", "V2DBb", "V2TB")'), ("mk_b2_sha.py", 'NAMES = ("C0R0B_s0", "V2DB_s0", "C0R0Bb_s0", "V2DBb_s0", "V2TB_s0")'),
                    ("pull_b2.sh", 'RUNS="C0R0B_s0 V2DB_s0 C0R0Bb_s0 V2DBb_s0 V2TB_s0"'), ("drive_b2.sh", 'RUNS="C0R0B_s0 V2DB_s0 C0R0Bb_s0 V2DBb_s0 V2TB_s0"')):
        t = text(f)
        assert must in t, (f, must)
        assert not re.search(r"U2D(10|30)", t), f
    t = text("run_assemble_b2.sh")
    assert "--pairs AC_V2DB:AC_C0R0B,AC_V2DBb:AC_C0R0Bb,AC_V2DB:AC_V2TB,AC_C0R0B:AC_C0R0,AC_C0R0Bb:AC_C0R0b,AC_V2TB:AC_V2T,AC_V2DB:AC_U2D10 " in t and "--spread-arm AC_C0R0B " in t
    assert "for a in AC_C0R0_s0 AC_C0R0b_s0 AC_V2T_s0 AC_U2D10_s0; do" in t and "assemble_b2.py" in t and "read_acfam_b2.py" in t
    t = text("adam_sat_b2.py")
    assert '("A185B2_V2DB_s0", W_V), ("A185B2_V2DBb_s0", W_V)' in t and "mechanism_prediction_beside" in t and 'BASE_ARM = "A185B2_C0R0B_s0"' in t
    assert 'for r, ctl in (("A185B2_V2DB_s0", "A185B2_C0R0B_s0"), ("A185B2_V2DBb_s0", "A185B2_C0R0Bb_s0")):' in t and '"A157_C0R0_s0"' not in t.split("mech = {}")[1]       # a pod control is never the mechanism control


def test_adam_sat_never_falls_back_to_a_pod_control():
    t = text("adam_sat_b2.py")
    assert 'c = ctl if ctl in rec["arms"] else "A185B2_C0R0B_s0"' in t


def test_pull_reads_from_box2_not_a_pod_and_verifies_and_banks():
    t = text("pull_b2.sh")
    assert "D:/tanitad/a185b2/run_a185b2" in t and "workspace" not in t and "pssh.sh" not in t                      # box 2, not a pod
    assert "A185B2_CHAIN.DONE" in t and "Get-FileHash" in t and "sha256sum" in t and 'RUN_RECORD' in t and "BANKED.txt" in t and "PULLED.txt" in t
    assert 'actcons_v2d_b2/$A' in t and "HF_HUB_DISABLE_XET=1" in t and "bank_hf.py" in t and "/c/Users/Admin/v8proof_runs" in t
    assert not re.search(r"\bput\b", t) and "Remove-Item" not in t and "rm -rf" not in t and "mv " in t                       # read-only on box 2: no put, no remove
    assert "[0-9]{1,3}\\.[0-9]{1,3}" not in t and not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", t) and not re.search(r"hf_[A-Za-z0-9]{8}", t)    # no address, no token


def test_drive_ships_no_checkpoint_and_deletes_none():
    t = text("drive_b2.sh")
    assert "ckpt_last.pt" not in t.replace("train/ckpt_last.pt", "")                           # no checkpoint ship line
    assert "rhacc10k/inputs" not in t and "cki()" not in t and "put \"$src\"" not in t
    assert "5 runs listed" in t and "checkpoints missing: 0" in t and "chain_rhacc.sh a185b2_q rhacc10k" in t and "BOX2_BUSY.txt" in t and "ZZA185B2-DONE" in t
    rem = [ln for ln in t.splitlines() if "Remove-Item" in ln]
    assert len(rem) == 1 and "rhacc10k\\\\runs\\\\$a" in rem[0] and "inputs" not in rem[0]                    # only the box-2 DUMP copies (runs/AC_*) are removed, after the verified pull; nothing was shipped, so no input is removed
    assert "B2B2" not in t and "DEL=$B/DELETIONS_A185B2.log" in t


def test_no_doubled_rename_anywhere():
    for f in sorted(os.listdir(HERE)):
        if f.endswith((".py", ".sh", ".cmd")) and f not in ("make_reads_b2.py", "assemble_edits_b2.py", "test_reads_b2.py"):
            assert "B2B2" not in text(f) and "A185B2B2" not in text(f), f


def test_bash_n_on_every_script():
    bash = GIT_BASH if os.path.exists(GIT_BASH) else shutil.which("bash")
    scripts = sorted(f for f in os.listdir(HERE) if f.endswith(".sh"))
    assert set(scripts) >= {"drive_b2.sh", "pull_b2.sh", "run_b2_reads.sh", "run_assemble_b2.sh", "watch_b2_reads.sh"}
    for f in scripts:
        p = os.path.join(HERE, f).replace("\\", "/")
        r = subprocess.run([bash, "-n", p], capture_output=True, text=True)
        assert r.returncode == 0, (f, r.stderr[-300:])


def test_cmd_files_are_clean_crlf():
    sys.path.insert(0, "F:/TanitAD-scratch/v8proof/anticopy/b2fam")
    try:
        import check_cmd
    finally:
        sys.path.pop(0)
    for f, lit in (("a185b2_q.cmd", r"D:\tanitad\rhacc10k\kit\box2_b2_queue.py"), ("run_drive_b2.cmd", "drive_b2.sh"), ("run_reads_b2.cmd", r"ac_reads_driver_b2.py")):
        assert check_cmd.check(open(os.path.join(HERE, f), "rb").read(), [lit]) is None, f


def test_python_files_compile_and_carry_no_stale_pod_label():
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".py"):
            compile(open(os.path.join(HERE, f), encoding="utf-8").read(), f, "exec")
    for f in ("ac_reads_driver_b2.py", "assemble_b2.py", "read_acfam_b2.py", "box2_b2_queue.py", "mk_b2_sha.py", "b2_cfg_export.py", "adam_sat_b2.py", "wua_b2.py"):
        t = text(f)
        assert not re.search(r"A185_[V|C]", t), f                       # no pod-style label of the ADD185 arms (A185_V2D_s0 ...)
    assert "A185_CHAIN" not in text("pull_b2.sh")
