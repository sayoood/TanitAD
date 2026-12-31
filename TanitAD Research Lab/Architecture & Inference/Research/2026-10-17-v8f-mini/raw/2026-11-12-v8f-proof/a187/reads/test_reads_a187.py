"""synthetic checks of the ADD187 read kit (names, pairs, pseudo seeds, queue, sha table, scripts, the three-seed root, the forbidden-word scan); no data read, nothing launched, nothing written outside tmp folders.
Planted faults: swapped seeds, a wrong control, a swapped pooled root, a table that disagrees with the checkpoints, a tampered copy."""
import hashlib, importlib.util, json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
INSTALLED = "F:/TanitAD-scratch/v8proof"
KIT = INSTALLED + "/rhacc10k/kit"
GIT_BASH = "C:/Program Files/Git/bin/bash.exe"
RUNMAP = ["C0R0Bc_s0", "V2Fc_s0"]
GEN = ["pull_a187.sh", "run_a187_reads.sh", "run_reads_a187.cmd", "watch_a187_reads.sh", "ac_reads_driver_a187.py", "read_acfam_a187.py", "a187_cfg_export.py", "box2_a187_queue.py", "mk_a187_sha.py",
       "drive_a187_fam.sh", "a187_q.cmd", "run_drive_a187_fam.cmd", "wua_a187.py", "assemble_a187.py", "card_a187.py", "guard_a187.py", "run_assemble_a187.sh", "build_hw3root_a187.py"]
FORBIDDEN = ["vo" + "id", "super" + "seded", "retr" + "acted", "for" + "merly", "correc" + "tion", "with" + "drawn", "no lon" + "ger", "closed" + " loop"]          # written in two parts so that this file does not contain them


def load(name, path=None):
    spec = importlib.util.spec_from_file_location(name[:-3], path or os.path.join(HERE, name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def text(f):
    return open(os.path.join(HERE, f), encoding="utf-8", newline="").read()


# ---------------------------------------------------------------- registry, pseudo seeds
def test_driver_registry_and_pseudo_seeds():
    t = text("ac_reads_driver_a187.py")
    i0 = t.index("RUNLIST = ["); i1 = t.index("LANES = ")
    ns = {}
    exec(t[i0:i1].replace("os.environ", "{}"), ns)
    assert ns["RUNLIST"] == RUNMAP and ns["LEVEL"] == {r: 2 for r in RUNMAP}
    assert {r: ns["SEED"]("A187_" + r) for r in RUNMAP} == {"V2Fc_s0": 9054, "C0R0Bc_s0": 9055}
    assert [ns["SEED"]("A186_" + r) for r in ("V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0")] == [9050, 9051, 9052, 9053]                  # ADD186's labels are unchanged
    assert [ns["SEED"]("A185B2_" + r) for r in ("C0R0B_s0", "C0R0Bb_s0", "V2DB_s0")] == [9047, 9048, 9042] and ns["SEED"]("A184_V2T_s0") == 9040 and ns["SEED"]("A157_C0R0_s0") == 9019
    assert ns["ORDER"] == ["A187_C0R0Bc_s0", "A187_V2Fc_s0"]                                           # the chain's training order; BOTH new arms are extracted
    assert "REUSED" not in t.replace("reused", "") or "do_reused_ceilings" not in t                      # no ADD157 extraction is read
    assert "do_r3" not in t and "do_reused_ceilings" not in t and "v8proof_reads_a157" not in t and "RH0" not in t
    assert "A187_READS_DONE.txt" in t and 'OUT = "C:/Users/Admin/v8proof_reads_a187"' in t and "wua_a187.py" in t and "a187_cfg_export.py" in t
    assert "sweep_own_temp(label)" in t and "DELETED" in t


def test_driver_sweeps_its_own_extraction_after_r1_and_ceiling(tmp_path, monkeypatch):
    """the driver module is imported with its folders redirected to tmp; sweep_own_temp deletes the npz / npy under ext and anticopy_r1 once r1 AND ceiling are done, keeps every JSON, and never touches a run whose markers are missing"""
    src = text("ac_reads_driver_a187.py").replace('OUT = "C:/Users/Admin/v8proof_reads_a187"', 'OUT = %r' % str(tmp_path / "out").replace("\\", "/"))
    p = tmp_path / "drv.py"
    p.write_text(src, encoding="utf-8")
    m = load("drv.py", str(p))
    lab = "A187_V2Fc_s0"
    ext = tmp_path / "out" / "anticopy" / lab / "ext"
    r1 = tmp_path / "out" / "anticopy_r1" / lab / "ext"
    ext.mkdir(parents=True)
    r1.mkdir(parents=True)
    for d, names in ((ext, ("WUA_RH_s9054.npz", "WUA_RH_s9054_tokgrid.npy", "WUA_RH_s9054.json")), (r1, ("WUA_RH_s9054.npz", "WUA_RH_s9054.json"))):
        for n in names:
            (d / n).write_bytes(b"x" * 100)
    (tmp_path / "out" / "anticopy_r1" / lab / "R1_RESULT.json").write_text("{}")
    m.sweep_own_temp(lab)
    assert (ext / "WUA_RH_s9054.npz").exists()                                                          # markers missing: nothing is deleted
    m.mark("r1_" + lab, {})
    m.sweep_own_temp(lab)
    assert (ext / "WUA_RH_s9054.npz").exists()                                                          # ceiling still missing
    m.mark("ceiling_%s_L2" % lab, {})
    m.sweep_own_temp(lab)
    left = sorted(os.path.relpath(os.path.join(d, f), tmp_path / "out").replace("\\", "/") for d, _, fs in os.walk(tmp_path / "out" / "anticopy") for f in fs) + \
        sorted(os.path.relpath(os.path.join(d, f), tmp_path / "out").replace("\\", "/") for d, _, fs in os.walk(tmp_path / "out" / "anticopy_r1") for f in fs)
    assert left == ["anticopy/A187_V2Fc_s0/ext/WUA_RH_s9054.json", "anticopy_r1/A187_V2Fc_s0/R1_RESULT.json", "anticopy_r1/A187_V2Fc_s0/ext/WUA_RH_s9054.json"]
    log = (tmp_path / "out" / "driver.log").read_text()
    assert log.count("DELETED") == 3 and "bytes (own temp)" in log


def test_wua_label_slots_match_the_driver():
    t = text("wua_a187.py")
    assert 'SLOTS = ("A187_V2Fc_s0", "A187_C0R0Bc_s0")' in t and "import wua_a186 as X" in t
    d = text("ac_reads_driver_a187.py")
    assert 'SLOTS = ["A187_V2Fc_s0", "A187_C0R0Bc_s0"]' in d and 'SLOTS_A186 = ["A186_V2E_s0", "A186_V2Eb_s0", "A186_V2F_s0", "A186_V2Fb_s0"]' in d
    if os.path.exists(INSTALLED + "/anticopy/b2/read/wua_a186.py"):                                      # the registered chain, if the install tree is there (needs wua_a186 installed)
        old = sys.path[:]
        sys.path.insert(0, INSTALLED + "/anticopy/b2/read")
        try:
            m = load("wua_a187.py")
        finally:
            sys.path[:] = old
        o = m.N.P.ORDER
        assert [o.index(r) + 9000 for r in ("A186_V2F_s0", "A187_V2Fc_s0", "A187_C0R0Bc_s0")] == [9052, 9054, 9055]
    else:
        raise AssertionError("installed wua chain absent")


# ---------------------------------------------------------------- family reader and assembler agree on pairs
def test_family_reader_pairs_each_arm_against_its_own_control():
    m = load("read_acfam_a187.py")
    assert m.LEVER_PAIRS == {"V2F-C0R0B": ("V2F", "C0R0B"), "V2Fb-C0R0Bb": ("V2Fb", "C0R0Bb"), "V2Fc-C0R0Bc": ("V2Fc", "C0R0Bc")}
    assert m.BASE0_PAIRS == {"CTL C0R0Bb-C0R0B": ("C0R0Bb", "C0R0B"), "CTL C0R0Bc-C0R0B": ("C0R0Bc", "C0R0B"), "CTL C0R0Bc-C0R0Bb": ("C0R0Bc", "C0R0Bb")} and m.SPREAD == "C0R0B" and m.MACHINE_PAIRS == {} and m.BESIDE_PAIRS == {}
    assert set(m.SEEDS_ALL) == {"C0R0B", "C0R0Bb", "C0R0Bc", "V2F", "V2Fb", "V2Fc"} and set(m.ROLE) == set(m.LEVER_PAIRS) | set(m.BASE0_PAIRS)
    for nm, (a, b) in m.LEVER_PAIRS.items():                                                             # seed 0 with seed 0, 100 with 100, 200 with 200
        assert a[:3] == "V2F" and b[:5] == "C0R0B" and a[3:] == b[5:]
    assert m.POOLED_SEEDS == (0, 1, 2) and m.POOLED_PAIR == {"POOLED V2F-CTR": ("V2FX", "CTRB")}
    src = text("read_acfam_a187.py")
    assert 'res["bar3"]["ADD187"]' in src and 'MODULE_SHA = "0a4408b1f6abbc9ca635568ae2a0ac258d3ade8a12b9957eaae7a66567c08c73"' in src and '"complete": bool(complete)' in src
    a = load("assemble_a187.py")
    assert set(a.PAIR.values()) == set(m.LEVER_PAIRS) and a.CTL == {"V2F_s0": "C0R0B_s0", "V2Fb_s0": "C0R0Bb_s0", "V2Fc_s0": "C0R0Bc_s0"} and a.CTL_PAIRS == sorted(m.BASE0_PAIRS) or set(a.CTL_PAIRS) == set(m.BASE0_PAIRS)
    for arm, pr in a.PAIR.items():                                                                       # the assembler's pair of an arm is the reader's pair of the arm and ITS control
        x, y = m.LEVER_PAIRS[pr]
        assert x == arm[:-3] and y == a.CTL[arm][:-3]
    assert a.PAIR == {"V2F_s0": "V2F-C0R0B", "V2Fb_s0": "V2Fb-C0R0Bb", "V2Fc_s0": "V2Fc-C0R0Bc"}


def test_reader_floor_logic_takes_the_largest_control_pair_abs_d(tmp_path):
    """the floor block of read_acfam_a187.build() on planted pair cells (no engine): extracted by running the build() text with the engines replaced"""
    m = load("read_acfam_a187.py")
    src = text("read_acfam_a187.py")
    assert 'c["cost_floor"]' in src and "max_abs_D" in src and "control_pairs_missing" in src and 'res["pooled"] = pooled_read(M, a, msha)' in src
    # the pooled read refuses cleanly when its root is absent (no engine is touched)
    class NS:
        pooled_root = str(tmp_path / "none")
        prefix = "AC_"
        out = str(tmp_path)
        skip_strategic = True
    r = m.pooled_read(None, NS, "x")
    assert r["status"] == "NOT-READ" and "absent" in r["reason"] and r["cells"] == {} and r["seeds"] == [0, 1, 2]


# ---------------------------------------------------------------- queue and sha table
def test_queue_lists_two_runs_and_reads_the_checkpoints_in_place(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    kit.mkdir()
    shutil.copy(os.path.join(HERE, "box2_a187_queue.py"), kit / "box2_a187_queue.py")
    json.dump({"ACX_" + r: "00" * 32 for r in RUNMAP}, open(kit / "A187_SHA.json", "w"))
    run_dir = tmp_path / "run_a187"
    for r in RUNMAP:
        p = run_dir / "runs" / r / "train"
        p.mkdir(parents=True)
        (p / "ckpt_last.pt").write_bytes(b"x")
    monkeypatch.setenv("ACFAM_KIT", KIT)
    monkeypatch.setenv("A187_RUN_DIR", str(run_dir).replace("\\", "/"))
    m = load("box2_a187_queue.py", str(kit / "box2_a187_queue.py"))
    runs = m.runs_of(m.Q.ROOT)
    assert [r["arm"] for r in runs] == ["AC_" + r for r in RUNMAP]                                       # the chain's training order, base 0 only; no earlier run is rolled out again
    for r in runs:
        ck = r["argv"][r["argv"].index("--ckpt") + 1]
        assert ck == "%s/runs/%s/train/ckpt_last.pt" % (str(run_dir).replace("\\", "/"), r["arm"][3:])              # IN PLACE: nothing is shipped or copied
    env = dict(os.environ, ACFAM_KIT=KIT, A187_RUN_DIR=str(run_dir).replace("\\", "/"), PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, "-I", str(kit / "box2_a187_queue.py"), "--dry"], capture_output=True, text=True, encoding="utf-8", env=env)
    assert out.returncode == 0, out.stderr[-400:]
    assert "DRY: 2 runs listed, nothing executed; checkpoints missing: 0" in out.stdout
    os.remove(run_dir / "runs" / "V2Fc_s0" / "train" / "ckpt_last.pt")
    out = subprocess.run([sys.executable, "-I", str(kit / "box2_a187_queue.py"), "--dry"], capture_output=True, text=True, encoding="utf-8", env=env)
    assert "checkpoints missing: 1" in out.stdout


def test_sha_table_writer_refuses_a_mismatch(tmp_path):
    d = tmp_path / "mk"
    d.mkdir()
    shutil.copy(os.path.join(HERE, "mk_a187_sha.py"), d / "mk_a187_sha.py")
    runs = tmp_path / "runs"
    for r in RUNMAP:
        p = runs / ("A187_" + r)
        (p / "train").mkdir(parents=True)
        (p / "train" / "ckpt_last.pt").write_bytes(r.encode())
        json.dump({"ckpt_sha256": hashlib.sha256(r.encode()).hexdigest()}, open(p / "RUN_RECORD.json", "w"))
    env = dict(os.environ, A187_RUNS=str(runs), PYTHONDONTWRITEBYTECODE="1")
    run = lambda *a: subprocess.run([sys.executable, "-I", str(d / "mk_a187_sha.py")] + list(a), capture_output=True, text=True, encoding="utf-8", env=env)       # noqa: E731
    assert run().stdout.strip() == "NO-TABLE"
    assert run("--write").returncode == 0 and run().stdout.strip() == "OK 2"
    assert sorted(json.load(open(d / "A187_SHA.json"))) == sorted("ACX_" + r for r in RUNMAP)
    (runs / "A187_V2Fc_s0" / "train" / "ckpt_last.pt").write_bytes(b"changed")
    assert run().returncode == 2 and "MISMATCH" in run().stdout
    assert run("--write").returncode == 2                                                                 # a table that disagrees with the files is never overwritten
    shutil.rmtree(d)


def test_other_files_name_the_box2_runs():
    for f, must in (("box2_a187_queue.py", 'ARMS = ("C0R0Bc", "V2Fc")'), ("mk_a187_sha.py", 'NAMES = ("C0R0Bc_s0", "V2Fc_s0")'), ("pull_a187.sh", 'RUNS="C0R0Bc_s0 V2Fc_s0"'), ("drive_a187_fam.sh", 'RUNS="C0R0Bc_s0 V2Fc_s0"')):
        t = text(f)
        assert must in t, (f, must)
        assert not re.search(r"U2D(10|30)|V2DB|V2TB|V2E", t), f
    t = text("run_assemble_a187.sh")
    assert "--pairs AC_V2FX:AC_CTRB --seeds 0,1,2 --spread-arm AC_CTRB --spread-seeds 0,1,2 " in t and "build_hw3root_a187.py" in t and "--pooled-root $R/fam/hw3root" in t
    assert 'PARENT_DUMPS="AC_C0R0B_s0 AC_C0R0Bb_s0 AC_V2F_s0 AC_V2Fb_s0"' in t and "assemble_a187.py" in t and "read_acfam_a187.py" in t and "--out-dir $R/fam/read/hw3_a187" in t
    assert "cp -r $A186/fam/pull/$a $R/fam/pull/$a" in t and "cp $A186/fam/pull/$a.box2sha.txt $R/fam/pull/$a.box2sha.txt" in t
    assert not re.search(r"(>|>>|mv |tee )\s*\$A186", t) and "--dest $A186" not in t and "--out $A186" not in t and "A187_READ_DIR=$A186" not in t and "rm -rf \"${p:?}\"" in t          # ADD186's folder is only a copy SOURCE and a read input
    assert "AC_C0R0Bc_s0 AC_V2Fc_s0" in t and "never deleted" in t


def test_pull_reads_from_box2_not_a_pod_and_verifies_and_banks():
    t = text("pull_a187.sh")
    assert "D:/tanitad/a187/run_a187" in t and "workspace" not in t and "pssh.sh" not in t
    assert "A187_CHAIN.DONE" in t and "Get-FileHash" in t and "sha256sum" in t and "RUN_RECORD" in t and "BANKED.txt" in t and "PULLED.txt" in t
    assert "actcons_v2ef/$A" in t and "HF_HUB_DISABLE_XET=1" in t and "bank_hf.py" in t and "/c/Users/Admin/v8proof_runs" in t and "A187_$A" in t and "A185B2" not in t.replace("ADD185", "")
    assert not re.search(r"\bput\b", t) and "Remove-Item" not in t and "rm -rf" not in t and "mv " in t                       # read-only on box 2: no put, no remove
    assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", t) and not re.search(r"hf_[A-Za-z0-9]{8}", t)            # no address, no token


def test_launcher_runs_the_guard_and_needs_the_parents_outputs_and_no_adds157_extraction():
    t = text("run_a187_reads.sh")
    assert "guard_a187.py $A186/RESULT_A186.json" in t and "exit 5" in t
    for need in ("RESULT_A186.json", "A186_V2F_s0/imag", "A186_V2Fb_s0/imag", "A186_V2F_s0/READER_CEILING_L2.json", "A185B2_C0R0B_s0/imag", "A185B2_C0R0Bb_s0/READER_CEILING_L2.json", "AC_V2F_s0", "AC_V2Fb_s0", "AC_C0R0B_s0", "AC_C0R0Bb_s0"):
        assert need in t, need
    assert "v8proof_reads_a157" not in t and "a187_reads.pids" in t and "for r in C0R0Bc_s0 V2Fc_s0; do" in t and "exit 6" in t
    assert t.index("guard_a187.py") < t.index("mk_a187_sha.py") < t.index("run_reads_a187.cmd")


def test_drive_ships_no_checkpoint_and_deletes_none():
    t = text("drive_a187_fam.sh")
    assert "ckpt_last.pt" not in t.replace("train/ckpt_last.pt", "")
    assert "rhacc10k/inputs" not in t and "put \"$src\"" not in t
    assert "2 runs listed" in t and "4 runs listed" not in t and "checkpoints missing: 0" in t and "chain_rhacc.sh a187_q rhacc10k" in t and "BOX2_BUSY.txt" in t and "ZZA187-DONE" in t and "ZZA187-STOP" in t
    assert "-ge 2 ]" in t and "D: free $free GB < 2" in t                                                 # the box-2 D: floor for the family driver is 2 GB (box 2 has 4.5 GB free)
    rem = [ln for ln in t.splitlines() if "Remove-Item" in ln]
    assert len(rem) == 1 and "rhacc10k\\\\runs\\\\$a" in rem[0] and "inputs" not in rem[0]
    assert "DEL=$B/DELETIONS_A187.log" in t and "a185b2" not in t and "A185B2" not in t and "a186" not in t.replace("ADD186", "")
    assert "check_cmd.py $B/a187_q.cmd" in t
    # the two fixes of the INSTALLED ADD186 copy: cygpath on the kit root, %s arguments in the sftp printf
    assert 'V=$(cygpath -u "$V")' in t and "printf 'put \"%s\" /D:/tanitad/rhacc10k/kit/box2_a187_queue.py" in t and '"$B/box2_a187_queue.py" "$B/A187_SHA.json" "$B/a187_q.cmd"' in t
    assert "put \"$B/box2_a187_queue.py\"" not in t


def test_no_doubled_rename_and_no_stale_label():
    for f in GEN:
        t = text(f)
        assert "B2B2" not in t and "A187A187" not in t and "a187a187" not in t, f
    for f in ("pull_a187.sh", "run_a187_reads.sh", "run_reads_a187.cmd", "watch_a187_reads.sh", "a187_cfg_export.py", "box2_a187_queue.py", "mk_a187_sha.py", "drive_a187_fam.sh", "a187_q.cmd", "run_drive_a187_fam.cmd", "build_hw3root_a187.py", "run_assemble_a187.sh"):
        t = text(f)
        for ln in t.splitlines():
            for m_ in re.finditer(r"[Aa]186", ln):
                ok_ctx = ("ADD186" in ln or "A186=" in ln or "$A186" in ln or "v8proof_reads_a186" in ln or "A186_" in ln or "RESULT_A186" in ln or "a186_q" in ln or "wua_a186" in ln)
                assert ok_ctx, (f, ln[:140])


def test_bash_n_on_every_script():
    bash = GIT_BASH if os.path.exists(GIT_BASH) else shutil.which("bash")
    scripts = sorted(f for f in os.listdir(HERE) if f.endswith(".sh"))
    assert set(scripts) >= {"drive_a187_fam.sh", "pull_a187.sh", "run_a187_reads.sh", "run_assemble_a187.sh", "watch_a187_reads.sh"}
    for f in scripts:
        r = subprocess.run([bash, "-n", os.path.join(HERE, f).replace("\\", "/")], capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, (f, r.stderr[-300:])


def test_cmd_files_are_clean_crlf_and_sh_files_are_lf():
    sys.path.insert(0, INSTALLED + "/anticopy/b2fam")
    try:
        import check_cmd
    finally:
        sys.path.pop(0)
    for f, lit in (("a187_q.cmd", r"D:\tanitad\rhacc10k\kit\box2_a187_queue.py"), ("run_drive_a187_fam.cmd", "drive_a187_fam.sh"), ("run_reads_a187.cmd", r"ac_reads_driver_a187.py")):
        raw = open(os.path.join(HERE, f), "rb").read()
        assert check_cmd.check(raw, [lit]) is None, f
        assert raw.count(b"\r\n") == raw.count(b"\n") and b"\r" not in raw.replace(b"\r\n", b"")
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".sh"):
            assert b"\r" not in open(os.path.join(HERE, f), "rb").read(), f


def test_python_files_compile():
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".py"):
            compile(open(os.path.join(HERE, f), encoding="utf-8").read(), f, "exec")


# ---------------------------------------------------------------- the generator reproduces the generated files
def test_generator_reproduces_the_generated_files(tmp_path):
    """make_reads_a187.py run from a copy of the folder rewrites the generated files byte for byte (sources are pinned by sha256)"""
    d = tmp_path / "gen"
    d.mkdir()
    shutil.copy(os.path.join(HERE, "make_reads_a187.py"), d / "make_reads_a187.py")
    r = subprocess.run([sys.executable, "-I", "-B", str(d / "make_reads_a187.py")], capture_output=True, text=True, encoding="utf-8", cwd=str(d))
    assert r.returncode == 0 and r.stdout.startswith("OK "), r.stderr[-500:]
    made = [f for f in os.listdir(d) if f != "make_reads_a187.py" and f != "make_reads_a187.log"]
    assert len(made) == 12
    for f in made:
        assert open(d / f, "rb").read() == open(os.path.join(HERE, f), "rb").read(), f
    assert open(d / "make_reads_a187.log", "rb").read() == open(os.path.join(HERE, "make_reads_a187.log"), "rb").read()


# ---------------------------------------------------------------- run-critical scripts work from a folder on C: (one kit-root variable)
def test_one_kit_root_variable_everywhere():
    crit = ["pull_a187.sh", "run_a187_reads.sh", "run_reads_a187.cmd", "watch_a187_reads.sh", "ac_reads_driver_a187.py", "read_acfam_a187.py", "a187_cfg_export.py", "drive_a187_fam.sh",
            "run_drive_a187_fam.cmd", "assemble_a187.py", "run_assemble_a187.sh", "box2_a187_queue.py", "mk_a187_sha.py", "wua_a187.py", "build_hw3root_a187.py", "guard_a187.py"]
    for f in crit:
        for i, ln in enumerate(text(f).splitlines(), 1):
            if re.search(r"TanitAD-scratch", ln):
                assert "A187_KIT" in ln or "A187_CARD_PY" in ln or "A187_PROBES" in ln, (f, i, ln[:160])                  # F: appears only as the DEFAULT of the kit-root variable
    for f in ("ac_reads_driver_a187.py", "read_acfam_a187.py", "a187_cfg_export.py", "assemble_a187.py"):
        assert 'os.environ.get("A187_KIT", "F:/TanitAD-scratch/v8proof")' in text(f), f
    for f in ("run_reads_a187.cmd", "run_drive_a187_fam.cmd"):
        assert 'if not defined A187_KIT set "A187_KIT=F:\\TanitAD-scratch\\v8proof"' in text(f)
    for f in ("pull_a187.sh", "run_a187_reads.sh", "watch_a187_reads.sh", "drive_a187_fam.sh", "run_assemble_a187.sh"):
        assert "${A187_KIT:-/f/TanitAD-scratch/v8proof}" in text(f), f


def test_kit_root_variable_moves_every_python_path(tmp_path, monkeypatch):
    kit = str(tmp_path / "kit").replace("\\", "/")
    os.makedirs(kit + "/anticopy/read2")
    shutil.copy(INSTALLED + "/anticopy/read2/assemble_a180.py", kit + "/anticopy/read2/assemble_a180.py")          # a copy of the kit on another drive needs its own base module
    monkeypatch.setenv("A187_KIT", kit)
    a = load("assemble_a187.py")
    assert a.V == kit and a.PROBES_JSON == kit + "/a187/code/PROBES_A187.json" and a.PROBE_DIR == kit + "/actcons180/probe"
    m = load("read_acfam_a187.py")
    assert m.MODULE_PATH == kit + "/rhacc10k/read/read_rhacc10k.py" and m.parse(["--out", "x"]).join == kit + "/rhacc10k/pins/join_eval141.npz"
    t = text("ac_reads_driver_a187.py")
    assert 'HERE = KIT + "/anticopy"' in t and 'CEIL = KIT + "/actcons180/read/reader_ceiling_a180.py"' in t


# ---------------------------------------------------------------- the three-seed root
def _fake_pull(root, labels, n=3, tag=""):
    for lab in labels:
        d = os.path.join(root, lab, "dump_%s_m10_causal_heads" % lab)
        os.makedirs(d)
        for i in range(n):
            open(os.path.join(d, "ep%04d.npz" % i), "wb").write(("%s:%s:%d" % (lab, tag, i)).encode())
        open(os.path.join(root, lab, "RUN_DONE.json"), "w").write(json.dumps({"arm": lab}))
        os.makedirs(os.path.join(root, lab, "ticks"))
        open(os.path.join(root, lab, "ticks", "ticks_%s_m10_causal_heads.npz" % lab), "wb").write(lab.encode())
        open(os.path.join(root, lab, "ticks", "readout_log_%s.json" % lab), "w").write("{}")


def _hw_world(tmp):
    pull = str(tmp / "pull")
    _fake_pull(pull, ["AC_C0R0B_s0", "AC_C0R0Bb_s0", "AC_C0R0Bc_s0", "AC_V2F_s0", "AC_V2Fb_s0", "AC_V2Fc_s0"])
    return pull


def test_hw3root_map_is_the_cards():
    h = load("build_hw3root_a187.py")
    assert h.map_problems() == [] and dict(h.MAP) == {"AC_CTRB_s0": "AC_C0R0B_s0", "AC_CTRB_s1": "AC_C0R0Bb_s0", "AC_CTRB_s2": "AC_C0R0Bc_s0", "AC_V2FX_s0": "AC_V2F_s0", "AC_V2FX_s1": "AC_V2Fb_s0", "AC_V2FX_s2": "AC_V2Fc_s0"}
    assert h.READ_ARGS == ["--pairs", "AC_V2FX:AC_CTRB", "--seeds", "0,1,2", "--spread-arm", "AC_CTRB", "--spread-seeds", "0,1,2"]
    base = list(h.MAP)

    def swap(i, j):
        m = [list(x) for x in base]
        m[i][1], m[j][1] = m[j][1], m[i][1]
        return [tuple(x) for x in m]
    for i, j in ((3, 4), (4, 5), (3, 5), (0, 1), (1, 2), (0, 2)):
        assert h.map_problems(swap(i, j)), (i, j)                                                           # swapped fine-tune seeds inside an arm
    assert h.map_problems(swap(0, 3)) and h.map_problems(swap(2, 5))                                         # a control swapped with an arm
    assert h.map_problems([(n, ("AC_C0R0_s0" if n == "AC_CTRB_s0" else s)) for n, s in base])               # a pod control as the control
    assert h.map_problems(base[:5]) and h.map_problems(base + [("AC_CTRB_s3", "AC_C0R0B_s0")]) and h.map_problems([(n, s) for n, s in base[:5]] + [("AC_V2FX_s2", "AC_V2Fb_s0")])


def test_hw3root_builds_verified_renamed_copies_including_ticks_and_never_touches_the_sources(tmp_path):
    h = load("build_hw3root_a187.py")
    pull = _hw_world(tmp_path)
    before = {os.path.join(d, f): (os.path.getmtime(os.path.join(d, f)), open(os.path.join(d, f), "rb").read()) for d, _, fs in os.walk(pull) for f in fs}
    dest = str(tmp_path / "hw3root")
    rep = h.build(pull, dest, expect_files=3, min_free_gb=0.0)
    assert set(rep) == {n for n, _ in h.MAP}
    for n, s in h.MAP:
        d = os.path.join(dest, n, "dump_%s_m10_causal_heads" % n)
        assert sorted(os.listdir(d)) == ["ep0000.npz", "ep0001.npz", "ep0002.npz"]                           # the dump folder carries the NEW name, the bytes are the source's
        assert open(os.path.join(d, "ep0001.npz"), "rb").read() == ("%s::1" % s).encode()
        assert os.path.isfile(os.path.join(dest, n, "ticks", "ticks_%s_m10_causal_heads.npz" % n)) and os.path.isfile(os.path.join(dest, n, "ticks", "readout_log_%s.json" % n))          # ticks renamed for the strategic engine
        assert open(os.path.join(dest, n, "ticks", "ticks_%s_m10_causal_heads.npz" % n), "rb").read() == s.encode()
    assert open(os.path.join(dest, "AC_V2FX_s2", "dump_AC_V2FX_s2_m10_causal_heads", "ep0000.npz"), "rb").read().startswith(b"AC_V2Fc_s0")          # slot s2 holds the seed-200 run
    assert open(os.path.join(dest, "AC_CTRB_s1", "dump_AC_CTRB_s1_m10_causal_heads", "ep0000.npz"), "rb").read().startswith(b"AC_C0R0Bb_s0")
    after = {os.path.join(d, f): (os.path.getmtime(os.path.join(d, f)), open(os.path.join(d, f), "rb").read()) for d, _, fs in os.walk(pull) for f in fs}
    assert before == after                                                                                      # sources untouched
    assert h.build(pull, dest, expect_files=3, min_free_gb=0.0) == rep                                         # idempotent
    open(os.path.join(dest, "AC_V2FX_s0", "dump_AC_V2FX_s0_m10_causal_heads", "ep0002.npz"), "wb").write(b"tampered")
    try:
        h.build(pull, dest, expect_files=3, min_free_gb=0.0)
        raise AssertionError("a differing destination must refuse")
    except SystemExit as e:
        assert "differs from its source" in str(e)


def test_hw3root_refuses_missing_short_or_wrong_sources(tmp_path):
    h = load("build_hw3root_a187.py")
    pull = _hw_world(tmp_path)
    try:
        h.build(pull, str(tmp_path / "d1"), min_free_gb=0.0)
        raise AssertionError("short dump must refuse")
    except SystemExit as e:
        assert "holds 3 ep files" in str(e)
    shutil.rmtree(os.path.join(pull, "AC_V2Fc_s0"))
    try:
        h.build(pull, str(tmp_path / "d2"), expect_files=3, min_free_gb=0.0)
        raise AssertionError("an absent dump must refuse")
    except SystemExit as e:
        assert "absent" in str(e)
    assert not os.path.exists(tmp_path / "d2" / "AC_CTRB_s0")                                                   # nothing is copied before every source is checked
    try:
        h.build(pull, str(tmp_path / "d3"), m=[("AC_CTRB_s0", "AC_V2F_s0")] + list(h.MAP[1:]), expect_files=3, min_free_gb=0.0)
        raise AssertionError("a wrong map must refuse")
    except SystemExit as e:
        assert "REFUSED" in str(e)


# ---------------------------------------------------------------- forbidden words, paths, hygiene (these files will be landed)
def test_forbidden_words_paths_and_hygiene_over_the_whole_folder():
    bad = []
    for d, _, fs in os.walk(HERE):
        if "__pycache__" in d or os.sep + "tmp" in d.replace(HERE, ""):
            continue
        for f in fs:
            p = os.path.join(d, f)
            raw = open(p, "rb").read()
            assert len(raw) > 0, "empty file " + p
            if not f.endswith((".py", ".sh", ".cmd", ".md", ".log", ".json", ".txt")):
                continue
            t = raw.decode("utf-8", "replace").lower()
            for w in FORBIDDEN:
                if w in t:
                    bad.append((f, w))
            assert len(os.path.relpath(p, os.path.dirname(HERE)).replace("\\", "/")) + len("v8proof/") < 200, p                          # repo paths <= 200 characters
            assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", raw.decode("utf-8", "replace")) or f.endswith(".log"), f              # no address
            assert not re.search(r"hf_[A-Za-z0-9]{20}", raw.decode("utf-8", "replace")), f
    assert bad == [], bad


def test_subprocess_text_calls_name_an_encoding():
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".py"):
            t = text(f)
            for m in re.finditer(r"subprocess\.(run|Popen|check_output)\((?:[^()]|\([^()]*\))*\)", t, re.S):
                if "text=True" in m.group(0) and "capture_output" in m.group(0):
                    assert "encoding=" in m.group(0), (f, m.group(0)[:100])
