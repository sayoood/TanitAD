"""synthetic checks of the ADD186 read-stack copies (names, pairs, pseudo seeds, reused controls, queue, sha table, scripts, the two-seed headway root); no data read, nothing launched, nothing written outside tmp folders.
Planted faults: swapped doses, swapped seeds, a wrong control, a pod control, a swapped headway root, a headway file whose control failed."""
import hashlib, importlib.util, json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
INSTALLED = "F:/TanitAD-scratch/v8proof"
KIT = INSTALLED + "/rhacc10k/kit"
GIT_BASH = "C:/Program Files/Git/bin/bash.exe"
RUNMAP = ["V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0"]
GEN = ["pull_a186.sh", "run_a186_reads.sh", "run_reads_a186.cmd", "watch_a186_reads.sh", "adam_sat_a186.py", "ac_reads_driver_a186.py", "read_acfam_a186.py", "a186_cfg_export.py", "box2_a186_queue.py", "mk_a186_sha.py",
       "drive_a186_fam.sh", "a186_q.cmd", "run_drive_a186_fam.cmd", "wua_a186.py", "assemble_a186.py", "card_a186.py", "run_assemble_a186.sh", "build_hw2root_a186.py"]


def load(name, path=None):
    spec = importlib.util.spec_from_file_location(name[:-3], path or os.path.join(HERE, name))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def text(f):
    return open(os.path.join(HERE, f), encoding="utf-8", newline="").read()


# ---------------------------------------------------------------- registry, pseudo seeds
def test_driver_registry_and_pseudo_seeds():
    t = text("ac_reads_driver_a186.py")
    i0 = t.index("RUNLIST = ["); i1 = t.index("LANES = ")
    ns = {}
    exec(t[i0:i1].replace("os.environ", "{}"), ns)
    assert ns["RUNLIST"] == RUNMAP and ns["LEVEL"] == {r: 2 for r in RUNMAP}
    assert {r: ns["SEED"]("A186_" + r) for r in RUNMAP} == {"V2E_s0": 9050, "V2Eb_s0": 9051, "V2F_s0": 9052, "V2Fb_s0": 9053}
    assert [ns["SEED"]("A185B2_" + r) for r in ("C0R0B_s0", "C0R0Bb_s0", "V2DB_s0")] == [9047, 9048, 9042]                  # ADD185's labels are unchanged
    assert ns["SEED"]("A157_C0R0_s0") == 9019 and ns["SEED"]("A157_C0R0b_s0") == 9027 and ns["SEED"]("A184_V2T_s0") == 9040 and ns["SEED"]("A182_U2D10_s0") == 9038
    assert ns["REUSED"] == {"A157_C0R0_s0": 9019, "A157_C0R0b_s0": 9027}                      # the POD controls' L2 reader ceilings (c* 0.169 / 0.170): reader controls, unchanged
    assert ns["ORDER"] == ["A186_" + r for r in RUNMAP] and not any("C0R0B" in x for x in ns["ORDER"])                            # the controls are NEVER re-extracted
    d = text("ac_reads_driver_a186.py")
    assert "A186_READS_DONE.txt" in d and "v8proof_reads_a186" in d and "wua_a186.py" in d and "a186_cfg_export.py" in d
    assert "v8proof_reads_a185b2" not in d.split("OUT = ")[1].split("\n")[0]                    # the output folder is this card's own: ADD185's folder is never written


def test_wua_label_slots_match_the_driver():
    t = text("wua_a186.py")
    assert 'SLOTS = ("A186_V2E_s0", "A186_V2Eb_s0", "A186_V2F_s0", "A186_V2Fb_s0")' in t and "import wua_b2 as X" in t
    d = text("ac_reads_driver_a186.py")
    assert 'SLOTS = ["A186_V2E_s0", "A186_V2Eb_s0", "A186_V2F_s0", "A186_V2Fb_s0"]' in d
    if os.path.exists(INSTALLED + "/anticopy/b2/read/wua_b2.py"):                              # the registered chain, if the install tree is there
        old = sys.path[:]
        sys.path.insert(0, INSTALLED + "/anticopy/b2/read")
        try:
            m = load("wua_a186.py")
        finally:
            sys.path[:] = old
        o = m.N.P.ORDER
        assert [o.index("A186_" + r) + 9000 for r in RUNMAP] == [9050, 9051, 9052, 9053]


# ---------------------------------------------------------------- family reader and assembler agree on pairs
def test_family_reader_pairs_each_arm_against_its_own_control():
    m = load("read_acfam_a186.py")
    assert m.LEVER_PAIRS == {"V2E-C0R0B": ("V2E", "C0R0B"), "V2Eb-C0R0Bb": ("V2Eb", "C0R0Bb"), "V2F-C0R0B": ("V2F", "C0R0B"), "V2Fb-C0R0Bb": ("V2Fb", "C0R0Bb")}
    assert m.BASE0_PAIRS == {"FLOOR C0R0Bb-C0R0B": ("C0R0Bb", "C0R0B")} and m.SPREAD == "C0R0B" and m.MACHINE_PAIRS == {} and m.BESIDE_PAIRS == {}
    assert set(m.SEEDS_ALL) == {"C0R0B", "C0R0Bb", "V2E", "V2Eb", "V2F", "V2Fb"} and set(m.ROLE) == set(m.LEVER_PAIRS) | set(m.BASE0_PAIRS)
    for nm, (a, b) in m.LEVER_PAIRS.items():                                                   # a pod arm is never in a lever pair (bar 3); seed 0 with seed 0, seed 100 with seed 100
        assert a in ("V2E", "V2Eb", "V2F", "V2Fb") and b in ("C0R0B", "C0R0Bb") and (a.endswith("b")) == (b.endswith("b"))
    src = text("read_acfam_a186.py")
    assert 'res["bar3"]["ADD186"]' in src and 'MODULE_SHA = "0a4408b1f6abbc9ca635568ae2a0ac258d3ade8a12b9957eaae7a66567c08c73"' in src
    a = load("assemble_a186.py")
    assert set(a.PAIR.values()) == set(m.LEVER_PAIRS) and a.CTL == {"V2E_s0": "C0R0B_s0", "V2Eb_s0": "C0R0Bb_s0", "V2F_s0": "C0R0B_s0", "V2Fb_s0": "C0R0Bb_s0"}
    for arm, pr in a.PAIR.items():                                                              # the assembler's pair of an arm is the reader's pair of the arm and ITS control
        x, y = m.LEVER_PAIRS[pr]
        assert x == arm[:-3] and y == a.CTL[arm][:-3]


# ---------------------------------------------------------------- queue and sha table
def test_queue_lists_four_runs_and_reads_the_checkpoints_in_place(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    kit.mkdir()
    shutil.copy(os.path.join(HERE, "box2_a186_queue.py"), kit / "box2_a186_queue.py")
    json.dump({"ACX_" + r: "00" * 32 for r in RUNMAP}, open(kit / "A186_SHA.json", "w"))
    run_dir = tmp_path / "run_a186"
    for r in RUNMAP:
        p = run_dir / "runs" / r / "train"
        p.mkdir(parents=True)
        (p / "ckpt_last.pt").write_bytes(b"x")
    monkeypatch.setenv("ACFAM_KIT", KIT)
    monkeypatch.setenv("A186_RUN_DIR", str(run_dir).replace("\\", "/"))
    m = load("box2_a186_queue.py", str(kit / "box2_a186_queue.py"))
    runs = m.runs_of(m.Q.ROOT)
    assert [r["arm"] for r in runs] == ["AC_" + r for r in RUNMAP]                           # the chain's training order, base 0 only; no control is rolled out again
    for r in runs:
        ck = r["argv"][r["argv"].index("--ckpt") + 1]
        assert ck == "%s/runs/%s/train/ckpt_last.pt" % (str(run_dir).replace("\\", "/"), r["arm"][3:])              # IN PLACE: nothing is shipped or copied
    env = dict(os.environ, ACFAM_KIT=KIT, A186_RUN_DIR=str(run_dir).replace("\\", "/"), PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, "-I", str(kit / "box2_a186_queue.py"), "--dry"], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr[-400:]
    assert "DRY: 4 runs listed, nothing executed; checkpoints missing: 0" in out.stdout
    os.remove(run_dir / "runs" / "V2Fb_s0" / "train" / "ckpt_last.pt")
    out = subprocess.run([sys.executable, "-I", str(kit / "box2_a186_queue.py"), "--dry"], capture_output=True, text=True, env=env)
    assert "checkpoints missing: 1" in out.stdout


def test_sha_table_writer_refuses_a_mismatch(tmp_path):
    d = tmp_path / "mk"
    d.mkdir()
    shutil.copy(os.path.join(HERE, "mk_a186_sha.py"), d / "mk_a186_sha.py")
    runs = tmp_path / "runs"
    for r in RUNMAP:
        p = runs / ("A186_" + r)
        (p / "train").mkdir(parents=True)
        (p / "train" / "ckpt_last.pt").write_bytes(r.encode())
        json.dump({"ckpt_sha256": hashlib.sha256(r.encode()).hexdigest()}, open(p / "RUN_RECORD.json", "w"))
    env = dict(os.environ, A186_RUNS=str(runs), PYTHONDONTWRITEBYTECODE="1")
    run = lambda *a: subprocess.run([sys.executable, "-I", str(d / "mk_a186_sha.py")] + list(a), capture_output=True, text=True, env=env)       # noqa: E731
    assert run().stdout.strip() == "NO-TABLE"
    assert run("--write").returncode == 0 and run().stdout.strip() == "OK 4"
    assert sorted(json.load(open(d / "A186_SHA.json"))) == sorted("ACX_" + r for r in RUNMAP)
    (runs / "A186_V2E_s0" / "train" / "ckpt_last.pt").write_bytes(b"changed")
    assert run().returncode == 2 and "MISMATCH" in run().stdout
    assert run("--write").returncode == 2                                                       # a table that disagrees with the files is never overwritten
    shutil.rmtree(d)


def test_other_files_name_the_box2_runs():
    for f, must in (("box2_a186_queue.py", 'ARMS = ("V2E", "V2Eb", "V2F", "V2Fb")'), ("mk_a186_sha.py", 'NAMES = ("V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0")'),
                    ("pull_a186.sh", 'RUNS="V2E_s0 V2Eb_s0 V2F_s0 V2Fb_s0"'), ("drive_a186_fam.sh", 'RUNS="V2E_s0 V2Eb_s0 V2F_s0 V2Fb_s0"')):
        t = text(f)
        assert must in t, (f, must)
        assert not re.search(r"U2D(10|30)|V2DB|V2TB", t), f
    t = text("run_assemble_a186.sh")
    assert "--pairs AC_V2EX:AC_CTRB,AC_V2FX:AC_CTRB --seeds 0,1 --spread-arm AC_CTRB --spread-seeds 0,1 " in t and "build_hw2root_a186.py" in t
    assert "for a in AC_C0R0B_s0 AC_C0R0Bb_s0; do" in t and "assemble_a186.py" in t and "read_acfam_a186.py" in t and "--out-dir $R/fam/read/hw2_a186" in t
    assert "cp -r $A185/fam/pull/$a $R/fam/pull/$a" in t and "cp $A185/fam/pull/$a.box2sha.txt $R/fam/pull/$a.box2sha.txt" in t
    assert not re.search(r"(>|>>|mv |rm |tee )\s*\$A185", t) and "--dest $A185" not in t and "--out $A185" not in t and "A186_READ_DIR=$A185" not in t          # ADD185's folder is only a copy SOURCE and a read input
    t = text("adam_sat_a186.py")
    assert "mechanism_prediction_beside" in t and 'BASE_ARM = "A185B2_C0R0B_s0"' in t and "A157_C0R0_s0" not in t.split("mech = {}")[1]       # a pod control is never the mechanism control
    assert '("A186_V2E_s0", "A185B2_C0R0B_s0", W["V2E_s0"])' in t and '("A186_V2Eb_s0", "A185B2_C0R0Bb_s0", W["V2Eb_s0"])' in t and '("A186_V2F_s0", "A185B2_C0R0B_s0", W["V2F_s0"])' in t and '("A186_V2Fb_s0", "A185B2_C0R0Bb_s0", W["V2Fb_s0"])' in t
    assert abs((1.0 + (52700.0 * 1.14988 * 4.34961e-05) ** 2) ** 0.5 - 2.82) < 0.01 and abs((1.0 + (52700.0 * 1.14988 * 2.51125e-05) ** 2) ** 0.5 - 1.82) < 0.01      # the card's predictions


def test_pull_reads_from_box2_not_a_pod_and_verifies_and_banks():
    t = text("pull_a186.sh")
    assert "D:/tanitad/a186/run_a186" in t and "workspace" not in t and "pssh.sh" not in t
    assert "A186_CHAIN.DONE" in t and "Get-FileHash" in t and "sha256sum" in t and "RUN_RECORD" in t and "BANKED.txt" in t and "PULLED.txt" in t
    assert "actcons_v2ef/$A" in t and "HF_HUB_DISABLE_XET=1" in t and "bank_hf.py" in t and "/c/Users/Admin/v8proof_runs" in t and "A186_$A" in t and "A185B2" not in t.replace("ADD185", "")
    assert not re.search(r"\bput\b", t) and "Remove-Item" not in t and "rm -rf" not in t and "mv " in t                       # read-only on box 2: no put, no remove
    assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", t) and not re.search(r"hf_[A-Za-z0-9]{8}", t)            # no address, no token


def test_drive_ships_no_checkpoint_and_deletes_none():
    t = text("drive_a186_fam.sh")
    assert "ckpt_last.pt" not in t.replace("train/ckpt_last.pt", "")
    assert "rhacc10k/inputs" not in t and "put \"$src\"" not in t
    assert "4 runs listed" in t and "checkpoints missing: 0" in t and "chain_rhacc.sh a186_q rhacc10k" in t and "BOX2_BUSY.txt" in t and "ZZA186-DONE" in t and "ZZA186-STOP" in t
    assert "-ge 2 ]" in t and "D: free $free GB < 2" in t                                       # the box-2 D: floor for the family driver is 2 GB
    rem = [ln for ln in t.splitlines() if "Remove-Item" in ln]
    assert len(rem) == 1 and "rhacc10k\\\\runs\\\\$a" in rem[0] and "inputs" not in rem[0]
    assert "DEL=$B/DELETIONS_A186.log" in t and "a185b2" not in t and "A185B2" not in t
    assert "check_cmd.py $B/a186_q.cmd" in t


def test_no_doubled_rename_and_no_stale_label():
    for f in GEN:
        t = text(f)
        assert "B2B2" not in t and "A186A186" not in t and "a186a186" not in t, f
    for f in ("ac_reads_driver_a186.py", "read_acfam_a186.py", "box2_a186_queue.py", "mk_a186_sha.py", "a186_cfg_export.py", "wua_a186.py"):
        assert not re.search(r"A185_[V|C]", text(f)), f


def test_bash_n_on_every_script():
    bash = GIT_BASH if os.path.exists(GIT_BASH) else shutil.which("bash")
    scripts = sorted(f for f in os.listdir(HERE) if f.endswith(".sh"))
    assert set(scripts) >= {"drive_a186_fam.sh", "pull_a186.sh", "run_a186_reads.sh", "run_assemble_a186.sh", "watch_a186_reads.sh"}
    for f in scripts:
        r = subprocess.run([bash, "-n", os.path.join(HERE, f).replace("\\", "/")], capture_output=True, text=True)
        assert r.returncode == 0, (f, r.stderr[-300:])


def test_cmd_files_are_clean_crlf():
    sys.path.insert(0, INSTALLED + "/anticopy/b2fam")
    try:
        import check_cmd
    finally:
        sys.path.pop(0)
    for f, lit in (("a186_q.cmd", r"D:\tanitad\rhacc10k\kit\box2_a186_queue.py"), ("run_drive_a186_fam.cmd", "drive_a186_fam.sh"), ("run_reads_a186.cmd", r"ac_reads_driver_a186.py")):
        raw = open(os.path.join(HERE, f), "rb").read()
        assert check_cmd.check(raw, [lit]) is None, f
        assert raw.count(b"\r\n") == raw.count(b"\n") and b"\r" not in raw.replace(b"\r\n", b"")


def test_python_files_compile():
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".py"):
            compile(open(os.path.join(HERE, f), encoding="utf-8").read(), f, "exec")


# ---------------------------------------------------------------- run-critical scripts work from a folder on C: (one kit-root variable)
def test_one_kit_root_variable_everywhere():
    crit = ["pull_a186.sh", "run_a186_reads.sh", "run_reads_a186.cmd", "watch_a186_reads.sh", "adam_sat_a186.py", "ac_reads_driver_a186.py", "read_acfam_a186.py", "a186_cfg_export.py", "drive_a186_fam.sh",
            "run_drive_a186_fam.cmd", "assemble_a186.py", "run_assemble_a186.sh", "box2_a186_queue.py", "mk_a186_sha.py", "wua_a186.py", "build_hw2root_a186.py"]
    for f in crit:
        for i, ln in enumerate(text(f).splitlines(), 1):
            if re.search(r"TanitAD-scratch", ln):
                assert "A186_KIT" in ln or "A186_CARD_PY" in ln, (f, i, ln[:160])                  # F: appears only as the DEFAULT of the kit-root variable
    for f in ("ac_reads_driver_a186.py", "read_acfam_a186.py", "a186_cfg_export.py", "adam_sat_a186.py", "assemble_a186.py"):
        assert 'os.environ.get("A186_KIT", "F:/TanitAD-scratch/v8proof")' in text(f), f
    for f in ("run_reads_a186.cmd", "run_drive_a186_fam.cmd"):
        assert 'if not defined A186_KIT set "A186_KIT=F:\\TanitAD-scratch\\v8proof"' in text(f)
    for f in ("pull_a186.sh", "run_a186_reads.sh", "watch_a186_reads.sh", "drive_a186_fam.sh", "run_assemble_a186.sh"):
        assert "${A186_KIT:-/f/TanitAD-scratch/v8proof}" in text(f), f


def test_kit_root_variable_moves_every_python_path(tmp_path, monkeypatch):
    kit = str(tmp_path / "kit").replace("\\", "/")
    os.makedirs(kit + "/anticopy/read2")
    shutil.copy(INSTALLED + "/anticopy/read2/assemble_a180.py", kit + "/anticopy/read2/assemble_a180.py")          # a copy of the kit on another drive needs its own base module
    monkeypatch.setenv("A186_KIT", kit)
    a = load("assemble_a186.py")
    assert a.V == kit and a.PROBES_JSON == kit + "/a186/code/PROBES_A186.json" and a.PROBE_DIR == kit + "/actcons180/probe"
    m = load("read_acfam_a186.py")
    assert m.MODULE_PATH == kit + "/rhacc10k/read/read_rhacc10k.py" and m.parse(["--out", "x"]).join == kit + "/rhacc10k/pins/join_eval141.npz"
    t = text("ac_reads_driver_a186.py")
    assert 'HERE = KIT + "/anticopy"' in t and 'CEIL = KIT + "/actcons180/read/reader_ceiling_a180.py"' in t


# ---------------------------------------------------------------- the two-seed headway root
def _fake_pull(root, labels, n=3, seed_tag=""):
    for lab in labels:
        d = os.path.join(root, lab, "dump_%s_m10_causal_heads" % lab)
        os.makedirs(d)
        for i in range(n):
            open(os.path.join(d, "ep%04d.npz" % i), "wb").write(("%s:%s:%d" % (lab, seed_tag, i)).encode())
        open(os.path.join(root, lab, "RUN_DONE.json"), "w").write(json.dumps({"arm": lab}))
        os.makedirs(os.path.join(root, lab, "ticks"))
        open(os.path.join(root, lab, "ticks", "t.npz"), "wb").write(lab.encode())


def _hw_world(tmp):
    a185, new = str(tmp / "a185pull"), str(tmp / "newpull")
    _fake_pull(a185, ["AC_C0R0B_s0", "AC_C0R0Bb_s0"])
    _fake_pull(new, ["AC_V2E_s0", "AC_V2Eb_s0", "AC_V2F_s0", "AC_V2Fb_s0"])
    return a185, new


def test_hw2root_map_is_the_cards():
    h = load("build_hw2root_a186.py")
    assert h.map_problems() == [] and dict((n, s) for n, s, _ in h.MAP) == {"AC_CTRB_s0": "AC_C0R0B_s0", "AC_CTRB_s1": "AC_C0R0Bb_s0", "AC_V2EX_s0": "AC_V2E_s0", "AC_V2EX_s1": "AC_V2Eb_s0", "AC_V2FX_s0": "AC_V2F_s0", "AC_V2FX_s1": "AC_V2Fb_s0"}
    assert h.READ_ARGS == ["--pairs", "AC_V2EX:AC_CTRB,AC_V2FX:AC_CTRB", "--seeds", "0,1", "--spread-arm", "AC_CTRB", "--spread-seeds", "0,1"]
    base = list(h.MAP)

    def swap(i, j):
        m = [list(x) for x in base]
        m[i][1], m[j][1] = m[j][1], m[i][1]
        return [tuple(x) for x in m]
    assert h.map_problems(swap(2, 3)) and h.map_problems(swap(4, 5)) and h.map_problems(swap(0, 1))         # swapped seeds inside a dose / the controls
    assert h.map_problems(swap(2, 4)) and h.map_problems(swap(3, 5))                                         # swapped doses (E <-> F at one seed)
    assert h.map_problems([(n, s, ("NEW" if n.startswith("AC_CTRB") else r)) for n, s, r in base])           # a control taken from this card's folder
    assert h.map_problems([(n, ("AC_C0R0_s0" if n == "AC_CTRB_s0" else s), r) for n, s, r in base])           # a pod control as the control
    assert h.map_problems(base[:5]) and h.map_problems(base + [("AC_CTRB_s2", "AC_C0R0B_s0", "A185")])


def test_hw2root_builds_verified_renamed_copies_and_never_touches_the_sources(tmp_path):
    h = load("build_hw2root_a186.py")
    a185, new = _hw_world(tmp_path)
    before = {os.path.join(d, f): (os.path.getmtime(os.path.join(d, f)), open(os.path.join(d, f), "rb").read()) for r in (a185, new) for d, _, fs in os.walk(r) for f in fs}
    dest = str(tmp_path / "hw2root")
    rep = h.build(a185, new, dest, expect_files=3, min_free_gb=0.0)
    assert set(rep) == {n for n, _, _ in h.MAP}
    for n, s, _ in h.MAP:
        d = os.path.join(dest, n, "dump_%s_m10_causal_heads" % n)
        assert sorted(os.listdir(d)) == ["ep0000.npz", "ep0001.npz", "ep0002.npz"]                           # the dump folder carries the NEW name, the bytes are the source's
        src = [b for p, (m_, b) in before.items() if p.replace("\\", "/").endswith("/%s/dump_%s_m10_causal_heads/ep0001.npz" % (s, s))]
        assert len(src) == 1 and open(os.path.join(d, "ep0001.npz"), "rb").read() == src[0]
        assert os.path.isfile(os.path.join(dest, n, "ticks", "t.npz"))
    assert open(os.path.join(dest, "AC_V2EX_s1", "dump_AC_V2EX_s1_m10_causal_heads", "ep0000.npz"), "rb").read().startswith(b"AC_V2Eb_s0")          # slot s1 holds the seed-100 run
    assert open(os.path.join(dest, "AC_CTRB_s0", "dump_AC_CTRB_s0_m10_causal_heads", "ep0000.npz"), "rb").read().startswith(b"AC_C0R0B_s0")
    after = {os.path.join(d, f): (os.path.getmtime(os.path.join(d, f)), open(os.path.join(d, f), "rb").read()) for r in (a185, new) for d, _, fs in os.walk(r) for f in fs}
    assert before == after                                                                                      # sources untouched
    assert h.build(a185, new, dest, expect_files=3, min_free_gb=0.0) == rep                                    # idempotent
    open(os.path.join(dest, "AC_V2FX_s0", "dump_AC_V2FX_s0_m10_causal_heads", "ep0002.npz"), "wb").write(b"tampered")
    try:
        h.build(a185, new, dest, expect_files=3, min_free_gb=0.0)
        raise AssertionError("a differing destination must refuse")
    except SystemExit as e:
        assert "differs from its source" in str(e)


def test_hw2root_refuses_missing_short_or_wrong_sources(tmp_path):
    h = load("build_hw2root_a186.py")
    a185, new = _hw_world(tmp_path)
    for kw, want in (({"expect_files": 141}, "holds 3 ep files"), ):
        try:
            h.build(a185, new, str(tmp_path / "d1"), min_free_gb=0.0, **kw)
            raise AssertionError("short dump must refuse")
        except SystemExit as e:
            assert want in str(e)
    shutil.rmtree(os.path.join(new, "AC_V2F_s0"))
    try:
        h.build(a185, new, str(tmp_path / "d2"), expect_files=3, min_free_gb=0.0)
        raise AssertionError("an absent dump must refuse")
    except SystemExit as e:
        assert "absent" in str(e)
    assert not os.path.exists(tmp_path / "d2" / "AC_CTRB_s0")                                                   # nothing is copied before every source is checked
