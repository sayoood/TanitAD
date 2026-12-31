"""synthetic checks of the ADD188 read kit (registry and pseudo seeds, pairs, queue, sha table, scripts, the two-seed root, parent gate, the forbidden-word scan); no data read, nothing launched, nothing written outside tmp folders."""
import hashlib, importlib.util, json, os, re, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
INSTALLED = "F:/TanitAD-scratch/v8proof"
GIT_BASH = "C:/Program Files/Git/bin/bash.exe"
RUNMAP = ["C0R0Bc_s0", "C0R1Bb_s0", "C0R1Bc_s0"]
GEN = ["pull_a188.sh", "run_a188_reads.sh", "run_reads_a188.cmd", "watch_a188_reads.sh", "ac_reads_driver_a188.py", "read_acfam_a188.py", "a188_cfg_export.py", "box2_a188_queue.py", "mk_a188_sha.py",
       "drive_a188_fam.sh", "a188_q.cmd", "run_drive_a188_fam.cmd", "wua_a188.py", "assemble_a188.py", "card_a188.py", "guard_a188.py", "run_assemble_a188.sh", "build_hw2root_a188.py", "perclip_a188.py"]
FORBIDDEN = ["vo" + "id", "super" + "seded", "retr" + "acted", "for" + "merly", "correc" + "tion", "with" + "drawn", "no lon" + "ger", "closed" + " loop"]          # written in two parts so that this file does not contain them


def load(name, path=None):
    spec = importlib.util.spec_from_file_location(name[:-3] + "_t", path or os.path.join(HERE, name))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def text(f):
    return open(os.path.join(HERE, f), encoding="utf-8", newline="").read()


# ---------------------------------------------------------------- registry, pseudo seeds
def test_driver_registry_and_pseudo_seeds():
    t = text("ac_reads_driver_a188.py")
    i0 = t.index("RUNLIST = ["); i1 = t.index("LANES = ")
    ns = {}
    exec(t[i0:i1].replace("os.environ", "{}"), ns)
    assert ns["RUNLIST"] == RUNMAP and ns["LEVEL"] == {r: 2 for r in RUNMAP}
    assert {r: ns["SEED"](ns["LABEL_OF"][r]) for r in RUNMAP} == {"C0R0Bc_s0": 9055, "C0R1Bb_s0": 9056, "C0R1Bc_s0": 9057}
    assert ns["SEED"]("A187_V2Fc_s0") == 9054                                                            # ADD187's never-trained slot keeps its number
    assert [ns["SEED"]("A186_" + r) for r in ("V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0")] == [9050, 9051, 9052, 9053]
    assert [ns["SEED"]("A185B2_" + r) for r in ("C0R0B_s0", "C0R0Bb_s0", "V2DB_s0")] == [9047, 9048, 9042] and ns["SEED"]("A157_C0R0_s0") == 9019
    assert ns["ORDER"] == ["A187_C0R0Bc_s0", "A188_C0R1Bb_s0", "A188_C0R1Bc_s0"]
    assert "A188_READS_DONE.txt" in t and 'OUT = "C:/Users/Admin/v8proof_reads_a188"' in t and "wua_a188.py" in t and "a188_cfg_export.py" in t and "perclip_a188.py" in t
    assert "ceiling(" not in t and "READER_CEILING" not in t and "v8proof_reads_a157" not in t
    assert "parent_perclip" in t and "A185B2_C0R0Bb_s0" in t and "A186_V2Eb_s0" in t and "reproduces_1e-6" in t


def test_driver_sweeps_its_own_extraction_after_r1_and_perclip(tmp_path):
    src = text("ac_reads_driver_a188.py").replace('OUT = "C:/Users/Admin/v8proof_reads_a188"', 'OUT = %r' % str(tmp_path / "out").replace("\\", "/"))
    p = tmp_path / "drv.py"
    p.write_text(src, encoding="utf-8")
    m = load("drv.py", str(p))
    for lab, seed, run in (("A188_C0R1Bb_s0", 9056, "C0R1Bb_s0"), ("A187_C0R0Bc_s0", 9055, "C0R0Bc_s0")):
        ext = tmp_path / "out" / "anticopy" / lab / "ext"; r1 = tmp_path / "out" / "anticopy_r1" / lab / "ext"
        ext.mkdir(parents=True); r1.mkdir(parents=True)
        for d, names in ((ext, ("WUA_RH_s%d.npz" % seed, "WUA_RH_s%d_tokgrid.npy" % seed, "WUA_RH_s%d.json" % seed)), (r1, ("WUA_RH_s%d.npz" % seed, "WUA_RH_s%d.json" % seed))):
            for n in names:
                (d / n).write_bytes(b"x" * 100)
        (tmp_path / "out" / "anticopy_r1" / lab / "R1_RESULT.json").write_text("{}")
        m.sweep_own_temp(lab)
        assert (ext / ("WUA_RH_s%d.npz" % seed)).exists()                                                    # markers missing: nothing is deleted
        m.mark("r1_" + lab, {}); m.sweep_own_temp(lab)
        assert (ext / ("WUA_RH_s%d.npz" % seed)).exists()                                                    # perclip still missing
        m.mark("perclip_" + run, {}); m.sweep_own_temp(lab)
        assert not (ext / ("WUA_RH_s%d.npz" % seed)).exists() and (ext / ("WUA_RH_s%d.json" % seed)).exists() and (tmp_path / "out" / "anticopy_r1" / lab / "R1_RESULT.json").exists()
    assert (tmp_path / "out" / "driver.log").read_text().count("DELETED") == 6


def test_driver_perclip_steps_do_not_stop_on_a_failed_reproduction(tmp_path, monkeypatch):
    src = text("ac_reads_driver_a188.py").replace('OUT = "C:/Users/Admin/v8proof_reads_a188"', 'OUT = %r' % str(tmp_path / "out").replace("\\", "/"))
    p = tmp_path / "drv.py"; p.write_text(src, encoding="utf-8")
    m = load("drv.py", str(p))
    calls = []
    def fake_sh(name, args, timeout=0, env=None):
        calls.append((name, args))
        os.makedirs(m.OUT + "/perclip", exist_ok=True)
        json.dump({"reproduces_1e-6": False}, open(m.OUT + "/perclip/PERCLIP_X_s0.json", "w")); open(m.OUT + "/perclip/PERCLIP_X_s0.npz", "wb").write(b"x")
        return 4
    monkeypatch.setattr(m, "sh", fake_sh)
    assert m.perclip("X_s0", "ck", "bk") is True and not m.STOP.is_set()
    assert json.load(open(m.OUT + "/state/perclip_X_s0.done"))["reproduces_1e-6"] is False and calls[0][1][1] == "compute" and "--banked" in calls[0][1]
    assert m.parent_perclip("Y_s0", "NOFOLDER", "nofile") is False and m.STOP.is_set()                  # an absent parent checkpoint is a stop


def test_wua_label_slots_match_the_driver():
    t = text("wua_a188.py")
    assert 'SLOTS = ("A188_C0R1Bb_s0", "A188_C0R1Bc_s0")' in t and "import wua_a187 as X" in t
    d = text("ac_reads_driver_a188.py")
    assert 'SLOTS = ["A188_C0R1Bb_s0", "A188_C0R1Bc_s0"]' in d and 'SLOTS_A187 = ["A187_V2Fc_s0", "A187_C0R0Bc_s0"]' in d
    assert os.path.exists(INSTALLED + "/anticopy/b2/read/wua_a187.py"), "installed wua chain absent"
    old = sys.path[:]
    sys.path.insert(0, INSTALLED + "/anticopy/b2/read")
    try:
        m = load("wua_a188.py")
    finally:
        sys.path[:] = old
    o = m.N.P.ORDER
    assert [o.index(r) + 9000 for r in ("A186_V2F_s0", "A187_V2Fc_s0", "A187_C0R0Bc_s0", "A188_C0R1Bb_s0", "A188_C0R1Bc_s0")] == [9052, 9054, 9055, 9056, 9057]


# ---------------------------------------------------------------- family reader and assembler agree on pairs
def test_family_reader_pairs_each_arm_against_its_own_control():
    m = load("read_acfam_a188.py")
    assert m.LEVER_PAIRS == {"C0R1Bb-C0R0Bb": ("C0R1Bb", "C0R0Bb"), "C0R1Bc-C0R0Bc": ("C0R1Bc", "C0R0Bc")}
    assert m.BASE0_PAIRS == {"CTL C0R0Bb-C0R0B": ("C0R0Bb", "C0R0B"), "CTL C0R0Bc-C0R0B": ("C0R0Bc", "C0R0B"), "CTL C0R0Bc-C0R0Bb": ("C0R0Bc", "C0R0Bb")} and m.SPREAD == "C0R0B"
    assert set(m.SEEDS_ALL) == {"C0R0B", "C0R0Bb", "C0R0Bc", "C0R1Bb", "C0R1Bc"} and set(m.ROLE) == set(m.LEVER_PAIRS) | set(m.BASE0_PAIRS)
    for nm, (a, b) in m.LEVER_PAIRS.items():                                                             # seed 100 with 100, 200 with 200
        assert a[:4] == "C0R1" and b[:4] == "C0R0" and a[4:] == b[4:]
    assert "pooled_read" not in text("read_acfam_a188.py") and 'res["bar3"]["ADD188"]' in text("read_acfam_a188.py")
    assert 'MODULE_SHA = "0a4408b1f6abbc9ca635568ae2a0ac258d3ade8a12b9957eaae7a66567c08c73"' in text("read_acfam_a188.py")
    a = load("assemble_a188.py")
    assert a.FAMPAIR == {"C0R1Bb_s0": "C0R1Bb-C0R0Bb", "C0R1Bc_s0": "C0R1Bc-C0R0Bc"} and a.CTL == {"C0R1Bb_s0": "C0R0Bb_s0", "C0R1Bc_s0": "C0R0Bc_s0"} and set(a.CTL_PAIRS) == set(m.BASE0_PAIRS)
    for arm, pr in a.FAMPAIR.items():
        x, y = m.LEVER_PAIRS[pr]
        assert x == arm[:-3] and y == a.CTL[arm][:-3]


# ---------------------------------------------------------------- queue and sha table
def test_queue_lists_three_runs_and_reads_the_checkpoints_in_place(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    kit.mkdir()
    shutil.copy(os.path.join(HERE, "box2_a188_queue.py"), kit / "box2_a188_queue.py")
    json.dump({"ACX_" + r: "00" * 32 for r in RUNMAP}, open(kit / "A188_SHA.json", "w"))
    r188, r187 = tmp_path / "run_a188", tmp_path / "run_a187"
    for root, runs in ((r188, RUNMAP[1:]), (r187, RUNMAP[:1])):
        for r in runs:
            p = root / "runs" / r / "train"; p.mkdir(parents=True); (p / "ckpt_last.pt").write_bytes(b"x")
    env = dict(os.environ, ACFAM_KIT=INSTALLED + "/rhacc10k/kit", A188_RUN_DIR=str(r188).replace("\\", "/"), A188_A187_RUN_DIR=str(r187).replace("\\", "/"), PYTHONDONTWRITEBYTECODE="1")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    m = load("box2_a188_queue.py", str(kit / "box2_a188_queue.py"))
    runs = m.runs_of(m.Q.ROOT)
    assert [r["arm"] for r in runs] == ["AC_" + r for r in RUNMAP]                                       # control first, then the arms in the chain's order, base 0 only
    for r in runs:
        ck = r["argv"][r["argv"].index("--ckpt") + 1]
        run = r["arm"][3:]
        assert ck == "%s/runs/%s/train/ckpt_last.pt" % (str((r187 if run == "C0R0Bc_s0" else r188)).replace("\\", "/"), run)          # IN PLACE; the control is read where ADD187 trained it
    out = subprocess.run([sys.executable, "-I", str(kit / "box2_a188_queue.py"), "--dry"], capture_output=True, text=True, encoding="utf-8", env=env)
    assert out.returncode == 0, out.stderr[-400:]
    assert "DRY: 3 runs listed, nothing executed; checkpoints missing: 0" in out.stdout
    os.remove(r188 / "runs" / "C0R1Bb_s0" / "train" / "ckpt_last.pt")
    out = subprocess.run([sys.executable, "-I", str(kit / "box2_a188_queue.py"), "--dry"], capture_output=True, text=True, encoding="utf-8", env=env)
    assert "checkpoints missing: 1" in out.stdout


def test_sha_table_writer_refuses_a_mismatch(tmp_path):
    d = tmp_path / "mk"
    d.mkdir()
    shutil.copy(os.path.join(HERE, "mk_a188_sha.py"), d / "mk_a188_sha.py")
    runs = tmp_path / "runs"
    fold = {"C0R0Bc_s0": "A187_C0R0Bc_s0", "C0R1Bb_s0": "A188_C0R1Bb_s0", "C0R1Bc_s0": "A188_C0R1Bc_s0"}
    for r in RUNMAP:
        p = runs / fold[r]
        (p / "train").mkdir(parents=True)
        (p / "train" / "ckpt_last.pt").write_bytes(r.encode())
        json.dump({"ckpt_sha256": hashlib.sha256(r.encode()).hexdigest()}, open(p / "RUN_RECORD.json", "w"))
    env = dict(os.environ, A188_RUNS=str(runs), PYTHONDONTWRITEBYTECODE="1")
    run = lambda *a: subprocess.run([sys.executable, "-I", str(d / "mk_a188_sha.py")] + list(a), capture_output=True, text=True, encoding="utf-8", env=env)       # noqa: E731
    assert run().stdout.strip() == "NO-TABLE"
    assert run("--write").returncode == 0 and run().stdout.strip() == "OK 3"
    assert sorted(json.load(open(d / "A188_SHA.json"))) == sorted("ACX_" + r for r in RUNMAP)
    (runs / "A188_C0R1Bb_s0" / "train" / "ckpt_last.pt").write_bytes(b"changed")
    assert run().returncode == 2 and "MISMATCH" in run().stdout
    assert run("--write").returncode == 2                                                                 # a table that disagrees with the files is never overwritten


def test_other_files_name_the_box2_runs():
    for f, must in (("box2_a188_queue.py", 'ARMS = ("C0R0Bc", "C0R1Bb", "C0R1Bc")'), ("mk_a188_sha.py", 'NAMES = ("C0R0Bc_s0", "C0R1Bb_s0", "C0R1Bc_s0")'), ("drive_a188_fam.sh", 'RUNS="C0R0Bc_s0 C0R1Bb_s0 C0R1Bc_s0"')):
        t = text(f)
        assert must in t, (f, must)
        assert not re.search(r"U2D(10|30)|V2DB|V2TB|V2E|V2F", t), f
    t = text("run_assemble_a188.sh")
    assert "--pairs AC_R1XX:AC_CTRB --seeds 0,1 --spread-arm AC_CTRB --spread-seeds 0,1 " in t and "build_hw2root_a188.py" in t and "--pooled-root" not in t
    assert 'PARENT_DUMPS="AC_C0R0B_s0 AC_C0R0Bb_s0"' in t and "assemble_a188.py" in t and "read_acfam_a188.py" in t and "--out-dir $R/fam/read/hw2_a188" in t
    assert "cp -r $A186/fam/pull/$a $R/fam/pull/$a" in t and "cp $A186/fam/pull/$a.box2sha.txt $R/fam/pull/$a.box2sha.txt" in t
    assert not re.search(r"(>|>>|mv |tee )\s*\$A186", t) and "--dest $A186" not in t and "--out $A186" not in t and "A188_READ_DIR=$A186" not in t and "rm -rf \"${p:?}\"" in t
    assert "AC_C0R0Bc_s0 AC_C0R1Bb_s0 AC_C0R1Bc_s0" in t and "never deleted" in t


def test_pull_reads_from_box2_not_a_pod_and_verifies_and_banks():
    t = text("pull_a188.sh")
    assert "D:/tanitad/a188/run_a188" in t and "D:/tanitad/a187/run_a187" in t and "workspace" not in t and "pssh.sh" not in t
    assert "A188_CHAIN.DONE" in t and "Get-FileHash" in t and "sha256sum" in t and "RUN_RECORD" in t and "BANKED.txt" in t and "PULLED.txt" in t
    assert "actcons_v2ef/C0R0Bc_s0" in t and "r1_b2/C0R1Bb_s0" in t and "r1_b2/C0R1Bc_s0" in t and "HF_HUB_DISABLE_XET=1" in t and "bank_hf.py" in t and "A187_C0R0Bc_s0" in t and "A188_C0R1Bb_s0" in t
    assert "A187_CHAIN.DONE" not in t.replace("no A187_CHAIN.DONE", "")                                    # ADD187's chain was stopped on purpose: its marker is never required
    assert not re.search(r"\bput\b", t) and "Remove-Item" not in t and "rm -rf" not in t and "mv " in t
    assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", t) and not re.search(r"hf_[A-Za-z0-9]{8}", t)


def test_pull_spec_parsing_gives_each_run_its_folder_root_and_bank(tmp_path):
    """the spec loop of pull_a188.sh run against a stub: which box-2 root, local folder and bank name each run gets"""
    t = text("pull_a188.sh")
    spec = re.search(r'for spec in ("C0R0Bc_s0:[^;]*); do', t).group(1)
    assert len(spec.split('" "')) == 3
    parts = [s.strip('"') for s in spec.split('" "')]
    d = {p.split(":")[0]: p.split(":", 1)[1] for p in parts}
    assert d["C0R0Bc_s0"].startswith("A187_C0R0Bc_s0:$RB187:") and d["C0R1Bb_s0"].startswith("A188_C0R1Bb_s0:$RB:") and d["C0R1Bc_s0"].startswith("A188_C0R1Bc_s0:$RB:")
    assert d["C0R0Bc_s0"].endswith("actcons_v2ef/C0R0Bc_s0") and d["C0R1Bb_s0"].endswith("r1_b2/C0R1Bb_s0")


def test_launcher_runs_the_gate_and_needs_the_parents_outputs():
    t = text("run_a188_reads.sh")
    assert "guard_a188.py" in t and "exit 5" in t
    for need in ("RESULT_A185B2.json", "A185B2_C0R0B_s0/imag", "A185B2_C0R0Bb_s0/imag", "A186_V2Eb_s0/imag", "AC_C0R0B_s0", "AC_C0R0Bb_s0", "A187_C0R0Bc_s0", "A188_C0R1Bb_s0", "A188_C0R1Bc_s0"):
        assert need in t, need
    assert "v8proof_reads_a157" not in t and "a188_reads.pids" in t and "exit 6" in t
    assert t.index("guard_a188.py") < t.index("mk_a188_sha.py") < t.index("run_reads_a188.cmd")


def test_parent_gate_names_every_missing_parent_file(tmp_path):
    g = load("guard_a188.py")
    ok, why = g.gate(str(tmp_path / "a185"), str(tmp_path / "a186"), str(tmp_path / "runs"))
    assert ok is False and len(why) >= 8 and any("A187_C0R0Bc_s0/RUN_RECORD.json" in w for w in why) and not any("A187_CHAIN" in w for w in why)
    a185, a186, runs = tmp_path / "a185", tmp_path / "a186", tmp_path / "runs"
    for p in (a185 / "RESULT_A185B2.json", a185 / "anticopy/A185B2_C0R0Bb_s0/imag/RESULT_IMAG_s9048.json", a185 / "anticopy/A185B2_C0R0B_s0/imag/RESULT_IMAG_s9047.json", a186 / "anticopy/A186_V2Eb_s0/imag/RESULT_IMAG_s9051.json", runs / "A187_C0R0Bc_s0/RUN_RECORD.json"):
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps({"run": "C0R0Bc_s0", "ckpt_sha256": "ab"}))
    for p in (a185 / "A185B2_READS_DONE.txt", runs / "A185B2_C0R0Bb_s0/train/ckpt_last.pt", runs / "A186_V2Eb_s0/train/ckpt_last.pt", runs / "A187_C0R0Bc_s0/PULLED.txt", runs / "A187_C0R0Bc_s0/BANKED.txt"):
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text("x")
    assert g.gate(str(a185), str(a186), str(runs)) == (True, [])
    (runs / "A187_C0R0Bc_s0/RUN_RECORD.json").write_text(json.dumps({"run": "V2Fc_s0", "ckpt_sha256": "ab"}))
    assert g.gate(str(a185), str(a186), str(runs))[0] is False                                           # a record that names another run
    (runs / "A187_C0R0Bc_s0/RUN_RECORD.json").write_text("{not json")
    assert g.gate(str(a185), str(a186), str(runs))[0] is False


def test_drive_ships_no_checkpoint_and_deletes_none():
    t = text("drive_a188_fam.sh")
    assert "ckpt_last.pt" not in t.replace("train/ckpt_last.pt", "")
    assert "rhacc10k/inputs" not in t and "put \"$src\"" not in t
    assert "3 runs listed" in t and "2 runs listed" not in t and "checkpoints missing: 0" in t and "chain_rhacc.sh a188_q rhacc10k" in t and "BOX2_BUSY.txt" in t and "ZZA188-DONE" in t and "ZZA188-STOP" in t
    assert "-ge 2 ]" in t and "D: free $free GB < 2" in t
    rem = [ln for ln in t.splitlines() if "Remove-Item" in ln]
    assert len(rem) == 1 and "rhacc10k\\\\runs\\\\$a" in rem[0] and "inputs" not in rem[0]
    assert "DEL=$B/DELETIONS_A188.log" in t and "check_cmd.py $B/a188_q.cmd" in t
    assert 'V=$(cygpath -u "$V")' in t and "printf 'put \"%s\" /D:/tanitad/rhacc10k/kit/box2_a188_queue.py" in t and '"$B/box2_a188_queue.py" "$B/A188_SHA.json" "$B/a188_q.cmd"' in t


def test_no_doubled_rename_and_no_stale_label():
    for f in GEN:
        t = text(f)
        assert "B2B2" not in t and "A188A188" not in t and "a188a188" not in t, f
    for f in ("pull_a188.sh", "run_a188_reads.sh", "run_reads_a188.cmd", "watch_a188_reads.sh", "a188_cfg_export.py", "box2_a188_queue.py", "mk_a188_sha.py", "drive_a188_fam.sh", "a188_q.cmd", "run_drive_a188_fam.cmd", "build_hw2root_a188.py", "run_assemble_a188.sh"):
        t = text(f)
        for ln in t.splitlines():
            for m_ in re.finditer(r"[Aa]18[67]", ln):
                ok_ctx = ("ADD186" in ln or "ADD187" in ln or "A186=" in ln or "$A186" in ln or "v8proof_reads_a186" in ln or "A186_" in ln or "A187_" in ln or "a187/run_a187" in ln or "a186_q" in ln or "RB187" in ln or "A187" in ln or "a187" in ln)
                assert ok_ctx, (f, ln[:140])
    for f in ("watch_a188_reads.sh", "run_reads_a188.cmd", "run_drive_a188_fam.cmd", "a188_q.cmd"):
        assert "a187" not in text(f).lower() or "A187" in text(f), f


def test_bash_n_on_every_script():
    bash = GIT_BASH if os.path.exists(GIT_BASH) else shutil.which("bash")
    scripts = sorted(f for f in os.listdir(HERE) if f.endswith(".sh"))
    assert set(scripts) >= {"drive_a188_fam.sh", "pull_a188.sh", "run_a188_reads.sh", "run_assemble_a188.sh", "watch_a188_reads.sh"}
    for f in scripts:
        r = subprocess.run([bash, "-n", os.path.join(HERE, f).replace("\\", "/")], capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, (f, r.stderr[-300:])


def test_cmd_files_are_clean_crlf_and_sh_files_are_lf():
    sys.path.insert(0, INSTALLED + "/anticopy/b2fam")
    try:
        import check_cmd
    finally:
        sys.path.pop(0)
    for f, lit in (("a188_q.cmd", r"D:\tanitad\rhacc10k\kit\box2_a188_queue.py"), ("run_drive_a188_fam.cmd", "drive_a188_fam.sh"), ("run_reads_a188.cmd", r"ac_reads_driver_a188.py")):
        raw = open(os.path.join(HERE, f), "rb").read()
        assert check_cmd.check(raw, [lit]) is None, f
        assert raw.count(b"\r\n") == raw.count(b"\n") and b"\r" not in raw.replace(b"\r\n", b"")
    for f in sorted(os.listdir(HERE)):
        if f.endswith((".sh", ".py")):
            assert b"\r" not in open(os.path.join(HERE, f), "rb").read(), f


def test_python_files_compile():
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".py"):
            compile(open(os.path.join(HERE, f), encoding="utf-8").read(), f, "exec")


def test_one_kit_root_variable_everywhere():
    crit = ["pull_a188.sh", "run_a188_reads.sh", "run_reads_a188.cmd", "watch_a188_reads.sh", "ac_reads_driver_a188.py", "read_acfam_a188.py", "a188_cfg_export.py", "drive_a188_fam.sh",
            "run_drive_a188_fam.cmd", "assemble_a188.py", "run_assemble_a188.sh", "box2_a188_queue.py", "mk_a188_sha.py", "wua_a188.py", "build_hw2root_a188.py", "perclip_a188.py"]
    for f in crit:
        for i, ln in enumerate(text(f).splitlines(), 1):
            if re.search(r"TanitAD-scratch", ln):
                assert "A188_KIT" in ln or "A188_CARD_PY" in ln or "A188_A157" in ln or "A188_READ" in ln, (f, i, ln[:160])                  # F: appears only as the DEFAULT of the kit-root variable
    for f in ("ac_reads_driver_a188.py", "read_acfam_a188.py", "a188_cfg_export.py", "assemble_a188.py", "perclip_a188.py"):
        assert 'os.environ.get("A188_KIT", "F:/TanitAD-scratch/v8proof")' in text(f), f
    for f in ("run_reads_a188.cmd", "run_drive_a188_fam.cmd"):
        assert 'if not defined A188_KIT set "A188_KIT=F:\\TanitAD-scratch\\v8proof"' in text(f)
    for f in ("pull_a188.sh", "run_a188_reads.sh", "watch_a188_reads.sh", "drive_a188_fam.sh", "run_assemble_a188.sh"):
        assert "${A188_KIT:-/f/TanitAD-scratch/v8proof}" in text(f), f


# ---------------------------------------------------------------- the two-seed root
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
    _fake_pull(pull, ["AC_C0R0B_s0", "AC_C0R0Bb_s0", "AC_C0R0Bc_s0", "AC_C0R1Bb_s0", "AC_C0R1Bc_s0"])
    return pull


def test_hw2root_map_is_the_cards():
    h = load("build_hw2root_a188.py")
    assert h.map_problems() == [] and dict(h.MAP) == {"AC_CTRB_s0": "AC_C0R0Bb_s0", "AC_CTRB_s1": "AC_C0R0Bc_s0", "AC_R1XX_s0": "AC_C0R1Bb_s0", "AC_R1XX_s1": "AC_C0R1Bc_s0"}
    assert h.READ_ARGS == ["--pairs", "AC_R1XX:AC_CTRB", "--seeds", "0,1", "--spread-arm", "AC_CTRB", "--spread-seeds", "0,1"]
    base = list(h.MAP)

    def swap(i, j):
        m = [list(x) for x in base]
        m[i][1], m[j][1] = m[j][1], m[i][1]
        return [tuple(x) for x in m]
    for i, j in ((2, 3), (0, 1)):
        assert h.map_problems(swap(i, j)), (i, j)                                                           # swapped fine-tune seeds inside an arm
    assert h.map_problems(swap(0, 2)) and h.map_problems(swap(1, 3))                                         # a control swapped with an arm
    assert h.map_problems([(n, ("AC_C0R0B_s0" if n == "AC_CTRB_s0" else s)) for n, s in base])               # ADD185's seed-0 control as the control of seed 100
    assert h.map_problems(base[:3]) and h.map_problems(base + [("AC_CTRB_s2", "AC_C0R0B_s0")])


def test_hw2root_builds_verified_renamed_copies_and_never_touches_the_sources(tmp_path):
    h = load("build_hw2root_a188.py")
    pull = _hw_world(tmp_path)
    before = {os.path.join(d, f): (os.path.getmtime(os.path.join(d, f)), open(os.path.join(d, f), "rb").read()) for d, _, fs in os.walk(pull) for f in fs}
    dest = str(tmp_path / "hw2root")
    rep = h.build(pull, dest, expect_files=3, min_free_gb=0.0)
    assert set(rep) == {n for n, _ in h.MAP}
    for n, s in h.MAP:
        d = os.path.join(dest, n, "dump_%s_m10_causal_heads" % n)
        assert sorted(os.listdir(d)) == ["ep0000.npz", "ep0001.npz", "ep0002.npz"]
        assert open(os.path.join(d, "ep0001.npz"), "rb").read() == ("%s::1" % s).encode()
        assert open(os.path.join(dest, n, "ticks", "ticks_%s_m10_causal_heads.npz" % n), "rb").read() == s.encode()
    assert open(os.path.join(dest, "AC_R1XX_s1", "dump_AC_R1XX_s1_m10_causal_heads", "ep0000.npz"), "rb").read().startswith(b"AC_C0R1Bc_s0")          # slot s1 holds the seed-200 run
    assert open(os.path.join(dest, "AC_CTRB_s0", "dump_AC_CTRB_s0_m10_causal_heads", "ep0000.npz"), "rb").read().startswith(b"AC_C0R0Bb_s0")
    after = {os.path.join(d, f): (os.path.getmtime(os.path.join(d, f)), open(os.path.join(d, f), "rb").read()) for d, _, fs in os.walk(pull) for f in fs}
    assert before == after
    assert h.build(pull, dest, expect_files=3, min_free_gb=0.0) == rep
    open(os.path.join(dest, "AC_R1XX_s0", "dump_AC_R1XX_s0_m10_causal_heads", "ep0002.npz"), "wb").write(b"tampered")
    try:
        h.build(pull, dest, expect_files=3, min_free_gb=0.0)
        raise AssertionError("a differing destination must refuse")
    except SystemExit as e:
        assert "differs from its source" in str(e)


def test_hw2root_refuses_missing_short_or_wrong_sources(tmp_path):
    h = load("build_hw2root_a188.py")
    pull = _hw_world(tmp_path)
    try:
        h.build(pull, str(tmp_path / "d1"), min_free_gb=0.0)
        raise AssertionError("short dump must refuse")
    except SystemExit as e:
        assert "holds 3 ep files" in str(e)
    shutil.rmtree(os.path.join(pull, "AC_C0R1Bc_s0"))
    try:
        h.build(pull, str(tmp_path / "d2"), expect_files=3, min_free_gb=0.0)
        raise AssertionError("an absent dump must refuse")
    except SystemExit as e:
        assert "absent" in str(e)
    assert not os.path.exists(tmp_path / "d2" / "AC_CTRB_s0")
    try:
        h.build(pull, str(tmp_path / "d3"), m=[("AC_CTRB_s0", "AC_C0R1Bb_s0")] + list(h.MAP[1:]), expect_files=3, min_free_gb=0.0)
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
            assert len(os.path.relpath(p, os.path.dirname(HERE)).replace("\\", "/")) + len("v8proof/") < 200, p
            assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", raw.decode("utf-8", "replace")) or f.endswith(".log"), f
            assert not re.search(r"hf_[A-Za-z0-9]{20}", raw.decode("utf-8", "replace")), f
    assert bad == [], bad


def test_subprocess_text_calls_name_an_encoding():
    for f in sorted(os.listdir(HERE)):
        if f.endswith(".py"):
            t = text(f)
            for m in re.finditer(r"subprocess\.(run|Popen|check_output)\((?:[^()]|\([^()]*\))*\)", t, re.S):
                if "text=True" in m.group(0):
                    assert "encoding=" in m.group(0), (f, m.group(0)[:100])
