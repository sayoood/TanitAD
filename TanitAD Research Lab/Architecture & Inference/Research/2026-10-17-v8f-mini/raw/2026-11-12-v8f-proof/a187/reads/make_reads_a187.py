"""make_reads_a187.py -- derive the mechanical files of the ADD187 read kit from the ADD186 kit (a186/reads, byte-identical to the installed copies; drive_a186_fam.sh from the INSTALLED anticopy/b2fam copy, which holds the cygpath and printf fixes) by
replacements that are COUNTED and logged (make_reads_a187.log). Sources are pinned by sha256 prefix.
Written here: pull_a187.sh, run_a187_reads.sh, run_reads_a187.cmd, watch_a187_reads.sh, ac_reads_driver_a187.py, a187_cfg_export.py, box2_a187_queue.py, mk_a187_sha.py, drive_a187_fam.sh, a187_q.cmd, run_drive_a187_fam.cmd.
Not generated (written by hand): wua_a187.py, read_acfam_a187.py, build_hw3root_a187.py, card_a187.py, guard_a187.py, assemble_a187.py, run_assemble_a187.sh, the tests.
Usage: python -I make_reads_a187.py   (run from this folder; overwrites the generated files)."""
import hashlib, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
V = os.environ.get("A187_KIT", "F:/TanitAD-scratch/v8proof")
PARENT = V + "/a186/reads"
INSTALLED_FAM = V + "/anticopy/b2fam"
PIN = {"pull_a186.sh": "0196629b", "run_a186_reads.sh": "3800356a", "run_reads_a186.cmd": "27d463aa", "watch_a186_reads.sh": "5008709c", "ac_reads_driver_a186.py": "b5ccc1b7", "a186_cfg_export.py": "3becdca2",
       "box2_a186_queue.py": "531960a7", "mk_a186_sha.py": "de8c0bb9", "a186_q.cmd": "2968331a", "run_drive_a186_fam.cmd": "6ba86fc8", "drive_a186_fam.sh": "c8f95472", "read_acfam_a186.py": "a9855b03"}
LOG = []


def src(name):
    d = INSTALLED_FAM if name == "drive_a186_fam.sh" else PARENT
    raw = open(os.path.join(d, name), "rb").read()
    assert hashlib.sha256(raw).hexdigest().startswith(PIN[name]), (name, hashlib.sha256(raw).hexdigest())
    return raw.decode("utf-8")


class F:
    def __init__(self, name, new):
        self.name, self.new, self.t = name, new, src(name)
        self.crlf = "\r\n" in self.t
        if not self.crlf:
            assert "\r" not in self.t
        self.ren()          # the card-number rename comes FIRST: every anchor and every inserted text below is in the final (ADD187) form, and the parents' names are written out in full where they are meant

    def rep(self, a, b, n=1):
        c = self.t.count(a)
        assert c == n, (self.name, a[:80], c, n)
        self.t = self.t.replace(a, b)
        LOG.append((self.name, a[:60], n))
        return self

    def ren(self):
        """the three card-number renames; counted as one logged step"""
        n = sum(self.t.count(x) for x in ("A186", "a186", "ADD186"))
        self.t = self.t.replace("ADD186", "ADD187").replace("A186", "A187").replace("a186", "a187")
        LOG.append((self.name, "rename 186 -> 187", n))
        return self

    def cut(self, a, b, new):
        i0 = self.t.index(a)
        i1 = self.t.index(b, i0)
        self.t = self.t[:i0] + new + self.t[i1:]
        LOG.append((self.name, "cut " + a[:40] + " .. " + b[:40], 1))
        return self

    def write(self):
        t = self.t
        if self.crlf:
            t = t.replace("\r\n", "\n").replace("\n", "\r\n")
        open(os.path.join(HERE, self.new), "wb").write(t.encode("utf-8"))
        return self


# ---------------------------------------------------------------- pull_a187.sh
f = F("pull_a186.sh", "pull_a187.sh")
f.cut("# pull_a187.sh --", "V=${A187_KIT", """# pull_a187.sh -- ADD187: pull the TWO box-2 runs (read-only on box 2) from D:\\tanitad\\a187\\run_a187 (NOT a pod) to C:/Users/Admin/v8proof_runs/A187_<RUN>, sha256 vs the hash computed ON box 2 (Get-FileHash), the checkpoint also vs the
# RUN_RECORD.json ckpt_sha256 the chain wrote at the end of training, PULLED.txt per run, then bank each run via pod/bank_hf.py under actcons_v2ef/<RUN> (private HF model repo, HF_HUB_DISABLE_XET=1, hub-verified sha256, token read in place, never printed),
# as ADD186's pull does. Exit 2 when A187_CHAIN.DONE is absent on box 2. Light ssh only (one hash per file); nothing is written on box 2; the box-2 copy stays (the family rollouts read the checkpoints in place; nothing is shipped back).
# The runs of ADD186 and the controls of ADD185 are NOT pulled again. The ssh alias of the second computer is read from the local ssh config at run time and never written into a file. Resumable: a file already present and equal to its recorded hash is skipped.
""")
f.rep('RUNS="V2E_s0 V2Eb_s0 V2F_s0 V2Fb_s0"', 'RUNS="C0R0Bc_s0 V2Fc_s0"')
f.rep('"actcons_v2ef/$A"', '"actcons_v2ef/$A"')
f.write()

# ---------------------------------------------------------------- run_a187_reads.sh
f = F("run_a186_reads.sh", "run_a187_reads.sh")
f.cut("# run_a187_reads.sh --", "V=${A187_KIT", """# run_a187_reads.sh -- THE ONE COMMAND that starts the ADD187 reads, after pull_a187.sh finished (both runs hold PULLED.txt and BANKED.txt under C:/Users/Admin/v8proof_runs/A187_<RUN>):
#   bash $A187_KIT/next_arms/run_a187_reads.sh      (A187_KIT defaults to F:/TanitAD-scratch/v8proof)
# Launches two detached jobs (WMI, CreateFlags 0x08000200), pids in next_arms/a187_reads.pids:
#   reads : ac_reads_driver_a187.py (cfg check -> extract -> plain imag -> r1 -> reader ceiling at level 2, per run; pseudo seeds 9054 V2Fc_s0 and 9055 C0R0Bc_s0)   marker C:/Users/Admin/v8proof_reads_a187/A187_READS_DONE.txt
#   fam   : run_drive_a187_fam.cmd -> drive_a187_fam.sh (box 2, queued behind C:/Users/Admin/box2_ship/BOX2_BUSY.txt, 15 free minutes first; the checkpoints are already there, none is shipped)   ZZA187-DONE in anticopy/b2fam/drive_a187_fam.out
# Step 0: the activation guard of the card (section 0: ADD186's assembler must name ACTCONS-V2EF-THIRD-SEED with candidate dose F; guard_a187.py reads RESULT_A186.json, exit 5 otherwise), then mk_a187_sha.py --write, then the table is asserted present and verified (exit 4 otherwise).
# The parents are ADD186's and ADD185's finished outputs and are read, never written: RESULT_A186.json, the imag files and ceilings of V2F_s0 / V2Fb_s0 (ADD186) and of C0R0B_s0 / C0R0Bb_s0 (ADD185), and the dump folders AC_V2F_s0, AC_V2Fb_s0, AC_C0R0B_s0, AC_C0R0Bb_s0 of ADD186's pull folder
# must exist (exit 3). NO ADD157 extraction is needed (those files are gone: the parents' ceiling files are read). Refuses to launch twice (pid file present). Never touches box 2's GPU or any pod; never writes an address into any file.
""")
f.rep("for r in V2E_s0 V2Eb_s0 V2F_s0 V2Fb_s0; do", "for r in C0R0Bc_s0 V2Fc_s0; do")
f.cut("[ -d /c/Users/Admin/v8proof_reads_a157/anticopy/A157_C0R0_s0/ext ]", "# ADD181 lesson", """A186=/c/Users/Admin/v8proof_reads_a186; A185=/c/Users/Admin/v8proof_reads_a185b2
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe
$PY -I -B $V/anticopy/read2/guard_a187.py $A186/RESULT_A186.json < /dev/null || { echo "REFUSED: the card is not activated (guard_a187.py)"; exit 5; }
for d in $A186/RESULT_A186.json $A186/anticopy/A186_V2F_s0/imag $A186/anticopy/A186_V2Fb_s0/imag $A186/ceiling/A186_V2F_s0/READER_CEILING_L2.json $A186/ceiling/A186_V2Fb_s0/READER_CEILING_L2.json $A185/anticopy/A185B2_C0R0B_s0/imag $A185/anticopy/A185B2_C0R0Bb_s0/imag $A185/ceiling/A185B2_C0R0B_s0/READER_CEILING_L2.json $A185/ceiling/A185B2_C0R0Bb_s0/READER_CEILING_L2.json $A186/fam/pull/AC_C0R0B_s0 $A186/fam/pull/AC_C0R0Bb_s0 $A186/fam/pull/AC_V2F_s0 $A186/fam/pull/AC_V2Fb_s0 $A186/fam/pull/AC_C0R0B_s0.box2sha.txt $A186/fam/pull/AC_C0R0Bb_s0.box2sha.txt $A186/fam/pull/AC_V2F_s0.box2sha.txt $A186/fam/pull/AC_V2Fb_s0.box2sha.txt; do [ -e $d ] || { echo "REFUSED: parent output (reused) missing: $d"; exit 3; }; done
""")
f.rep("PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; MK=", "MK=")
f.write()

# ---------------------------------------------------------------- run_reads_a187.cmd, watch
f = F("run_reads_a186.cmd", "run_reads_a187.cmd")
f.write()
f = F("watch_a186_reads.sh", "watch_a187_reads.sh")
f.write()

# ---------------------------------------------------------------- ac_reads_driver_a187.py
f = F("ac_reads_driver_a186.py", "ac_reads_driver_a187.py")
f.cut('"""ac_reads_driver_a187.py', "import hashlib", '''"""ac_reads_driver_a187.py (ADD187; derived from ac_reads_driver_a186.py). A3/A4 reads (T0, dev-box CPU) of the TWO pulled box-2 runs A187_<RUN>: V2Fc_s0 (x3 sqrt(3), fine-tune seed 200, pseudo seed 9054) and C0R0Bc_s0 (its control, seed 200, 9055),
both level 2, vector target (wua_a187.py). BOTH new arms are extracted, read and given a level-2 ceiling. ADD186's and ADD185's arms are NEVER re-extracted or written here: their finished imag and ceiling files are read by the assembler. NO ADD157 extraction is used (those files are gone).
Per run: a187_cfg_export.py (pinned-class load check) -> INPUTS_LIST.json -> extract -> plain imag (A2/A3/A4 of ADD155; A4 level 2 k=5 and level 1 k=10) -> control r1 (copy-last on THIS run's extraction; MSE(imag)-MSE(copy) == 0.0 on every A3 cell)
-> reader ceiling c*_X at level 2 (actcons180/read/reader_ceiling_a180.py --level 2, on THIS run's own extraction).
The reader controls r3, the c* reproduction of the pod controls and the NEG3 bar-5 value are the parents' finished files, read by the assembler (r3 and the ceilings of A157_C0R0_s0 / C0R0b_s0 under ADD186's folder).
Disk (C: is short): each run's ext/*.npz AND its anticopy_r1 copy are deleted as soon as that run's r1 and ceiling are done (the JSONs with the sha256 stay; DELETED lines in driver.log); the tokgrid .npy is deleted right after extraction.
Guards: C: free >= 5 GB before each extraction (else STOP.txt), commit floor via cgate (5500 MB). Markers OUT/state, log OUT/driver.log, final OUT/A187_READS_DONE.txt or OUT/STOP.txt. Resumable: relaunching skips done markers.
The kit root is ONE variable (A187_KIT, default F:/TanitAD-scratch/v8proof): a copy of the kit on C: works when F: drops out."""
''')
f.rep('RH0 = KIT + "/rhacc10k/inputs/RH_s0/ckpt_last.pt"\nRH0_SHA = "351bb5f26ed0e1566ac9a3dd1c94f5d8b7b5dde5888654a09b859044e56348d5"\n', "")
f.rep('RUNLIST = ["V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0"]; LEVEL = {r: 2 for r in RUNLIST}          # the four box-2 runs in the training order of the chain; every run is read at world-model level 2 (cell L2 k5)',
      'RUNLIST = ["C0R0Bc_s0", "V2Fc_s0"]; LEVEL = {r: 2 for r in RUNLIST}          # the two box-2 runs in the training order of the chain; every run is read at world-model level 2 (cell L2 k5)')
f.rep('SLOTS = ["A187_V2E_s0", "A187_V2Eb_s0", "A187_V2F_s0", "A187_V2Fb_s0"]          # this card\'s run map: 9050-9053 (same list as wua_a187.py)\nORDER = list(SLOTS)',
      'SLOTS_A186 = ["A186_V2E_s0", "A186_V2Eb_s0", "A186_V2F_s0", "A186_V2Fb_s0"]          # ADD186\'s run map: 9050-9053 (same list as wua_a186.py)\nSLOTS = ["A187_V2Fc_s0", "A187_C0R0Bc_s0"]          # this card\'s run map: 9054 V2Fc_s0, 9055 C0R0Bc_s0 (same list as wua_a187.py)\nORDER = ["A187_" + r for r in RUNLIST]          # processing order = the chain\'s training order')
f.rep('+ SLOTS_B2 + SLOTS\n', '+ SLOTS_B2 + SLOTS_A186 + SLOTS\n')
f.rep('assert [SEED("A184_" + r) for r in A184_RUNLIST] == [9040, 9041] and [SEED("A187_" + r) for r in RUNLIST] == [9050, 9051, 9052, 9053] and',
      'assert [SEED("A184_" + r) for r in A184_RUNLIST] == [9040, 9041] and [SEED("A186_" + r) for r in ("V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0")] == [9050, 9051, 9052, 9053] and [SEED("A187_" + r) for r in ("V2Fc_s0", "C0R0Bc_s0")] == [9054, 9055] and')
f.cut("REUSED = {", "LANES = int", "")
f.rep('A157 = "C:/Users/Admin/v8proof_reads_a157"\n', "")
f.cut("def do_reused_ceilings():", "def worker(q):", "")
f.rep('    q = [do_r3, do_reused_ceilings] + [(lambda r=r: do_run(r)) for r in ORDER]', '    q = [(lambda r=r: do_run(r)) for r in ORDER]')
f.rep('    try: beside()\n    except Exception as e: log("BESIDE exception", type(e).__name__, e)\n', '')
f.rep('f"{ts()} cfg-check + extract + plain imag + r1 + ceiling (level 2) done for {ORDER}; r3 and the reused-control ceiling (L2) done\\n"', 'f"{ts()} cfg-check + extract + plain imag + r1 + ceiling (level 2) done for {ORDER}\\n"')
# disk hygiene: delete this run's extraction and its r1 copy once r1 and ceiling are done (the JSONs and their sha256 stay)
f.rep('    ceiling(label, f"{OUT}/anticopy/{label}/ext/WUA_RH_s{SEED(label)}.npz", LEVEL[run])\n    log("RUN-DONE", label)',
      '    if not ceiling(label, f"{OUT}/anticopy/{label}/ext/WUA_RH_s{SEED(label)}.npz", LEVEL[run]): return\n    sweep_own_temp(label)\n    log("RUN-DONE", label)')
f.rep("def do_run(label):", '''def sweep_own_temp(label):
    """C: is short: once a run's r1 and ceiling are both done, delete its extraction arrays (*.npz, *.npy under its ext folder and under its anticopy_r1 copy: own temp, re-creatable from the pulled checkpoint). The result JSONs and their sha256 stay
    (R1_RESULT.json, RESULT_IMAG, WUA_RH_*.json, READER_CEILING_L2.json). Deleted by literal absolute path, logged as DELETED path bytes."""
    if not (done(f"r1_{label}") and done(f"ceiling_{label}_L2")): return
    for top in (f"{OUT}/anticopy/{label}/ext", f"{OUT}/anticopy_r1/{label}"):
        for r, _, fs in os.walk(top):
            for n in fs:
                if n.endswith((".npz", ".npy")):
                    p = os.path.join(r, n); sz = os.path.getsize(p); os.remove(p); log("DELETED", p.replace(os.sep, "/"), sz, "bytes (own temp)")


def do_run(label):''')
f.write()

# ---------------------------------------------------------------- a187_cfg_export.py
f = F("a186_cfg_export.py", "a187_cfg_export.py")
f.write()

# ---------------------------------------------------------------- box2_a187_queue.py
f = F("box2_a186_queue.py", "box2_a187_queue.py")
f.cut('"""box2_a187_queue.py', "import json, os, sys", '''"""box2_a187_queue.py -- ADD187 four-family T1-kin rollouts on box 2: the TWO box-2 runs of the card, ONE rollout each, same recipe as box2_a186_queue.py (row H_R0K of ADD139, form R0, readout K, grid141),
imported unedited from box2_rhacc_queue. The checkpoints ARE ALREADY ON BOX 2 (the trainer's own train/ckpt_last.pt under D:/tanitad/a187/run_a187/runs/<RUN>/train/): nothing is shipped back, nothing is copied;
Q.ckpt_path is pointed at that folder. Arms (rname / ckpt family): AC_<ARM>_s0 reads ACX_<ARM>_s0 = runs/<ARM>_s0/train/ckpt_last.pt; ARM in V2Fc, C0R0Bc (base 0 only: the sha table A187_SHA.json decides which exist; runs whose
ckpt is absent from it are dropped). The table is written on the dev box from the PULLED checkpoints (each equal to its RUN_RECORD sha) and the queue re-hashes the in-place box-2 file against it (preflight). ADD186's four arms and ADD185's controls
are already pulled and are not rolled out again. --dry lists the runs and runs nothing."""
''')
f.rep('ARMS = ("V2E", "V2Eb", "V2F", "V2Fb")          # the training order of the chain\nLET = "ijkl"', 'ARMS = ("C0R0Bc", "V2Fc")          # the training order of the chain\nLET = "ij"')
f.rep("# box 2 must list 4 runs, 0 missing", "# box 2 must list 2 runs, 0 missing")
f.write()

# ---------------------------------------------------------------- mk_a187_sha.py
f = F("mk_a186_sha.py", "mk_a187_sha.py")
f.cut('"""mk_a187_sha.py', "import hashlib", '''"""mk_a187_sha.py -- ADD187 sha table of the two evaluated checkpoints (the trained train/ckpt_last.pt of each PULLED box-2 run; the pinned class loads them directly, see CFG_EXPORT.json).
  (no argument)  refuses unless both checkpoints exist and hash to A187_SHA.json (exit 0 = ok, exit 2 = mismatch or absent)
  --write        writes A187_SHA.json from the pulled checkpoints on disk; refuses to overwrite a table that disagrees with the files; also asserts each hash equals its RUN_RECORD.json ckpt_sha256
Root of the pulled runs: $A187_RUNS or C:/Users/Admin/v8proof_runs (folders A187_<RUN>). The table is shipped to box 2 as kit/A187_SHA.json; the box-2 queue re-hashes the in-place checkpoint against it."""
''')
f.rep('NAMES = ("V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0")', 'NAMES = ("C0R0Bc_s0", "V2Fc_s0")')
f.write()

# ---------------------------------------------------------------- drive_a187_fam.sh (from the INSTALLED ADD186 copy)
f = F("drive_a186_fam.sh", "drive_a187_fam.sh")
f.cut("# drive_a187_fam.sh --", "set -u", """# drive_a187_fam.sh -- ADD187 four-family T1-kin rollouts on box 2 (TWO runs, one queue job; labels AC_<RUN> and ACX_<RUN>), queued BEHIND C:/Users/Admin/box2_ship/BOX2_BUSY.txt. Script polling only.
# The two checkpoints are ALREADY on box 2 (the chain trained them there): this script ships NO checkpoint and deletes none; it ships only the queue, the sha table and the job file (a few KB), and the queue re-hashes the in-place checkpoints.
# Steps: (1) wait until mk_a187_sha.py succeeds (both PULLED checkpoints exist and hash to A187_SHA.json = their RUN_RECORD shas); content-check a187_q.cmd locally (check_cmd.py: no control byte, CRLF, literal backslash path); (2) wait until BOX2_BUSY.txt is absent 15 consecutive minutes
# (the training chain's drive_a187.sh holds it until A187_CHAIN.DONE); (3) take it with noclobber, ship queue + sha table + job file, verify sha256 on box 2 AND the content of what arrived (job file fetched back and re-checked; queue --dry run on box 2 must list 2 runs with 0 checkpoints missing), release it;
# (4) chain_rhacc.sh a187_q (takes the lock itself, telemetry + temperature guard); (5) pull the two dump folders, verify, delete the box-2 dump copies (re-creatable from the checkpoints; logged).
# Fixes of the installed ADD186 copy kept: `cygpath -u` on the kit root, %s arguments in the sftp printf. The box-2 D: floor for this driver is 2 GB (two dump folders are ~50 MB in total). Markers on stdout: ZZA187-STOP <why> | ZZA187-DONE. Never touches the lock while another card holds it.
""")
f.rep('RUNS="V2E_s0 V2Eb_s0 V2F_s0 V2Fb_s0"', 'RUNS="C0R0Bc_s0 V2Fc_s0"')
f.rep('*"4 runs listed"*', '*"2 runs listed"*')
f.rep("# the queue run as --dry on box 2 (lists, executes nothing): 4 runs, 0 checkpoints missing", "# the queue run as --dry on box 2 (lists, executes nothing): 2 runs, 0 checkpoints missing")
f.rep("# (1) all four checkpoints pulled and verified", "# (1) both checkpoints pulled and verified")
f.write()

# ---------------------------------------------------------------- .cmd launchers
f = F("a186_q.cmd", "a187_q.cmd")
f.write()
f = F("run_drive_a186_fam.cmd", "run_drive_a187_fam.cmd")
f.write()

# ---------------------------------------------------------------- read_acfam_a187.py
f = F("read_acfam_a186.py", "read_acfam_a187.py")
f.cut('r"""read_acfam_a187.py', "import argparse", '''r"""read_acfam_a187.py -- ADD187 four-family reader: ADD186's cells and bars (section 2 of the card: readers, cells and bars unchanged), applied to THREE own-seed pairs. Derived from read_acfam_a186.py (the engines, the pinned family rule
(rhacc10k/read/read_rhacc10k.py sha256 0a4408b1..., imported as a module, sha asserted) and the cell conventions are the same; only the arm tables and the floor differ). CPU only; reads the box-2 T1-kin dumps <pull>/AC_<ARM>_s<m>/ ; trains and rolls out nothing.

  python read_acfam_a187.py --pull C:/Users/Admin/v8proof_reads_a187/fam/pull --out C:/Users/Admin/v8proof_reads_a187/fam/read/acfam_a187 [--pooled-root C:/Users/Admin/v8proof_reads_a187/fam/hw3root]

Lever pairs (bar 3; A minus B, ONE base = RH_s0, two-level bootstrap B 2,000 with one seed level): V2F-C0R0B (fine-tune seed 0), V2Fb-C0R0Bb (seed 100), V2Fc-C0R0Bc (seed 200), each arm against its own-seed control.
Control pairs (BASE0_PAIRS in the code; beside every lever cell, they define the cost floor): C0R0Bb-C0R0B, C0R0Bc-C0R0B, C0R0Bc-C0R0Bb. The cost floor of a family cell is the LARGEST |D| among the three control pairs on that cell (card section 2); res["floor"]["cells"] carries it with the per-pair D.
The pull folder holds the two new dumps AND verified copies of ADD186's AC_V2F_s0 / AC_V2Fb_s0 and of the controls AC_C0R0B_s0 / AC_C0R0Bb_s0 (run_assemble_a187.sh step 0); nothing is rolled out again.
POOLED READ (beside, decides no name; card section 4): all family cells pooled over the three pairs, paired episode-cluster bootstrap, B 2,000, with the per-seed D of each. The three arms are the seeds 0, 1, 2 of the arm AC_V2FX and the three controls the seeds 0, 1, 2 of AC_CTRB in the
renamed-copy root --pooled-root (build_hw3root_a187.py; seed index 0 = fine-tune seed 0, 1 = seed 100, 2 = seed 200): the same two engines read it. This interval answers "another draw of episodes", not "another training run".
Families: LONGITUDINAL / LATERAL / TACTICAL cells from q3_read_r3.py (--same-sign) through read_rhacc10k.sub_read; STRATEGIC (route goal, PI ruling 11-16) read in full through read_rhacc10k.strategic_engine, pos cell at 30/50/80 m, third tick.
Bar 3 (ADD185 card section 5): "no cell of the four families separated worse than its C0 arm" = the pooled paired interval lies entirely on the worse side (every cell is an error: lower bound > 0). The module's own verdict is printed beside, never used for the bar.
Headway / time-gap (LONGITUDINAL distance keeping) is the three-seed read of headway_read_r2.py (run_assemble_a187.sh, folder fam/hw3root) and is carried BESIDE by assemble_a187.py; it does not decide bar 3.
Missing inputs are reported per family with the reason and n, never dropped silently. Exit 0 whenever the file was written."""
''')
f.rep('SEEDS_ALL = {"C0R0B": (0,), "C0R0Bb": (0,), "V2E": (0,), "V2Eb": (0,), "V2F": (0,), "V2Fb": (0,)}          # ADD185\'s controls C0R0B / C0R0Bb (copied dumps) and this card\'s four runs',
      'SEEDS_ALL = {"C0R0B": (0,), "C0R0Bb": (0,), "C0R0Bc": (0,), "V2F": (0,), "V2Fb": (0,), "V2Fc": (0,)}          # the three controls (C0R0B, C0R0Bb of ADD185 and C0R0Bc of this card) and the three arms (V2F, V2Fb of ADD186 and V2Fc of this card), one dump each')
f.rep('LEVER_PAIRS = {"V2E-C0R0B": ("V2E", "C0R0B"), "V2Eb-C0R0Bb": ("V2Eb", "C0R0Bb"), "V2F-C0R0B": ("V2F", "C0R0B"), "V2Fb-C0R0Bb": ("V2Fb", "C0R0Bb")}          # each arm against its OWN-seed ADD185 control (seed 0 and seed 100)',
      'LEVER_PAIRS = {"V2F-C0R0B": ("V2F", "C0R0B"), "V2Fb-C0R0Bb": ("V2Fb", "C0R0Bb"), "V2Fc-C0R0Bc": ("V2Fc", "C0R0Bc")}          # each arm against its OWN-seed control (fine-tune seeds 0, 100, 200)')
f.rep('BASE0_PAIRS = {"FLOOR C0R0Bb-C0R0B": ("C0R0Bb", "C0R0B")}                                         # the cost floor pair (ADD185\'s controls)',
      'BASE0_PAIRS = {"CTL C0R0Bb-C0R0B": ("C0R0Bb", "C0R0B"), "CTL C0R0Bc-C0R0B": ("C0R0Bc", "C0R0B"), "CTL C0R0Bc-C0R0Bb": ("C0R0Bc", "C0R0Bb")}          # the three control pairs: the cost floor of a cell is the largest |D| among them')
f.cut("ROLE = {", "SPREAD =", '''ROLE = {"V2F-C0R0B": "dose F (x3 sqrt(3)) seed 0: V2F_s0 (ADD186) against C0R0B_s0 (ADD185), both box 2 (bar 3 of the seed)", "V2Fb-C0R0Bb": "dose F seed 100: V2Fb_s0 (ADD186) against C0R0Bb_s0 (ADD185), both box 2 (bar 3 of the seed)",
        "V2Fc-C0R0Bc": "dose F seed 200: V2Fc_s0 against C0R0Bc_s0, both this card, box 2 (bar 3 of the seed)",
        "CTL C0R0Bb-C0R0B": "beside (control pair: fine-tune seed 100 minus seed 0 of the C0 recipe, ADD185 controls)", "CTL C0R0Bc-C0R0B": "beside (control pair: seed 200 minus seed 0 of the C0 recipe)",
        "CTL C0R0Bc-C0R0Bb": "beside (control pair: seed 200 minus seed 100 of the C0 recipe)"}
''')
f.rep('"cards": ["PREREG_V8F_PROOF_ADD187 (section 4, bar 3 as ADD185)"]', '"cards": ["PREREG_V8F_PROOF_ADD187 (section 2: ADD186 readers, cells and bars; bar 3 as ADD185)"]')
f.cut("    # ---- the noise floor beside every lever cell", "    # ---- bar 3 per pair", '''    # ---- the cost floor beside every lever cell: the LARGEST |D| among the three control pairs on that cell (card section 2); a control pair that was not read is named, and the floor is then marked incomplete
    ctl_pairs = {nm: res["pairs"][nm]["cells"] for nm in BASE0_PAIRS if nm in res["pairs"] and res["pairs"][nm]["cells"]}
    fl = {}
    for nm, cells in ctl_pairs.items():
        for k, c in cells.items():
            if c["D"] is None:
                continue
            e = fl.setdefault(k, {"D": c["D"], "interval": c["interval"], "max_abs_D": abs(c["D"]), "from_pair": nm, "per_pair": {}, "separated_worse": False})
            e["per_pair"][nm] = c["D"]
            if abs(c["D"]) > e["max_abs_D"]:
                e.update({"D": c["D"], "interval": c["interval"], "max_abs_D": abs(c["D"]), "from_pair": nm})
            e["separated_worse"] = bool(e["separated_worse"] or c["separated_worse"])
    res["floor"]["cells"] = fl
    res["floor"]["control_pairs_read"] = sorted(ctl_pairs)
    res["floor"]["control_pairs_missing"] = sorted(set(BASE0_PAIRS) - set(ctl_pairs))
    res["floor"]["complete"] = len(ctl_pairs) == len(BASE0_PAIRS)
    if not res["floor"]["complete"]:
        res["floor"]["note"] = "control pair(s) not read: " + ", ".join(res["floor"]["control_pairs_missing"]) + " (a floor from fewer than three pairs is partial; a cell without a floor counts as OUTSIDE in the assembler)"
    for nm, pr in res["pairs"].items():
        for k, c in pr["cells"].items():
            f = fl.get(k)
            c["cost_floor"] = None if f is None else {"D": f["D"], "max_abs_D": f["max_abs_D"], "from_pair": f["from_pair"], "n_control_pairs": len(f["per_pair"]), "base": "RH_s0 (seed 0 only)",
                                                      "abs_D_below_floor": (None if c["D"] is None or f["D"] is None else bool(abs(c["D"]) <= f["max_abs_D"]))}
    # ---- the pooled read (beside, decides no name)
    res["pooled"] = pooled_read(M, a, msha)
''')
f.rep('    res["bar3"]["ADD187"] = {"PASS_or_FAIL": {nm: out[nm]["bar3"] for nm in LEVER_PAIRS}, "pairs": out, "beside_pairs": sorted(BESIDE_PAIRS), "machine_pairs": sorted(MACHINE_PAIRS), "floor_pair": sorted(BASE0_PAIRS),\n                           "note": "cells read as D = first minus second; the floor pair is BESIDE (decides no name)"}',
      '    res["bar3"]["ADD187"] = {"PASS_or_FAIL": {nm: out[nm]["bar3"] for nm in LEVER_PAIRS}, "pairs": out, "beside_pairs": sorted(BESIDE_PAIRS), "machine_pairs": sorted(MACHINE_PAIRS), "control_pairs": sorted(BASE0_PAIRS),\n                           "note": "cells read as D = first minus second; the control pairs are BESIDE (they define the cost floor and decide no name)"}')
f.rep('"n_cells_read": len(pr["cells"]), "family_status": fam_status,', '"n_cells_read": len(pr["cells"]), "family_status": fam_status, "complete": bool(complete),')
f.rep('headway_read_r2.py (two seeds, run_assemble_a187.sh)', 'headway_read_r2.py (three seeds, run_assemble_a187.sh)')
f.rep('"## Cells (D, 95% interval, floor C0R0Bb-C0R0B D)"', '"## Cells (D, 95% interval, cost floor = largest |D| among the three control pairs)"')
f.rep('f = c.get("floor_C0R0Bb_minus_C0R0B")', 'f = c.get("cost_floor")')
f.rep('"n/a" if not f else "%.4f" % f["D"]))', '"n/a" if not f else "%.4f" % f["max_abs_D"]))')
f.rep('    ap.add_argument("--s5-all"', '    ap.add_argument("--pooled-root", default=DEFAULT_POOLED)\n    ap.add_argument("--s5-all"')
f.rep('DEFAULT_PULL = "C:/Users/Admin/v8proof_reads_a187/fam/pull"\n', 'DEFAULT_PULL = "C:/Users/Admin/v8proof_reads_a187/fam/pull"\nDEFAULT_POOLED = "C:/Users/Admin/v8proof_reads_a187/fam/hw3root"          # renamed copies AC_V2FX_s0..2 / AC_CTRB_s0..2 (build_hw3root_a187.py)\nPOOLED_PAIR = {"POOLED V2F-CTR": ("V2FX", "CTRB")}\nPOOLED_SEEDS = (0, 1, 2)          # 0 = fine-tune seed 0, 1 = seed 100, 2 = seed 200\n')
f.rep("def q3_tag(prefix, pair):", '''def pooled_read(M, a, msha):
    """beside: the family cells pooled over the three own-seed pairs by the SAME two engines, on the renamed-copy root (AC_V2FX_s0..2 against AC_CTRB_s0..2). NOT-READ with the reason when the root, a dump or a ticks file is absent; never raises."""
    root, prefix = a.pooled_root, a.prefix
    out = {"root": root, "seeds": list(POOLED_SEEDS), "seed_meaning": {"0": "fine-tune seed 0 (V2F_s0 - C0R0B_s0)", "1": "fine-tune seed 100 (V2Fb_s0 - C0R0Bb_s0)", "2": "fine-tune seed 200 (V2Fc_s0 - C0R0Bc_s0)"}, "estimators": {"LONGITUDINAL/LATERAL/TACTICAL": EST_FAM, "STRATEGIC": EST_STRAT},
           "status": "NOT-READ", "cells": {}, "note": "all family cells pooled over the three pairs; the interval answers 'another draw of episodes', not 'another training run' (card section 4)"}
    arms = {"V2FX": POOLED_SEEDS, "CTRB": POOLED_SEEDS}
    if not os.path.isdir(root):
        out["reason"] = "pooled root %s absent" % root
        return out
    inv = inventory(M, root, prefix, arms)
    out["inventory"] = inv
    bad = {k: v["reason"] for k, v in inv.items() if not v["dump_ok"]}
    if bad:
        out["reason"] = "dump absent or incomplete: " + "; ".join("%s (%s)" % (k, r) for k, r in sorted(bad.items()))
        return out
    pair = list(POOLED_PAIR.values())[0]
    nm = list(POOLED_PAIR)[0]
    d = os.path.join(a.out, "q3_pooled")
    rc, q3, cmd = run_q3(M, a, root, prefix, d, [pair], POOLED_SEEDS, "CTRB")
    out["q3_engine"] = {"rc": rc, "cmd": cmd, "controls": (q3 or {}).get("controls"), "window_counts": (q3 or {}).get("window_counts"), "missing": (q3 or {}).get("missing")}
    fam_status = {}
    cells = {}
    if q3 is not None and (q3["pairs"].get(q3_tag(prefix, pair)) or {}).get("families"):
        cells.update(fam_cells_of(M, q3["pairs"][q3_tag(prefix, pair)]))
        for f in FAMS[:3]:
            fam_status[f] = "READ"
    else:
        for f in FAMS[:3]:
            fam_status[f] = "NOT-READ"
    if a.skip_strategic:
        fam_status["STRATEGIC"] = "NOT-READ (--skip-strategic)"
    elif all(v["ticks_ok"] for v in inv.values()):
        try:
            sres = run_strat(M, a, root, prefix, ["V2FX", "CTRB"], {nm: pair}, "CTRB", POOLED_SEEDS, lambda s: print(s, flush=True))
        except BaseException as ex:                                                             # noqa: BLE001
            sres = {"ALL_PASS": False, "error": "%s: %s" % (type(ex).__name__, str(ex)[:400])}
        out["strategic_engine"] = {"ALL_PASS": sres.get("ALL_PASS"), "error": sres.get("error"), "controls": M.conv(sres.get("controls"))}
        sp = (sres.get("pairs") or {}).get(nm)
        if sp:
            cells.update(strat_cells_of(sp, ((sres.get("controls") or {}).get("episode_map") or {}).get("n_episodes")))
            fam_status["STRATEGIC"] = "READ"
        else:
            fam_status["STRATEGIC"] = "NOT-READ (strategic engine controls did not pass)"
    else:
        fam_status["STRATEGIC"] = "NOT-READ (ticks file absent)"
    out["family_status"] = fam_status
    out["cells"] = cells
    out["n_cells"] = len(cells)
    out["n_separated_worse"] = sum(1 for c in cells.values() if c["separated_worse"])
    out["separated_worse_cells"] = sorted(k for k, c in cells.items() if c["separated_worse"])
    out["status"] = "READ" if cells and all(v == "READ" for v in fam_status.values()) else ("PARTIAL" if cells else "NOT-READ")
    return out


def q3_tag(prefix, pair):''')
f.write()

open(os.path.join(HERE, "make_reads_a187.log"), "w", newline="\n").write("\n".join("%-28s %-70s x%d" % (a, repr(b), n) for a, b, n in LOG) + "\n")
print("OK", len(LOG), "counted replacements")
