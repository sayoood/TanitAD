"""make_reads_a186.py -- derive the mechanical files of the ADD186 read kit from the INSTALLED ADD185 box-2 kit (copies in src/, sha pinned) by replacements that are COUNTED and logged (make_reads_a186.log).
Written here: pull_a186.sh, run_a186_reads.sh, run_reads_a186.cmd, watch_a186_reads.sh, adam_sat_a186.py, ac_reads_driver_a186.py, read_acfam_a186.py, a186_cfg_export.py, box2_a186_queue.py, mk_a186_sha.py, drive_a186_fam.sh,
a186_q.cmd, run_drive_a186_fam.cmd, wua_a186.py. Not generated (written by hand): card_a186.py, assemble_a186.py, run_assemble_a186.sh, build_hw2root_a186.py, the tests.
Every file takes the kit root from ONE variable (A186_KIT; python: os.environ, shell: ${A186_KIT:-/f/...}, cmd: %A186_KIT%) with the F: path as the default only, so a run-critical script also works from a copy of the kit on C:.
Usage: python -I make_reads_a186.py   (run from this folder; overwrites the generated files)."""
import hashlib, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
PIN = {"pull_b2.sh": "0cd377a7", "run_b2_reads.sh": "7914b30d", "run_reads_b2.cmd": "278b753c", "watch_b2_reads.sh": "996cfe86", "adam_sat_b2.py": "d1e242c8", "ac_reads_driver_b2.py": "b1f2a0ec", "read_acfam_b2.py": "20915e3d",
       "b2_cfg_export.py": "eb92be87", "box2_b2_queue.py": "e755a180", "mk_b2_sha.py": "1b41a19e", "drive_b2.sh": "0dd4f2dd", "a185b2_q.cmd": "ea2a6ca2", "run_drive_b2.cmd": "e0a90757", "wua_b2.py": "e29e2025"}
LOG = []


def src(name):
    raw = open(os.path.join(SRC, name), "rb").read()
    assert hashlib.sha256(raw).hexdigest().startswith(PIN[name]), (name, hashlib.sha256(raw).hexdigest())
    return raw.decode("utf-8")


class F:
    def __init__(self, name, new):
        self.name, self.new, self.t = name, new, src(name)
        self.crlf = "\r\n" in self.t
        if not self.crlf:
            assert "\r" not in self.t

    def rep(self, a, b, n=1):
        c = self.t.count(a)
        if os.environ.get('MAKE_SOFT') and c != n:
            print('COUNT', self.name, repr(a[:70]), c, 'expected', n)
            n = c
        assert c == n, (self.name, a[:80], c, n)
        self.t = self.t.replace(a, b)
        LOG.append((self.name, a[:60], n))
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


KITPY = 'KIT = os.environ.get("A186_KIT", "F:/TanitAD-scratch/v8proof")          # ONE variable: the kit root (a copy of the kit on C: works when F: drops out)\n'
KITSH = 'V=${A186_KIT:-/f/TanitAD-scratch/v8proof}'

# ---------------------------------------------------------------- pull_a186.sh
f = F("pull_b2.sh", "pull_a186.sh")
f.cut("# pull_b2.sh --", "W=/f/TanitAD", """# pull_a186.sh -- ADD186: pull the FOUR box-2 runs (read-only on box 2) from D:\\tanitad\\a186\\run_a186 (NOT a pod) to C:/Users/Admin/v8proof_runs/A186_<RUN>, sha256 vs the hash computed ON box 2 (Get-FileHash), the checkpoint also vs the
# RUN_RECORD.json ckpt_sha256 the chain wrote at the end of training, PULLED.txt per run, then bank each run via pod/bank_hf.py under actcons_v2ef/<RUN> (private HF model repo, HF_HUB_DISABLE_XET=1, hub-verified sha256, token read in place, never printed),
# as ADD185's pull does. Exit 2 when A186_CHAIN.DONE is absent on box 2. Light ssh only (one hash per file); nothing is written on box 2; the box-2 copy stays (the family rollouts read the checkpoints in place; nothing is shipped back).
# The controls C0R0B_s0 / C0R0Bb_s0 are ADD185's and are NOT pulled again. The ssh alias of the second computer is read from the local ssh config at run time and never written into a file. Resumable: a file already present and equal to its recorded hash is skipped.
""")
f.rep("W=/f/TanitAD-scratch/v8proof/pod; OUT=${A185B2_OUT:-/c/Users/Admin/v8proof_runs}; RB=D:/tanitad/a185b2/run_a185b2", KITSH + "; W=$V/pod; OUT=${A186_OUT:-/c/Users/Admin/v8proof_runs}; RB=D:/tanitad/a186/run_a186")
f.rep("A185B2_CHAIN.DONE", "A186_CHAIN.DONE", 2)
f.rep("SB=$OUT/.pull_b2.sftp", "SB=$OUT/.pull_a186.sftp")
f.rep('RUNS="C0R0B_s0 V2DB_s0 C0R0Bb_s0 V2DBb_s0 V2TB_s0"', 'RUNS="V2E_s0 V2Eb_s0 V2F_s0 V2Fb_s0"')
f.rep("d=$OUT/A185B2_$A", "d=$OUT/A186_$A", 2)
f.rep('"actcons_v2d_b2/$A"', '"actcons_v2ef/$A"')
f.write()

# ---------------------------------------------------------------- run_a186_reads.sh
f = F("run_b2_reads.sh", "run_a186_reads.sh")
f.cut("# run_b2_reads.sh --", "N=/f/TanitAD", """# run_a186_reads.sh -- THE ONE COMMAND that starts the ADD186 reads, after pull_a186.sh finished (all FOUR runs hold PULLED.txt and BANKED.txt under C:/Users/Admin/v8proof_runs/A186_<RUN>):
#   bash $A186_KIT/next_arms/run_a186_reads.sh      (A186_KIT defaults to F:/TanitAD-scratch/v8proof)
# Launches two detached jobs (WMI, CreateFlags 0x08000200), pids in next_arms/a186_reads.pids:
#   reads : ac_reads_driver_a186.py (cfg check -> extract -> plain imag -> r1 -> reader ceiling at level 2 per run; r3; reused POD-control ceiling at L2; A3/A4 on pseudo seeds 9050 9051 9052 9053)   marker C:/Users/Admin/v8proof_reads_a186/A186_READS_DONE.txt
#   fam   : run_drive_a186_fam.cmd -> drive_a186_fam.sh (box 2, queued behind C:/Users/Admin/box2_ship/BOX2_BUSY.txt, 15 free minutes first; the checkpoints are already there, none is shipped)   ZZA186-DONE in anticopy/b2fam/drive_a186_fam.out
# Step 0: mk_a186_sha.py --write, then the table is asserted present and verified (exit 4 otherwise). The CONTROLS are ADD185's finished outputs and are read, never written: its RESULT_A185B2.json, the imag and ceiling files of C0R0B_s0 / C0R0Bb_s0 / V2DB_s0,
# and the pulled dump folders AC_C0R0B_s0 / AC_C0R0Bb_s0 must exist (exit 3). Refuses to launch twice (pid file present). Never touches box 2's GPU or any pod; never writes an address into any file.
""")
f.rep("N=/f/TanitAD-scratch/v8proof/next_arms; NW='F:\\TanitAD-scratch\\v8proof'", KITSH + "; N=$V/next_arms; NW=${A186_KIT_WIN:-'F:\\TanitAD-scratch\\v8proof'}")
f.rep("PIDS=$N/b2_reads.pids", "PIDS=$N/a186_reads.pids")
f.cut("for r in C0R0B_s0 V2DB_s0", "# ADD181 lesson:", """for r in V2E_s0 V2Eb_s0 V2F_s0 V2Fb_s0; do [ -e /c/Users/Admin/v8proof_runs/A186_$r/PULLED.txt ] && [ -e /c/Users/Admin/v8proof_runs/A186_$r/BANKED.txt ] || { echo "pull/bank not done for A186_$r (PULLED.txt and BANKED.txt required)"; exit 2; }; done
[ -d /c/Users/Admin/v8proof_reads_a157/anticopy/A157_C0R0_s0/ext ] || { echo "REFUSED: ADD157 reads folder (reader controls) missing"; exit 3; }
A185=/c/Users/Admin/v8proof_reads_a185b2
for d in $A185/RESULT_A185B2.json $A185/anticopy/A185B2_C0R0B_s0/imag $A185/anticopy/A185B2_C0R0Bb_s0/imag $A185/anticopy/A185B2_V2DB_s0/imag $A185/ceiling/A185B2_C0R0B_s0/READER_CEILING_L2.json $A185/ceiling/A185B2_C0R0Bb_s0/READER_CEILING_L2.json $A185/fam/pull/AC_C0R0B_s0 $A185/fam/pull/AC_C0R0Bb_s0 $A185/fam/pull/AC_C0R0B_s0.box2sha.txt $A185/fam/pull/AC_C0R0Bb_s0.box2sha.txt; do [ -e $d ] || { echo "REFUSED: ADD185 output (reused control) missing: $d"; exit 3; }; done
""")
f.rep("# ADD181 lesson: its box-2 driver stalled 1.5 h on NO-TABLE because the sha table was never written after the pull. Write it HERE (idempotent, refuses to overwrite a differing table), then assert it exists and verifies.",
      "# ADD181 lesson: a box-2 driver stalled 1.5 h on NO-TABLE because the sha table was never written after the pull. Write it HERE (idempotent, refuses to overwrite a differing table), then assert it exists and verifies.")
f.rep("MK=/f/TanitAD-scratch/v8proof/anticopy/b2fam/mk_b2_sha.py", "MK=$V/anticopy/b2fam/mk_a186_sha.py")
f.rep("[ -s /f/TanitAD-scratch/v8proof/anticopy/b2fam/A185B2_SHA.json ] || { echo \"REFUSED: A185B2_SHA.json absent after --write\"; exit 4; }", "[ -s $V/anticopy/b2fam/A186_SHA.json ] || { echo \"REFUSED: A186_SHA.json absent after --write\"; exit 4; }")
f.rep("A185B2_SHA.json does not verify", "A186_SHA.json does not verify")
f.rep("mkdir -p /c/Users/Admin/v8proof_reads_a185b2", "mkdir -p /c/Users/Admin/v8proof_reads_a186")
f.rep('p1=$(wmi "cmd /c $NW\\next_arms\\run_reads_b2.cmd")', 'p1=$(wmi "cmd /c $NW\\next_arms\\run_reads_a186.cmd")')
f.rep('p3=$(wmi "cmd /c $NW\\anticopy\\b2fam\\run_drive_b2.cmd")', 'p3=$(wmi "cmd /c $NW\\anticopy\\b2fam\\run_drive_a186_fam.cmd")')
f.rep("ZZA185B2-LAUNCHED", "ZZA186-LAUNCHED")
f.rep("REFUSED: mk_b2_sha.py --write failed", "REFUSED: mk_a186_sha.py --write failed")
f.write()

# ---------------------------------------------------------------- run_reads_a186.cmd (CRLF)
f = F("run_reads_b2.cmd", "run_reads_a186.cmd")
f.t = ('@echo off\r\nif not defined A186_KIT set "A186_KIT=F:\\TanitAD-scratch\\v8proof"\r\n'
       '"C:\\Users\\Admin\\venvs\\tanitad\\Scripts\\python.exe" -I -B %A186_KIT%\\anticopy\\read2\\ac_reads_driver_a186.py < NUL > C:\\Users\\Admin\\v8proof_reads_a186\\driver_a186.out 2>&1\r\n')
LOG.append(("run_reads_b2.cmd", "rewritten", 1))
f.write()

# ---------------------------------------------------------------- watch_a186_reads.sh
f = F("watch_b2_reads.sh", "watch_a186_reads.sh")
f.rep("# watch_b2_reads.sh : polls the two ADD185 AM2 read jobs (A3/A4 driver, box-2 families) every 5 min; pids from next_arms/b2_reads.pids (written by run_b2_reads.sh).",
      "# watch_a186_reads.sh : polls the two ADD186 read jobs (A3/A4 driver, box-2 families) every 5 min; pids from next_arms/a186_reads.pids (written by run_a186_reads.sh).")
f.rep("A185B2READS_", "A186READS_", 8)
f.rep("R=C:/Users/Admin/v8proof_reads_a185b2", "R=C:/Users/Admin/v8proof_reads_a186")
f.rep("B=F:/TanitAD-scratch/v8proof/anticopy/b2fam/drive_b2.out\nPF=F:/TanitAD-scratch/v8proof/next_arms/b2_reads.pids", 'V=${A186_KIT:-/f/TanitAD-scratch/v8proof}\nB=$V/anticopy/b2fam/drive_a186_fam.out\nPF=$V/next_arms/a186_reads.pids')
f.rep("A185B2_READS_DONE.txt", "A186_READS_DONE.txt")
f.rep("ZZA185B2-DONE", "ZZA186-DONE")
f.rep("ZZA185B2-STOP", "ZZA186-STOP")
f.write()

# ---------------------------------------------------------------- mk_a186_sha.py
f = F("mk_b2_sha.py", "mk_a186_sha.py")
f.cut('"""mk_b2_sha.py', "import hashlib", '''"""mk_a186_sha.py -- ADD186 sha table of the four evaluated checkpoints (the trained train/ckpt_last.pt of each PULLED box-2 run; the pinned class loads them directly, see CFG_EXPORT.json).
  (no argument)  refuses unless all four checkpoints exist and hash to A186_SHA.json (exit 0 = ok, exit 2 = mismatch or absent)
  --write        writes A186_SHA.json from the pulled checkpoints on disk; refuses to overwrite a table that disagrees with the files; also asserts each hash equals its RUN_RECORD.json ckpt_sha256
Root of the pulled runs: $A186_RUNS or C:/Users/Admin/v8proof_runs (folders A186_<RUN>). The table is shipped to box 2 as kit/A186_SHA.json; the box-2 queue re-hashes the in-place checkpoint against it."""
''')
f.rep('T = os.path.join(H, "A185B2_SHA.json")', 'T = os.path.join(H, "A186_SHA.json")')
f.rep('RUNS = os.environ.get("A185B2_RUNS", "C:/Users/Admin/v8proof_runs")', 'RUNS = os.environ.get("A186_RUNS", "C:/Users/Admin/v8proof_runs")')
f.rep('NAMES = ("C0R0B_s0", "V2DB_s0", "C0R0Bb_s0", "V2DBb_s0", "V2TB_s0")', 'NAMES = ("V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0")')
f.rep('"%s/A185B2_%s/train/ckpt_last.pt"', '"%s/A186_%s/train/ckpt_last.pt"')
f.rep('"%s/A185B2_%s/RUN_RECORD.json"', '"%s/A186_%s/RUN_RECORD.json"')
f.rep('print("REFUSED: A185B2_SHA.json exists', 'print("REFUSED: A186_SHA.json exists')
f.write()

# ---------------------------------------------------------------- box2_a186_queue.py
f = F("box2_b2_queue.py", "box2_a186_queue.py")
f.cut('"""box2_b2_queue.py', "import json, os, sys", '''"""box2_a186_queue.py -- ADD186 four-family T1-kin rollouts on box 2: the FOUR box-2 runs of the card, ONE rollout each, same recipe as box2_b2_queue.py / box2_a157_queue.py (row H_R0K of ADD139, form R0, readout K, grid141),
imported unedited from box2_rhacc_queue (sha a64e7e33...). The checkpoints ARE ALREADY ON BOX 2 (the trainer's own train/ckpt_last.pt under D:/tanitad/a186/run_a186/runs/<RUN>/train/): nothing is shipped back, nothing is copied;
Q.ckpt_path is pointed at that folder. Arms (rname / ckpt family): AC_<ARM>_s0 reads ACX_<ARM>_s0 = runs/<ARM>_s0/train/ckpt_last.pt; ARM in V2E, V2Eb, V2F, V2Fb (base 0 only: the sha table A186_SHA.json decides which exist; runs whose
ckpt is absent from it are dropped). The table is written on the dev box from the PULLED checkpoints (each equal to its RUN_RECORD sha) and the queue re-hashes the in-place box-2 file against it (preflight). The controls C0R0B_s0 / C0R0Bb_s0 are ADD185's:
their dumps are already pulled and are not rolled out again. --dry lists the runs and runs nothing."""
''')
f.rep('SHA = json.load(open(os.path.join(HERE, "A185B2_SHA.json")))', 'SHA = json.load(open(os.path.join(HERE, "A186_SHA.json")))')
f.rep('RUN_B2 = os.environ.get("A185B2_RUN_DIR", "D:/tanitad/a185b2/run_a185b2")          # the box-2 chain folder (b2_a185_chain.RUN)', 'RUN_B2 = os.environ.get("A186_RUN_DIR", "D:/tanitad/a186/run_a186")          # the box-2 chain folder (b2_a186_chain.RUN)')
f.rep('ARMS = ("C0R0B", "V2DB", "C0R0Bb", "V2DBb", "V2TB")          # the training order of the chain', 'ARMS = ("V2E", "V2Eb", "V2F", "V2Fb")          # the training order of the chain')
f.rep('LET = "ijklm"', 'LET = "ijkl"')
f.rep("# box 2 must list 5 runs, 0 missing", "# box 2 must list 4 runs, 0 missing")
f.write()

# ---------------------------------------------------------------- a186_q.cmd, run_drive_a186_fam.cmd (CRLF)
f = F("a185b2_q.cmd", "a186_q.cmd")
f.rep("box2_b2_queue.py", "box2_a186_queue.py")
f.write()
f = F("run_drive_b2.cmd", "run_drive_a186_fam.cmd")
f.t = ('@echo off\r\nif not defined A186_KIT set "A186_KIT=F:\\TanitAD-scratch\\v8proof"\r\nif not defined A186_KIT_SH set "A186_KIT_SH=/f/TanitAD-scratch/v8proof"\r\nset "PATH=C:\\Program Files\\Git\\usr\\bin;%PATH%"\r\n'
       '"C:\\Program Files\\Git\\bin\\bash.exe" %A186_KIT_SH%/anticopy/b2fam/drive_a186_fam.sh < NUL > %A186_KIT%\\anticopy\\b2fam\\drive_a186_fam.out 2>&1\r\n')
LOG.append(("run_drive_b2.cmd", "rewritten", 1))
f.write()

# ---------------------------------------------------------------- drive_a186_fam.sh
f = F("drive_b2.sh", "drive_a186_fam.sh")
f.cut("# drive_b2.sh --", "set -u", """# drive_a186_fam.sh -- ADD186 four-family T1-kin rollouts on box 2 (FOUR runs, one queue job; labels AC_<RUN> and ACX_<RUN>), queued BEHIND C:/Users/Admin/box2_ship/BOX2_BUSY.txt. Script polling only.
# The four checkpoints are ALREADY on box 2 (the chain trained them there): this script ships NO checkpoint and deletes none; it ships only the queue, the sha table and the job file (a few KB), and the queue re-hashes the in-place checkpoints.
# Steps: (1) wait until mk_a186_sha.py succeeds (all four PULLED checkpoints exist and hash to A186_SHA.json = their RUN_RECORD shas); content-check a186_q.cmd locally (check_cmd.py: no control byte, CRLF, literal backslash path); (2) wait until BOX2_BUSY.txt is absent 15 consecutive minutes
# (the training chain's drive_a186.sh holds it until A186_CHAIN.DONE); (3) take it with noclobber, ship queue + sha table + job file, verify sha256 on box 2 AND the content of what arrived (job file fetched back and re-checked; queue --dry run on box 2 must list 4 runs with 0 checkpoints missing), release it;
# (4) chain_rhacc.sh a186_q (takes the lock itself, telemetry + temperature guard); (5) pull the four dump folders, verify, delete the box-2 dump copies (re-creatable from the checkpoints; logged).
# The box-2 D: floor for this driver is 2 GB (four dump folders are ~120 MB in total). Markers on stdout: ZZA186-STOP <why> | ZZA186-DONE. Never touches the lock while another card holds it.
""")
f.rep("V=/f/TanitAD-scratch/v8proof; B=$V/anticopy/b2fam;", "V=${A186_KIT:-/f/TanitAD-scratch/v8proof}; B=$V/anticopy/b2fam;")
f.rep("RD=/c/Users/Admin/v8proof_reads_a185b2", "RD=/c/Users/Admin/v8proof_reads_a186")
f.rep('DEL=$B/DELETIONS_A185B2.log', 'DEL=$B/DELETIONS_A186.log')
f.rep('RUNS="C0R0B_s0 V2DB_s0 C0R0Bb_s0 V2DBb_s0 V2TB_s0"', 'RUNS="V2E_s0 V2Eb_s0 V2F_s0 V2Fb_s0"')
f.rep("ZZA185B2-STOP", "ZZA186-STOP", 2)
f.rep("# (1) all five checkpoints pulled and verified", "# (1) all four checkpoints pulled and verified")
f.rep("ZZA185B2-DONE", "ZZA186-DONE")
f.rep("drive_b2 start", "drive_a186_fam start")
f.rep("mk_b2_sha.py", "mk_a186_sha.py", 3)
f.rep("mk_b2_sha.out", "mk_a186_sha.out", 6)
f.rep("A185B2_SHA.json", "A186_SHA.json", 7)
f.rep("box2_b2_queue.py", "box2_a186_queue.py", 5)
f.rep("a185b2_q", "a186_q", 18)
f.rep("ADD185 AM2 family reads", "ADD186 family reads")
f.rep('"5 runs listed"', '"4 runs listed"')
f.rep("5 runs, 0 checkpoints missing", "4 runs, 0 checkpoints missing")
f.rep('"F:/TanitAD-scratch/v8proof/anticopy/b2fam/box2_a186_queue.py"', '"$B/box2_a186_queue.py"')
f.rep('"F:/TanitAD-scratch/v8proof/anticopy/b2fam/A186_SHA.json"', '"$B/A186_SHA.json"')
f.rep('"F:/TanitAD-scratch/v8proof/anticopy/b2fam/a186_q.cmd"', '"$B/a186_q.cmd"')
f.write()

# ---------------------------------------------------------------- wua_a186.py
f = F("wua_b2.py", "wua_a186.py")
f.cut('"""wua_b2.py', "import os, sys", '''"""wua_a186.py -- ADD186 A3/A4 reads (box-2 arms). New file beside wua_b2.py (unedited). Imports wua_b2 (which imports wua_a184 ... and registers the ADD185 box-2 labels 9042-9049), then APPENDS the label slots of this card's runs to
wua_path_only.ORDER: A186_V2E_s0 9050, A186_V2Eb_s0 9051, A186_V2F_s0 9052, A186_V2Fb_s0 9053. Existing seeds unchanged (asserted).
  extract LABEL CKPT SHA256 | imag LABEL CKPT SHA256 plain | r1 LABEL SRC_NPZ SRC_JSON CKPT SHA256     (same commands as wua_a157.py; plain = wua_path_only.cmd_imag: A2/A3/A4 of ADD155, A4 at level 2 k=5 and level 1 k=10; frozen readers wua_extract.py 039181c1 and wua_imag.py 1d2dd802)"""
''')
f.cut("import wua_a184 as X", "if __name__", '''import wua_b2 as X
N = X.N
RUNS = ("V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0")
SLOTS = ("A186_V2E_s0", "A186_V2Eb_s0", "A186_V2F_s0", "A186_V2Fb_s0")
LABELS = SLOTS
for _r in SLOTS:
    if _r not in N.P.ORDER:
        N.P.ORDER.append(_r)
assert [N.P.ORDER.index(r) + 9000 for r in ("A157_C0R0_s0", "A157_C0R0b_s0", "A157_NEG_s0")] == [9019, 9027, 9028]
assert [N.P.ORDER.index(r) + 9000 for r in X.LABELS] == [9042, 9043, 9047, 9048, 9049]
assert [N.P.ORDER.index(r) + 9000 for r in LABELS] == [9050, 9051, 9052, 9053]
''')
f.write()

# ---------------------------------------------------------------- a186_cfg_export.py
f = F("b2_cfg_export.py", "a186_cfg_export.py")
f.cut('"""b2_cfg_export.py', "import dataclasses", '''"""a186_cfg_export.py RUN -- ADD186: which checkpoint is evaluated for A186_<RUN> (a box-2 run pulled by pull_a186.sh). Loads the trained ckpt with the PINNED model class (rhacc10k/tree stack, V8FMiniConfig(**ckpt['cfg']) + load_state_dict strict, the loader of v8f_t1_eval.py cmd_run and wua_extract.load).
If the pinned class accepts the trained cfg unchanged: evaluated = trained (nothing dropped). Else: drop EXACTLY the cfg fields the class refuses (those not in V8FMiniConfig's fields), assert every tensor bit-equal and every other key equal, save
C:/Users/Admin/v8proof_reads_a186/exports/<RUN>/ckpt_cfgstripped.pt, re-load it with the pinned class. Writes CFG_EXPORT.json (dropped_cfg, shas, PASS). Read-only on the pulled checkpoint. CPU only."""
''')
f.rep('TREE = "F:/TanitAD-scratch/v8proof/rhacc10k/tree"', KITPY.strip().replace("  # ONE", "  # ONE") + '\nTREE = KIT + "/rhacc10k/tree"')
f.rep('src = f"C:/Users/Admin/v8proof_runs/A185B2_{R}/train/ckpt_last.pt"', 'src = f"C:/Users/Admin/v8proof_runs/A186_{R}/train/ckpt_last.pt"')
f.rep('d = f"C:/Users/Admin/v8proof_reads_a185b2/exports/{R}"', 'd = f"C:/Users/Admin/v8proof_reads_a186/exports/{R}"')
f.rep("import dataclasses, hashlib, json, os, sys", "import dataclasses, hashlib, json, os, sys")
f.write()

# ---------------------------------------------------------------- adam_sat_a186.py
f = F("adam_sat_b2.py", "adam_sat_a186.py")
f.cut('"""adam_sat_b2.py', "import argparse", '''"""adam_sat_a186.py -- ADD186 beside diagnostic (CPU, decides nothing): the mechanism prediction of the card (section 3) on the box-2 runs.

Reads AdamW's second moment (exp_avg_sq) from each pulled run's train/ckpt_last.pt at step 3,000 and reports, per parameter group, the RMS of sqrt(exp_avg_sq).
Card section 3 mechanism prediction: the predictors.1 (group predictor_L2) RMS ratio to the OWN-SEED ADD185 control at step 3,000 reads sqrt(1 + (52,700 x 1.14988 x W_V)^2) = 2.82 at x9 and 1.82 at x3 sqrt(3), within +-25 %
(V2E_s0 and V2F_s0 against C0R0B_s0, V2Eb_s0 and V2Fb_s0 against C0R0Bb_s0, both ADD185 box-2 runs; a POD control is never used). ADD185's V2DB_s0 and V2TB_s0 are read beside as references.
  python -I adam_sat_a186.py [--out <json>]   (default C:/Users/Admin/v8proof_reads_a186/beside/ADAM_SAT_A186.json)
"""
''')
f.cut("RUNS = ", "GROUPS = ", '''RUNS = "C:/Users/Admin/v8proof_runs"
KIT = os.environ.get("A186_KIT", "F:/TanitAD-scratch/v8proof")          # ONE variable: the kit root
PROBES = KIT + "/a186/code/PROBES_A186.json"
W = {r: float(v) for r, v in json.load(open(PROBES))["w"].items()}          # 4.34961e-05 (E) and 2.51125e-05 (F): the chain refuses anything else
RHO_CARD = 1.14988                                           # the card's rho (ADD184's RHO_A184.json median); 52,700 x rho x W is the card's prediction constant
COEF = 52700.0
ARMS = [("A185B2_C0R0B_s0", 0.0), ("A185B2_C0R0Bb_s0", 0.0), ("A185B2_V2DB_s0", 1.44987e-05), ("A185B2_V2TB_s0", 4.8329e-06),
        ("A186_V2E_s0", W["V2E_s0"]), ("A186_V2Eb_s0", W["V2Eb_s0"]), ("A186_V2F_s0", W["V2F_s0"]), ("A186_V2Fb_s0", W["V2Fb_s0"])]          # the new runs and ADD185's controls / references
BASE_ARM = "A185B2_C0R0B_s0"                                  # the ratio table is against the box-2 seed-0 control
OUT_DEFAULT = "C:/Users/Admin/v8proof_reads_a186/beside/ADAM_SAT_A186.json"          # read by assemble_a186.py (mechanism prediction, beside)
''')
f.cut("    rho = json.load", "    print(\"mechanism\"", '''    mech = {}
    for r, ctl, w in (("A186_V2E_s0", "A185B2_C0R0B_s0", W["V2E_s0"]), ("A186_V2Eb_s0", "A185B2_C0R0Bb_s0", W["V2Eb_s0"]), ("A186_V2F_s0", "A185B2_C0R0B_s0", W["V2F_s0"]), ("A186_V2Fb_s0", "A185B2_C0R0Bb_s0", W["V2Fb_s0"])):
        if r not in rec["arms"] or ctl not in rec["arms"]:
            continue
        g = rec["arms"][r]["groups"]["predictor_L2"]["rms_sqrt_v"] / rec["arms"][ctl]["groups"]["predictor_L2"]["rms_sqrt_v"]
        pred = (1.0 + (COEF * RHO_CARD * w) ** 2) ** 0.5
        mech[r] = {"control_used": ctl, "control_is_own_seed": True, "ratio_predictors1": g, "predicted": pred, "within_25pct": bool(abs(g / pred - 1.0) <= 0.25)}
    rec["mechanism_prediction_beside"] = {"W": W, "rho_card": RHO_CARD, "prediction": "sqrt(1 + (52,700 x rho x W)^2)", "arms": mech, "note": "decides no name"}
''')
f.write()

# ---------------------------------------------------------------- read_acfam_a186.py
f = F("read_acfam_b2.py", "read_acfam_a186.py")
f.cut('r"""read_acfam_b2.py', "import argparse", '''r"""read_acfam_a186.py -- ADD186 four-family reader, bar 3 of ADD185's card applied to this card's four runs. Derived from read_acfam_b2.py (ADD185 AM2; the engines, the pinned family rule (rhacc10k/read/read_rhacc10k.py sha256 0a4408b1..., imported as a module,
sha asserted) and the cell conventions are the same; only the arm tables differ). CPU only; reads the box-2 T1-kin dumps <pull>/AC_<ARM>_s<m>/ ; trains and rolls out nothing.

  python read_acfam_a186.py --pull C:/Users/Admin/v8proof_reads_a186/fam/pull --out C:/Users/Admin/v8proof_reads_a186/fam/read/acfam_a186

Lever pairs (bar 3; A minus B, ONE base = RH_s0, two-level bootstrap B 2,000 with one seed level): V2E-C0R0B, V2Eb-C0R0Bb, V2F-C0R0B, V2Fb-C0R0Bb (each arm against its own-seed ADD185 control; C0R0B_s0 serves both seed-0 arms and C0R0Bb_s0 both seed-100 arms).
Floor pair (beside every lever cell): FLOOR C0R0Bb-C0R0B (ADD185's two controls). The pull folder holds the four new dumps AND verified copies of ADD185's AC_C0R0B_s0 / AC_C0R0Bb_s0 dump folders (run_assemble_a186.sh step 0); nothing is rolled out again.
Families: LONGITUDINAL / LATERAL / TACTICAL cells from q3_read_r3.py (--same-sign) through read_rhacc10k.sub_read; STRATEGIC (route goal, PI ruling 11-16) read in full through read_rhacc10k.strategic_engine, pos cell at 30/50/80 m, third tick.
Bar 3 (ADD185 card section 5): "no cell of the four families separated worse than its C0 arm" = the pooled paired interval lies entirely on the worse side (every cell is an error: lower bound > 0). The module's own verdict is printed beside, never used for the bar.
Headway / time-gap (LONGITUDINAL distance keeping) is the two-seed read of headway_read_r2.py (run_assemble_a186.sh, folder fam/hw2root) and is carried BESIDE by assemble_a186.py; it does not decide bar 3.
Missing inputs are reported per family with the reason and n, never dropped silently. Exit 0 whenever the file was written."""
''')
f.rep('MODULE_PATH = "F:/TanitAD-scratch/v8proof/rhacc10k/read/read_rhacc10k.py"', KITPY + 'MODULE_PATH = KIT + "/rhacc10k/read/read_rhacc10k.py"')
f.rep('DEFAULT_PULL = "C:/Users/Admin/v8proof_reads_a185b2/fam/pull"', 'DEFAULT_PULL = "C:/Users/Admin/v8proof_reads_a186/fam/pull"')
f.cut("SEEDS_ALL = {", "SPREAD = ", '''SEEDS_ALL = {"C0R0B": (0,), "C0R0Bb": (0,), "V2E": (0,), "V2Eb": (0,), "V2F": (0,), "V2Fb": (0,)}          # ADD185's controls C0R0B / C0R0Bb (copied dumps) and this card's four runs
LEVER_PAIRS = {"V2E-C0R0B": ("V2E", "C0R0B"), "V2Eb-C0R0Bb": ("V2Eb", "C0R0Bb"), "V2F-C0R0B": ("V2F", "C0R0B"), "V2Fb-C0R0Bb": ("V2Fb", "C0R0Bb")}          # each arm against its OWN-seed ADD185 control (seed 0 and seed 100)
BASE0_PAIRS = {"FLOOR C0R0Bb-C0R0B": ("C0R0Bb", "C0R0B")}                                         # the cost floor pair (ADD185's controls)
MACHINE_PAIRS = {}                                                                                 # none: controls and arms ran on the same machine, tree and environment
BESIDE_PAIRS = {}
ROLE = {"V2E-C0R0B": "dose E (x9) seed 0: V2E_s0 against C0R0B_s0 (ADD185, box 2; bar 3 of the dose)", "V2Eb-C0R0Bb": "dose E (x9) seed 100: V2Eb_s0 against C0R0Bb_s0 (ADD185, box 2; bar 3 of the dose)",
        "V2F-C0R0B": "dose F (x3 sqrt(3)) seed 0: V2F_s0 against C0R0B_s0 (ADD185, box 2; bar 3 of the dose)", "V2Fb-C0R0Bb": "dose F (x3 sqrt(3)) seed 100: V2Fb_s0 against C0R0Bb_s0 (ADD185, box 2; bar 3 of the dose)",
        "FLOOR C0R0Bb-C0R0B": "beside (the cost floor pair: fine-tune seed 100 minus seed 0 of the C0 recipe, ADD185 controls, both trained on box 2)"}
''')
f.rep('"reader": "read_acfam_b2.py", "cards": ["PREREG_V8F_PROOF_ADD185 (section 5, bar 3)", "PREREG_V8F_PROOF_ADD185_AM2 (section 3)"]', '"reader": "read_acfam_a186.py", "cards": ["PREREG_V8F_PROOF_ADD186 (section 4, bar 3 as ADD185)"]')
f.rep('res["bar3"]["ADD185"] = ', 'res["bar3"]["ADD186"] = ')
f.rep('"note": "the MACH pairs (AM2 machine check), V2DB-V2TB and V2DB-U2D10 are BESIDE (they decide no name); their cells read as D = first minus second"', '"note": "cells read as D = first minus second; the floor pair is BESIDE (decides no name)"')
f.rep("is read by headway_read_r2.py (run_assemble_b2.sh) and carried beside by assemble_b2.py; this file carries the family cell tables of bar 3", "is read by headway_read_r2.py (two seeds, run_assemble_a186.sh) and carried beside by assemble_a186.py; this file carries the family cell tables of bar 3")
f.rep('# READ_ACFAM -- four families, bar 3 of ADD185 on box 2 + the AM2 machine check (one base, RH_s0)', '# READ_ACFAM -- four families, bar 3 of ADD186 on box 2 (one base, RH_s0)')
for a, b in (('"F:/TanitAD-scratch/v8proof/rhacc10k/inputs/tracks/native_tracks.pt"', 'KIT + "/rhacc10k/inputs/tracks/native_tracks.pt"'), ('"F:/TanitAD-scratch/v8proof/rhacc10k/pins/join_eval141.npz"', 'KIT + "/rhacc10k/pins/join_eval141.npz"'),
             ('"F:/TanitAD-scratch/v8proof/res/cache/frames.npz"', 'KIT + "/res/cache/frames.npz"'), ('"F:/TanitAD-scratch/v8proof/rhacc10k/tree"', 'KIT + "/rhacc10k/tree"'), ('"F:/TanitAD-scratch/v8proof/spatial/q3"', 'KIT + "/spatial/q3"'),
             ('"F:/TanitAD-scratch/v8proof/pod/stageB"', 'KIT + "/pod/stageB"'), ('"F:/TanitAD-scratch/v8proof/rhacc10k/tree/taniteval"', 'KIT + "/rhacc10k/tree/taniteval"')):
    f.rep(a, b)
f.write()

# ---------------------------------------------------------------- ac_reads_driver_a186.py
f = F("ac_reads_driver_b2.py", "ac_reads_driver_a186.py")
f.cut('"""ac_reads_driver_b2.py', "import hashlib, json, os, shutil", '''"""ac_reads_driver_a186.py (ADD186; derived from ac_reads_driver_b2.py, the installed ADD185 copy). A3/A4 reads (T0, dev-box CPU) of the FOUR pulled box-2 runs A186_<RUN> = V2E_s0 (x9, seed 0, pseudo seed 9050), V2Eb_s0 (x9, seed 100, 9051),
V2F_s0 (x3 sqrt(3), seed 0, 9052), V2Fb_s0 (seed 100, 9053) -- all level 2, vector target (wua_a186.py). The controls C0R0B_s0 (9047) and C0R0Bb_s0 (9048) are ADD185's: their extractions and reads exist in C:/Users/Admin/v8proof_reads_a185b2 and are NEVER re-extracted or written here.
Per run: a186_cfg_export.py (pinned-class load check) -> INPUTS_LIST.json -> extract -> plain imag (A2/A3/A4 of ADD155; A4 level 2 k=5 and level 1 k=10) -> control r1 (copy-last on THIS run's extraction; MSE(imag)-MSE(copy) == 0.0 on every A3 cell)
-> reader ceiling c*_X at level 2 (actcons180/read/reader_ceiling_a180.py --level 2, on THIS run's own extraction; the extraction npz is kept). Every run of the card has its own c* (bar 1 reads s / c* of each arm against its own).
Reader controls kept from the parent: r3 (RH_s0 re-read, label r3, pseudo seed 9008) vs ADD155's RESULT_IMAG_s0, assembled by assemble_a186.py; the POD dumps of ADD157's C0R0_s0 and C0R0b_s0 get their reader ceilings at level 2 (c* 0.169 / 0.170); NEG3_s0 (ADD179) is read by the assembler from banked files.
Not part of this card: the own-probe readings and the machine check of ADD185 (controls and arms ran on one machine).
Guards: C: free >= 5 GB before each extraction (else STOP.txt), commit floor via cgate (5500 MB). Markers OUT/state, log OUT/driver.log, final OUT/A186_READS_DONE.txt or OUT/STOP.txt. Resumable: relaunching skips done markers.
The kit root is ONE variable (A186_KIT, default F:/TanitAD-scratch/v8proof): a copy of the kit on C: works when F: drops out. Own temp: each extraction's tokgrid .npy is deleted after extraction (re-creatable; logged in driver.log as DELETED path bytes)."""
''')
f.rep('HERE = "F:/TanitAD-scratch/v8proof/anticopy"', KITPY + 'HERE = KIT + "/anticopy"')
f.rep('OUT = "C:/Users/Admin/v8proof_reads_a185b2"', 'OUT = "C:/Users/Admin/v8proof_reads_a186"')
f.rep('W = f"{HERE}/b2/read/wua_b2.py"; CFG = f"{HERE}/read2/b2_cfg_export.py"; CEIL = "F:/TanitAD-scratch/v8proof/actcons180/read/reader_ceiling_a180.py"; OWNP = "F:/TanitAD-scratch/v8proof/actcons180/read/own_probe_read180.py"',
      'W = f"{HERE}/b2/read/wua_a186.py"; CFG = f"{HERE}/read2/a186_cfg_export.py"; CEIL = KIT + "/actcons180/read/reader_ceiling_a180.py"')
f.rep('PROBE_DIR = "F:/TanitAD-scratch/v8proof/actcons180/probe"; G_B = "F:/TanitAD-scratch/v8proof/actcons_rh/probe/PROBE_RH_s0.pt"\n', "")
f.rep('RH0 = "F:/TanitAD-scratch/v8proof/rhacc10k/inputs/RH_s0/ckpt_last.pt"', 'RH0 = KIT + "/rhacc10k/inputs/RH_s0/ckpt_last.pt"')
f.rep('RUNLIST = ["C0R0B_s0", "V2DB_s0", "C0R0Bb_s0", "V2DBb_s0", "V2TB_s0"]; LEVEL = {r: 2 for r in RUNLIST}          # the five box-2 runs in the training order of the chain; every run is read at world-model level 2 (cell L2 k5)',
      'RUNLIST = ["V2E_s0", "V2Eb_s0", "V2F_s0", "V2Fb_s0"]; LEVEL = {r: 2 for r in RUNLIST}          # the four box-2 runs in the training order of the chain; every run is read at world-model level 2 (cell L2 k5)')
f.rep('SLOTS = ["A185B2_V2DB_s0", "A185B2_V2DBb_s0", "RSV_9044", "RSV_9045", "RSV_9046", "A185B2_C0R0B_s0", "A185B2_C0R0Bb_s0", "A185B2_V2TB_s0"]          # the AM2 run map: pseudo seeds 9042, 9043, three reserved, 9047, 9048, 9049 (same list as wua_b2.py)\nORDER = [s for s in SLOTS if not s.startswith("RSV_")]',
      'SLOTS_B2 = ["A185B2_V2DB_s0", "A185B2_V2DBb_s0", "RSV_9044", "RSV_9045", "RSV_9046", "A185B2_C0R0B_s0", "A185B2_C0R0Bb_s0", "A185B2_V2TB_s0"]          # ADD185\'s run map: pseudo seeds 9042, 9043, three reserved, 9047, 9048, 9049 (same list as wua_b2.py)\nSLOTS = ["A186_V2E_s0", "A186_V2Eb_s0", "A186_V2F_s0", "A186_V2Fb_s0"]          # this card\'s run map: 9050-9053 (same list as wua_a186.py)\nORDER = list(SLOTS)')
f.rep('["A184_" + r for r in A184_RUNLIST] + SLOTS', '["A184_" + r for r in A184_RUNLIST] + SLOTS_B2 + SLOTS')
f.rep('[SEED("A185B2_" + r) for r in RUNLIST] == [9047, 9042, 9048, 9043, 9049]', '[SEED("A186_" + r) for r in RUNLIST] == [9050, 9051, 9052, 9053] and [SEED("A185B2_" + r) for r in ("C0R0B_s0", "C0R0Bb_s0", "V2DB_s0")] == [9047, 9048, 9042]')
f.rep('run = label[len("A185B2_"):]', 'run = label[len("A186_"):]')
f.cut("def beside():", "def worker(q):", '''def beside():
    """no beside read in this card: ADD185's own-probe readings and machine check are not part of ADD186 (controls and arms ran on one machine)"""
    log("BESIDE: none in this card")


''')
f.rep('open(f"{OUT}/A185B2_READS_DONE.txt", "w")', 'open(f"{OUT}/A186_READS_DONE.txt", "w")')
f.rep('log("A185B2_READS_DONE")', 'log("A186_READS_DONE")')
f.rep("log(\"b2 reads driver start pid\"", "log(\"a186 reads driver start pid\"")
f.rep("stop(f\"b2_cfg_export {run} rc {rc}\")", "stop(f\"a186_cfg_export {run} rc {rc}\")")
f.write()

# ---------------------------------------------------------------- report
open(os.path.join(HERE, "make_reads_a186.log"), "w").write("".join("%s | %s | %d\n" % x for x in LOG))
print("generated; replacements counted:", len(LOG))
