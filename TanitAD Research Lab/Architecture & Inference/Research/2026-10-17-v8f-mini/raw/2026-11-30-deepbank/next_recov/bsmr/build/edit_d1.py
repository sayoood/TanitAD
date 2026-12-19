"""edit_d1.py -- hand edit of run_bsm_read.py: docstring, the frozen sha, per-step free-commit floors (measured peak + 6 GiB), the codecarry / key replays and the g_head read (secondary 2), the headfit arms (BSM only; BS and BS4 files are read in place)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed  # noqa: E402

P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/run_bsm_read.py"
SHA = "8d24c57c06650a5724f262bca35fca5575d417220282527b91c17d1d8187417f"

DOC = '''"""run_bsm_read.py -- the PREREG_L2_BSM read sequence, unattended, memory-gated (read7/r7_gate.py: two readings of free commit >= the step's floor 60 s apart, own-tree kill below KILL GiB), CPU only.  Port of run_bs4_read.py.
  0. P0: the sha256 of PREREG_L2_BSM.md AND of the two base files (PREREG_L2_BS.md da9f8c0d..., PREREG_L2_BS_AM1.md 22fa0c27...) each equals its own .sha256 file and its frozen value (else STOP_P0).   1. argv precondition: bsm_roll.py --diff all_pass.
  2. NO BSM DATA NEEDED: C1 = control identity (bs/t9r_manifest.py check rc 0 AND BS's block EQUAL (mm_bs/bs_block_manifest.py check) AND D_T9r against T6's banked dumps reproduces the B-hd read's C1_T9R.json to 4 decimals;
     bsm_read.py --c1-only -> C1_BSM.json).  T9r is REUSED in place (next_recov/bhd/out/t1, next_recov/bhd/replay): NO T9r rollout or replay step exists in this driver.  A failed C1 stops the sequence (every name would read BLOCKED).
  3. WAIT (polls every 60 s, by this script; cap 72 h) until C:/Users/Admin/lever3/runs/BSM_s0/ARM_DONE, BSM_s1/ARM_DONE (and their train/ckpt_last.pt) exist AND C:/Users/Admin/deepbank/bsm_chain.rc reads `RC 0`.  A chain rc that
     reads anything else stops the sequence at once.  No BSM step starts before.
  4. argv diff again, 5. the 4 BSM rollouts (aged first; tags I10BSM_RR50E1P30_sK and I10BSM_RR50E1_sK), 6. the 2 replays of the aged BSM runs -> replay/REC_BSM_sK.npz, 7. dvhat_replay.py on each BSM aged argv (--max-windows 20) -> diag/DVHAT_BSM_sK.json
     (beside), 7a. SECONDARY 2: codecarry/codecarry.py on each BSM aged argv (the OWN condition and the label conditions) and the key replay (offset_replay_resume.py --key, C0 of codecarry_read), then bsm_codecarry.py read ->
     RESULT_CODECARRY_BSM.json (a failure is recorded, the head name reads NOT-READ and the primary is not blocked), 7b. headfit.py on each BSM arm (own-code and teacher-forced rows apart; the BS and BS4 files of next_recov/bs4r are read in place),
     7c. the BS block check (mm_bs/bs_block_manifest.py check -> BS_BLOCK_CHECK.json; the BSM - BS reads only on EQUAL), 8. bsm_engine.py (BESIDE: BSM - T9r always; BSM - BS only on EQUAL), 9. bsm_read.py -> RESULT_BSM.json,
     10. only when the name is M-CLEARS: the 8 blind rollouts (BSM and T9r x cam / off x seeds), then bsm_read.py again.
One heavy job at a time.  Every CPU step starts only when free commit >= its measured peak + 6 GiB (STEP_PEAK_GIB; `--start-gib` overrides every floor).  F: must have >= 2 GiB free before each rollout (else STOP_F_DISK_LOW, a named marker).
Records: BSM_SEQ.json (steps; a relaunch APPENDS and never overwrites the history), BSM.done (one line, also on failure; a relaunch moves a failed one aside to BSM.done.<utc>), run_bsm_read.rc (written by run_bsm_read.cmd).
A relaunch skips every step whose T1_DONE / record already exists.
usage: python -I run_bsm_read.py [--start-gib GIB] [--kill-gib 1.0] [--wait-arm-s 259200] [--wait-mem-s 172800] [--poll-s 60] [--runs DIR] [--rec-dir DIR] [--out-root DIR] [--chain-rc FILE]"""
'''
s = ed.read(P)
i, j = s.index('"""run_bsm_read.py'), s.index("import os as _os")
ed.write(P, s[:i] + DOC + s[j:])

ed.sub(P, 'PREREG_SHA = "56b77cac325b22361678737acac7e4d935506a98c86a7ec682af9c425a1d16da"', 'PREREG_SHA = "%s"' % SHA)
ed.sub(P, 'HEADFIT_ARMS = ["BS_s0", "BS_s1", "BSM_s0", "BSM_s1"]\n', 'HEADFIT_ARMS = ["BSM_s0", "BSM_s1"]                  # the BS and BS4 head fits exist in next_recov/bs4r (HEADFIT_BS_sK.json, HEADFIT_BS4_sK.json) and are read in place\n')
ed.sub(P, 'F_FLOOR_GIB = 2.0\n', '''F_FLOOR_GIB = 2.0
MARGIN_GIB = 6.0                                    # a step starts only with its measured peak + this much free commit
STEP_PEAK_GIB = {"roll": 6.6,                       # MEASURED (upper bound: start free - min free of the rollouts in bs4r/BS4_SEQ.json, other jobs included)
                 "replay": 4.1, "dvhat": 4.1,       # MEASURED: the offset replay's own peak, 4.1 GiB (run_dvkey.py / run_codecarry.py comments); dvhat is the same code path (UNVERIFIED for its own run)
                 "codecarry": 4.1, "key": 4.1,      # the same replay path plus read-only extra forwards / the key rows (UNVERIFIED for the extra forwards)
                 "headfit": 7.0,                    # ~7 GB commit (bs4r/HANDOFF_READ_BS4.md, MEASURED on BS4)
                 "engine": 7.0, "read": 7.0}        # ESTIMATED (the bs4r driver started both at 8.5 GiB free; no own peak was recorded)
CC_DIR = NR + "/codecarry"
CC_OUT = HERE + "/codecarry_out"
''')
ed.sub(P, '    ap.add_argument("--start-gib", type=float, default=11.0)\n', '    ap.add_argument("--start-gib", type=float, default=None, help="override of every step\'s floor; default: STEP_PEAK_GIB[step] + MARGIN_GIB")\n')

# the floors
ed.sub(P, '    env_run = dict(os.environ, CUDA_VISIBLE_DEVICES="-1"', '    def floor(kind):\n        return a.start_gib if a.start_gib is not None else STEP_PEAK_GIB[kind] + MARGIN_GIB\n\n    env_run = dict(os.environ, CUDA_VISIBLE_DEVICES="-1"')
ed.sub(P, '            r = run(step, cmd, lf, a.start_gib, guard=True, env=env, cwd=cwd)', '            r = run(step, cmd, lf, floor("roll"), guard=True, env=env, cwd=cwd)')
ed.sub(P, 'HERE + f"/blind_{nm}_s{k}.log", a.start_gib, guard=True, env=env_run, cwd=NR)', 'HERE + f"/blind_{nm}_s{k}.log", floor("roll"), guard=True, env=env_run, cwd=NR)')
ed.sub(P, 'recf], lf, a.start_gib, mem=True, env=env_rep, cwd=NR)', 'recf], lf, floor("replay"), mem=True, env=env_rep, cwd=NR)')
ed.sub(P, 'HERE + f"/dvhat_{arm}.log", a.start_gib, guard=True, mem=True, env=env_run, cwd=NR)', 'HERE + f"/dvhat_{arm}.log", floor("dvhat"), guard=True, mem=True, env=env_run, cwd=NR)')
ed.sub(P, 'HERE + f"/headfit_{arm}.log", a.start_gib, guard=True, mem=True, env=env_run, cwd=NR)', 'HERE + f"/headfit_{arm}.log", floor("headfit"), guard=True, mem=True, env=env_run, cwd=NR)')
ed.sub(P, 'HERE + "/bsm_engine.py"], lf, a.start_gib, guard=True, mem=True, env=dict(env_run))', 'HERE + "/bsm_engine.py"], lf, floor("engine"), guard=True, mem=True, env=dict(env_run))')
ed.sub(P, 'HERE + "/bsm_read.py"], lf, a.start_gib, guard=True, mem=True, env=dict(env_run))', 'HERE + "/bsm_read.py"], lf, floor("read"), guard=True, mem=True, env=dict(env_run))')

# the head-fit comment (BS files are read in place)
ed.sub(P, '    # ---- 7b. the head fit on training rows (beside, never blocks), 7c. the B-s block check (beside gate)\n', '''    # ---- 7a. SECONDARY 2: codecarry.py (OWN condition) and the key replay on each BSM aged argv, then bsm_codecarry.py read (never blocks the primary)
    os.makedirs(CC_OUT, exist_ok=True)
    env_cc = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", TMP=HERE + "/tmp", TEMP=HERE + "/tmp")
    for arm in ARMS:
        kind, k = arm.split("_s")
        argvf = f"{a.out_root}/I10{kind}_{FORM['aged']}_s{k}/argv.txt"
        for step, floor_kind, final, make in (("codecarry", "codecarry", f"{CC_OUT}/{arm}_code.npz", lambda o, f: [PY, "-I", CC_DIR + "/codecarry.py", argvf, o, f"{CC_OUT}/{arm}.npz"]),
                                              ("key", "key", f"{CC_OUT}/KEY_{arm}_key.npz", lambda o, f: [PY, "-I", NR + "/offset_replay_resume.py", argvf, o, f"{CC_OUT}/KEY_{arm}.npz", "--key"])):
            if os.path.isfile(final):
                rec["steps"].append({"step": f"{step}_{arm}", "skipped": "output exists"})
                dump()
                continue
            outd = f"{CC_OUT}/out_{step}_{arm}"
            r = run(f"{step}_{arm}", make(outd, final), HERE + f"/{step}_{arm}.log", floor(floor_kind), guard=True, mem=True, env=env_cc, cwd=NR)
            rec["steps"].append({"step": f"{step}_{arm}", "rc": r["rc"], "wall_s": r["wall_s"], "pass": r["rc"] == 0 and os.path.isfile(final), "note": "SECONDARY 2 only; a failure never blocks the primary"})
            dump()
            if os.path.isdir(outd):
                assert outd == f"{CC_OUT}/out_{step}_{arm}"
                n = sum(os.path.getsize(os.path.join(rr, f)) for rr, _, fs in os.walk(outd) for f in fs)
                shutil.rmtree(outd)
                open(DELLOG, "a", encoding="utf-8").write(f"{G.now()}  {outd}  {n} B  (own {step} replay output; {os.path.basename(final)} is kept; re-creatable by run_bsm_read.py)\\n")
    r = run("codecarry_read", [PY, "-I", HERE + "/bsm_codecarry.py", "read"], HERE + "/codecarry_read.log", 0, env=env_cc, cwd=NR)
    rec["steps"].append({"step": "codecarry_read", "rc": r["rc"], "wall_s": r["wall_s"], "pass": r["rc"] == 0, "note": "SECONDARY 2: RESULT_CODECARRY_BSM.json; a failure reads head_name NOT-READ and never blocks the primary"})
    dump()
    # ---- 7b. the head fit on training rows (beside, never blocks; the BS and BS4 fits are read in place from bs4r), 7c. the BS block check (beside gate)
''')
print("edit_d1 done")
