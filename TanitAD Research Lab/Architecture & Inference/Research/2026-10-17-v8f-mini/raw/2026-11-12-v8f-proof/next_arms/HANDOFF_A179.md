# HANDOFF A179 (card ADD179 ACTCONS-CAL), written 2026-12-07 ~22:35Z by the coordinator

## State
* Card `PREREG_V8F_PROOF_ADD179.md` frozen (sha256 506a5e94…) before any probe file; row 260 (reader ceiling ~0.17) + card in hold 189.
* Probes `actcons179/probe/PROBE179_RH_{s0,s0_N3,s1,s2}.pt` (dev box + pod `a179/probe/`), shas and W in `CALIB179.json` / `next_arms/a179code/PROBES_ADD179.json`. Not on git (re-creatable: `fit_probe.py --base 2` then `calib179.py`).
* Chain `a179_chain.py` launched detached on the pod 2026-12-07T22:16:10Z (pid in `/workspace/v8proof/run_a179/chain.pid`); render equal to `dry_add179` (empty diff). Order: selfchecks (5, CPU) → smoke C1P_s0 60 steps → C1P_s0, NEG3_s0, C1P_s1, C0R0_s2, C1P_s2. STOP at 7,320 GPU-s realised + projected. Shares the GPU lock with ADD176 AM3 (blocks interleave).
* Watcher: `bash F:/TanitAD-scratch/v8proof/next_arms/watch_a179.sh` (one EVENT line; `--skip-smoke` for the second watch).
* RH_s2 base shipped to pod `rh/RH_s2/ckpt_last.pt` (sha 0ba5d78e…).

## Next steps
1. On SMOKE_DONE: read `run_a179/smoke/C1P_s0/SMOKE_PACE.json`; re-arm the watcher with `--skip-smoke`.
2. On STOP: read `run_a179/STOP.txt`, fix, delete STOP.txt, relaunch: `cd /workspace/v8proof && (nohup setsid ./venv/bin/python -P /workspace/v8proof/a179/code/a179_chain.py >> /workspace/v8proof/a179/chain_stdout.log 2>&1 < /dev/null &)`.
3. On DONE: pull the 5 checkpoints (pattern `next_arms/pull_a157.sh`), bank on the private Hub bank under `actcons_cal/<RUN>/` (HF_HUB_DISABLE_XET=1), then reads with ADD157's stack (`HANDOFF_A157_READS.md`): pseudo seeds 9029-9033 in run order; A3/A4 on the dev box; families on box 2 (pairs C1P_s<b> − C0R0_s<b>, NEG3_s0 − C0R0_s0; C0R0_s0/s1 and C0R0b_s0 reused from `C:/Users/Admin/v8proof_reads_a157` — KEEP that folder until ADD179 is assembled); reader ceiling per extraction with `reader_ceiling_a4.py`'s computation on the arm extraction (needs an `--ext` path option: add it in a copy, the landed file is not edited).
4. Assemble against card section 5 (bars 1-5, names ACTCONS-CAL-*), rows 261-262, hold 190.

## Numbering
Next free: ADD180 / row 263 / hold 191 (hold 190 reserved for ADD179's result rows 261-262).

## 2026-12-08T01:50Z event: SMOKE_DONE
- Smoke pace 0.186 s/step, startup 247 s, about 805 s per run. Projection for all 5 runs is 1.19 GPU-h against the 2.03 GPU-h stop. Smoke cost 260 GPU-s.
- The smoke started about 3.5 h after the 22:16Z launch, most likely because it waited on the shared GPU lock behind ADD176 AM3. Later runs can wait the same way.
- Run C1P_s0 started at 01:47:09Z. Watcher re-armed with --skip-smoke (task biocyclo7).
- Next event: DONE, STOP or DEAD, then follow the DONE steps above.

## 2026-12-08T04:09Z event: DONE
- All 5 runs done: C1P_s0 920, NEG3_s0 940, C1P_s1 900, C0R0_s2 820, C1P_s2 900 GPU-s, plus smoke 260. Total 4,740 GPU-s of the 7,320 line.
- Pull + bank: `next_arms/pull_a179.sh` (from pull_a157.sh; HF prefix actcons_cal/<RUN>), log `next_arms/pull_a179.log`, running in the background.
- Reads stack: a Sonnet build agent is writing the *_a179* copies of ADD157's stack, plus a reader-ceiling per extraction and the assembler, and launches them if the pull log ends in PULL_BANK_DONE. Its handoff will be `next_arms/HANDOFF_A179_READS.md`.
- Pull+bank PULL_BANK_DONE (40 files, hub-verified).
