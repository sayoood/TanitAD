# VDAC-TRK navtest dump: rehearsal under the real interpreter, 2026-11-30 (MM)

**Why.** The chain's step 3 (navtest dump of the three heads) and step 3b (assemble, then `verify_nt.py`) had never run on real tokens with a real head. B23 left that to "the first real dump". The VAGT mint failure (`raw/2026-11-29-vagt/chain/MINT_FIX_20261130.md`) shows what an unrehearsed step costs. So the steps were run before the chain reaches them, about 15 h from now.

**Setup.** Script: `chain/rehearse_dump.sh`.
- Interpreter and code: `$PYD` (driverl-eval), the chain's own tip export and the dump environment from `run_vdt_chain.sh` lines 70-74.
- Planner: C1 f09949e2.
- Heads: the REAL s0 head `F:/vdactrk_run/train_s0/aux_drv.pt` (10,000 updates, ZG PASS 43/43), plus the launch gate's s1 and shuf SMOKE heads.
- Data: one log, the smallest in `plan/job_navtest.json`: `2021.05.25.17.54.41_veh-35_04967_05098`, 8 tokens.
- Device: CPU (`--device cpu --no-lock`, `CUDA_VISIBLE_DEVICES=-1`), because ENS1 shard 6 held the GPU.

| step | result (MEASURED, `rehearsal_20261130/`) |
|---|---|
| `vdt_dump.py` (no `--require-bit-identical`) | rc 0, records 8/8, misses 0, 275 s on CPU |
| CTRL-PLAN vs banked `stage2_p5c_c1.proposals.npz` / `trk_c1.npz` | pick **8/8** bit-equal; k_ship **8/8**; logits 0/8 bit-equal, max_abs_diff 0.0206; proposals 0/8, max_abs_diff 0.0025; s_plan max_abs_diff 0.0206 → `pass_bit_identical` false |
| `--verify-dir` | rc 4, as designed for a non-identical dump |
| `--assemble` with the real tracker parts | rc 0; token [8], s_plan [8,64,6], k_ship [8], dk_HT_{s0,s1,SHUF} [8,64] |
| `verify_nt.py` (N = 8) | `ZZNTVERIFY PASS`: keys, shapes, finite, unique |

**What this does NOT show.**
1. **GPU bit-identity.** On CPU the logits differ in the second decimal, so CTRL-PLAN's bit-for-bit bar can only be met on the GPU.
   - Precedent (INHERITED, LOOP_STATE 11-26 ~21:55Z, not re-verified): the SAFE-HEAD cache tool drove the same REFePlanner on the dev-box GPU over 60 navtest tokens, and its props and logits were bit-identical to `stage2_p5c_c1.proposals.npz`.
   - The dump's forward hook on `scene_proj` only keeps the output and never modifies it. The heads run after `planner.infer`, on a detached tap.
   - ESTIMATED: the GPU dump passes. If it does not, it stops on the FIRST log (`return 4`, line 531), minutes into the dump, not hours.
2. **A trap found by reading the code.** `vdt_dump.py` saves a log's npz and report BEFORE it returns 4, and a re-run skips any log whose npz exists.
   - So after a CTRL-PLAN failure, re-running the chain would skip the failed log without re-checking it.
   - Guard (MM read step, added to `confirm/HANDOFF.md`): after DUMP.DONE, run `vdt_dump.py --verify-dir F:/vdactrk_run/dump_nt` with the default refs. It must return rc 0 over all 136 logs before `vdt_read.py read`.
   - ⛔ Do not edit `run_vdt_chain.sh` while it runs: bash reads a script incrementally.
3. The real `--assemble` covers 136 logs and 12,146 tokens; `verify_nt.py` then checks N = 12,146.
