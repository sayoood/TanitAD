# READ_L2B: the L2B read build (H-ST-L2B-1), CPU, built 2026-12-08

Card: `next_recov/l2/PREREG_L2_B.md` (frozen, sha256 6244b05c...) as amended by `PREREG_L2_B_AM1.md` (sha256 0563778e...). Port of `next_recov/dose/` (the T9 read) with L2B in the T9 slot. No rollout, training, GPU lock, commit or push was run here; the L2B checkpoints did not exist at build time. Nothing is staged in git (rule 1 of the brief: the F: deep-bank reads are banked by the MM's own lander).

## Read tree (item 1 of the brief; MEASURED, `READ_TREE_L2B.json`, `treecmp.py`, `imports_probe.py`)
* The wrapper (`lever3/read/inputs/build/v8f_t1_eval_reader_rule_rzgfhq.py`) imports the pinned tool `v8f_t1_eval.py` (sha 61e140ed) from `--tree`; the tool imports `tanitad.models.v8f_mini` from the same tree.
* The read tree's `v8f_mini.py` (sha256 388f453a...) equals `C:/Users/Admin/deepbank/tree_recov/.../v8f_mini.py` byte for byte. `tree_l2b`'s differs (976803ae..., the along head).
* Of the 28 tree modules the wrapper chain loads (imports_probe.py), exactly one differs between the read tree and `tree_l2b`: `v8f_mini.py`. The other files that differ between the two trees (trainer, dagger bank, tests) are not imported by the chain.
* Built: `deepbank/read_tree_l2b` = copy of the read tree (3,407 files) with ONLY `stack/tanitad/models/v8f_mini.py` replaced by `tree_l2b`'s; verified file by file (sha256): one file differs, none added or missing.

## Files (all in `next_recov/l2b/`)
| file | does |
|---|---|
| `run_l2b_read.py` / `run_l2b_read.cmd` | detached driver (the MM launches). Argv diff, C1, T6's 4 blind rollouts, wait (poll 60 s, cap 72 h) for `lever3/runs/L2B_s0` and `L2B_s1` `ARM_DONE` + `train/ckpt_last.pt`, argv diff, 4 L2B primary rollouts (aged first), 4 L2B blind rollouts, 2 replays, engine, read. One heavy job at a time, memory gate of `read7/r7_gate.py` (START 11 GiB two readings 60 s apart, own-tree kill guard 1.0 GiB; both are driver arguments). Records `L2B_SEQ.json`, `L2B.done`, `run_l2b_read.rc`. A relaunch skips finished steps. |
| `l2b_roll.py` | argv builders and the argv rule: primary (lever 3 renderer, `--tree` read_tree_l2b), C1 (T6_s0 banked argv + `--max-windows 64`), blind (the arm's primary argv with exactly one flag value changed). `ARGV_DIFF.json`: 13 of 13 pass, MEASURED now. |
| `l2b_engine.py` | `dose_engine.py` with T9 -> L2B (a test pins this). Four families L2B - T6 aged and fresh, STRATEGIC in full. |
| `l2b_read.py` | PREREG_L2_B + AM1: `D_B`, names B-LOWERS / B-NO-EFFECT / B-RAISES / UNRESOLVED / BLOCKED, blind reads `D_B^cam`, `D_B^off`, `S_X`, wording rule, controls P0 and C1-C4, route read, beta on dv*t_k, cross-track delta, fresh guard. Writes `RESULT_L2B.json`; rc 2 = a control failed. |
| `build_read_tree.py`, `treecmp.py`, `imports_probe.py` | read tree build and its evidence. |
| `test_l2b_read.py`, `run_l2b_mutants.py` | whole-file CPU tests; mutants of the read port. |

## What differs from the dose read (every change)
1. Arm L2B for T9; control T6 banked dumps (`deepbank/read/out/t1`) and replay records (`next_recov/replay/REC_T6_s*.npz`). No C5, no trainfit, no label.
2. New rollouts run under `read_tree_l2b`; the argv rule is T6's banked argv with the checkpoint, tag, out / log / dump paths and `--tree` allowed to differ.
3. Blind rollouts (AM1), aged P30, both arms, both seeds: `--scene logged` -> `frozen` (camera) and `--limit causal` -> `off` (band); T6's four use T6's banked argv with `--tree` swapped. The pinned tool takes both modes (`SCENE_MODES`, `LIMIT_MODES`), and the wrapper passes them through, so no blind read is BLOCKED by the tool.
4. **Blind rollouts also write a record.** Under a blind mode the wrapper's PRE-ROLL runs under that mode too (it copies the rollout's scene / limit arguments), so the own pose at the aged state differs from the primary run's. The own-pose reference track of the along / cross read must come from the blind run's own record. A blind run therefore goes through `next_recov/offset_replay.py` (the same wrapper and argv, plus the record): one run gives the dump and the record, no extra replay. The brief's "2 replays" are the primary L2B ones, unchanged.
5. `D_B^X` pairs the blind aged run with the arm's PRIMARY fresh run for the `F_along` term (blind runs are aged only); the aged term and the reference are the blind run's own. This is a reading of "the primary's statistic under mode X"; stated here because the prereg does not spell it out.
6. `S_X = 1 - D_B^X / D_B` with its interval from one episode-draw matrix over the union of the episodes (rng 0, B 2000): resample b of `D_B^X` over resample b of `D_B`. Resamples with `|D_B|` below 1e-9 are counted (`n_unstable`) and left out of the percentile. With the same episode universe the shared-draw intervals of `D_B` and `D_X` equal `statepart.boot_mean` (tested).
7. Wording (AM1 clause 3) in `l2b_read.wording()`; for a B-LOWERS it always states that the head was TRAINED with the logged (future-derived) band and route as inputs (PI 2026-10-27) and that the primary reads a causal band and a dead-reckoned route. The prereg's clause "if D_B^band keeps a separated gain ... survives a causal band" is kept only as information about `D_B^off` ("a separated gain remains with the band zeroed"); AM1 replaced the band clause and does not restate it. **MM: confirm or drop that sentence.**
8. Controls (any failing = BLOCKED, rc 2): P0 the two prereg files carry their frozen sha256 (an integrity pin added here); C1 `c1_compare` recomputed from the dumps (exact equality of g, v0, cl, ol, fl, ha0, eid for the 64 windows, found in the banked dump by (clip_index, ws); max_abs_diff and exactly-equal count recorded); C2 `along_head_probe` numbers recomputed (identity_max_abs == 0.0, bias_x_err <= 1e-4, loss_grad_last_layer > 0, control_y_head_grad == 0.0, control_prior_grad == 0.0; the record's `pass` is never used; booleans and NaN refused); C3 `along_head.2.weight` non-zero, every `along_head.*` parameter has optimiser state (the index -> name map is rebuilt from the built model the way the trainer's optimiser groups were, and refused unless group sizes and stored state shapes agree), strict load into read_tree_l2b; C4 window keys of every primary rollout equal T6's (blind keys reported; a blind mismatch makes that blind read BLOCKED).
9. Beside: replay fidelity per aged run is reported (not a control). The trained head's dv_hat is NOT read: the replay record has no such field.
10. C2 selfcheck path: `runs/L2B_sK/selfcheck/selfcheck.json`, else `gpu_smoke/**/selfcheck.json`, else `train/selfcheck.json` (kit10 had not written one at build time; `--runs DIR` overrides).

## Tested (MEASURED, this session; `pytest_run.log`, `MUTANTS_RESULT_L2B.txt`)
See the hand-back for the counts. Real-data checks: C1's comparator on T6_s0's banked dump (64 evenly spaced windows written to a scratch folder: pass, 64 of 64 exactly equal; a 1e-9 change, a wrong count, T6_s1's dump, an absent folder and a NaN each fail); C4 and `seed_block_x` equal `statepart2.seed_block2` on T6's real data; C3's index map verified on T6_s0's real checkpoint (with another head prefix); C2 reads a real selfcheck (T6_s0's) without the probe as failing.

## NOT run (needs the arms or the CPU time)
* **C1 itself** (a rollout, read_tree_l2b + T6_s0 checkpoint, 64 windows): free commit was below 10 GiB on this machine; left to the driver. RISK: the 64-window run batches windows differently from the banked 1,271-window run; if CPU float results depend on batch composition, C1 reads NOT equal by float noise. `C1_L2B.json` then carries the max_abs_diff per array and the exactly-equal count, so the MM can tell noise from a different model; the control is as frozen (bit for bit).
* All L2B and blind rollouts, replays, the engine (`l2b_engine.py --dry` only), `l2b_read.py` end to end (it needs the dumps). The engine port is UNVERIFIED on L2B names beyond the dry listing.
* The engine stages junctions (`work/stage`) at run time, as the dose engine did; none was created here.

## Launch (the MM launches; not launched here)
`python F:/TanitAD-scratch/rollhist/deepbank/kit7/launch_wmi.py F:\TanitAD-scratch\rollhist\deepbank\next_recov\l2b\run_l2b_read.cmd` (use the `launch_wmi.py` of kit9 or kit10 if kit7's is not the current one). It can start before the arms exist: it does C1 and T6's blind rollouts, then waits. Results: `RESULT_L2B.json` (name, controls, blind_reads, wording, fresh_guard), `C1_L2B.json`, `L2B_SEQ.json`, `L2B.done`.

## Limits
A separated CI answers the episode question only (H-ESTIM-SEED-1). The committed meaning table is copied into `RESULT_L2B.json` and applied by the MM.
