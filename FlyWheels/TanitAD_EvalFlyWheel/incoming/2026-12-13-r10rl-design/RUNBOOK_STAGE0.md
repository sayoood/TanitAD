# RUNBOOK: R10-RL stage 0 (the training-free probe) on Thor

Prep only. Nothing here was launched. Binding text: `PREREG_R10RL_DRAFT.md` sec. 3 (DRAFT, not sealed: the MM seals it before the go). Build state: `BUILD_REPORT.md`.
**Assert on markers and artifacts, never on an rc.** The sample is the registered navtrain selection sample (2,089 tokens, 30 logs). Navtest is never opened.

## 0. The go file
A live probe REFUSES (exit 10, marker `ZZREFUSE_no_go`) unless `--go-file` names an existing, non-empty file. **No script of this kit writes it.** The MM writes it with the PI's words, e.g. `/home/nvidia/r8ns/nt/GO_R10RL_STAGE0.txt`. `--dry` needs no go file and writes nothing.

## 1. Files to place on Thor
`stack/tanitad/rl/ddv2_refcv10.py`, `stack/scripts/r10rl_probe.py`, `r10rl_hold.py`, `r10rl_probe_read.py` into an export of the tip (8de223e7 + these). The three test files stay on the dev box (Thor has no pytest). Probe, hold script and reader need only numpy and torch; checked on the dev box with scipy, sklearn and pytest blocked at import. The reader also needs `taniteval/adapters/navsim_ci.py` (next to `stack/`, or `--taniteval-dir`).
Python: the roll kit's `$PY`. `PYTHONPATH=<export>/stack`.

## 2. Inputs (confirmed by the MM; NOT re-checked from the dev box)
| input | path |
|---|---|
| A1X-C checkpoint + config (`--ckpt`, `--config`; parameters: if R10-BEV is admitted, pass its pair) | `/home/nvidia/r8ns/nt/runs/nt-a1x-cont-s0/ckpt_ema_21837.pt`, `.../config.json` |
| sample tokens / inputs | `$N/NAVTRAIN_SAMPLE_TOKENS.json`, `$N/inputs/navtrain_sample_inputs.json.gz` (`$N` as in `2026-12-13-thor-sample-reads/RUNBOOK_THOR_SAMPLE.md`) |
| sample metric cache | `$N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample` |
| pool metric cache | `/home/nvidia/r8ns/navtrain_full/metric_cache_navtrain` (1,191 log folders) |
| labels | `/home/nvidia/r8ns/nt/labels/a1/` (per the MM); frame bank, logs root, road plane: `$SAMPLE_BANK`, `$SAMPLE_LOGS`, `$ROAD` of the roll kit |
| human 4 s plan per token | **no source exists yet** (card sec. 12 item 4). Without `--human-knots` the probe stores the pick as a stand-in and marks `human_present` false; the reader then says the bar rule was NOT applied and gives no R1 verdict. Build `{token: [[x,y] x 8]}` from the logs first |

## 3. Checks BEFORE the go (read-only, minutes)
1. `python r10rl_probe.py <args> --dry` prints `ZZR10RL_DRY ... plans_per_token=318` (sample) or `9` (pool) and writes nothing.
2. **Metric-cache coverage.** A live run refuses the WHOLE run (`ZZREFUSE_metric_cache_missing`, exit 11, before loading the model) if one token has no `metric_cache.pkl`. For the 2,089 sample tokens against the sample cache, a refusal costs seconds. For the 99,400-clip pool, 103,289 directories at depth 3 may not equal the tokens: draw the pool token list only from tokens that HAVE a cache (card sec. 12 item 3, still open).
3. **Pool frames (the largest open item).** L1's fit needs frozen features of up to 20,000 pool tokens, so it needs a pool inputs file and a frame bank for those tokens. The confirmed inputs cover the SAMPLE only. If no pool bank exists, L1 is NO VERDICT; P0, R1 and R2 still run.
4. RL-HOLD (needed: pool mode refuses without it, and the reader gives no L1 verdict): `python r10rl_hold.py --pool-logs <file of pool log names> --out-dir <dir>` writes `RL_HOLD_LOGS.txt` (100 logs, sorted by sha256 of the name) and `RL_HOLD_LOGS.sha256.txt`; refuses to overwrite. The MM seals the list before any run.

## 4. The runs (detached; a job over ~4 min is detached and the launching agent writes a HANDOFF.md and ends)
Common: `export TANITAD_R10_EVAL_RANK=blended`; the GPU lock as in `roll_scr.sh` (`x2x3_gpu_protocol`, `gpu_lock.acquire` -> `--gpu-lock-token`); `--device cuda`; one probe on the GPU at a time. The probe writes `part_<arm>_NNNN.npz` every 50 tokens (atomic) and resumes: relaunching skips tokens already in a part. It refuses to resume with another checkpoint, dose set, mode or hold list (`ZZREFUSE_resume_other_run`).

**A. Sample, two inference seeds (P0, R1, R2, L1's read set).** One run per arm, `R8_LEGAL` then `R8_LEGAL_s1` (the arm name is the seed):
`python stack/scripts/r10rl_probe.py --bridge-code $P/code --ckpt $CK --config $CFG --inputs $SAMPLE_INP --bank1 $SAMPLE_BANK --bank1-kind navtest --logs-root $SAMPLE_LOGS --road-plane $ROAD --tokens-file $N/NAVTRAIN_SAMPLE_TOKENS.json --metric-cache $N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample --arm R8_LEGAL --mode sample --chains on --doses D1,D2,D3 --human-knots $HUMAN --pdm-code-dir <navsim code> --label-workers 10 --device cuda --gpu-lock-token $TOK --go-file $GO --out $OUT/sample_s0`
P0 runs on the first 64 tokens of each arm (`--parity-n`); one differing bit aborts with `ZZR10RL_PARITY_FAIL`: a build defect, not a reading.

**B. Pool (L1's fit).** `--mode pool --chains off --hold-file RL_HOLD_LOGS.txt --tokens-file <pool tokens with a cache> --metric-cache /home/nvidia/r8ns/navtrain_full/metric_cache_navtrain --out $OUT/pool`, up to 20,000 tokens (the curve fits on 5,000, 10,000, 20,000). Pool mode refuses `--chains on`. Only if item 3 above is settled.
Markers: `ZZR10RL_PROGRESS n/N s/token` (every 25 tokens: re-price from the first one), `ZZR10RL_DONE arm= mode= n= wall_s=`.

## 5. Expected time (ESTIMATED from MEASURED rates; no probe smoke exists)
Sample, per token: forward **0.179 s** (MEASURED on Thor: 396.1 s per seed over 2,089 tokens) + chain re-drives, 3 doses x 96 chains x 2 steps (ESTIMATED 0.2 to 0.6 s; refcv7's 11.6 s for 58x as many chain-steps gives about 0.2 s) + labels for **318 plans** (9 moves + 20 candidate plans + 1 human + 3 x 96 chains; rate MEASURED: R10-SCR's labels took 2.0 s for 16 x 149 = 2,384 plans on 10 workers = 0.84 ms per plan -> 0.27 s).
= 0.65 to 1.05 s per token; x 2,089 x 2 seeds = **0.8 to 1.2 GPU-h** (A).
Pool, per token: forward 0.179 s + labels for 9 plans (0.008 s) = 0.19 s; x 20,000 = 3,800 s = **1.1 GPU-h** (B), plus frame-bank reads (not measured).
**Total about 2 to 2.5 GPU-h**, inside the card's "at most 3 Thor GPU-h". Reading is CPU only, minutes. If the first `ZZR10RL_PROGRESS` lines of A read above 1.5 s/token, stop and re-price.

## 6. Reading (CPU; numpy + torch)
`python stack/scripts/r10rl_probe_read.py --sample-s0 $OUT/sample_s0 --sample-s1 $OUT/sample_s1 --pool $OUT/pool --hold-file RL_HOLD_LOGS.txt --out $OUT/read.json`
Prints P0, R1, R2 per dose, L1 (ridge, boosted trees, network; Bonferroni 98.3 %; paired log-cluster bootstrap B 2,000, seed 0), the 5k/10k/20k curve, the controls (shuffled labels never pass; a planted true label is found), the log-overlap assertion (0), and ONE stage 0 outcome row of the card. A missing input gives NO VERDICT for that item; a sample with fewer than 2,089 tokens, or with different tokens at the two seeds, counts as missing. The reader writes no go file and takes no action.

## 7. After
Pull `part_*.npz`, `parity_*.jsonl`, `meta_*.json` md5-checked; the Thor dumps are the only copy until pulled and verified. Delete only banked copies, by literal path, logged (path, size).

## 8. UNVERIFIED (only Thor can show)
* P0 on the real A1X-C checkpoint with its real conditioning (dev-box parity: a tiny random refcv8-type build with the conditioning forced open).
* That `BridgeSource` (mirror of `run_bridge8.py:154-239` plus `refcv8_bridge.run_model8`) runs end to end: never executed (no GPU, no NAVSIM here). Tests use a synthetic source and a source-text check that the bridge forward is wrapped in the capture.
* The real `pdm` labeller: only the synthetic backend ran.
* The human-plan source; pool frames; pool metric-cache coverage; all seconds above.
