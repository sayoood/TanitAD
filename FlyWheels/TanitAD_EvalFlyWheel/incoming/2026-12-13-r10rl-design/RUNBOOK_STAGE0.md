# RUNBOOK: R10-RL stage 0 (the training-free probe) on Thor

Prep only. Nothing here was launched. Binding text: `PREREG_R10RL_DRAFT.md` sec. 3 (DRAFT, not sealed: the MM seals it before the go). Build state: `BUILD_REPORT.md`. The three inputs that were missing (human plan, pool inputs and frames, pool token list) are built by `stack/scripts/r10rl_inputs.py`; sources, sizes and what is not shown: `INPUTS_REPORT.md`.
**Assert on markers and artifacts, never on an rc.** The sample is the registered navtrain selection sample (2,089 tokens, 30 logs). Navtest is never opened.

## 0. The go file
A live probe REFUSES (exit 10, marker `ZZREFUSE_no_go`) unless `--go-file` names an existing, non-empty file. **No script of this kit writes it.** The MM writes it with the PI's words, e.g. `/home/nvidia/r8ns/nt/GO_R10RL_STAGE0.txt`. `--dry` needs no go file and writes nothing. Everything in sec. 3 (building the inputs) is CPU only and needs no go file, but Thor is training: run each step under `nice -n 19`, one at a time, and not while the dev-box commit or Thor memory is tight (the largest, step 4, holds ~2 to 3 GB).

## 1. Files to place on Thor
`stack/tanitad/rl/ddv2_refcv10.py`, `stack/scripts/r10rl_probe.py` (CHANGED: `--bank1-kind v2ep`), `r10rl_inputs.py` (NEW), `r10rl_hold.py`, `r10rl_probe_read.py` into an export of the commit that landed this runbook. The four test files stay on the dev box (Thor has no pytest). Probe, hold script, inputs script and reader need only numpy and torch (the frame source also torchvision's `decode_png`, as `nt_e1.py` used on Thor); checked on the dev box with scipy, sklearn and pytest blocked at import. The reader also needs `taniteval/adapters/navsim_ci.py` (next to `stack/`, or `--taniteval-dir`).
Python: the roll kit's `$PY`. `PYTHONPATH=<export>/stack`. Shorthands below: `P=<export>/stack/scripts`, `NT=/home/nvidia/r8ns/nt`, `NS=/home/nvidia/r8ns/navtrain` (sample inputs, sample logs; listed on Thor: `inputs/`, `navsim_logs/trainval` with 1,310 pickles, `NAVTRAIN_SAMPLE_TOKENS.json`), `X=$NT/r10rl_in` (new folder, about 0.3 GB at the end).

## 2. Inputs (confirmed by the MM; items marked MEASURED were listed read-only from the dev box on 2026-12-13)
| input | path |
|---|---|
| A1X-C checkpoint + config (`--ckpt`, `--config`; if R10-BEV is admitted, pass its pair) | `$NT/runs/nt-a1x-cont-s0/ckpt_ema_21837.pt`, `.../config.json` |
| sample tokens / inputs | `$NS/NAVTRAIN_SAMPLE_TOKENS.json`, `$NS/inputs/navtrain_sample_inputs.json.gz` (MEASURED 1,398,451 B, same size as the dev-box copy) |
| sample metric cache | `$N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample` (as the roll kit) |
| pool metric cache | `/home/nvidia/r8ns/navtrain_full/metric_cache_navtrain` (MEASURED: 1,193 entries) |
| **pool inputs (exist)** | `$NT/inputs/a1_inputs.json.gz` (99,824 records, 67,369,973 B, sha256 66eaaeb8...; INTERFACE.md sec. 1). Step 4 cuts the 20,000 asked records out of it |
| **pool frames (exist, read in place)** | `$NT/v2ep_a1/navtrain-<token>.v2ep.pt` (MEASURED: 99,401 files), `$NT/MANIFEST_A1.jsonl` (64,686,079 B, 99,400 rows), `$NT/RIGS_A1.json` (20,321 B). **No second frame bank**: a bank would be 20,000 x 1,277,952 B = 25.6 GB and Thor has 25 GB free |
| **human 4 to 6 s plan per sample token** | built in step 6 from the OpenScene log pickles `$NS/navsim_logs/trainval/<log>.pkl` with `navtrain_common` from `/home/nvidia/r8ns/code/navtrain` |
| labels | `/home/nvidia/r8ns/nt/labels/a1/` (per the MM); sample frame bank, logs root, road plane: `$SAMPLE_BANK`, `$SAMPLE_LOGS`, `$ROAD` of the roll kit |

## 3. Build the inputs, then check them BEFORE the go (read-only for the data; each step prints one `ZZR10RL_*` line)
**MM 2026-12-13: while Thor trains, steps 1 to 4 and 6 run on the DEV BOX** on pulled copies (manifest, inputs, the sample's 30 log pickles, and a `find` listing of the metric cache turned into `cache_index.json`); only their small outputs go to Thor, checked by sha256. Steps 5 and 7 need Thor's frames and run after the armed queue.
1. **Pool log names** (scans 103k cache folders; ESTIMATED 1 to 3 min; writes `$X/cache_index.json` ~5 MB for the next steps):
   `nice -n 19 $PY $P/r10rl_inputs.py pool --manifest $NT/MANIFEST_A1.jsonl --metric-cache /home/nvidia/r8ns/navtrain_full/metric_cache_navtrain --cache-index $X/cache_index.json --sample-tokens $NS/NAVTRAIN_SAMPLE_TOKENS.json --out-dir $X/pool`
   -> `ZZR10RL_POOL_LOGS n=<logs>` and `$X/pool/POOL_LOGS.txt` (logs with at least one cached token, minus every sample log). It never overwrites.
2. **RL-HOLD** (the MM seals it before any run; seconds): `$PY $P/r10rl_hold.py --pool-logs $X/pool/POOL_LOGS.txt --out-dir $X/hold` -> `ZZR10RL_HOLD n=100 sha256=...`.
3. **Pool token lists** (<1 min, reuses the cache index): the step 1 command again plus `--hold-file $X/hold/RL_HOLD_LOGS.txt`. Writes `POOL_TOKENS_5000.json`, `_10000.json`, `_20000.json` (nested prefixes in the reader's sha256 order) and `POOL_REPORT.json`, prints `ZZR10RL_POOL {...}`. **Read these numbers:** `n_no_metric_cache` (tokens without a cache: reported, never listed), `n_cache_log_disagrees`, `n_eligible`, `short` (must be `[]`; if not, the curve loses its 20,000 point and the MM decides). The reader gives the L1 verdict only with 5,000 / 10,000 / 20,000 rows that really exist.
4. **Pool inputs subset** (loads the 67 MB file: ESTIMATED 1 to 2 min, 2 to 3 GB RAM; output ~14 MB): `nice -n 19 $PY $P/r10rl_inputs.py subset-inputs --inputs $NT/inputs/a1_inputs.json.gz --tokens-file $X/pool/POOL_TOKENS_20000.json --out $X/pool/pool_inputs_20000.json.gz` -> `ZZR10RL_SUBSET n=20000 ...`.
5. **Frame source check** (200 tokens: PNG decode, three sha checks per frame; ESTIMATED 0.2 to 0.5 s each on Thor, prints the true rate): `$PY $P/r10rl_inputs.py bank-check --v2ep-dir $NT/v2ep_a1 --manifest $NT/MANIFEST_A1.jsonl --rigs $NT/RIGS_A1.json --tokens-file $X/pool/POOL_TOKENS_20000.json --n 200` -> `ZZR10RL_BANKCHECK n=200 s_per_token=... rigs=yes`. If it prints a rate above 0.5 s, raise `lookahead` / threads in `V2epBank` or stop and re-price: the decode runs in threads beside the GPU and is hidden only if 3 threads x (1 / rate) exceed 5 tokens/s.
6. **Human plan for the sample** (30 log pickles, 2,089 tokens; ESTIMATED 1 to 3 min): `$PY $P/r10rl_inputs.py human --inputs $NS/inputs/navtrain_sample_inputs.json.gz --tokens-file $NS/NAVTRAIN_SAMPLE_TOKENS.json --logs-root $NS/navsim_logs/trainval --navtrain-code /home/nvidia/r8ns/code/navtrain --out $X/human/sample_human_knots.json`
   -> `ZZR10RL_HUMAN n=2089 filled=<k> max_dev_m=<<=1e-3>` and `sample_human_knots.json.report.json`. **It refuses the whole file** (`ZZREFUSE_devkit_xcheck`) if any token's log knots at 0.5 to 4 s differ from the devkit's human pose by more than 1 mm: a wrong frame, shifted knot or reference point cannot get through. Expected from the 5,000-token dev-box run: max dev 1e-14 m, about 1.8 % of tokens with a filled 6 s tail, 0.3 % gap before 4 s. A missing log pickle refuses by name.
7. **Rig table equals the log-derived rig** (UNVERIFIED until this runs; needs the roll kit's bridge on the path, no GPU): for 3 tokens compare `RIGS_A1.json[rig_key]` with `RB7.R7.F4.rig_record(<frame>["cams"])` of the token's log frame (`run_bridge7.stage1_rigs`). If they differ in any field, drop `--v2ep-rigs` below (the probe then rebuilds the rigs from `--logs-root`, which must hold the pool's log pickles: `$NS/navsim_logs/trainval`).
8. `python $P/r10rl_probe.py <args> --dry` prints `ZZR10RL_DRY ... plans_per_token=318` (sample) or `9` (pool) and writes nothing.
9. **Control 10 (after run A, not before the go):** `$PY $P/r10rl_inputs.py check-human --dump $OUT/sample_s0` -> `ZZR10RL_HUMAN_CONTROL {"verdict": "PASS"|"FAIL"|"NO VERDICT", "share_nc1", "share_dac1", "share_both", ...}`; PASS needs NC = 1 and DAC = 1 jointly on at least 95 % of the distinct sample clips scored by the NAVSIM v1.1 labeller. Exit 1 on a fail. A FAIL stops the R1 reading (card control 10), it is not a verdict on the model.
Then the MM seals the hold list and the card; the go file follows.

## 4. The runs (detached; a job over ~4 min is detached and the launching agent writes a HANDOFF.md and ends)
Common: `export TANITAD_R10_EVAL_RANK=blended`; the GPU lock as in `roll_scr.sh` (`x2x3_gpu_protocol`, `gpu_lock.acquire` -> `--gpu-lock-token`); `--device cuda`; one probe on the GPU at a time. The probe writes `part_<arm>_NNNN.npz` every 50 tokens (atomic) and resumes: relaunching skips tokens already in a part. It refuses to resume with another checkpoint, dose set, mode or hold list (`ZZREFUSE_resume_other_run`).

**A. Sample, two inference seeds (P0, R1, R2, L1's read set).** One run per arm, `R8_LEGAL` then `R8_LEGAL_s1` (the arm name is the seed):
`python stack/scripts/r10rl_probe.py --bridge-code $P/code --ckpt $CK --config $CFG --inputs $SAMPLE_INP --bank1 $SAMPLE_BANK --bank1-kind navtest --logs-root $SAMPLE_LOGS --road-plane $ROAD --tokens-file $NS/NAVTRAIN_SAMPLE_TOKENS.json --metric-cache $N/nsexp/r8sel_navtrain/metric_cache_navtrain_sample --arm R8_LEGAL --mode sample --chains on --doses D1,D2,D3 --human-knots $X/human/sample_human_knots.json --pdm-code-dir <navsim code> --label-workers 10 --device cuda --gpu-lock-token $TOK --go-file $GO --out $OUT/sample_s0`
P0 runs on the first 64 tokens of each arm (`--parity-n`); one differing bit aborts with `ZZR10RL_PARITY_FAIL`: a build defect, not a reading. The sample keeps its own frame bank (`navtest` kind): its v2ep files do not exist (only 201 K1 files).

**B. Pool (L1's fit).** Three launches into ONE `--out`, each resuming the last and decoding only what is still open (the probe walks a tokens file in sorted-token order, so only whole lists are prefixes of each other): `POOL_TOKENS_5000.json`, then `_10000`, then `_20000`:
`python stack/scripts/r10rl_probe.py --bridge-code $P/code --ckpt $CK --config $CFG --inputs $X/pool/pool_inputs_20000.json.gz --bank1 $NT/v2ep_a1 --bank1-kind v2ep --v2ep-manifest $NT/MANIFEST_A1.jsonl --v2ep-rigs $NT/RIGS_A1.json --logs-root $NS/navsim_logs/trainval --road-plane $ROAD --tokens-file $X/pool/POOL_TOKENS_5000.json --metric-cache /home/nvidia/r8ns/navtrain_full/metric_cache_navtrain --arm R8_LEGAL --mode pool --chains off --hold-file $X/hold/RL_HOLD_LOGS.txt --pdm-code-dir <navsim code> --label-workers 10 --device cuda --gpu-lock-token $TOK --go-file $GO --out $OUT/pool`
The probe refuses a pool run whose tokens lack a cache (`ZZREFUSE_metric_cache_missing`, exit 11) and a v2ep run without `--v2ep-manifest` (exit 14); pool mode refuses `--chains on`. Markers: `ZZR10RL_PROGRESS n/N s/token` (every 25 tokens: re-price from the first one), `ZZR10RL_DONE arm= mode= n= wall_s=`.

## 5. Expected time and disk (ESTIMATED from MEASURED rates; no probe smoke exists)
Sample, per token: forward **0.179 s** (MEASURED on Thor: 396.1 s per seed over 2,089 tokens) + chain re-drives, 3 doses x 96 chains x 2 steps (ESTIMATED 0.2 to 0.6 s) + labels for **318 plans** (rate MEASURED: 0.84 ms per plan -> 0.27 s) = 0.65 to 1.05 s per token; x 2,089 x 2 seeds = **0.8 to 1.2 GPU-h** (A).
Pool, per token: forward 0.179 s + labels for 9 plans (0.008 s) + frame decode 0.16 s (MEASURED on the dev box by L7-NS-2; hidden by the decode threads if step 5 confirms the rate) = 0.19 s; x 20,000 = **1.1 GPU-h** (B).
**Total about 2 to 2.5 GPU-h**, inside the card's "at most 3 Thor GPU-h". If the first `ZZR10RL_PROGRESS` lines of A read above 1.5 s/token, or of B above 0.4 s/token, stop and re-price.
Steps 1 to 6 (CPU): about 10 to 15 minutes in total, ESTIMATED; step 4 is the longest.
**Disk on Thor (25 GB free):** new files ~0.3 GB in total (pool lists 3 x ~0.4 MB, cache index ~5 MB, inputs subset ~14 MB, human file < 1 MB, sample dumps ~35 MB, pool dump ~40 MB). Reads: 20.5 GB from `v2ep_a1` (no copy). Nothing is deleted by this kit; the files in `$X` are the only copies of the lists until banked (sec. 7).

## 6. Reading (CPU; numpy + torch)
`python stack/scripts/r10rl_probe_read.py --sample-s0 $OUT/sample_s0 --sample-s1 $OUT/sample_s1 --pool $OUT/pool --hold-file RL_HOLD_LOGS.txt --out $OUT/read.json`
Prints P0, R1, R2 per dose, L1 (ridge, boosted trees, network; Bonferroni 98.3 %; paired log-cluster bootstrap B 2,000, seed 0), the 5k/10k/20k curve, the controls (shuffled labels never pass; a planted true label is found), the log-overlap assertion (0), and ONE stage 0 outcome row of the card. A missing input gives NO VERDICT for that item; a sample with fewer than 2,089 tokens, or with different tokens at the two seeds, counts as missing. The reader writes no go file and takes no action.

## 7. After
Pull `part_*.npz`, `parity_*.jsonl`, `meta_*.json` md5-checked; also bank `$X/pool/POOL_TOKENS_*.json`, `POOL_REPORT.json`, `$X/hold/*`, `$X/human/*` (the token lists stay on Thor / in the register, never in a report). The Thor dumps are the only copy until pulled and verified. Delete only banked copies, by literal path, logged (path, size).

## 8. UNVERIFIED (only Thor can show)
* P0 on the real A1X-C checkpoint with its real conditioning (dev-box parity: a tiny random refcv8-type build with the conditioning forced open).
* That `BridgeSource` (mirror of `run_bridge8.py:154-239` plus `refcv8_bridge.run_model8`) runs end to end: never executed (no GPU, no NAVSIM here). Tests use a synthetic source, and a stub-bridge test of the new frame source (frames and rig reach `pack_rows` and `hires_lift_for_rig`).
* The real `pdm` labeller: only the synthetic backend ran. Control 10 (sec. 3 step 9) is the first real scoring of the human plan.
* `V2epBank` on Thor: torchvision decode, its rate (step 5), and that `RIGS_A1.json` equals the log-derived rig (step 7).
* The pool metric-cache coverage (step 3 prints it); that the 30 sample logs are among the 1,310 pickles of `$NS/navsim_logs/trainval` (step 6 refuses by name if not).
