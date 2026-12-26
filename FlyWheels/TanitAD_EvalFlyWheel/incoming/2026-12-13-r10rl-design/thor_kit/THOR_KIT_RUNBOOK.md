# R10-RL Thor kit (B5): runbook

Built and dry-run on the dev box only. Nothing here has run on Thor. Every Thor step needs a go file that the Master Mind writes with the PI's go for that step; the kit never writes one, never mints on its own, never fires. Times are ESTIMATED (plan sec. 5 / LITERALS), not measured.

Files (all LF): `r10rl_prelaunch.sh`, `r10rl_fill.py`, `r10rl_ktrl.py`, `r10rl_zero_smoke.py`, `r10rl_row9_knots.py`. Tests: `stack/tests/test_r10rl_thor_kit.py` (54), `stack/tests/test_r10rl_row9_knots.py` (12). They live in `stack/scripts/` (MM 2026-12-16: moved there from this folder so they ship in the launch tree; the shell script finds the tools beside itself).

Inputs by environment: `R10RL_IN_INIT, _POOL, _HOLD, _HUMAN, _ROW9, _PROBE_TOKENS, _PROBE_CODE, _METRIC_CACHE, _PDM_CODE_DIR`, `R10RL_BRIDGE_CONFIG`, `R7CODE` (dir with `gpu_lock.py`). Hashes are computed, never typed. There is no `R10RL_IN_ROW9_KNOTS`: the knots are made by stage 3 and the later fills take that file.

| # | stage | what it does | writes (under `<out-root>/r10rl_kit/<commit12>/`) | time | PI go |
|---|---|---|---|---|---|
| 1 | `fill` | verifies and hashes every named input (20 markers: 8 files + 3 dirs + 7 hashes + 2 halts); the base dump and the row-9 knots do not exist yet and stay open | `fills_pre.json` | ~1 min, CPU | yes (any Thor step) |
| 2 | `basedump` | A1X-C base dump of the 1,000 probe tokens (`r10rl_inrun_probe.py base-dump`), GPU lock | `base/probe_base.npz` | 20-40 min | yes |
| 3 | `row9knots` | A1X-C's DEPLOYED PICK knots on the 410 row-9 clips (LITERALS rows 9 / 15), by `r10rl_row9_knots.py run`: the base dump's own subprocess, sidecar argv, scene seed and checkpoint, on the row-9 list (read by sha256, count 410); GPU lock. Refuses a list sha or count that is not row 9's, a missing or extra clip, a NaN, a pick that is not the fan's own, an existing output | `row9/row9_knots.json` (the file `--r10-rl-row9-knots` reads), `row9/row9_knots_record.json` (n, list / knots sha256, checkpoint md5, commit), `row9/work/` | 8-16 min (ESTIMATED: the base dump's 20-40 min for 1,000 tokens, scaled to 410; the fan scoring is the cost, the knots need none of its labels) | yes |
| 4 | `fillsmoke` | the smoke argv: lr 0.0, steps 40, disarm halts, own `--out` | `smoke/argv.smoke.json`, `smoke/fills_smoke.json` | seconds | yes |
| 5 | `ktrl` | picks 64 pool tokens (smallest sha256), KT-RL batch 1 and 16 + 3 RED arms | `ktrl/ktrl_tokens.json`, `ktrl/ktrl_record.json` | ~10 min | yes |
| 6 | `smoke` | 40 updates at lr 0, asserts gen bit-identity, derives K1 / K2 | `smoke/k12_record.json` | ~16 min + build | yes (trainer run) |
| - | STOP | the Master Mind writes `_R10RL_HALT` (the two literals) and `_R10RL_KTRL_SHA256` (sha256 of `ktrl_record.json`) into `launch_gate.py`, runs every `test_launch_gate*.py`, lands, ships the new tree | | | MM / PI |
| 7 | `fillfinal` | the argv to bind; refuses unless the shipped `launch_gate.py` pins equal the two records | `final/nt-r10rl-s0.argv.json`, `final/fills_final.json` | seconds | yes |
| 8 | `gate` | G-LIVE + mint (`launch_gate.py run --profile r10rl`); needs `--gate-go-file` | `gate/` | 30-60 min | separate go for the mint |

`all` = stages 1-6 (fill, basedump, row9knots, fillsmoke, ktrl, smoke). `--dry-run` prints every command, takes no lock, runs no Python.

Open pins this kit closes: R10RL-K12 (record 5), R10RL-KTRL (record 4). R10RL-PREREG and R10RL-COST stay with the MM and the PI.

KT-RL tolerance (stated before any data; from plan sec. 1.4): batch 1 with the scene seed, every input and output bit-identical (max abs deviation exactly 0.0, 64 tokens). Batch 16: inputs bit-identical per item; outputs recorded, not barred (start noise is drawn per batch, so they differ by design). PASS needs the three arms RED (`no_legal`, `train_mode`, `nav_swap`).

K1 / K2 (LITERALS rows 5a, 5b): K1 = 3 x max pre-clip grad norm over the 40 updates; K2 = max(3 x max out-of-box share, 0.02); both rounded up at 9 significant digits. K3-UNARMED at update 40 is expected at lr 0 and is the only halt the smoke may end with.

Unverified on Thor (ordered by risk): (a) `r10rl_ktrl.py run` swaps `refcv10_rl_data.launch` and calls `refc_v3_train.main(argv)`; the real trainer, `BridgeSource` and the pool-token coverage of the probe sidecar's `--inputs` and `--bank1` have never met it. (b) The bridge side shares the sidecar argv of the in-run probe, so a token missing from its bank stops the run. (c) The `gate` command lists only the flags every profile needs; any r10rl-specific evidence flag is the coordinator's to add. (d) The row-9 knots builder (stage 3) has run only on the tiny rig with the synthetic labeller: the real bridge, the 410-clip list on Thor (sha256 `750b01b4...`, refused otherwise) and the NAVSIM labeller have not met it. It reads the pick from the probe's `feat_plan` column and refuses unless that plan ends where the fan's own `pick` ends.

## Stage-2 read kit (seal v2 D7): `r10rl_stage2.sh` (new, LF), `r10rl_famext_frame.py` (new, LF)

Runs AFTER the pilot has finished (`<run-dir>/halt_status.json` exists), on the same Thor rules as the pre-launch kit (GPU lock, empty GPU, go file, no mint, no fire). Every row NEEDS THE PI'S GO (a go file the Master Mind writes; the kit never writes one). All times are ESTIMATED (scaled from the base dump's 20-40 min per 1,000 tokens; nothing here has run on Thor; `--family-inputs` also reads one metric cache per token, so the true time may be longer).

| # | stage | what it does | writes (under `<out-root>/r10rl_kit/<commit12>/stage2/`) | ESTIMATED time | PI go |
|---|---|---|---|---|---|
| S1 | `dumps` | EIGHT dumps with `r10rl_probe.py --mode sample --chains off --full-fan --family-inputs`: set {sample 2,089, hold} x arm {base = A1X-C `R10RL_IN_INIT`, rl = `--rl-ckpt`, the run's FINAL EMA checkpoint} x inference seed {0 = `--arm R8_LEGAL`, 1 = `R8_LEGAL_s1`}; the bridge argv is `probe_bridge.json`, the RL arm reads `<run-dir>/config.json` (split), base reads A1X-C's config; a dump whose log holds `ZZR10RL_DONE` is skipped | `dumps/<set>_<arm>_s<seed>/`, `log/` | sample: 4 dumps x 42-84 min = 2.8-5.6 h; hold (about 3,968 tokens, cap 50 per log): 4 x 80-160 min = 5.3-10.6 h; in all 8-16 h GPU | yes |
| S2 | `frame` | the famext frame check on the sample base dump, seed 0: the cache's logged human future (global) in the ego frame vs the export's `gt_future`, per pose; PASS needs every residual within `--tol-m` over `--frame-n` tokens. UNREADABLE (a cache layout the extraction does not know) and FAIL both stop the kit and leave distance keeping UNQUOTABLE | `frame_record.json` | < 10 min, CPU | yes |
| S3 | `read` | `r10rl_read.py` on the eight dumps + `<run-dir>/halt_status.json` + `<run-dir>/DOSE.json` -> `read.json`; refuses unless the frame record is PASS (or `--no-frame-check`, which writes `DK_NOT_QUOTABLE.txt`); then STOPS | `read.json` | 5-20 min, CPU | yes |

`all` = S1, S2, S3. The kit stops at `read.json`: the outcome row, stage 3 (navtest), and every claim are the Master Mind's and the PI's.

`--frame-n N` and `--tol-m X` have NO default: they are numbers for the PI / the card to set before S2. The extraction of the human trajectory from a real `metric_cache.pkl` is UNVERIFIED (written against the nuPlan layout, tested on synthetic data only): the frame check is built so that a layout it cannot read is a refusal, never a pass. Tests: `stack/tests/test_r10rl_thor_kit.py` (dry run, refusals, flag reachability into `r10rl_probe.py` / `r10rl_read.py` / the frame script, the pure frame verdict with a deliberate offset and a deliberate yaw error both FAIL).

Also new in the pre-launch fill (seal D3): `r10rl_fill.py --stage pre` writes `counts` {pool, hold, row9} into `fills_pre.json` (read as the trainer reads the lists; an uncountable file reads None, never 0) and takes `--expect-pool N --expect-hold N --expect-row9 N` (no defaults; a mismatch is a refusal). The numbers (91,042 / 108 / 410 are the trainer's own constants) are for the caller to pass at seal time.

## First live run, 2026-12-16 (MM 4a3d05; PI go "Yes up to 8.5"; D-R10RL-THORWIRE-1)

Five wiring defects surfaced at the first live stage that the dry run could not see (a dry run runs no Python). All five are fixed in `thor_r10rl_pilot_env.sh` v2 / git:
1. `R10RL_IN_POOL` named the stage-0 inputs file; it is `r10rl_in/pool_full/POOL_TOKENS_91042.json`.
2. `R10RL_IN_HUMAN` named the folder `r10rl_in/human`; the trainer reads a FILE `{token: [8,2]}` over every pool token: `pool_human_knots_91042.json` (sha256 87b43e7a.. = its build report).
3. `stack/scripts/probe_bridge.json` (the probe's bridge argv) did not exist; it is in git now, with the FULL `nt/inputs/a1_inputs.json.gz` (the stage-0 pool inputs cover 0 of the 1,000 probe tokens and 86 of the 410 row-9 clips) and the SPLIT bridge config `nt/r10rl_kit/bridge_config_r10rl_split.json` (`make_split_bridge_config.py`; `split_load_test.py` PASS on Thor).
4. boot8.py's env (TANITAD_REPO = a tree WITH the FlyWheels refcv6/refcv7 suites, R8_*, TANITAD_R10_EVAL_RANK=blended) was never set; trees are shipped by `ship_r10rl_tree.sh` (the gate hashes stack/ + taniteval/ only).
5. `thor_r10rl_env.sh:85` reads KITDIR, set only by the stage-0 script: unbound under `set -u`; the env sets it.

NO scipy overlay on PYTHONPATH: the label workers (navsim-cpu, py3.9) inherit PYTHONPATH and take scipy from their own venv.

Driver: `r10rl_kit_run_33ee.sh` (one kit call per stage, stops at the first stage without its DONE marker, checks the fill counts 91,042 / 108 / 410). Watcher: `watch_r10rl_kit.sh` (reads only the latest driver run's lines).

Gate (stage 8): the kit's `gate` passes only the flags every profile needs. Profile r10rl requires G-SUITE (`--suite-verdict` = the pin commit's clean Thor suite) and G-SUITE-PINNED (the dev-box half, `--import-evidence`; it needs F: >= 22 GB free), and the cost decision `--pi-cost-approval nt/pi_cost_approval_nt-r10rl-s0_20261216.json`. G-MAP-OVERFIT / G-BOX-OVERFIT are NOT in r10rl's required checks.

Fire: `r10rl_fire.sh` (new). Beyond r10s3's fire it exports the bridge env and a gpu_lock TOKEN (`R10RL_GPU_LOCK_TOKEN`, `R7_GPU_LOCK`) in the run manifest: the supervisor provides neither, and without the token the first in-run probe (update 284) reads PROBE-UNEVALUABLE = FAIL-BUILD. Release the token after the run.

## KT-RL first contact, 2026-12-16 (MM 4a3d05; D-R10RL-KTRL-DVB-1)

The first real-trainer RL launch (KT-RL on Thor) stopped eight times before it PASSED. Each stop was a path the CPU test rig never exercised. All fixes are in git with tests; the debug runs used a scratch copy of the launch tree (`nt/r10rl_dbg_tree`) and their records are NOT the pilot's.
1. G-DVB read the RL freeze as 820 undeclared frozen parameters: `attach` now writes a declared freeze record (`refcv10_rl_train.FREEZE_ATTR`), exempted for frozen tensors OUTSIDE the gen modules only.
2. The gradient-conflict detector (auto-ON for a refcv6 arm with perception terms) found no trainable trunk: the argv names `--conflict-detector off`; profile r10rl requires it by value.
3. `verify_warm_start` compared cuda tensors with the cpu checkpoint: compared on the CPU (still exact).
4. KT-RL was OOM-killed at 97 GB (it kept every token's frames on both paths): large arrays are kept as exact digests, one device copy per tensor.
5. The KT-RL seam passed the trainer's LOSS call as the forward: it now uses `refcv10_rl_data.make_forward` (the RL loop's own wrapper) and refuses any forward that does not return the model's own output.
6. The RL launch returns before the supervised loop's per-step body, the only place `_r8_no_rc` and the emission switch were set: `attach` stamps `_r8_no_rc` from the argv; `load_init` sets the emission switch from the INIT checkpoint by the deployed loader's rule.
7. The trainer read the NavSim camera rotation through the table's quaternion, the bridge through the rig record's matrix (6.1e-16 per rotation -> 2.3e-10 in the lift grid): the pilot reads `labels/a1/nt_train_plus_eval139_extrinsics_exactR.json` (built by `make_exactR_table.py`; an entry with `R_cam_to_rig` is read through it, `tanitad.data.exact_rotation`).
8. With every model input exact (the ego window is now recorded too), the detected agents still differed on 64/64 tokens: the compiled trunk. The deployed loader runs it eager; the argv drops `--trunk-compile` and profile r10rl forbids it. KT-RL then PASSED bit for bit on all 64 tokens, every regression arm RED.

KT-RL now also records the sampler's own inputs (`smp::*`, the context, the prior, the candidate sources, the start noise) as DIAGNOSTICS outside the verdict: they say WHERE two paths part.

The zero-lr smoke after the KT-RL PASS (debug run 8): status OK, gen identity exact on 1,165 tensors, K1 89.2037373 / K2 0.436523438, the in-run probes at updates 8 / 16 / 24 / 32 evaluable, halted K3-UNARMED at update 40 as designed (zero lr moves nothing). Micro-step median 6.12 s (eager trunk; the PI's cap is 8.5 s); a few outliers up to 328 s (the probe updates).
