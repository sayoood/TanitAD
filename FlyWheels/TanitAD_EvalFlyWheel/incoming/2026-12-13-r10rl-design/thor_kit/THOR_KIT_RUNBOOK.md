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
