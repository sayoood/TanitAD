# R10-RL Thor kit (B5): runbook

Built and dry-run on the dev box only. Nothing here has run on Thor. Every Thor step needs a go file that the Master Mind writes with the PI's go for that step; the kit never writes one, never mints on its own, never fires. Times are ESTIMATED (plan sec. 5 / LITERALS), not measured.

Files (all LF): `r10rl_prelaunch.sh`, `r10rl_fill.py`, `r10rl_ktrl.py`, `r10rl_zero_smoke.py`. Tests: `stack/tests/test_r10rl_thor_kit.py` (52). They live in `stack/scripts/` (MM 2026-12-16: moved there from this folder so they ship in the launch tree; the shell script finds the tools beside itself).

Inputs by environment: `R10RL_IN_INIT, _POOL, _HOLD, _HUMAN, _ROW9, _ROW9_KNOTS, _PROBE_TOKENS, _PROBE_CODE, _METRIC_CACHE, _PDM_CODE_DIR`, `R10RL_BRIDGE_CONFIG`, `R7CODE` (dir with `gpu_lock.py`). Hashes are computed, never typed.

| # | stage | what it does | writes (under `<out-root>/r10rl_kit/<commit12>/`) | time | PI go |
|---|---|---|---|---|---|
| 1 | `fill` | verifies and hashes every named input (20 markers: 8 files + 3 dirs + 7 hashes + 2 halts) | `fills_pre.json` | ~1 min, CPU | yes (any Thor step) |
| 2 | `basedump` | A1X-C base dump of the 1,000 probe tokens (`r10rl_inrun_probe.py base-dump`), GPU lock | `base/probe_base.npz` | 20-40 min | yes |
| 3 | `fillsmoke` | the smoke argv: lr 0.0, steps 40, disarm halts, own `--out` | `smoke/argv.smoke.json`, `smoke/fills_smoke.json` | seconds | yes |
| 4 | `ktrl` | picks 64 pool tokens (smallest sha256), KT-RL batch 1 and 16 + 3 RED arms | `ktrl/ktrl_tokens.json`, `ktrl/ktrl_record.json` | ~10 min | yes |
| 5 | `smoke` | 40 updates at lr 0, asserts gen bit-identity, derives K1 / K2 | `smoke/k12_record.json` | ~16 min + build | yes (trainer run) |
| - | STOP | the Master Mind writes `_R10RL_HALT` (the two literals) and `_R10RL_KTRL_SHA256` (sha256 of `ktrl_record.json`) into `launch_gate.py`, runs every `test_launch_gate*.py`, lands, ships the new tree | | | MM / PI |
| 6 | `fillfinal` | the argv to bind; refuses unless the shipped `launch_gate.py` pins equal the two records | `final/nt-r10rl-s0.argv.json`, `final/fills_final.json` | seconds | yes |
| 7 | `gate` | G-LIVE + mint (`launch_gate.py run --profile r10rl`); needs `--gate-go-file` | `gate/` | 30-60 min | separate go for the mint |

`all` = stages 1-5. `--dry-run` prints every command, takes no lock, runs no Python.

Open pins this kit closes: R10RL-K12 (record 5), R10RL-KTRL (record 4). R10RL-PREREG and R10RL-COST stay with the MM and the PI.

KT-RL tolerance (stated before any data; from plan sec. 1.4): batch 1 with the scene seed, every input and output bit-identical (max abs deviation exactly 0.0, 64 tokens). Batch 16: inputs bit-identical per item; outputs recorded, not barred (start noise is drawn per batch, so they differ by design). PASS needs the three arms RED (`no_legal`, `train_mode`, `nav_swap`).

K1 / K2 (LITERALS rows 5a, 5b): K1 = 3 x max pre-clip grad norm over the 40 updates; K2 = max(3 x max out-of-box share, 0.02); both rounded up at 9 significant digits. K3-UNARMED at update 40 is expected at lr 0 and is the only halt the smoke may end with.

Unverified on Thor (ordered by risk): (a) `r10rl_ktrl.py run` swaps `refcv10_rl_data.launch` and calls `refc_v3_train.main(argv)`; the real trainer, `BridgeSource` and the pool-token coverage of the probe sidecar's `--inputs` and `--bank1` have never met it. (b) The bridge side shares the sidecar argv of the in-run probe, so a token missing from its bank stops the run. (c) The `gate` command lists only the flags every profile needs; any r10rl-specific evidence flag is the coordinator's to add. (d) The row-9 knots builder of the plan's B5 row is not part of this kit: `r10_rl_row9_knots` must already exist on Thor.
