# RUNBOOK: R10-SCR launch on Thor (arm `nt-r10scr-s0`, profile `r10scr`) -- from "pins landed" to "trainer started"

Status: PREP, written 2026-12-07 on the dev box. Nothing was run on Thor except read-only probes (`ls`, `cat`, `df`, `ps -eo args | grep`); no token minted. Evidence class per line: MEASURED = read in the repo at the build commit, run on the dev box (`test_r10scr_prelaunch.py`) or read-only on Thor on 2026-12-07; UNVERIFIED = inferred, not run.
Kit: `stack/scripts/r10scr_prelaunch.sh` (+ `stack/scripts/r10scr_fill_argv.py`), derived from `r10wps_prelaunch.sh` by named edits S0-S13 (the R1/R2 staging, lock protocol, bind, gate and fire are kept; the WPS dose check is replaced by the `@@FILL` step, a prereg-seal guard, an other-run guard, a cost-approval check and the labeller preflights). It mirrors `RUNBOOK_R10WPS_LAUNCH.md` / `RUNBOOK_R10BEV_LAUNCH.md`; read those for the shared mechanics.

## 0. Read first

1. **SCR FIRES ONLY AFTER R10-BEV's RUN HAS ENDED** (MEASURED 2026-12-07: `nt-r10bev-s0` supervisor + trainer alive, `runs/nt-r10bev-s0` has no `summary.json`, trainer at step 13,000). One head set per warm restart, one GPU. The kit refuses, in `fire` always and in real `bind` / `gate`: any live `sup_refcv7.sh nt-*` / `refc_v3_train.py` of another arm (`REFUSED: another run's supervisor/trainer is live`), and any `runs/<other arm>` without `summary.json` `"done": true` (`REFUSED: another nt run is unfinished`). `gpu_take` then queues on the lock and refuses a non-empty GPU.
2. **THE SCR TREE IS NOT `nt/launch_tree`.** R10-BEV trains from `/home/nvidia/r8ns/nt/launch_tree`. The kit REFUSES `--code` resolving to it (`REFUSED: --code resolves to R10-BEV's tree`), as the WPS kit does. Unpack to `nt/launch_tree_r10scr_<c12>` (section 3). The committed argv keeps two code-config paths as LITERALS under `/home/nvidia/r8ns/nt/launch_tree/stack/...` (`--join-defect-masks`, `--nt-heldout`); the `argv-code-path` preflight checks each is under `nt/launch_tree/stack/` AND byte-equal to this tree's copy. Do not move or delete `launch_tree` before SCR has started. (The task brief said "`--code` must equal `nt/launch_tree`"; the WPS precedent and the brief's own RED list say the opposite, so the kit follows WPS. MM: confirm.)
3. **Two env vars, every mode** (`@@FILL` markers in the argv, open item R10-LABEL-ENV): `R10SCR_METRIC_CACHE` = the NAVSIM v1.1 metric-cache ROOT (`<root>/<log>/<scenario_type>/<token>/metric_cache.pkl`) covering every train token; `R10SCR_PDM_CODE_DIR` = `/home/nvidia/r8ns/nt/r10_code` (PREREG_R10SCR S2; MEASURED present on Thor 2026-12-07). The kit writes a COPY to `$OUT_ROOT/r10scr_filled/<c12>/nt-r10scr-s0.argv.json` (never the git file; an existing different copy is refused with `never rewritten`). Bind, gate, token and supervisor hash THAT copy. It refuses a PENDING token, any other `@@FILL`, a non-absolute path, or an env value that disagrees with a literal already in the git argv.
4. **PREREG SEAL.** MEASURED at the build commit: `launch_gate._R10_PREREG_BLOB = "64d8319f..."` and equals `git rev-parse` of `PREREG_R10SCR.md` (R10-PREREG CLOSED 2026-12-05). The kit refuses every mode if it reads `None` (`REFUSED: R10-PREREG is not sealed`).
5. **COST NEEDS ITS OWN PI APPROVAL FILE** (ESTIMATED, PREREG_R10SCR S2: ~11.7 s/step at 10 workers, ~12.4 at 8; A1's cap was 9.8 and R10-BEV's approval is 10.5, both for other arms). A real `gate` fails preflight `cost-approval` without `--pi-cost-approval <file>`; the file must carry `arm == nt-r10scr-s0`, `max_s_per_step > 0` and `pi_verbatim` (the PI's own words). The kit never writes one; the MM writes it from the PI's chat answer, in the shape of `/home/nvidia/r8ns/nt/pi_cost_approval_nt-r10bev-s0_20261206.json` (MEASURED shape: `max_s_per_step, pi_verbatim, date, arm, context, recorded_by`). The pace guard S3 (stop if the median of `step_s/log_every` over steps 200-1,200 exceeds **13.0**) is separate and binds regardless.
6. **BIND IS NEEDED** (UNVERIFIED by run; reasoned as in the WPS runbook sec. 0.4): both overfit records bind the whole launch-argv sha256, and SCR's differs from every earlier arm's. Plan the full map + box bind (~2 h of the single GPU, INHERITED).

## 0b. OPEN ITEMS (the gate stays shut on each until closed; none is the kit's to close)

| # | item | state 2026-12-07 | owner |
|---|---|---|---|
| O1 | **DONE 2026-12-07 (MM):** the navtrain metric cache was built on the shared A5000 pod (PI 12-06 "On the pod now"; rc 0, 38 batches, 0 failed, 103,288 `metric_cache.pkl`, 09:28:13Z), measured 34,822 MB (not ~42 GB), and copied to Thor `/home/nvidia/r8ns/navtrain_full/metric_cache_navtrain` after the PI's 'Delete only banked runs' sweep (Thor `/` 20 -> 51 GB): Thor MEASURED 13:25Z: pod->Thor 103,294 files each, 200-file sha256 sample identical; 103,288 unique tokens vs token_table_nt.json md5 24005dd6 (99,400 tokens): comm 0 missing; pod build rc 0, 38 batches, 0 failed, 09:28:13Z. Set `R10SCR_METRIC_CACHE` to that path | PI (space) / MM (build) |
| O2 | **DONE 2026-12-07 (MM):** `_R10_OPEN` keeps only the closed R10-PREREG item, so `PROFILES["r10scr"]["open_items"]` is x4c's (none); the closure evidence is in launch_gate's comment block; `test_r10_gate.py` pins it (and drops `open_items` from the x4c-diff list); the kit's `profile-closed` preflight passes. The labeller import itself stays a hard gate-time preflight (`labeller-env-imports`): no Python was run on Thor beside R10-BEV | MM |
| O3 | **DONE 2026-12-07 (MM):** the committed argv now ends `--r10-label-python /home/nvidia/venvs/navsim-cpu/bin/python` (PREREG_R10SCR S2), with its `edits` entry; `test_the_tip_argv_state_is_what_the_kit_expects` and `test_r10_gate.py` `LEVER` pin it. MEASURED on Thor (file listing, no Python run beside R10-BEV): the venv is cpython 3.9 aarch64 whose `.pth` points at `navsim-thor/src/navsim-v2` + `nuplan-devkit`, while `nt/r10_code/navsim` is NAVSIM v1.1 (`WeightedMetricIndex.COMFORTABLE = 2` in its `pdm_enums.py`): the code dir must shadow the `.pth` copy, which the kit's `labeller-env-imports` probe checks at the gate | MM |
| O4 | **workers: argv 8, PREREG S2 says 10.** `launch_gate._r10scr_profile` pins `--r10-label-workers` = `"8"` as a required VALUE, so changing the argv alone is refused by the gate; both must move together if the MM wants 10 (+~2.6 s/step saved is an ESTIMATE) | MM |
| O5 | **DONE 2026-12-07:** PI answer *"Approve up to 13.0 (Recommended)"* -> Thor `/home/nvidia/r8ns/nt/pi_cost_approval_nt-r10scr-s0_20261207.json` (`max_s_per_step` 13.0, the R10-BEV schema); pass it to `gate` as `--pi-cost-approval` | PI |
| O6 | the full stack suite on the closure commit; dev-box G-SUITE-PINNED and the Thor suite verdict (section 7) | MM |
| O7 | `taniteval/taniteval/bench/navsim/bridge.py` of the launch tree byte-identical to `r10_code/taniteval/bench/navsim/bridge.py` (PREREG S2 "before the launch"); kit preflight `bridge-byte-identical` | MM (re-export at the launch commit if it differs) |

## 1. Preconditions (check, do not assume)

| # | what | how |
|---|---|---|
| P1 | R10-BEV finished: `summary.json` has `"done": true` and a `zerograd_gate` record; no supervisor / trainer alive; GPU empty | `ssh -n -o BatchMode=yes tanitad-thor-wifi 'grep -c "\"done\": true" /home/nvidia/r8ns/nt/runs/nt-r10bev-s0/summary.json; ps -eo args \| grep -c "sup_refcv[7].sh nt-r10bev-s0"; nvidia-smi --query-compute-apps=pid --format=csv,noheader \| grep -c "[0-9]"'`; expect `1`, `0`, `0` (the `[7]` bracket, never `pgrep -f`). MEASURED today: `nt-a1-s0` and `nt-a1x-cont-s0` read `1` (done); `nt-r10bev-s0` not done |
| P2 | pins landed at land commit `C` (40 hex): `_R10_PREREG_BLOB` set (MEASURED at the build commit), `R10-LABEL-ENV` closed (O2), argv carries `--r10-label-python` (O3) | MM |
| P3 | A1's warm-restart source: `nt/runs/nt-a1-s0/{ckpt.pt,model_ema.pt}`; `nt/runs.d/nt-a1-s0.env` has a `ZEROGRAD_ALLOW=` line (fire inherits it, R4) | `ls -l` / `grep -c "^ZEROGRAD_ALLOW="` |
| P4 | the a1x tools `/home/nvidia/r8ns/nt/a1x_tools/{a1x_stage.sh,a1x_r2_check.py}` (MEASURED: a dir `a1x_tools_bde8fb192c0c` exists; the plain `a1x_tools` name is UNVERIFIED: the WPS runbook uses it) | `ls`; else `A1X_TOOLS=/home/nvidia/r8ns/nt/a1x_tools_bde8fb192c0c` or ship from `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-03-a1x-build/tools/` |
| P5 | labeller code dir `/home/nvidia/r8ns/nt/r10_code` (MEASURED: exists; holds `taniteval/` as a package copy), venv `/home/nvidia/venvs/navsim-cpu` (MEASURED: exists). Entries the kit requires: `navsim_pdm_targets.py`, `navsim_dac.py`, `taniteval/bench/navsim/bridge.py`, `navsim`, `rasterio`; then it runs an import probe under `--r10-label-python` that mirrors the worker's `_pdm_init` (imports `navsim_pdm_targets`, requires `COMFORTABLE` in `WeightedMetricIndex`, imports `knots_to_navsim`) | the gate preflights `labeller-code-dir`, `labeller-env-imports`, `bridge-byte-identical` |
| P6 | the metric cache (O1) at `R10SCR_METRIC_CACHE`, rows >= 99,400 (`R10SCR_N_TOKENS` overrides the count; default 99400) | preflight `metric-cache-rows:N>=99400` |
| P7 | disk `df -BG /home/nvidia/r8ns/nt` >= 20 GB (kit floor `MIN_FREE_G`). MEASURED 20 G free today, BEFORE the ~42 GB cache | `df` |
| P8 | dev-box half (G-SUITE-PINNED for `C`, profile `r10scr`) and the Thor suite verdict `suite_bound.json`, as for R10-BEV P7 | MM / dev box |

## 2. Dev box: export the tree at the land commit and ship it

```bash
C=<40-hex land commit>; C12=${C:0:12}
git -C C:/Users/Admin/tanitad-push fetch -q origin agent/arch-inf-20260803
git -C C:/Users/Admin/tanitad-push ls-remote origin agent/arch-inf-20260803          # must print $C (or a descendant: build on the tip you landed)
mkdir -p C:/Users/Admin/r10scr_ship && cd C:/Users/Admin/r10scr_ship
git -C C:/Users/Admin/tanitad-push -c core.autocrlf=false archive $C stack taniteval -o r10scr_tree_$C12.tar    # stack + taniteval ONLY; autocrlf=false is required
sha256sum r10scr_tree_$C12.tar | tee r10scr_tree_$C12.tar.sha256
scp r10scr_tree_$C12.tar tanitad-thor-wifi:/home/nvidia/r8ns/nt/
ssh tanitad-thor-wifi "cd /home/nvidia/r8ns/nt && sha256sum r10scr_tree_$C12.tar"       # must equal the dev-box line
```

## 3. Thor: unpack as a SEPARATE tree (never over `launch_tree`)

```bash
ssh tanitad-thor-wifi
cd /home/nvidia/r8ns/nt
C=<40-hex>; C12=${C:0:12}
mkdir launch_tree_r10scr_$C12 && tar -xf r10scr_tree_$C12.tar -C launch_tree_r10scr_$C12
sha256sum launch_tree_r10scr_$C12/stack/scripts/r10scr_prelaunch.sh launch_tree_r10scr_$C12/stack/ops/runs.d/nt-r10scr-s0.argv.json   # compare with the dev-box tree
for f in stack/tanitad/configs/refcv8_join_label_defects_train4572.json stack/tanitad/configs/refcv8_nt/nt_heldout.json; do cmp launch_tree/$f launch_tree_r10scr_$C12/$f && echo SAME $f; done
sha256sum launch_tree_r10scr_$C12/taniteval/taniteval/bench/navsim/bridge.py r10_code/taniteval/bench/navsim/bridge.py      # O7: the two must be equal
rm r10scr_tree_$C12.tar                                   # own scratch tarball; the source (git) exists and the sha was verified
```
Log the tarball deletion (path, size) in the handoff.

## 4. Env (every mode; same shell or `export` each time)

```bash
export C=<40-hex> C12=${C:0:12}
export CODE=/home/nvidia/r8ns/nt/launch_tree_r10scr_$C12 COMMIT=$C OUT_ROOT=/home/nvidia/r8ns/nt
export R10SCR_METRIC_CACHE=<the navtrain pool cache root, O1>        # no default: the kit refuses an empty value
export R10SCR_PDM_CODE_DIR=/home/nvidia/r8ns/nt/r10_code
export A1X_TOOLS=/home/nvidia/r8ns/nt/a1x_tools
export MIN_FREE_G=20
export PYTHON=/home/nvidia/venvs/tanitad-train/bin/python
K="bash $CODE/stack/scripts/r10scr_prelaunch.sh"
```
The manifest the kit writes at fire (`$OUT_ROOT/runs.d/nt-r10scr-s0.env`): `CODE`, `COMMIT`, `PYTHON`, `GATE_TOKEN=$OUT_ROOT/gate_<c12>_nt-r10scr-s0/PASS_<c12>.json`, `GATE_ARGV_FILE=$OUT_ROOT/r10scr_filled/<c12>/nt-r10scr-s0.argv.json`, the OMP / HF-offline lines, `MAX_RELAUNCH=4`, `POLL_S=300`, and A1's `ZEROGRAD_ALLOW=` line. `$OUT_ROOT/runs/nt-r10scr-s0` is the argv's `--out` (the kit refuses any other).

## 5. Dry run first (no lock, no GPU; writes only the argv copy + render files under `$OUT_ROOT`)

```bash
for m in bind gate fire; do $K --dry-run $m --code $CODE --commit $COMMIT --out-root $OUT_ROOT 2>&1 | tail -6; done
```
Expected: `[r10scr-prelaunch:<mode>:nt-r10scr-s0] prereg sealed (blob 64d8319f1a..); filled argv: FILL-OK ...` and ends `ZZNTBIND-DRYOKZZ` / `ZZNTGATE-DRYOKZZ` / `ZZNTFIRE-DRYOKZZ`. A dry `fire` needs a token file and runs the other-run guard (it refuses while R10-BEV trains: that is the guard working). A dry `gate` runs the labeller / cache / bridge preflights wherever their paths exist (on Thor they do) and prints `PF-FAIL` lines for O1-O3 until closed. Note the printed filled argv sha: bind, gate, token and manifest bind THAT file.

## 6. Bind (GPU, ~2 h, detached)

```bash
nohup $K bind --code $CODE --commit $COMMIT --out-root $OUT_ROOT > $OUT_ROOT/r10scr_bind.out 2>&1 &
# poll by artifact, never by model turns:  until grep -q "ZZNTBIND-OKZZ\|ZZNTPRELAUNCH-REFUSEDZZ" $OUT_ROOT/r10scr_bind.out; do sleep 60; done
```
PASS = last line `ZZNTBIND-OKZZ` with `$OUT_ROOT/bind_<c12>_nt-r10scr-s0/{map,box}_closure.json`, `run_map/g_map_overfit.json`, `run_box/gbo_binding.json`. UNVERIFIED that the two harnesses accept the SCR flags in `--launch-argv` (the first bind is the test; a refusal names its reason in `$BD/{map,box}.out`). Each `gpu_take` touches `$NT/NT_LAUNCH_PENDING` (the MM clears it after launch).

## 7. Gate (both suite halves, hours; takes the lock)

(a) dev-box G-SUITE-PINNED for `C` (`launch_gate.py check ... --profile r10scr --checks G-SUITE-PINNED`; evidence dir with `G-SUITE-PINNED.json`); (b) the Thor suite verdict `suite_bound.json`. Then:
```bash
nohup $K gate --code $CODE --commit $COMMIT --out-root $OUT_ROOT \
   --devbox-evidence <devbox_evidence_dir_of_C> --suite-verdict <suite_bound.json> \
   --pi-cost-approval <the MM-written approval file for nt-r10scr-s0, section 0.5> > $OUT_ROOT/r10scr_gate.out 2>&1 &
```
Preflights (`PF-OK` / `PF-FAIL` in `$OUT_ROOT/gate_<c12>_nt-r10scr-s0/prelaunch/preflight.txt`): `profile-closed`, `argv-lever-flag`, `argv-label-backend-pdm`, `argv-r10-label-python-present`, `labeller-code-dir`, `bridge-byte-identical`, `labeller-env-imports`, `metric-cache-rows`, `cost-approval-file`, `argv-code-path--*`, `a1-warm-restart-source`, `run-dir-fresh`, disk floor. PASS = `ZZNTGATE-PASSZZ` and `PASS_<c12>.json`. Read the G-LIVE rows (UNVERIFIED which keys the gate prints; the trainer logs them): every declared loss term finite incl. `r10_scorer`, `r10_n_labelled` == 16 on every row (the identity row), `r10_n_failed` / `r10_n_no_parts` small, a non-zero gradient on the 6 `core.decoder.r10_scr.*` tensors, and the labeller-OFF zero control (`REFCV10_LAB_MUTATE=no_labels` on the synthetic backend reads EXACTLY 0.0, a CPU control in `test_r10_scorer.py`). s/step is MEASURED by the gate smoke and judged against `--pi-cost-approval`. A token is never hand-written or edited.

## 8. Fire (the MM's step; only after P1 holds)

```bash
nohup $K fire --code $CODE --commit $COMMIT --out-root $OUT_ROOT > $OUT_ROOT/r10scr_fire.out 2>&1 &
```
Order: other-run guard -> `launch_gate.py verify` = `MATCH` (`prelaunch/verify.json`) -> R1 `a1x_stage.sh` (A1's `ckpt.pt` copied into `runs/nt-r10scr-s0/`, md5-checked; record `$OUT_ROOT/r10scr_stage_record.json` = `R1_PASS`) -> R2 `a1x_r2_check.py` (`R2_PASS`) -> manifest -> `gpu_take` -> `nohup bash $CODE/stack/ops/sup_refcv7.sh nt-r10scr-s0 $OUT_ROOT/runs.d` (inherits fd 9: the lock is held for the whole run). Ends `ZZNTFIRE-OKZZ`.

## 9. After start (first minutes; no model turns while it trains)

`RUN=/home/nvidia/r8ns/nt/runs/nt-r10scr-s0`
* Supervisor gate + resume: `grep "ZZGATEOK-" $RUN/sup_nt-r10scr-s0.log`; **`grep "resumed hier at step 12478" $RUN/train.log`** (`[v3] resumed hier at step 12478`). MEASURED source: the A1 ckpt is step 12,478 (as for R10-BEV/WPS); UNVERIFIED on a real SCR launch.
* **The warm-restart admission line** (MEASURED, trainer source `stack/scripts/refc_v3_train.py:11495`): `grep "\[r10\] warm restart" $RUN/train.log` must read
  **``[r10] warm restart: 6 new `core.decoder.r10_scr.*` tensors admitted, optimiser re-keyed by position``**.
  Count 6 = `PdmTermHeads` = 3 `Linear` x (weight, bias) (`refcv10_scorer.py:59-64`), ONE head set (`attach` sets a single `decoder.r10_scr`, not one per layer; MEASURED by `test_r10scr_prelaunch.py::test_the_trainer_warm_restart_line_and_head_count_are_what_the_runbook_quotes`). Any other count, or `[r10] warm restart REFUSED`, is a STOP. Note the prefix differs from BEV/WPS lines (`[r10-bev]`, `[r10-wps]`): grep this exact tag.
* `$RUN/config.json`: `r10_scorer` stamp (`declared` + `built: true`, `n_params`, `terms` = nc/dac/ttc/c/ep), `r10_warm_restart` with `n_new_keys` == 6 (equal to the log's count), `w_r10_scorer` 1.0, `init_from.applied` as for A1X-C.
* **The labeller produces finite labels** (UNVERIFIED on a real run; keys MEASURED in `refcv10_scorer.py` telemetry): in the first logged rows of `$RUN/metrics.jsonl` / `train.log` `r10_scorer` (the BCE) finite and non-zero, `r10_bce_nc|dac|ttc|c|ep` finite, `r10_n_labelled` == 16 (batch) per step, `r10_n_failed` == 0 and `r10_n_no_parts` == 0 (the labeller raises above a 2 % failure share after 200 sets: a run that survives step 1,000 with 0 failed is the evidence the cache covers the tokens it saw), `r10_label_stall_s` small, `r10_label_cpu_s` ~ 25.8 per step (ESTIMATED from PREREG S2). A NaN or an all-masked batch is a STOP. In-run pick quality: `r10_pick_pdms` vs `r10_oracle_pdms` rows (PREREG S7, UNVERIFIED key names).
* **Pace against the cap** (the A1 baseline is 9.146 s/step MEASURED; SCR ESTIMATED ~11.7 at 10 workers / ~12.4 at 8): compute `step_s/log_every` per `--log-every 50` row and the MEDIAN over steps 200-1,200 (note `elapsed_s` resets per launch: take it per segment). **STOP at a median above 13.0 s/step (PREREG S3: an ops result, not a lever result)**, and send a projected overrun beyond the PI's ~80 Thor-h C1 envelope to the PI before step 1,200. Compare with the approved `max_s_per_step` of section 0.5.
* A loud `RESUMED FROM A ckpt.pt WITHOUT RNG STATE` warning is expected (as A1X-C / R10-BEV / R10-WPS).
* Clear `$NT/NT_LAUNCH_PENDING` (MM).

## 10. Stop / recover

Never `pkill -f` / `pgrep -f`. Kill the supervisor by PID (`grep -o "supervisor pid [0-9]*" $RUN/sup_nt-r10scr-s0.log`) FIRST, then the trainer by `$RUN/train.pid`, then the labeller worker processes by their PIDs (UNVERIFIED that they exit with the trainer: list with `ps -eo pid,args | grep "refcv10_label_wor[k]"`). A new argv needs a new gate run and token.

## 11. Deletions this runbook asks for (own temp data only, literal path, log path + size)

`/home/nvidia/r8ns/nt/r10scr_tree_<c12>.tar` after section 3. `launch_tree_r10scr_<c12>` only after the run's results are banked and nothing reads it. The metric cache is NOT scratch: it is the lever's input, and its only copy unless rebuilt (~38.9 CPU-h); never delete it while R10-SCR or its replicate may run.
