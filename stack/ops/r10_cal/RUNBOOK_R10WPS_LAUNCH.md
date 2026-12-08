# RUNBOOK: R10-WPS launch on Thor (arm `nt-r10wps-s0`, profile `r10wps`) -- from "pins landed" to "trainer started"

Status: PREP, written 2026-12-06 on the dev box. Nothing was run on Thor, no token minted. Evidence class per line: MEASURED = read in the repo at the build commit or run on the dev box (`test_r10wps_prelaunch.py`); UNVERIFIED = inferred, not run.
Kit: `stack/scripts/r10wps_prelaunch.sh`, derived from `stack/scripts/r10bev_prelaunch.sh` by named edits W0-W12 (the R10-BEV kit's R1/R2 staging, lock protocol, bind, gate and fire are kept; the BEV fill step is replaced by a dose check). It mirrors `RUNBOOK_R10BEV_LAUNCH.md`; read that for the shared mechanics.

**AMENDMENT 2 (sealed 2026-12-08, sha256 c303f9a9; supersedes the "fixed weight, controller OFF" dose of PREREG_R10WPS sec. 2).** The committed argv now ends with the P4 dose controller ON for `r10_wps`: `--r10-dose-terms r10_wps --r10-dose-band 0.05,0.15 --r10-dose-damping 0.5 --r10-dose-w-hi 109.0 --r10-dose-every 500` (floor = the controller's constant `W_LO` 0.01). `--w-r10-wps 93.4` is the controller's INITIAL weight, not a fixed dose. The `r10wps` profile REQUIRES all five flags and values (a missing flag or a drifted value is a gate refusal: `launch_gate.R10W_DOSE_FLAGS`), and `--r10-bev-sem` / `--online-pdm-scorer` stay forbidden. G-LIVE's smoke is rewritten by `smoke_argv` to EXACTLY ONE controller firing on its last logged row and `r10dose_live_reasons` refuses a smoke without a finite non-zero `dose_r10_wps_share` and a finite `dose_r10_wps_w`. The kit's dose step still checks only `--w-r10-wps` against the pin; the five dose flags are enforced by the gate. The in-run dose rows to read are `dose_r10_wps_share`, `dose_r10_wps_w`, `dose_r10_wps_w_before`, `dose_r10_wps_clamped`.

## 0. Read first

1. **WPS FIRES ONLY AFTER R10-BEV's RUN HAS ENDED.** One head set per warm restart, one GPU. The kit's `gpu_take` takes `/home/nvidia/refcv7_post/thor_gpu.lock` (blocking, <= 2 h) and then REFUSES if `nvidia-smi --query-compute-apps` is non-empty (`the GPU is not empty under the lock`); the R10-BEV supervisor holds fd 9 for its whole run, so a WPS `bind` / `gate` / `fire` queues behind it and dies at the 2 h cap. Do not issue them while `nt-r10bev-s0` trains; check P1.
2. **The WPS tree is NOT `nt/launch_tree`.** R10-BEV trains from `/home/nvidia/r8ns/nt/launch_tree` (its supervisor re-reads `sup_refcv7.sh` and the trainer from it). The kit REFUSES `--code` resolving to that path (`REFUSED: --code resolves to R10-BEV's tree`). Unpack to `nt/launch_tree_r10wps_<c12>` (section 3). The committed argv keeps two code-config paths as LITERALS under `/home/nvidia/r8ns/nt/launch_tree/stack/tanitad/configs/...` (`--join-defect-masks`, `--nt-heldout`; the latter is a REQUIRED VALUE of the gate, `launch_gate.py:1075`). The kit's `argv-code-path` preflight therefore checks that each literal path is under `nt/launch_tree/stack/` AND that its sha256 equals the same file in `--code` (Thor: the BEV tree's file must still exist; dry run: only that the file is in `--code`). **Do not move `launch_tree` aside or delete it before WPS has started** (UNVERIFIED consequence: the trainer reads those two files at that path).
3. **No env, no `@@FILL`.** `--w-r10-wps`, `--r10-wps-labels` and `--r10-wps-labels-md5` are literals in the argv. The kit instead REFUSES, in every mode: a `--w-r10-wps` that is missing, `PENDING*`, or not EXACTLY the string `launch_gate._R10W_DOSE_CAL["w"]` (tip: `93.4`); `_R10W_DOSE_CAL` unset; any `PENDING*` / `@@FILL` token in the argv; a missing `--r10-wps` flag. It then copies the committed argv byte-for-byte to `$OUT_ROOT/r10wps_filled/<c12>/nt-r10wps-s0.argv.json` (same stable-file design as R10-BEV, so binding records, token and supervisor hash one file; an existing copy that differs is refused with `never rewritten`).
4. **BIND IS NEEDED (UNVERIFIED by run; reasoned from the R10-BEV runbook sec. 0.1).** Both overfit records bind the whole launch-argv sha256; WPS's argv differs from every earlier arm's (lever flags, `--out`, dose), so neither A1X-C's nor R10-BEV's records can be reused, and the `bind_box_only.sh` / `map_reuse_check.py` route of the R10-BEV bind (it checked the new argv hashed to the OLD map record's sha, `MAPSHA` hard-coded) does not apply. Plan the full map + box bind (~2 h of the single GPU, INHERITED). The box replay already strips `--r10-wps` (`g_box_overfit.py` `R10_TRAINONLY`, E1-REC5), so the harness runs on the A1X-C-shaped model; UNVERIFIED that `closure_run.py --binding` accepts the four WPS flags in `--launch-argv` (the first bind is the test; a refusal names its reason in `$BD/{map,box}.out`).

## 1. Preconditions (check, do not assume)

| # | what | how |
|---|---|---|
| P1 | R10-BEV is finished: `nt/runs/nt-r10bev-s0/summary.json` has `"done": true` and a `zerograd_gate` record; no trainer / supervisor alive | `ssh tanitad-thor-wifi 'grep -c "\"done\": true" /home/nvidia/r8ns/nt/runs/nt-r10bev-s0/summary.json; ps -eo args \| grep -c "sup_refcv[7].sh nt-r10bev-s0"; nvidia-smi --query-compute-apps=pid --format=csv,noheader \| grep -c "[0-9]"'` (the `[7]` bracket, never `pgrep -f`); expect `1`, `0`, `0` |
| P2 | pins landed at land commit `C` (40 hex): `_R10W_DOSE_CAL = {"w": "93.4"}`, `_R10W_PREREG_BLOB` set, argv `--w-r10-wps 93.4` (MEASURED at the build commit: `test_r10wps_prelaunch.py::test_the_tip_argv_carries_the_literals_the_kit_checks`) | MM |
| P3 | A1's warm-restart source on Thor: `nt/runs/nt-a1-s0/{ckpt.pt,model_ema.pt}` and `nt/runs.d/nt-a1-s0.env` has a `ZEROGRAD_ALLOW=` line (fire inherits it, R4) | `ls -l` / `grep -c "^ZEROGRAD_ALLOW="` |
| P4 | the a1x tools: `/home/nvidia/r8ns/nt/a1x_tools/{a1x_stage.sh,a1x_r2_check.py}` | `ls`; else ship from `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-03-a1x-build/tools/` |
| P5 | label store at the argv's `--r10-wps-labels` (`/home/nvidia/r8ns/nt/labels/r10_wps/r10_wps_navtrain_v2.zip`), md5 `a47f58b5a04e81a23cb1480df5814daf` (`launch_gate.R10W_LABELS_MD5`) | the gate preflight `md5--r10-wps-labels` re-checks it (real mode always; a dry run on Thor checks it too, elsewhere prints `PF-SKIP`) |
| P6 | disk `df -BG /home/nvidia/r8ns/nt` >= 20 GB (kit floor `MIN_FREE_G`); sweep your own scratch first (`wps_work/` once banked) | `df` |
| P7 | the dev-box half of the gate (G-SUITE-PINNED) and the Thor suite verdict for `C`, as for R10-BEV (`RUNBOOK_R10BEV_LAUNCH.md` P7), profile `r10wps` | MM / dev box |

## 2. Dev box: export the tree at the land commit and ship it

```bash
C=<40-hex land commit>; C12=${C:0:12}
git -C C:/Users/Admin/tanitad-push fetch -q origin agent/arch-inf-20260803
git -C C:/Users/Admin/tanitad-push ls-remote origin agent/arch-inf-20260803          # must print $C (or its descendant: build on the tip you landed)
mkdir -p C:/Users/Admin/r10wps_ship && cd C:/Users/Admin/r10wps_ship
git -C C:/Users/Admin/tanitad-push -c core.autocrlf=false archive $C stack taniteval -o r10wps_tree_$C12.tar    # stack + taniteval ONLY (never the whole tip: 14 GB)
sha256sum r10wps_tree_$C12.tar | tee r10wps_tree_$C12.tar.sha256
scp r10wps_tree_$C12.tar tanitad-thor-wifi:/home/nvidia/r8ns/nt/
ssh tanitad-thor-wifi "cd /home/nvidia/r8ns/nt && sha256sum r10wps_tree_$C12.tar"       # must equal the dev-box line
```
`-c core.autocrlf=false` is required (CRLF-converting the tau record fails 9 tests on its sha).

## 3. Thor: unpack as a SEPARATE tree (never over `launch_tree`)

```bash
ssh tanitad-thor-wifi
cd /home/nvidia/r8ns/nt
C=<40-hex>; C12=${C:0:12}
mkdir launch_tree_r10wps_$C12 && tar -xf r10wps_tree_$C12.tar -C launch_tree_r10wps_$C12
find launch_tree_r10wps_$C12/stack launch_tree_r10wps_$C12/taniteval -type f | wc -l
sha256sum launch_tree_r10wps_$C12/stack/scripts/r10wps_prelaunch.sh launch_tree_r10wps_$C12/stack/ops/runs.d/nt-r10wps-s0.argv.json   # compare with the dev-box tree
# the two literal code-config paths must hold the same bytes in launch_tree (BEV's) and in this tree:
for f in stack/tanitad/configs/refcv8_join_label_defects_train4572.json stack/tanitad/configs/refcv8_nt/nt_heldout.json; do cmp launch_tree/$f launch_tree_r10wps_$C12/$f && echo SAME $f; done
rm r10wps_tree_$C12.tar                                   # own scratch tarball; the source (git) exists and the sha was verified
```
Log the tarball deletion (path, size) in the handoff. (`--join-defect-masks`'s file name is UNVERIFIED here: read it from the argv, `--join-defect-masks` value; the kit's preflight does the same comparison itself.)

## 4. Env (every mode; same shell or `export` each time)

```bash
export C=<40-hex> C12=${C:0:12}
export CODE=/home/nvidia/r8ns/nt/launch_tree_r10wps_$C12 COMMIT=$C OUT_ROOT=/home/nvidia/r8ns/nt
export A1X_TOOLS=/home/nvidia/r8ns/nt/a1x_tools
export MIN_FREE_G=20
export PYTHON=/home/nvidia/venvs/tanitad-train/bin/python
K="bash $CODE/stack/scripts/r10wps_prelaunch.sh"
```
No label/weight env: nothing is filled. Contents of the manifest the kit writes at fire (`$OUT_ROOT/runs.d/nt-r10wps-s0.env`): `CODE`, `COMMIT`, `PYTHON`, `GATE_TOKEN=$OUT_ROOT/gate_<c12>_nt-r10wps-s0/PASS_<c12>.json`, `GATE_ARGV_FILE=$OUT_ROOT/r10wps_filled/<c12>/nt-r10wps-s0.argv.json`, the OMP / HF-offline lines, `MAX_RELAUNCH=4`, `POLL_S=300`, and A1's `ZEROGRAD_ALLOW=` line appended. `$OUT_ROOT/runs/nt-r10wps-s0` is the argv's `--out` (the kit refuses any other).

## 5. Dry run first (no lock, no GPU; writes only the argv copy + render files under `$OUT_ROOT`)

```bash
for m in bind gate fire; do $K --dry-run $m --code $CODE --commit $COMMIT --out-root $OUT_ROOT 2>&1 | tail -4; done
```
Expected: each prints `[r10wps-prelaunch:<mode>:nt-r10wps-s0] dose OK: --w-r10-wps=93.4 == _R10W_DOSE_CAL; argv copy ...` and ends `ZZNTBIND-DRYOKZZ` / `ZZNTGATE-DRYOKZZ` / `ZZNTFIRE-DRYOKZZ` (dry `fire` needs a token file: `no PASS token` before the gate has passed is expected). Note the printed argv sha: bind, gate, token and manifest bind THAT file. A `REFUSED` here is the kit working: `PENDING placeholder` / `is not launch_gate._R10W_DOSE_CAL` = the pin and argv disagree (a new commit is needed); `resolves to R10-BEV's tree` = section 3.

## 6. Bind (GPU, ~2 h, detached)

```bash
nohup $K bind --code $CODE --commit $COMMIT --out-root $OUT_ROOT > $OUT_ROOT/r10wps_bind.out 2>&1 &
# poll by artifact, not by turns:  until grep -q "ZZNTBIND-OKZZ\|ZZNTPRELAUNCH-REFUSEDZZ" $OUT_ROOT/r10wps_bind.out; do sleep 60; done
```
PASS = last line `ZZNTBIND-OKZZ`, with `$OUT_ROOT/bind_<c12>_nt-r10wps-s0/{map,box}_closure.json`, `run_map/g_map_overfit.json`, `run_box/gbo_binding.json`. Each `gpu_take` touches `$NT/NT_LAUNCH_PENDING` (the MM clears it after launch).

## 7. Gate (both suite halves, hours; takes the lock)

Two halves, as for A1X-C / R10-BEV: (a) the **dev-box half** G-SUITE-PINNED for commit `C` (clean tree of `C`, `launch_gate.py check ... --profile r10wps --checks G-SUITE-PINNED`; evidence dir with `G-SUITE-PINNED.json`); (b) the **Thor suite verdict** (`suite_bound.json`, the Thor-bound pinned tests, `thor_suite/README.md` of the a1x-build). Then:
```bash
nohup $K gate --code $CODE --commit $COMMIT --out-root $OUT_ROOT \
   --devbox-evidence <devbox_evidence_dir_of_C> --suite-verdict <suite_bound.json> \
   --pi-cost-approval <the file the r10wps profile accepts; UNVERIFIED which> > $OUT_ROOT/r10wps_gate.out 2>&1 &
```
Preflights (`PF-OK` / `PF-FAIL` in `$OUT_ROOT/gate_<c12>_nt-r10wps-s0/prelaunch/preflight.txt`): `profile-closed` (r10wps open items 0), `argv-code-path--*`, `md5--r10-wps-labels`, `a1-warm-restart-source`, `run-dir-fresh`, disk floor. PASS = `ZZNTGATE-PASSZZ` and `PASS_<c12>.json`. Read the G-LIVE rows: every declared loss term finite incl. `r10_wps`, non-zero gradient on the `_perception.r10_wps.*` tensors. A token is never hand-written or edited.

## 8. Fire (the MM's step; only after P1 holds)

```bash
nohup $K fire --code $CODE --commit $COMMIT --out-root $OUT_ROOT > $OUT_ROOT/r10wps_fire.out 2>&1 &
```
Order: `launch_gate.py verify` = `MATCH` (`prelaunch/verify.json`) -> R1 `a1x_stage.sh` (A1's `ckpt.pt` copied into `runs/nt-r10wps-s0/`, md5-checked; record `$OUT_ROOT/r10wps_stage_record.json` = `R1_PASS`; BEV's and A1X-C's records are not touched) -> R2 `a1x_r2_check.py` (`R2_PASS`) -> manifest `$OUT_ROOT/runs.d/nt-r10wps-s0.env` -> `gpu_take` (lock; REFUSES a non-empty GPU, so it will not start on top of R10-BEV) -> `nohup bash $CODE/stack/ops/sup_refcv7.sh nt-r10wps-s0 $OUT_ROOT/runs.d` (inherits fd 9: the lock is held for the whole run). Ends `ZZNTFIRE-OKZZ`.

## 9. After start (first minutes; no model turns while it trains)

* `RUN=/home/nvidia/r8ns/nt/runs/nt-r10wps-s0`: `grep "ZZGATEOK-" $RUN/sup_nt-r10wps-s0.log`; `grep "resumed hier at step 12478" $RUN/train.log`.
* **The warm-restart line** (MEASURED, trainer source `stack/scripts/refc_v3_train.py:11476`): `grep "\[r10-wps\] warm restart" $RUN/train.log` must read
  **`[r10-wps] warm restart: 20 new `_perception.r10_wps.*` tensors admitted, optimiser re-keyed by position`**.
  The count is 5 tensors per head (`WpsHead`: `inp.weight`, `inp.bias`, `step`, `out.weight`, `out.bias`, `refcv10_wps.py:89-91`) x one head per decoder layer carrying a `bev_wp` sampler (`refcv10_wps.py:164`); the sized small config has 4 decoder layers (MEASURED: `refc_v3_sized_config("small").core.decoder.layers == 4`, and `refc.py:2727` gives every layer a sampler), so **20**. The unit test builds 2 layers and reads 10 (`test_r10_wps.py:559`). Cross-check against `$RUN/config.json` `r10_wps.n_heads` x 5 (UNVERIFIED on a real launch). Any other count, or `[r10-wps] warm restart REFUSED`, is a stop.
* `$RUN/config.json`: `r10_wps` set (declared + built, `n_heads`, `n_params`), `r10_wps_warm_restart` set (`n_new_keys` equal to the log's count), `w_r10_wps` 93.4.
* Pace: first ~100 steps after the resume vs A1's ~9.1 s/step (cap 9.8); the gradient-share rows (`--grad-share-at 13750,16250,18700,21250,23750,24950`) separate `r10_wps`.
* A loud `RESUMED FROM A ckpt.pt WITHOUT RNG STATE` warning is expected (as A1X-C / R10-BEV).
* Clear `$NT/NT_LAUNCH_PENDING` (MM).

## 10. Stop / recover

Never `pkill -f` / `pgrep -f`. Kill the supervisor by PID (`grep -o "supervisor pid [0-9]*" $RUN/sup_nt-r10wps-s0.log`) FIRST, then the trainer by `$RUN/train.pid`. A new argv needs a new gate run and token.

## 11. Deletions this runbook asks for (own temp data only, literal path, log path + size)

`/home/nvidia/r8ns/nt/r10wps_tree_<c12>.tar` after section 3; the calibration's `wps_work/` after its record is banked. `launch_tree_r10wps_<c12>` only after the run's results are banked and nothing reads it.
