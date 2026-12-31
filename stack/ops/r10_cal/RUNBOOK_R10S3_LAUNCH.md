# RUNBOOK: refcv10 S3 launch on Thor (R10-H `nt-r10s3h-s0` profile `r10s3-h`; R10-F `nt-r10s3f-s0` profile `r10s3-f`) -- from "pins landed" to "trainer started"

Status: PREP, written 2026-12-11 on the dev box (WP18). Nothing was run on Thor, no token minted. MEASURED = run on the dev box (`test_build_r10s3_argv.py`, `test_r10s3_prelaunch.py`); UNVERIFIED = needs Thor.
Kit: `stack/scripts/r10s3_prelaunch.sh`, derived from `stack/scripts/r10wps_prelaunch.sh` by the generator `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-r10s3-launch-kit/gen/mk_r10s3_prelaunch.py` (named edits S0-S15; `--check` must be silent).
Argv: `stack/scripts/build_r10s3_argv.py` writes both manifests (`nt-r10s3h-s0.argv.json`, `nt-r10s3f-s0.argv.json`) into `stack/ops/runs.d/`. Mirrors `RUNBOOK_R10WPS_LAUNCH.md`; read it for the shared mechanics (lock protocol, R1/R2 staging, bind).

## 0. Read first

1. **Order: R10-H first, then R10-F** (SPEC_REFCV10_S3). `fire` of R10-F REFUSES unless `$OUT_ROOT/gate_<c12>_nt-r10s3h-s0/PASS_<c12>.json` exists for the SAME commit. One GPU: the second fire queues behind the first run's lock (fd 9 held by its supervisor).
2. **Own tree.** `--code` must be `/home/nvidia/r8ns/nt/launch_tree_r10s3_<c12>`. The kit REFUSES R10-BEV's `nt/launch_tree` and any other `launch_tree_r10*` (WPS, SCR, BEV).
3. **Open values refuse `gate` and `fire`** (bind may run): the kit reads `launch_gate.py` of `--code` and names every one still `None`. It never guesses one.
4. **Fills come from the environment** (the committed argv keeps `@@FILL:<name>@@`): `R10S3_STR_LABELS`, `R10S3_STR_LABELS_MD5` (both arms); `R10S3_HIER_CONST`, `R10S3_HIER_CONST_MD5` (R10-F only); any other lever's marker via `R10S3_FILL_<NAME>`. A missing / non-md5 value, or any `@@FILL` / `PENDING` left, REFUSES in every mode. The filled copy is `$OUT_ROOT/r10s3_filled/<c12>/<arm>.argv.json`; a different fill for the same commit is refused ("never rewritten").
5. In gate / fire the filled md5s must EQUAL `launch_gate._R10S3_STR_LABELS_MD5` / `_R10S3_HIER_CONST_MD5`, and the store files' md5 must equal them (preflight `md5--r10-str-labels`, `md5--r10-hier-const`; a dry run off Thor prints `PF-SKIP`).
6. A dosed admitted lever (R10-WPS / R10-BEV) runs a FIXED dose with its controller OFF (`build_r10s3_argv.py --dose <lever>=<w>`). Resolved since WP19 (`launch_gate._R10S3_FIXED_DOSE`: the S3 profile requires the fixed weight and forbids the controller flags); rehearsed 2026-12-14 at `r10bev` 19 (REPORT_REHEARSAL.md, addendum). If R10-BEV is admitted its weight is 19.0.

## 0b. The driver (2026-12-14): sections 2 to 9 in one resumable command

```bash
bash FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-14-r10s3-gate-suites/r10s3_launch_driver.sh <C 40-hex> nt-r10s3h-s0 [first step] [last step]      # run detached on the dev box; state in C:/Users/Admin/r10s3_gate/<c12>_<arm>.driver.log, end in .done
```
Steps: 1 ship, 2 dry bind + pull the filled argv, 3 Thor suite, 4 bind, 5 dev-box half, 6 wait, 7 gate, 8 fire, 9 first checks. It stops at the first refusal; resume with that step's number. R10-F: start at step 2 (tree and suite exist).
Gate and fire REFUSE without exactly one `pi_cost_approval_<arm>_*.json` for that arm at the pinned cap; R10-F's fire also needs `nt/R10S3F_RELEASED_<c12>.txt` (written by the MM after R10-H's mechanism read).
**Step 3 waits until Thor's read / label / probe queues are gone** (up to 13 h): the suite's tests really start files named like the trainer and its supervisor, and a queue that sees one refuses its next step, i.e. skips a read. To put S3 first, stop the waiting queue (never a running read) and relaunch it after S3.
Tested: 18 unit tests; steps 1 and 2 for both arms on Thor with a never-pushed trial commit (real label md5s, `r10bev` admitted, no cost cap: gate and fire REFUSED as they must); step 5 and the stop path of step 6 on the dev box. NOT yet run: steps 3, 4 and 7 to 9 on Thor. The sections below stay the reference for each step.

## 1. Preconditions (check, do not assume)

| # | what | closed by |
|---|---|---|
| P1 | `R10S3_ADMITTED_S2` written (a tuple; `()` = none) | MM, after the R10-WPS read and the R10-BEV relaunch |
| P2 | `_R10S3_PREREG_BLOB` = git blob of the sealed `PREREG_R10S3.md` | MM |
| P3 | `_R10S3_COST_CAP` (s/step stop line) | the PI, asked BEFORE the pins commit from the estimated pace: the kit refuses `gate` while this pin is open, so no measured pace can exist first (`D-S3-COSTCAP-ORDER-1`). The gate then holds the measured pace to the approval file |
| P4 | `_R10S3_STR_LABELS_MD5`, `_R10S3_HIER_CONST_MD5` = md5 of the stores WP10 built on Thor | MM (WP10) |
| P5 | the stores exist: `grep -l DONE /home/nvidia/r8ns/nt/labels/r10_s3/*.status` shows `ZZWP10-DONE` and `ZZHIERAUX-DONE`; `md5sum` them against P4 | MM |
| P6 | nothing trains or reads on Thor: no `sup_refcv[7].sh` process, `nvidia-smi --query-compute-apps` empty, and the read queues ahead of S3 are done or waiting on the GPU lock | -- |
| P7 | A1's source on Thor: `nt/runs/nt-a1-s0/{ckpt.pt,model_ema.pt}` (step 12,478) | `ls -l` |
| P8 | a1x tools: `/home/nvidia/r8ns/nt/a1x_tools_bde8fb192c0c/{a1x_stage.sh,a1x_r2_check.py}` (the plain `a1x_tools` does NOT exist on Thor, MEASURED 2026-12-14) | `ls` |
| P9 | disk `df -BG /home/nvidia/r8ns/nt` >= 20 GB; sweep your own scratch first | `df` |
| P10 | argv manifests generated at the admitted set and committed: `python stack/scripts/build_r10s3_argv.py --admitted <set> [--dose l=w] --out-dir stack/ops/runs.d`, then `... --check` silent | MM |

Closing P1-P4 is a reviewed code change to `launch_gate.py`; re-run `tests/test_r10_s3_gate*.py` and every launch-gate test (a pin edit moves profile fingerprints).

## 2. Dev box: pinned half, export, ship

F: needs >= 22 GB free first (the run extracts the full commit, ~14.5 GB, under `--suite-work`; sweep dead tars; `--suite-work` may name another NTFS drive with that room, never exFAT E:). Other sessions' trainings on the
dev box come first: agree the time with them. The limit is MEMORY (~5.5 GB commit), not the GPU: the run is `--cpu-only` and its one CUDA test is a registered skip (corrected 2026-12-14; the last 12 passes ran so).
Script: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-14-r10s3-gate-suites/r10s3_devbox_pinned.sh <C> <arm> <Thor-filled argv>`, one run per arm (evidence is bound to the argv sha256), ~55 min; it waits for 12 GB free commit, ships the evidence on PASS. The filled argv exists after the dry bind (sec. 5), so run sec. 3 to 5 first. Run G-SUITE-PINNED for commit `C` on the clean tree (`launch_gate.py check ... --profile r10s3-h --checks G-SUITE-PINNED`; repeat for `r10s3-f`), keep the evidence dirs.
```bash
C=<40-hex>; C12=${C:0:12}
git -C C:/Users/Admin/tanitad-push ls-remote origin agent/arch-inf-20260803        # must print $C or a descendant
git -C C:/Users/Admin/tanitad-push -c core.autocrlf=false archive $C stack taniteval -o r10s3_tree_$C12.tar
sha256sum r10s3_tree_$C12.tar; scp r10s3_tree_$C12.tar tanitad-thor-wifi:/home/nvidia/r8ns/nt/
```

## 3. Thor: unpack as a SEPARATE tree, suite

```bash
cd /home/nvidia/r8ns/nt; mkdir launch_tree_r10s3_$C12 && tar -xf r10s3_tree_$C12.tar -C launch_tree_r10s3_$C12
for f in stack/tanitad/configs/refcv8_join_label_defects_train4572.json stack/tanitad/configs/refcv8_nt/nt_heldout.json; do cmp launch_tree/$f launch_tree_r10s3_$C12/$f && echo SAME $f; done
rm r10s3_tree_$C12.tar        # own scratch tarball; source is git, sha verified: log path + size
```
Run the Thor-bound suite for `C` (`suite_bound.json`, as for R10-BEV / R10-WPS). Both halves are inputs to `gate`.

## 4. Env

```bash
export C=<40-hex> C12=${C:0:12} CODE=/home/nvidia/r8ns/nt/launch_tree_r10s3_$C12 COMMIT=$C OUT_ROOT=/home/nvidia/r8ns/nt
export A1X_TOOLS=/home/nvidia/r8ns/nt/a1x_tools_bde8fb192c0c MIN_FREE_G=20 PYTHON=/home/nvidia/venvs/tanitad-train/bin/python
export R10S3_STR_LABELS=<store path> R10S3_STR_LABELS_MD5=<md5 = P4>
export R10S3_HIER_CONST=<r10_hier_const.json path> R10S3_HIER_CONST_MD5=<md5 = P4>     # R10-F needs these; R10-H does not read them
K="bash $CODE/stack/scripts/r10s3_prelaunch.sh"; ARM=nt-r10s3h-s0                       # then nt-r10s3f-s0
```

## 5. Dry run first (no lock, no GPU)

```bash
for m in bind gate; do $K --dry-run $m --arm $ARM --code $CODE --commit $COMMIT --out-root $OUT_ROOT 2>&1 | tail -4; done
```
Expect `fill OK: ZZR10S3FILL-OKZZ filled=...` then `ZZNTBIND-DRYOKZZ` / `ZZNTGATE-DRYOKZZ`. A `REFUSED` naming an open value is the kit working. Note the printed argv sha: bind, gate, token and manifest bind that copy.

## 6. Bind (GPU, ~2 h, detached) -- may run before P1-P4 close

```bash
nohup $K bind --arm $ARM --code $CODE --commit $COMMIT --out-root $OUT_ROOT > $OUT_ROOT/r10s3_bind_$ARM.out 2>&1 &
# poll by artifact: until grep -q "ZZNTBIND-OKZZ\|ZZNTPRELAUNCH-REFUSEDZZ" $OUT_ROOT/r10s3_bind_$ARM.out; do sleep 60; done
```
Binding records bind the argv sha, so R10-H and R10-F each need their own bind (UNVERIFIED by run; same reasoning as R10-WPS runbook sec. 0.4).

## 7. Gate (hours; takes the lock) -- needs P1-P5

```bash
nohup $K gate --arm $ARM --code $CODE --commit $COMMIT --out-root $OUT_ROOT --devbox-evidence <dir of C> --suite-verdict <suite_bound.json> \
   --pi-cost-approval $OUT_ROOT/pi_cost_approval_${ARM}_<YYYYMMDD>.json > $OUT_ROOT/r10s3_gate_$ARM.out 2>&1 &
```
The approval file is JSON `{"max_s_per_step": <number>, "pi_verbatim": "<the PI's words>", "date": "YYYY-MM-DD", "arm": "<arm>"}` (FROM SOURCE `launch_gate.judge_new2_live`; the same form as R10-BEV's), one per arm, written only from the PI's words. A measured pace above `max_s_per_step` reads PI-DECISION, not PASS.

PASS = `ZZNTGATE-PASSZZ` + `PASS_<c12>.json`. Read the S3 G-LIVE rows (`det["r10s3"]`): R10-H goal-path groups live, R10-F's exactly 0.0, planner-to-`phi_tac` probe, H == F parameter count.

## 8. Fire (the MM's step): R10-H, then the mechanism check, then R10-F

⛔ Between the two fires (S3 card sec. 2.3): bank R10-H s0, read its mechanism check (PI read go), apply the stop rule. If it fires, R10-F is NOT launched. R10-F launches from the SAME commit as R10-H, with its own bind, gate,
PI cost approval and >= 20 GB free on Thor.

```bash
nohup $K fire --arm nt-r10s3h-s0 --code $CODE --commit $COMMIT --out-root $OUT_ROOT > $OUT_ROOT/r10s3_fire_h.out 2>&1 &
# only after R10-H s0 has ended, its mechanism check is read and the stop rule did not fire (the kit itself checks only R10-H's PASS token for $C):
nohup $K fire --arm nt-r10s3f-s0 --code $CODE --commit $COMMIT --out-root $OUT_ROOT > $OUT_ROOT/r10s3_fire_f.out 2>&1 &
```
Order inside fire: `verify` = MATCH, store md5 recheck, R1 `a1x_stage.sh` (A1's `ckpt.pt` into the arm's `--out`; record `$OUT_ROOT/r10s3_stage_record_<arm>.json` = `R1_PASS`), R2 (`R2_PASS`), manifest `$OUT_ROOT/runs.d/<arm>.env` (its `ZEROGRAD_ALLOW` is DERIVED for the arm by `zerograd_allow_from_gate.py`, never A1's; the dry fire prints it), `gpu_take`, `sup_refcv7.sh`.

## 9. After start

`RUN=/home/nvidia/r8ns/nt/runs/<arm>`: `grep "ZZGATEOK-" $RUN/sup_<arm>.log`; `grep "resumed hier at step 12478" $RUN/train.log`; `$RUN/config.json` shows `r10_hier_feed` live / const and `uplink_grad` true; the run stops at `--stop-at-step 21837`. UNVERIFIED: the union warm-restart log line (not exercised by the gate smoke; the MM's separate rehearsal covers it). Clear `$NT/NT_LAUNCH_PENDING` (MM).

## 10. Stop / recover / deletions

Never `pkill -f` / `pgrep -f`: kill the supervisor by PID first, then the trainer by `$RUN/train.pid`. A new argv needs a new gate run. Delete (own temp, literal path, log path + size): `r10s3_tree_<c12>.tar` after section 3; `launch_tree_r10s3_<c12>` only after the results are banked.
