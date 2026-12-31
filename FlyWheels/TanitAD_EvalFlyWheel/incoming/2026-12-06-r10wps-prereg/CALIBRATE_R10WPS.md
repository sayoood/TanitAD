# CALIBRATE_R10WPS -- the R10-WPS dose calibration on Thor (PREREG_R10WPS sec. 2 DOSE / open item R10W-CALIBRATION)

Tool `stack/scripts/r10wps_calibrate.py`, provider `stack/scripts/r10wps_provider.py:provide`, tests `stack/tests/test_r10wps_calibrate.py` (22 pass, dev-box CPU). The sealed R10-BEV
tool (`r10bev_calibrate.py`, `r10bev_provider.py`) is imported, NOT edited (sha256 identical to the tip). **NOT RUN on real data (UNVERIFIED on real data)**: the lever needs `--v2-cache`,
the 10 cm map GT, the rig extrinsics and the NAVSIM store, none of which exist on the dev box. **Run only when no Thor training job is running** (needs the GPU alone).

## What it does (PREREG_R10WPS sec. 2)
6 `r10_wps` trunk-share readings at the FIXED weight 1.0 on 6 different batches from A1's step-12,478 ckpt (no optimiser step; every dose controller OFF; `grad_share.measure`, group
`trunk`, on the fp32 replay of the step when the trunk is bf16, only `r10_wps` separated, prefix `dosep_`). s_cal = mean of the six shares. w_cal = `map_dose_ctl.solve` (target 0.10, range
[0.01, 10]) called once on the mean recovered (a1sq, a1b, B2) triple; the clip is reported. The record carries all six readings, sd, s_cal, w_cal, `w_argv` (3 sf), `clipped_to_outer_bounds`,
`clip_edge`. A FIXED weight: no band, no bounds. **The tool never writes an argv**: the minted `nt-r10wps-s0.argv.json` is opened read-only (sha256 banked); the weight 1.0 is substituted in
memory by `r10wps_provider.trainer_argv`; `--w-r10-wps` stays `PENDING-CALIBRATION` on disk until the MM lands the reviewed edit.

## Inputs (parameters, because the store is being rebuilt)
| input | value |
|---|---|
| checkpoint | Thor `/home/nvidia/r8ns/nt/runs/nt-a1-s0/ckpt.pt` (or `ckpt_12478.pt`), the path `RUNBOOK_R10BEV_CAL.md` uses (INHERITED, not re-verified here); it must store `step` 12478 (the provider refuses a ckpt with no step and a trainer step other than the ckpt's) |
| minted argv | `stack/ops/runs.d/nt-r10wps-s0.argv.json` (read only) |
| label store | `R10WPS_LABELS=/home/nvidia/r8ns/nt/labels/r10_wps/<store>.zip`, `R10WPS_LABELS_MD5=<md5 of THAT file>`; both OVERRIDE the minted `--r10-wps-labels` / `-md5` and the override is stamped in `provenance.departures`. The trainer's `WpsStore` re-checks the md5 and the join of EVERY window (a gap refuses). The minted md5 `ceb7b71efd25380668620c55f7fab147` belongs to the store being replaced: do not reuse it for the rebuilt one |
| python | `/home/nvidia/venvs/tanitad-train/bin/python` |
| tree | the launch tree that contains these files (stack exported with `core.autocrlf=false`), e.g. `/home/nvidia/r8ns/nt/launch_tree` |
| disk | free space >= 1 x the ckpt size under the scratch dir (a COPY of the ckpt is staged as `<scratch>/run_*/ckpt.pt`; deleted at the end) |

## Command (do not run from here)
```bash
cd /home/nvidia/r8ns/nt/launch_tree
export PYTHONPATH=/home/nvidia/r8ns/nt/launch_tree/stack:/home/nvidia/r8ns/nt/launch_tree/stack/scripts:/home/nvidia/r8ns/nt/launch_tree
export R10WPS_LABELS=/home/nvidia/r8ns/nt/labels/r10_wps/<store>.zip  R10WPS_LABELS_MD5=<md5 of that file>
export R10WPS_CAL_WORKDIR=/home/nvidia/r8ns/nt/r10wps_cal_work     # scratch (default <out>.work)
export R10WPS_COMMIT=<launch tree commit sha>                      # provenance (no .git in the kit)
mkdir -p /home/nvidia/r8ns/nt/r10wps_cal
nohup /home/nvidia/venvs/tanitad-train/bin/python stack/scripts/r10wps_calibrate.py \
  --provider r10wps_provider:provide \
  --ckpt /home/nvidia/r8ns/nt/runs/nt-a1-s0/ckpt.pt \
  --argv-json stack/ops/runs.d/nt-r10wps-s0.argv.json \
  --out /home/nvidia/r8ns/nt/r10wps_cal/r10wps_cal_record.json \
  --n-readings 6 > /home/nvidia/r8ns/nt/r10wps_cal/cal.log 2>&1 &
```
Do not set `CUDA_VISIBLE_DEVICES`. The job exceeds 4 min: launch detached and END; a fresh agent reads `cal.log` / the record (TOKEN BUDGET rule 1).

## Memory guard (needed before launch; thresholds ESTIMATED/UNVERIFIED, no WPS run exists)
1. GPU alone: `nvidia-smi --query-compute-apps=pid --format=csv,noheader` must be EMPTY, and no `supervise_run.sh` / trainer chain is alive (match the executable, never `pgrep -f`).
2. Thor unified memory: judge by `MemAvailable` in `/proc/meminfo` (the cgroup `usage_in_bytes` counts reclaimable page cache and lies, TRAPS.md); require it to cover the training run's own peak (same model, batch 16, grad-ckpt, plus the fp32 replay: assume the FULL training footprint) PLUS the six retained batches (a few GB, INHERITED from the R10-BEV runbook) PLUS the label store's join of every window (size UNVERIFIED: read the store's zip size and add it).
3. `df /dev/shm` for orphans (Thor shm orphans, memory note) and `df` on the scratch dir >= 1 x ckpt size.
4. A CUDA OOM at the first reading: do NOT halve anything in the argv (batch is a trainer pin); report it.

## Expected cost (ESTIMATED, not measured for WPS)
R10-BEV's figure: ~6 x 500 s for the readings (PREREG_R10BEV sec. 8 S2.2; K2DC's measured firing was ~580 s), plus ~10-20 min build + resume + `--trunk-compile` warm-up =>
**~1 h for the six readings, ~1.5 h in total.** The WPS replay separates only `r10_wps` (3 backward passes: term, rest, total), so it should not exceed R10-BEV's per reading; the head adds
well under 1 % of a step (PREREG_R10WPS cost line, INHERITED). Read the real figure from `provenance` / `cal.log`.

## What the provider asserts before the first reading (it dies loudly otherwise)
trainer step == ckpt step; every ckpt tensor equals the built model's bit for bit and the only added keys are `_perception.r10_wps.*`; no dose controller on the model
(`_r10_dose_ctl`, `_r10_bev_dose_ctl`, `_map_dose_ctl`); the trunk group is non-empty; no leftover `PENDING` / `@@FILL` token; the tool refuses a zero or non-finite reading (no labelled window
in a batch, weight 0, detached term) instead of averaging it in.

## After it ends (MM)
1. Read `r10wps_cal_record.json`: `shares`, `share_sd`, `share_mean_s_cal`, `w_cal`, `w_argv`, `clipped_to_outer_bounds` (a clip to 0.01 or 10 means target 0.10 is unreachable in range: report, do not hide). Prereg INVALID-DOSE band for the arm's DOSE-MEAN is [0.05, 0.15].
2. Bank the record (sha256-verified copy off Thor).
3. Write the printed `launch_gate__R10W_DOSE_CAL` (`{"w": "<w 3 sf>"}`) into `launch_gate._R10W_DOSE_CAL` and replace `PENDING-CALIBRATION` in `nt-r10wps-s0.argv.json` (`--w-r10-wps`): a reviewed code change BEFORE the mint; a pin edit moves profile fingerprints, so re-run the launch_gate tests. Closes `R10W-CALIBRATION`.
4. Delete `R10WPS_CAL_WORKDIR` and `/home/nvidia/r8ns/nt/r10wps_cal/cal.log` once the record is banked.
