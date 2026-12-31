# RUNBOOK -- R10-BEV dose calibration on Thor (PREREG_R10BEV sec. 8 S2.2 / S2.3)

Driver `stack/scripts/r10bev_calibrate.py`, provider `stack/scripts/r10bev_provider.py:provide` (the trainer's OWN `main`/`train()` runs on the minted argv; nothing is re-implemented).
**Run only when the current Thor training job has ended** (needs the GPU; never beside a training job). Build/tests: CPU tiny only (13 tests, `stack/tests/test_r10bev_provider.py`). The provider has NOT run on real data (evidence class: UNVERIFIED on real data).

## Inputs
| input | value |
|---|---|
| checkpoint | Thor `/home/nvidia/r8ns/nt/runs/nt-a1-s0/ckpt.pt` (or `ckpt_12478.pt`); must store `step` 12478 (the provider refuses a ckpt with no step; the trainer must resume at exactly that step) |
| minted argv | `stack/ops/runs.d/nt-r10bev-s0.argv.json` (dose fields stay `PENDING-CALIBRATION`; the provider substitutes w=1.0 and drops the 4 controller flags) |
| label store | the NAVSIM BEV-semantic store + md5 built for this run: `@@FILL:r10_bev_labels@@` / `..._md5@@` are filled from the env `R10BEV_LABELS`, `R10BEV_LABELS_MD5` (any other `@@FILL`/`PENDING` token is refused) |
| python | `/home/nvidia/venvs/tanitad-train/bin/python` (no scipy, no cv2: the provider imports only stdlib + torch + the trainer) |
| tree | the launch tree containing this package, e.g. `/home/nvidia/r8ns/nt/launch_tree` (stack + taniteval exported with `core.autocrlf=false`) |
| disk | free space >= 1 x the ckpt size under the scratch dir (the trainer's resume reads `<scratch>/ckpt.pt`, a COPY; deleted at the end) |

## Command
```bash
cd /home/nvidia/r8ns/nt/launch_tree
export PYTHONPATH=/home/nvidia/r8ns/nt/launch_tree/stack:/home/nvidia/r8ns/nt/launch_tree/stack/scripts:/home/nvidia/r8ns/nt/launch_tree
export R10BEV_LABELS=<label store .npz>  R10BEV_LABELS_MD5=<its md5>
export R10BEV_CAL_WORKDIR=/home/nvidia/r8ns/nt/r10bev_cal_work     # scratch (default <out>.work)
export R10BEV_COMMIT=<launch tree commit sha>                      # provenance (no .git in the kit)
nohup /home/nvidia/venvs/tanitad-train/bin/python stack/scripts/r10bev_calibrate.py \
  --provider r10bev_provider:provide \
  --ckpt /home/nvidia/r8ns/nt/runs/nt-a1-s0/ckpt.pt \
  --argv-json stack/ops/runs.d/nt-r10bev-s0.argv.json \
  --out /home/nvidia/r8ns/nt/r10bev_cal/r10bev_cal_record.json \
  --n-readings 6 > /home/nvidia/r8ns/nt/r10bev_cal/cal.log 2>&1 &
```
Do not set `CUDA_VISIBLE_DEVICES`. Check `nvidia-smi` is idle first (and `df /dev/shm` for orphans). The job exceeds 4 min: launch detached and END; a fresh agent reads `cal.log` / the record.

## Expected cost (ESTIMATED, not measured)
* time: build + resume + `--trunk-compile` warm-up ~10-20 min, then 6 fp32 replays (bf16 trunk => `grad_share.fp32_replay` per reading). K2DC's measured firing cost was ~580 s (comment in `r9_e3_make_argv.py`: 47 Thor-h / 293 firings), so ~1 h for the six readings; **~1.5 h total**.
* GPU memory: ~ the training run's own peak (same model, batch 16, grad-ckpt) plus the fp32 replay; **assume up to the full training footprint, nothing else on the GPU**. Host RAM: 6 retained u8 batches (a few GB). All HYPOTHESIS until the first real run; a CUDA OOM at the first reading means halve nothing in the argv (batch is part of the trainer's pins): report it instead.

## What the provider asserts before the first reading (it dies loudly otherwise)
trainer step == ckpt step; every ckpt tensor equals the built model's bit for bit and the only added keys are `_perception.r10_bev_sem.*`; the model carries no dose controller; the trunk group is non-empty. The record's `provenance` carries ckpt sha256, argv sha256, commit, the departures and the exact trainer argv.

## After it ends (MM)
1. Read `r10bev_cal_record.json`: `shares`, `share_mean_s_cal`, `share_sd`, `w_cal`, `clipped_to_outer_bounds` (a clip to 0.1 or 10 means the target 0.10 is unreachable inside the build's bounds: report, do not hide).
2. Bank the record (sha256-verified copy off Thor).
3. Write the printed `launch_gate__R10B_DOSE_CAL` value (`{"w": "<w 3 sf>", "bounds": "<lo>,<hi>"}`) into `launch_gate._R10B_DOSE_CAL` (reviewed code change BEFORE the mint; a pin edit moves profile fingerprints: re-run the launch_gate tests), and replace `PENDING-CALIBRATION` in `nt-r10bev-s0.argv.json` for `--w-r10-bev-sem` and `--r10-bev-w-bounds` (the record's `argv` block has both strings, plus target 0.10 / every 500 / group trunk).
4. Delete the scratch dir `R10BEV_CAL_WORKDIR` (the provider already removes its `run_*` ckpt copy) and the `/home/nvidia/r8ns/nt/r10bev_cal` logs once the record is banked.
