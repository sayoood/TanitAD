# PREREG ADD174 AM1 — AUXIMAG on the shared A5000 pod

**Status:** frozen by the coordinator before any ADD174 selfcheck, smoke or run exists on the pod. It amends `PREREG_V8F_PROOF_ADD174.md` (sha256 74af68d2…, frozen 2026-12-03T12:38:13Z). Every clause of the card not named here stands as written. Register row H-V8F-PROOF-251, hold 180 (unchanged).

## 1. Why the route changes

On 2026-12-03 the PI gave the go for ADD174's 4 runs, at about 19:40Z ("Yes, go"). The route was the dev box, after the REFe MM's window.

The dev-box queue put the runs' start at about 14:30Z–19:30Z on 12-04 (ESTIMATED). The PI then chose the shared RTX A5000 pod twice:

* about 21:50Z: "Yes, use the pod";
* about 22:15Z: "Push 23 GB to the pod". This answered the choice between running ADD174 on the dev box before the REFe window and exempting v8proof from the pod's no-home-push rule.

## 2. Data identity on the pod (checked before any run)

* **Pushed byte for byte from home, each file hash-checked on the pod against its home hash** (`F:/TanitAD-scratch/v8proof/pod/push_pod.py`, records in `pod/push_state/*.done`):
  * the code tree `tree_b2` (the six patched files' sha256 as in `BUILD_ADD174.md`);
  * ADD156's rendered argvs and `AM1_RENDER.json`;
  * `REAL_CHECKS.json` (W = 5.503);
  * the label inputs (`v9_labels_union.npz` md5 9881b170…, `lead_union.npz`, `speed_union.jsonl`, `native_tracks_union.pt`, `join_union.npz`);
  * `p10_prior.pt`;
  * RH_s0 and RH_s1 `ckpt_last.pt`;
  * the banks s0 and s1 (the same per-base bank sha256 as `AM1_RENDER.json`);
  * the 4,512 corpus clips of `cache_union` (dev-box encode 361bc287), each checked against the union manifest's md5.
* **The 10,000 HF clips are repacked on the pod** by `l3_build.py tenk`. The tool is unedited except that the token path reads `/root/.hf_token` in place. It pulls from the same HF shard tars, each verified against the hub sha256. `verify_tenk.py` must PASS before any run. That needs three things for every clip:
  * the pod's source member md5 equals the home build's `src_md5`;
  * the kept key set is equal;
  * the clip file exists.
* **Why this proves tensor identity:** l3_build's control b1 checks, on both sides, that the kept tensors equal the source tensors byte for byte. So the pod's clip tensors equal the home clips' tensors.
* **The file md5 may differ:** `torch.save` writes a per-machine serialization id, and the trainer never reads clip-file md5s (`v8f_mini_data.py`).
* The union `manifest.jsonl` and `meta.json` are the home files.

## 3. Environment

* The pod venv `/workspace/v8proof/venv`: Python 3.13, torch 2.11.0+cu128, numpy 2.5.1, scipy 1.18.0. This is the dev-box set: torch 2.11.0+cu128, numpy 2.5.1, scipy 1.18.0, Python 3.13.5.
* The GPU differs: RTX A5000 on the pod against RTX 4060 for ADD156's runs.

## 4. Changes to section 3 and to A4 of section 10

* **The ordering clause is lifted for the runs.** The card had ADD174's runs start only after ADD156's CTL, CTLb and RKHI existed. That clause ordered one GPU queue on the dev box. It was never a precondition of any comparison. The reads in section 5 still need all nine checkpoints, so no read starts before ADD156's runs exist.
* **p1 stands as measured on the dev box** (`BUILD_ADD174.md`: the selfcheck half and the 20-step half both PASS).
* **On the pod, each run's own real-data selfcheck (CPU) must pass the dev-box chain's checks before its GPU step.** These are `b2/b2_chain.py`'s selfcheck rules:
  * SELFCHECK PASS;
  * declared-vs-built PASS;
  * G-LIVE pass;
  * `wm_aux_probe`: a non-zero predictor gradient at every level, every control exactly 0.0, i2 true, and the measured weight within 1 % of W.
  
  The PASS record binds the argv sha256 and the tree sha list.
* **Pod-vs-dev-box selfcheck identity (reported, deciding nothing):** the pod selfcheck of RKHI_s0 with `--wm-aux off --w-wm-aux 0.0` is compared with the dev-box `b2/real/RKHI_s0_off/selfcheck.json`.
  * The levers, the declared-vs-built record and the state-dict key set must be EQUAL, or the pod route is refused.
  * The loss terms are reported with their relative difference. CPU kernels can differ across machines, so a difference there does not refuse.
* **Compute:** the pod's GPU, under `flock /workspace/locks/gpu.lock`. No unit starts while `/workspace/locks/PRIORITY_refcv9` exists, and a running unit that sees it appear stops and resumes later from its checkpoint.
  * The 4 GPU-hour stop for the 4 runs stands, projected from a 60-step pod smoke of AXRK_s0 and AX1_s0 plus 900 s of start-up per run.
  * The hardware control in section 5 is outside that budget.
  * The GPU-hours are posted in `/workspace/SHARING.md` before the first run.

## 5. Added: the hardware control HW (one run)

* **Arm HW = RKHI_s0_pod:** ADD156's RKHI_s0 argv, with only the path flags changed to the pod copies, trained on the pod. Base RH_s0, seed 0, 3,000 steps, the same bank.
* **What it measures:** the hardware term `HW(cell) = RKHI_s0_pod − RKHI_s0` on the deciding cells of bar 4. These are the A4 L1 near slope and the A3 L1 k10 near `lead_gap` skill, plus every four-family cell. It is read with the same readers and estimators as the card.
* **Committed use, before any read exists:**
  * If |HW| ≤ |CTLb − CTL| on BOTH bar-4 cells, the card's pairs read as written: AXRK − RKHI and AX1 − CTL, cross-hardware.
  * If |HW| exceeds that floor on EITHER bar-4 cell, the deciding s0 pair of bars 1, 2 and 4 is AXRK_s0 − RKHI_s0_pod (same GPU), and the s1 pairs are reported with HW beside them. The card name then carries the suffix `-HWLIMITED`.
  * In both cases HW is reported beside every cross-hardware pair, per family, with its paired episode-cluster bootstrap interval.

## 6. Unchanged

These stand exactly as frozen in the card:

* the arms;
* W = 5.503;
* the bars;
* the names and their committed next arms;
* the four families (STRATEGIC in full);
* the evidence tier (T0 for A3/A4, T1-kin/hb0.2 for the families);
* the estimators;
* the i1 export before any read.
