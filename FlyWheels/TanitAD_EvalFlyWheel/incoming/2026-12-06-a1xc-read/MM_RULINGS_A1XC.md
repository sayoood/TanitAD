# MM rulings on the A1X-C read kit (MM 4a3d05, 2026-12-06, before any A1X-C snapshot was read on any set)

These answer `A1XC_READ_PLAN.md` sec. 5. They fill gaps; nothing in PREREG_NT_DECIDE, Amendment 2 or Amendment 3 is changed.

* **M1 Placement: the pod (B_POD).** A1's incumbent (89.5667), A0, A1 and the inference floors are banked on the pod. Per-token agreement
  across GPUs is only ~56 %, so a Thor read could not be paired with the banked pod rows without re-rolling A1, the incumbent and A0 there
  (~+3 GPU-h, ESTIMATED). Thor's GPU is also queued: V1, then the R10-BEV bind and arm.
* **M2 R2 carry-over: `--r2 apply`.** `AMENDMENT_ACK_X2X3.txt` R2 ruled the missing sec. 4.1 row (P >= L_D but the paired interval not
  above 0) to be **DATA NOT SHOWN**. Amendment 2 re-applies sec. 4.1 "unchanged". Carrying the ruling over maps A1 and A1X-C through the
  same table.
* **M3 Sample cross-check: ADDED, non-gating.** Re-roll A1's incumbent (`ckpt_ema_12478`, R8_LEGAL) on the pod sample beside the
  selection (~+15 min GPU, ~13 min scoring). It is reported beside the selection and cannot gate it: it is not in the sealed text. It
  measures whether the 12-03 banked 89.5667 reproduces on the same pod today.
* **M4 RAW order:** RAW rolls after the navtest read and is never chosen. This is A1's R3 ruling.
* **M5 Controls:**
  * K1-K4 ride on A1's `CONTROLS_B_final.json` (same data; INHERITED).
  * K0 (warm-start identity) does not apply to a warm restart. R1 (staging) and R2 replace it.
  * R2 is MEASURED: R2_PASS, 1,035 tensors bit-equal, 0 differ, num_updates 12,478 (landed 59c9958b; evidence
    `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-05-a1xc-suite-fix/r2fix/`).
* **M6 The read needs the PI's read go** (`REFCV10_PLAN.md` R1: "each NAVSIM read needs a go"). That covers the sample selection, the
  navtest read and RAW: ~3.8 pod GPU-h, ESTIMATED from A1's pod logs. Asked 2026-12-06. `AMENDMENT_ACK_A1XC.txt` is written only with the
  PI's go text, its date, the blob shas of P / A2 / A3 / `AMENDMENT_ACK_NT.txt`, and M2. `a1xc_navtest_read.sh` refuses without it.
