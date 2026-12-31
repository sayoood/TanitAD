# PREREG ADD174 AM2 — all nine arms on one GPU

**Status:** frozen by the coordinator on 2026-12-04, before any selfcheck, smoke or run output exists on the pod. It amends `PREREG_V8F_PROOF_ADD174_AM1.md` (sha256 7128b27e…) section 5. Everything else in the card and in AM1 stands.

* **What changed:** ADD156's 7 runs move to the same RTX A5000 pod (`anticopy/PREREG_V8F_PROOF_ADD156_AM2.md`). The reused arms CTL, CTLb and RKHI are therefore trained on the same GPU, with the same trainer flag-off path (p1), as AXRK and AX1.
* **Effect on AM1 section 5's hardware control HW:**
  * There is no dev-box RKHI_s0 to compare against, and every deciding pair of bars 1–4 is a same-GPU pair.
  * HW is not run as a separate arm. Its recipe (ADD156's RKHI_s0 argv with pod paths) is exactly ADD156's RKHI_s0 on the pod.
  * The `-HWLIMITED` suffix cannot arise.
* **Pod order** (short jobs, s0 first, so the s0 reads can start earliest): RKHI_s0, CTL_s0, AXRK_s0, AX1_s0, CTLb_s0, RKHI_s1, CTL_s1, AXRK_s1, AX1_s1, RKLO_s0, RKLO_s1.
* **Budgets (separate):**
  * ADD156's 7 runs: 6 GPU-h.
  * ADD174's 4 runs: 4 GPU-h.
  
  Both are projected from one pod smoke (60 steps each of CTL_s0, RKHI_s0, AXRK_s0, AX1_s0).
