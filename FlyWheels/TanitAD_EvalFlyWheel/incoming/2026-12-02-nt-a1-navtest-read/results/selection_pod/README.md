# X2 step 5: A1 snapshot selection on backend B_POD (2026-12-03)

**What this is.** RUNBOOK_X2X3 steps 3-5 run on the RunPod pod (backend B_POD, admitted by K0-POD PASS, `../k0pod/K0_POD.json`).
A1 = `nt-a1-s0`. Its five EMA snapshots (1,560 / 3,120 / 6,239 / 9,359 / 12,478) were rolled on the registered navtrain
selection sample (2,089 tokens) at two inference seeds (R8_LEGAL, R8_LEGAL_s1) and scored on the pod CPU. Then
`code/x2_read.py select` (= `nt_decide_rules.select`) read the 10 CSVs on the dev box.

**Selection is a procedural step, not a result.** The X2 result is the navtest read of the chosen snapshot against A0
(PREREG_NT_DECIDE). These sample numbers are never quoted as driving performance.

| EMA step | PDMS s0 | PDMS s1 | mean |
|---|---|---|---|
| 1,560 | 80.8411 | 80.3011 | 80.5711 |
| 3,120 | 85.4028 | 85.4509 | 85.4269 |
| 6,239 | 88.5269 | 88.4451 | 88.4860 |
| 9,359 | 89.2555 | 89.1762 | 89.2158 |
| **12,478** | 89.6729 | 89.4606 | **89.5668** |

MEASURED (`SELECTION.json`, CSVs in `scores/`). Tier: NAVSIM v1.1 PDMS, open loop, navtrain selection sample, B_POD.
Beside it, A0 (theta_DEC) on the same sample and backend read 76.5229 / 75.7525 (`../k0pod/K0_POD.json`).

* **chosen_step = 12,478** (highest two-seed EMA mean; registered rule, RUNBOOK step 5). **Final; RAW never chosen.**
* **F_inf = 0.1923** (mean over the 5 EMA snapshots of |s0 - s1|): the inference-seed spread on this sample.
* **plateau_holds = false**: EMA 12,478 - EMA 6,239 = 1.0808 > max(2 F_inf, 1.0) = 1.0. The curve was still rising at
  the end of A1's training. The flag enters the X2 verdict as registered (`nt_decide_rules.verdict(..., plateau)`).
* Count guards: 10/10 PASS (every CSV has the registered token count).
* RAW snapshots (reported beside, never chosen) are rolled after this on the pod and are not in this file.

Provenance: rolls `pod_sel.sh` (pod md5 58b20eba) 02:02-03:31Z, scoring 03:31-05:33Z; selection 05:34Z, dev-box chain
`sel_chain.sh` (log `sel_chain.log`). A1 checkpoints md5-checked against Thor's before rolling (`a1_md5.txt`, 13/13).
