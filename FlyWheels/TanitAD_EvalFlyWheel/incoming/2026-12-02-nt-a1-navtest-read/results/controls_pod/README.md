# X2 controls on backend B_POD (RUNBOOK_X2X3 steps 2 + 6, chosen EMA 12,478), 2026-12-03

`pod_ctrl.sh 12478` under `pod_gpu_stage.sh`, ZZCTRL_ALL_PASS at 07:21:47Z (`pod_ctrl.out`). All MEASURED on the pod.
Every control must pass before the navtest read (PREREG 5/8); `pod_nt.sh` refuses without ZZCTRL_ALL_PASS.

| control | known value | read | verdict |
|---|---|---|---|
| K0W: every tensor of A1's warm-start saves (ckpt_0, ema_0) == theta_DEC | equal | equal (`K0_weights.json`) | PASS; mutation arm FAILS as required (`K0_weights_MUTATE.json`) |
| K7: the trunk actually trained (snapshots differ from theta_DEC; grad share at 1000/6250/12450) | moved | moved (`K7.json`) | PASS; mutation arm FAILS as required (`K7_MUTATE.json`) |
| K6: the estimator reads its known values on the chosen snapshot's seed-0 sample CSV | self-pair 0 [0,0], shuffle widens | self-pair 0.0 [0.0, 0.0] over 30 log clusters; token-shuffled pair widens (`K6.json`); drive level CANNOT-RULE on the sample (7 drives < 8) | PASS |
| STOP re-scored on the pod, same 2,089 sample tokens | Thor 67.57 | **67.5714** | (K5 baseline) |
| K5 clause 1: BLIND (nav withheld, scene blank) < STOP, same backend + tokens | BLIND < STOP | **23.0600 < 67.5714** | PASS |
| K5 clause 2: TURN_L/TURN_R swapped -> turn-cell PDMS falls | wrong < legal | **69.7380 < 88.0811** (n_turn 645; straight cells identical 90.3839, n 1,444) | PASS |
| K5 self-test (`pod_k5_check.py --self-test`) | regression arm must read FAIL | good PASS, regression FAIL, control_ok | PASS |

Tier: NAVSIM v1.1 PDMS (x100), open loop, navtrain selection sample, B_POD. These are controls, never results.
RAW snapshots (reported beside the selection, never chosen) are in `../selection_pod/SELECTION_with_raw.json`: two-seed
means 1,560 87.15 / 3,120 87.43 / 6,239 88.61 / 9,359 88.85 / 12,478 89.20 (EMA chosen 12,478 = 89.57 unchanged; count guards PASS).
