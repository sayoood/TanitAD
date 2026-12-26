# X2 RESULT -- H-NT-DECIDE-1 navtest read on backend B_POD (2026-12-03): **UNDERTRAINED**

A1 = `nt-a1-s0` EMA 12,478 (theta_DEC fine-tuned on NAVSIM navtrain, refc architecture unchanged; chosen by the registered
rule, `../selection_pod/`). A0 = theta_DEC (`ckpt_wiseft_mod2_DEC.pt`, md5 dad4cb5b5fb3...). Every paired arm rolled AND scored
on the pod (ADDENDUM2_POD P3). All MEASURED. Tier: **T1-family, NAVSIM v1.1 PDMS, non-reactive OPEN LOOP**, RunPod RTX A5000
roll + pod CPU scorer (the reader's `tier` string says "Thor CUDA / Thor CPU": hard-coded in `x2_read.py`; the backend is B_POD).
Estimator: paired navsim log-cluster bootstrap, B 2000, seed 0, 136 logs (sensitivity: 44 nuplan drives), n 12,146 tokens.
It answers *another draw of logs*; inference variance = F_inf; training variance = A1r (not trained; one training seed).

## PDMS (x100)

| | s0 | s1 | mean |
|---|---|---|---|
| **A1** | 83.3449 | 83.2153 | **83.2801** (= P) |
| **A0** | 70.0815 | 70.2211 | **70.1513** |
| A1 - A0 | **+13.2634** [12.155, 14.400] | **+12.9942** [11.849, 14.188] | +13.1288 [12.031, 14.304] (seed-mean pairing, beside) |
| floors | STOP 61.8202 | PRIOR_ha0p 58.6613 | A1 - PRIOR +24.68 / +24.55 |

Separated above 0 at log_name AND nuplan_drive at BOTH inference seeds. F_inf on navtest: A1 0.1296, A0 0.1396.
Sub-scores A1 - A0 (s0 / s1, all separated): NC +5.20 / +5.07, DAC +6.26 / +6.21, TTC +8.69 / +8.55, EP +14.31 / +13.94,
C +0.05 / +0.07. Command cells: straight (n 8,070) 85.55 vs 73.08, +12.47 [11.25, 13.64]; turn (n 4,076) 78.99 vs 64.15,
+14.84 [12.82, 16.90] (s0).

## The registered verdict (PREREG_NT_DECIDE sec. 4.1, L_D 84.5 from AMENDMENT_ACK_NT.txt)

* P 83.28 < L_D 84.5, and the plateau rule FAILS on the selection sample (EMA 12,478 - EMA 6,239 = 1.08 > max(2 F_inf, 1.0))
  -> **UNDERTRAINED**: "not a verdict about sensors. The next lever is extending to 4 epochs (PI compute)."
* |P - L_D| = 1.22 > 1.0 -> no boundary band -> `needs_A1r_replicate` false (sec. 4.3).
* Split (sec. 4.2, reported under every verdict): **D = 0.697** (share of the full REFe gap 70.15 -> 88.99 closed),
  **D_M = 0.918** (share of the method-matched gap 70.15 -> 84.46 closed) -> committed reading for D_M >= 0.8:
  **"keep the refc trunk, port the PDM scorer first"**. Residual to REFe 88.99: 5.71 (scorer/route-goal + cameras + backbone).

## The four metric families (RUNBOOK step 11; `families_*.json`, paired_families_navsim.py, same 136-log bootstrap; P1/P2/P3 PASS)

A1 - A0, s0 / s1 (negative error = A1 better):

| family | metric | s0 | s1 |
|---|---|---|---|
| ADE | ade_m | **-0.659** [-0.725, -0.601] | **-0.666** [-0.730, -0.607] |
| LONGITUDINAL | speed MAE m/s | -0.346 [-0.380, -0.316] | -0.350 [-0.383, -0.318] |
| | along-track MAE m | -0.558 | -0.563 |
| | distance keeping | UNAVAILABLE: no lead track on the NavSim bridge, n 0 | |
| LATERAL | cross-track MAE m | -0.191 [-0.219, -0.164] | -0.193 |
| | heading MAE deg | -1.50 [-1.71, -1.29] | -1.51 |
| | yaw-rate MAE rad/s (pair-masked) | -0.0184 | -0.0185 |
| | curvature MAE 1/m | -0.0052 | -0.0053 |
| TACTICAL | lat decision agreement | +7.6 pp [6.3, 9.0] | +7.6 pp |
| | lon decision agreement | +15.4 pp [14.0, 17.0] | +16.0 pp |
| STRATEGIC | -- | UNAVAILABLE: NavSim scores no strategic decision and the bridge has no strategic output, n 0 | |

A1 - PRIOR_ha0p (model-free): ADE -0.762 / -0.764 m, heading -3.29 deg, lat +13.2 pp, lon +13.1 pp: A0's ADE was only
~0.10 m better than the model-free prior on navtest; A1 adds ~0.66 m.

## Controls (every one PASS before the verdict)

K0 on B_POD = **K0-POD** (ADDENDUM2_POD line 20, registered before any pod number; PASS, `../k0pod/K0_POD.json`): A0 sample
76.52 / 75.75 vs Thor 76.36 / 75.68, inside +-1.36. K5 BLIND 23.06 < STOP 67.57; wrong-token turn cell 69.74 < 88.08; K6 self-pair
0 and shuffle widens; K7 trunk moved; identical tokens all arms; scorer count guards PASS on every arm; REFe P2 reads 88.98 (88.99);
REFe method arm reads 84.4561 (84.46; `refe_method_check_only/`, see below).

## MM rulings and incidents (all before the verdict was read)

1. **Thor-K0 vs K0-POD.** The first read (`X2_VERDICT_REFUSED_thorK0_on_BPOD.json`) stopped STOPPED_CONTROL_FAILED on
   `K0_A0_sample_reads_76.36_75.68` (tol 0.01): the reader's K0 is Thor's identity check, which ADDENDUM2_POD REPLACES on
   B_POD by the +-1.36 band. The read was repeated without the pod's A0 sample CSVs, so the reader skips its Thor-K0 and the
   registered K0-POD PASS stands in. No other input changed; no control was relaxed. The refused file is kept.
2. **REFe method arm has no counts.json** (banked with a report.json): the guarded read would refuse it, so it is read once in
   `refe_method_check_only/` (same reader, same A1/A0 CSVs, --no-require-counts); only its REFe_method_reads_84.46 control is quoted.
   D_M uses the constant 84.46 (`nt_decide_rules.py:53`).
3. **A truncated metric-cache file on the pod** (token 2fd327a8eff250ba: 32,768 of 212,184 B, mtime 1970, under rsync rc 0; the
   transfer md5-checked only .pt files) failed every shard k2of4 scoring job. Fixed from Thor (md5 dc9080f7); a path + size audit of
   all 23,850 transferred files found no other mismatch (`xfer_audit/`); only the six failed jobs were re-run (`pod_nt_rescore.sh`,
   their failed outputs kept as *.failed_eof on the pod); PRIOR_ha0p k2, started after the fix, passed first time.
4. The roll launcher's `ps -u nvidia` python_busy guard is blind on the pod (no such user); correctness unaffected.

## Next lever (Rule Zero)

UNDERTRAINED names it: **extend A1 to 4 epochs -- PI compute** (A1 took 114,051 s = 31.7 h for 12,478 steps on Thor, 9.1 s/step;
+2 epochs ~32 h as a continuation, a fresh 4-epoch schedule ~63 h, ESTIMATED; navtrain data lives on Thor, which E3 holds until ~12-04).
D_M 0.918 adds the committed refcv9 reading: keep the refc trunk; port the PDM scorer first.
