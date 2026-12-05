# E-NS-HEAD result (pod, B_POD) -- A1's own 149-candidate fan holds a much better plan than A1 picks: HEADROOM

Master Mind, 2026-12-03. Prereg `../../fanhead/PREREG_A1_FAN_HEADROOM.md` (sha256 713edb4c) + `AMENDMENT-1` (988a0ed4, ckpt md5
corrected before any fan existed). Reader `../../fanhead/code/fan_headroom.py`. Read on the pod 2026-12-03T18:45:39Z.

**Tier:** T1-family NAVSIM v1.1 PDMS, non-reactive open loop. **H is an ORACLE ceiling (max over the fan, chosen with the
ground truth), never a capability claim.** Tokens: the 2,089-token navtrain selection sample (30 logs; never navtest).

## Outcome: HEADROOM (H >= 8.0), both seeds agree, all controls PASS

| seed | H = mean(oracle - own) x100 | log-cluster bootstrap (30 logs, B 2000, seed 0) | own PDMS | oracle PDMS | uniform random candidate |
|---|---|---|---|---|---|
| s0 | **9.9736** | [8.0922, 11.9101] | 89.6729 | 99.6465 | 53.4135 |
| s1 | **10.1997** | [8.2078, 12.1699] | 89.4606 | 99.6603 | 53.4379 |

Two-seed mean **H 10.0867**; inference floor F_H = |H_s0 - H_s1| = **0.2261** (H / F_H = 44.6). The interval answers "would
another draw of LOGS give this H" only; it is blind to training variance (one A1 training seed, H-ESTIM-SEED-1).

Where the gap sits (oracle - own, x100, s0 / s1): **EP 12.02 / 12.32, TTC 8.57 / 8.52**, NC 2.68 / 2.51, DAC 2.01 / 2.39,
comfort 0.00 / 0.00. A1's pick already has the fan's best PDMS value on 41.0 % / 40.4 % of tokens (the best index only
3.8 % / 3.6 %: ties at the top). Within a token, A1's selection score ranks the candidates' PDMS at mean Spearman 0.499 / 0.499.

## Controls (all PASS; `verdict/FANHEAD_VERDICT.json` -> controls)
* K1 fan identity: the dumped fan's own pick reproduces the banked seam on 2,089 / 2,089 tokens, max pose diff 0.0 (both
  seeds). K1-MUT (deliberately wrong pick) FAILS as required: 0 / 2,089, max pose diff 11.8 / 13.6 m.
* K2 ruler: the per-candidate scorer on the own pick vs the harness CSV: 2,089 / 2,089 within 1e-3, max diff 2.98e-08.
* K3 fan shape (2089, 149, 8, 2), all finite; K4 selection index in range; K5 token coverage 2,089 everywhere.
* SMOKE (`identity/`): the dumping roll is bit-identical to the banked roll on 20 tokens (tol 0.0); mutation RED.

## Four families: the PDMS-oracle pick vs A1's own pick, against the human log (paired log-cluster bootstrap, 30 logs)
`verdict/families_oracle_minus_own_s{0,1}.json` / `.log`. d = oracle - own; every interval excludes 0, both seeds.

| family | metric | s0 | s1 |
|---|---|---|---|
| ADE | ade_m / fde_m | +0.921 [0.791, 1.041] / +2.227 | +0.931 [0.802, 1.050] / +2.253 |
| LONGITUDINAL | speed MAE m/s / along-track m / accel MAE | +0.523 / +0.792 / +0.309 | +0.524 / +0.792 / +0.310 |
| LONGITUDINAL | distance keeping | UNAVAILABLE (no lead-agent track on the NAVSIM bridge, n 0; a work item) | same |
| LATERAL | cross-track m / heading deg / yaw rate / curvature | +0.353 / +3.00 / +0.054 / +0.0169 | +0.365 / +3.06 / +0.054 / +0.0170 |
| TACTICAL | traj lat correct / lon correct | -0.229 / -0.236 | -0.224 / -0.243 |
| STRATEGIC | -- | UNAVAILABLE (NAVSIM scores no strategic decision; the bridge exports none, n 0) | same |

**Reading:** the plans NAVSIM scores best are FURTHER from the human on every computable family (most of the gap is EP:
the oracle drives more progress than the human did). A selector trained purely on PDMS targets will trade imitation for
PDMS; every L7-NS read therefore reports the four families beside PDMS, and separated-worse family rows go to the PI.

## Disclosures
1. **First read refused (K5), kept:** `verdict/FANHEAD_VERDICT_REFUSED_K5_average_row.json`, `read_REFUSED_K5_average_row.out`.
   NAVSIM appends an `average` aggregate row to each score CSV; the harness reader counted it as a 2,090th token. The fix
   drops only that row (as `navsim_bars8.read_scores_csv` does) and K5 still fails on a real extra token
   (`fanhead/tests/test_harness_average_row.py`). **H was visible in the refused read (10.0867) before the fix; the fix
   touches no threshold, definition or input, and H is identical in both reads.**
2. The families step of the first run failed (rc 20, the families tool was not in the pod tree); the tool was shipped with
   the kit (`fanhead/pod/pod_fanhead.sh` FAM=) and the re-run (`provenance/pod_fanhead_r2.out`) skipped every finished stage.
3. **The prereg says "38 logs"; the sample has 30.** 38 is the number of metadata pickles SCANNED when the sample was fixed
   (`NAVTRAIN_SAMPLE_TOKENS.json`: n_metadata_pickles_read 38, n_logs 30; inputs manifest n_logs 30). The reader takes the
   clusters from the data (n_clusters 30), so H and its intervals are unaffected. RETRACTION_LOG R-FANHEAD-LOGS-1.
4. Winner's curse: A1 was CHOSEN on this sample, which places its own pick optimistically and can only shrink H.

## Next lever (Rule Zero): `../../l7ns0/PREREG_L7NS0_RERANK.md`, sealed in the same commit as this result
The committed step 2 (prereg section 4) is the L7-NS pilot on a navtrain-TRAIN fan bank. Its inputs are not on the pod: A1's
training frames and a train-token metric cache live on Thor, which is training E3 (no compute there until ~12-04 11:40Z,
ESTIMATED). The cheapest experiment that can run now: a zero-GPU re-ranker over A1's OWN fan outputs (candidate geometry +
A1's selection scores; no ground truth, no scene features), 5-fold log-disjoint CV on this sample, then one navtest read if
it clears +1.0 PDMS. It tells how much of H is reachable without scene context, and it ships if it clears the bar.

## Files
* `verdict/` FANHEAD_VERDICT.json, read.out, the refused read, families (+ the families tool as run, `.fh.py`), oracle seams.
* `roll/` the run's own seams + manifests (`seam_R8_LEGAL*.npz`) and `fan_dump_record.json`.
* `identity/` SMOKE FANID + mutate records. `provenance/` pod_fanhead.out, pod_fanhead_r2.out, fanhead_chain.out,
  smoke_score.out, score_s{0,1}.out, `md5_pod_fanhead.txt` (pod md5 of all 4,208 pulled files).
* NOT in git (sizes): the fans `fan_R8_LEGAL{,_s1}.npz` (20.0 MB each; sha256 in the verdict's inputs_sha256) and the
  per-candidate score npz `scores_s{0,1}/` (2,089 x 2 files, 4.2 GB). Copies: the pod `/workspace/r8ns/nt/x2x3/fanhead/`
  and `E:/Projects/TanitAD-artifacts/mm/x2pod/fanhead_out/` (md5 equal). The fans are re-creatable (the dumping roll is
  bit-identical, SMOKE); the scores are re-creatable from the fans (K2).
