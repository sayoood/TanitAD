# P9 L-VLM v2 result: sealed bars V0-V5 (Qwen3-VL-8B exit label, debiased call rule)

Prereg `PREREG_P9_EXIT_VLM_V2.md`, sealed sha256 `54d61f51bef4b2388f5247b1ac517436c24eb6e216587dbd052a0333910ef03b` (verify_seal OK, 2026-12-06). `cf_vectors_v2.json` md5 `c7f477860d91640d7b505b4e32997b64` (matches the value frozen before the full run). Scorer `p9vlm_score_v2.py` unchanged. Pod run ended `ZZFULLV2_ALLDONE` (main 8,448/8,448, shuffle 1,200/1,200 passes). Pulled results sha256-verified against the pod (raw/results_sha256.txt).

Evidence class: MEASURED (ours; `p9vlm_v2_score.json`, `raw/`). Label-quality evaluation, not a driving eval, so no eval tier applies. Estimator: clip-cluster bootstrap (2000 reps, seed 20261207); it answers "would another draw of CLIPS say this" and is blind to VLM training and inference variance. POST-HOC INSTRUMENT: v2 was designed after v1's MISS on the same 2,112 events (prereg section 0); this verdict is reported BESIDE v1, never instead.

## Verdict: ARM MISS. V1, V2 and V5 fail. V5 reads RED as sealed, so every other bar is void.

| bar | rule | v2 | v1 | v2 verdict |
|---|---|---|---|---|
| V0 | >=95 % records, parse mass median >=0.5, no throughput stop | 8,448/8,448, mass median 0.99999, `THROUGHPUT STOP` count 0 | PASS | PASS |
| V1 | POS recall >=0.60 and CI lower >=0.40 | 22/45 = 0.489, CI [0.341, 0.644] | 0.244 [0.130, 0.370] | MISS (rate and lower bound both short) |
| V2 | NEG call rate <=0.10 and CI upper <=0.15 | 0.189 (327/1,727), CI [0.170, 0.210] | 0.067 | MISS (new failure: debias bought recall with false calls) |
| V3 | train clips with exit >=70 | 319 | PASS | PASS |
| V4 | outside clips with exit in [40, 94] | 65 of 239 | 27, MISS | PASS |
| V5 | shuffled POS rate <=0.25 AND <= V1 - 0.25 | 11/45 = 0.244, CI [0.130, 0.378]; clause (a) met; clause (b) threshold 0.489 - 0.25 = 0.239, missed by 0.0056 (a quarter of one event) | RED | RED as sealed |

ARM_PASS = False. V5 RED: by the prereg, the call is not read from the pixels at the sealed standard, and every other bar is void. The bar is not moved.

## Reading it honestly

* The letter prior is gone as designed: uncalibrated per-shift exit-call rates were 0.025 / 0.009 / 0.929 / 0.118 (the prior dominates, shift 2 calls exit 93 %), calibrated 0.270 / 0.123 / 0.255 / 0.275. EXIT_R share of exit calls fell from 156/161 (v1) to 295/439 (67 %); EXIT_L 144. Side agreement with the reference side on exit calls 0.569.
* But the pixel signal did not improve: diagnostic AUC of p_exit, POS vs NEG, 0.743 (v1 0.767, no bar). Calibration raised the overall exit-call rate on both POS and NEG roughly in proportion (POS 0.244 to 0.489, NEG 0.067 to 0.189), which is a threshold shift, not better separation.
* Post-hoc, NO BAR, not promotable: on the 300 shuffle events, shuffled frames call exit at 0.244 on POS and 0.231 on 255 NEG, versus real 0.489 on POS and 0.188 on the same NEG. So real POS beats shuffled POS by 11 events of 45 (a visible gap), but the shuffled NEG rate equals the real NEG rate: the NEG false-call rate is the instrument's content-free floor after calibration, not a pixel reading. Mean p_exit POS 0.545, NEG 0.284, shuffled POS 0.332.
* Unlabelled events: exit call rate 0.444 (n 45), no bar. Calibrated shift flip share 0.243 (uncalibrated 0.920).
* Summary: the 8B model carries some exit signal on POS (22 vs 11 hits) but the calibrated rule cannot meet V2 and V5 together. Per prereg section 4 ("miss with a debiased letter distribution"), the 8B pixel signal looks like the limit.

## What the prereg commits next (Rule Zero)

Prereg section 4 names: (1) a larger VLM on the same events (new prereg and a PI go, GPU on the pod), (2) L8, the predicted goal point, (3) closing P9 as a token source. v2 is not tuned a second time on this event set (a v3 would be a further post-hoc change). A threshold re-score of the existing p_exit (AUC 0.743) would be post-hoc and cannot rescue the sealed arm. Blocked on: GPU and PI go for (1); (2) is a separate work package. The one zero-GPU item: the PI's 40-strip blind check (v1 prereg section 2), which would show whether the CoT-NEG reference missed true exits (V2 false calls would then be partly real exits). It needs the PI's marks, no compute.

Not semantic exit truth, not deployability, not a driving result. Families: LONGITUDINAL, LATERAL, STRATEGIC not applicable (no trajectory or route output); TACTICAL touched only as a maneuver-class label.

Files: `p9vlm_v2_score.json`, `raw/` (STATUS, driver/log ZZ lines, post-hoc diagnostic, results sha256). `results_*.jsonl` and `events_vlm_LOCAL_ONLY.npz` stay local.
