# P9 L-VLM result: sealed bars V0-V5 (Qwen3-VL-8B exit label)

Prereg `PREREG_P9_EXIT_VLM.md`, sha256 `dac2093fd4237f1b8745994a60f05c6ad64ed7dbdcdf9cfb04fb1a55381c13ca`: seal re-verified 2026-12-06 by an independent hash of the bytes above the final `sha256:` line (match). Scorer `p9vlm_score.py` unchanged; V1 and V2 were also recomputed independently from the raw JSONL (identical). Aggregates: `results/p9vlm_result.json`.

Evidence class: MEASURED (ours, `out/full/results_{main,shuffle,noq}.jsonl`, 4,224 + 600 + 600 passes, run finished ZZFULL_ALLDONE). This is a LABEL-quality evaluation, not a driving eval, so no eval tier applies. Estimator for every interval: clip-cluster bootstrap (2000 reps, seed 20261207): it answers "would another draw of CLIPS say this", and is blind to training and inference variance of the VLM.

## Verdict: ARM MISS. V1, V4 and V5 fail. V5 reads RED as sealed, so every other bar is void.

| bar | sealed rule | measured | verdict |
|---|---|---|---|
| V0 | >= 95 % records, mass median >= 0.5, no throughput stop | 4,224 / 4,224 records, mass median 0.99998, THROUGHPUT STOP count 0 | PASS |
| V1 | POS recall >= 0.60 and CI lower >= 0.40 | 11 / 45 = 0.244, CI [0.130, 0.370], n 45 events (44 clips) | MISS |
| V2 | NEG call rate <= 0.10 and CI upper <= 0.15 | 116 / 1,727 = 0.0672, CI [0.0543, 0.0813] | PASS |
| V3 | train clips with >= 1 exit event >= 70 | 115 clips (134 exit events of 1,817) | PASS |
| V4 | outside clips with exit in [40, 94] | 27 of 239 candidate outside clips (27 exit events of 295) | MISS (< 40, not decision-grade) |
| V5 | shuffled POS call rate <= 0.25 AND <= (V1 - 0.25) | shuffle 3 / 45 = 0.0667, CI [0, 0.156]; clause (a) met; clause (b) threshold is 0.244 - 0.25 = -0.006, so it cannot be met | RED as sealed |

Reading V5 honestly. By the sealed letter it is RED, and it was never going to be possible to pass it: when real recall V1 is below 0.25, clause (b) demands a negative rate. I do not move the bar. The substantive picture is mixed rather than clean: shuffled frames give 0.067 on POS and 0.082 on 255 NEG events (post-hoc, no bar), the same level as the real NEG rate 0.067, so the shuffle behaves like "NEG-like frames give about 7 %". Real POS 0.244 versus shuffled POS 0.067 is a gap of 0.18 with overlapping intervals at n 45. Mean p_exit: POS 0.461, NEG 0.259, POS-shuffled 0.297. So there is some pixel signal (diagnostic AUC of p_exit, POS vs NEG, 0.767), but the instrument did not demonstrably read the exit pixels at the sealed standard. The PI decides whether to treat V5 RED as void; the prereg says it voids everything.

## Diagnostics (no bar)

* Letter-order flip: 46.8 % of events change their call between the two letter passes. The label is highly order-sensitive.
* Side: of 161 exit calls, 156 are EXIT_R and 5 EXIT_L, while the events are 973 L / 1,139 R. Side agreement with the departure side 0.621, which is what a near-always-RIGHT caller gives. The model is not reading side.
* Calls on the 45 UNLABELED: 7 / 45 = 0.156, CI [0.047, 0.277].
* Question removed (noq): the scorer prints call rate 1.0. This is a tie-break artefact: with letters only, canonical means are about 0.25 each (A/B letter bias; 168 argmax EXIT_L, 132 EXIT_R). Read as pure letter-position bias, not an exit call.
* Whole-set argmax: 5 EXIT_L, 156 EXIT_R, 1,951 NONE, 0 UNSURE.
* Counts: outside yield 27 clips is below even the 40 floor; train yield 115 clips clears V3, yet the 134 train exit events sit on a pool where the reference CoT has only 45 POS and the VLM recovers 11 of them.

## Metric families (why each applies or not)

LONGITUDINAL, LATERAL: not applicable, there is no trajectory or controller here (n 0), this scores a classification label on 2,112 events. TACTICAL: the label is a maneuver-class reading (exit vs stays) so it is the only family touched: recall 0.244 on 45 POS, false-call 0.067 on 1,727 NEG, as above, but it is a label, not a decision-quality eval. STRATEGIC: unpaused since 11-16 but not applicable to this label read (no route or goal output).

## Control strips

40 strips (20 called EXIT, 20 called NONE, sampling rule sealed, `control_ids`) are built locally, named by event index, with the key file separate: `C:/Users/Admin/p9vlm_work/out/strips_LOCAL_ONLY/`. They carry no clip ids but stay local. The PI's marks are pending and carry no bar.

## Next lever (Rule Zero)

1. The prereg names L8 (predicted goal point, GPU-days, an architecture go, G-DVB entries, prior 0) or closing P9 as a token source. Both need PI decisions.
2. The only cheap rerun named is a larger VLM on the same 2,112 events: a NEW prereg, needs a larger weight download and pod GPU (new compute and download, needs the PI's go).
3. Zero-new-compute options (new prereg, cannot move these bars): the PI marks the 40 strips to see if V2's 116 NEG calls and the 11 POS hits are real exits (if the CoT reference missed true exits, V1 recall against it is understated); a re-score of the existing logits with a threshold on p_exit (AUC 0.767) would be post-hoc and cannot rescue the sealed arm. The right-side bias (97 % R) and 47 % order-flip suggest a side-aware prompt or per-side debiasing as a prompt change, which needs a rerun on the pod (about 30 min GPU, weights already there) under a new prereg.

## Frozen code md5 (written into the JSON)

See `results/p9vlm_result.json` `code_md5`. The test file `stack/tests/test_p9_exit_vlm.py` is not in this workspace: its md5 is UNVERIFIED here.
