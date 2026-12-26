# PREREG P9-EXIT-VLM-V2: a DEBIASED scoring instrument for the same Qwen3-VL-8B on the same 2,112 events

STATUS: written 2026-12-06 by the L-VLM v2 pod agent BEFORE any v2 pass on the main/shuffle arms exists; sealed at the bottom by `p9vlm_lib.seal_file`. The only v2 passes that ran before the seal are the dry run (section 6): 20 ids on the main arm and the 12 content-free passes; no bar was read.
Parent: `PREREG_P9_EXIT_VLM.md` (v1, sealed sha256 `dac2093fd4237f1b8745994a60f05c6ad64ed7dbdcdf9cfb04fb1a55381c13ca`) stays untouched and its verdict stays. This document changes ONE thing, the call rule (how the 4-way letter read is turned into a call), and nothing else. Same model, same revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, same pod, same frames, same prompt text, same events, same bars.

## 0. What v1 measured, and why this exists (MEASURED: `p9_exit/P9_VLM_RESULT.md`, `results/p9vlm_result.json`, landed 33f1fbc9)

* v1 verdict: **ARM MISS**. V1 recall 0.244 (11/45) MISS; V4 27/239 MISS; V5 (shuffled frames) RED as sealed (clause b needs shuffle <= V1 - 0.25); V0, V2, V3 PASS.
* Bias diagnostics: p_exit AUC POS vs NEG 0.767 (a weak pixel signal exists); **46.8 % of events flip their call between the two letter orders**; **156 of 161 exit calls are EXIT_R**; the content-free (`noq`) arm's call rate of 1.0 is a letter tie-break artefact.
* Reading: the instrument has a strong letter/position prior that swamps the image evidence. v1 averaged only 2 orders (canonical and reverse), which does not put every option in every position.

**HONESTY STATEMENT (binding on how this is reported).** v2 was designed AFTER seeing v1's MISS and its bias diagnostics. It runs on the SAME 2,112 events because no other labelled set exists. It is a **post-hoc instrument change with the bars held fixed**, NOT a fresh test: the design choices below were informed by what v1 got wrong, and a v2 PASS does not carry the evidential weight of a first-pass pre-registered PASS. The v2 verdict is reported ALONGSIDE v1, never instead of it. No design parameter below was tuned on any v2 output (none exists); every one is fixed from first principles or from the literature.

## 1. The debias (PRIMARY, the only decision rule)

1. **All 4 cyclic shifts of the option-letter order** (`p9vlm_lib.PERMS_V2`): in shift s, letter i (A..D) names canonical option (i+s) mod 4, canonical order = (EXIT_L, EXIT_R, NONE, UNSURE). It is a Latin square: every option sits at every letter position exactly once, so a pure letter prior cancels exactly in the shift average. Prompt text is byte-identical to v1's apart from the letter assignment (`build_prompt(perm_idx, design="v2")`).
2. **Contextual calibration** (Zhao et al. 2021, "Calibrate Before Use: Improving Few-Shot Performance of Language Models", arXiv 2102.09690; PUBLISHED, cited, **NOT banked in the Library**: `tools/kb_add.py` writes into a checkout this agent does not own; the Master Mind banks it): in each shift, divide each option's probability by its probability under a **content-free input in the same letter order**, then renormalise (`p9vlm_lib.calibrate`).
   * **The content-free input**: the SAME prompt (all 4 time labels, the same statements, the same letter order) with the 4 images replaced by **solid colour frames, 512 x 288: grey RGB(128,128,128), black (0,0,0), white (255,255,255)**. The content-free vector of a shift = the mean over these three kinds of the canonical-order letter-renormalised probabilities (Zhao et al. average several content-free inputs). 3 kinds x 4 shifts = 12 passes (arm `cf`), computed ONCE during the dry run on no event; the 4 vectors are frozen in section 6 and in `cf_vectors_v2.json` (md5 in section 6) before the seal. They are not recomputed and not edited afterwards.
   * Division floor `CF_FLOOR = 1e-3` on a content-free probability (a numerical guard from first principles: it bounds any option's boost at 1000x; no data chose it).
3. **Event call (`p9vlm_lib.event_call_v2`)**: calibrate each shift's canonical-order vector with ITS OWN shift's content-free vector, average the 4 calibrated vectors, **argmax**; the event is a VLM-EXIT iff the argmax is EXIT_L or EXIT_R; side = that option. **No threshold exists or is tuned**; ties go to the lower canonical index (as v1). `p_exit` = mean calibrated P(EXIT_L)+P(EXIT_R) (diagnostic AUC, no bar). A VLM-exit **clip** has at least one VLM-exit event (as v1).
4. Everything else as v1 section 1: first-token letter log-probabilities of one forward pass, renormalised over A..D, no generation, bf16, greedy; 4 frames per event at 512 x 288; the side is not given to the model; frames from `p9vlm_frames.py` already on the pod (8,448 jpg, unchanged).

Diagnostics added (NO bar, never a bar): shift-average WITHOUT calibration (V1/V2 rates), per-shift call rates and argmax-letter counts (the letter prior, before and after calibration), share of events whose 4 shift-wise calls disagree, calibrated option distribution of the event calls (is EXIT_R still ~97 % of exit calls?), side agreement, AUC.

## 2. Arms and compute

| arm | events | shifts | passes |
|---|---|---|---|
| main | 2,112 | 4 | 8,448 |
| shuffle (v1's 300: all 45 POS + 255 NEG by `sha256(b"P9VLM_SHUF_V1|"+id)`, derangement seed 20261208) | 300 | 4 | 1,200 |
| cf (content-free, once, in the dry run) | 3 kinds | 4 | 12 |
| dry run main (20 sealed dry-run ids) | 20 | 4 | 80 |

Full run = 9,648 passes; with the 92 dry passes 9,740. **ESTIMATED GPU time** = 9,648 x 0.34 s/pass (MEASURED v1 dry run median, `PREREG_P9_EXIT_VLM.md` 1a) = 3,280 s = **0.91 GPU-h** (+ ~15 s model load per 15-min chunk, ~5 chunks) against the **2 GPU-h cap**: the full 4 shifts fit, no 2-shift fallback. The `noq` arm of v1 is dropped (the content-free arm replaces its purpose). If the dry run's s/pass forces the estimate above 2 GPU-h, the run is NOT launched and the shortfall is reported to the PI.

## 3. Bars: EXACTLY v1's, same numbers, same regression arm (no bar moved)

Estimator: clip-cluster bootstrap (2000 reps, `default_rng(20261207)`, percentile 95 %), as v1.

| id | bar | PASS |
|---|---|---|
| V0 | >= 95 % of the 4 x 2,112 (event, shift) records present, parse mass (sum of the 4 letter probabilities) median >= 0.5, no throughput/WDDM stop | else VOID |
| V1 | recall on the 45 POS events: VLM-EXIT call rate >= 0.60 AND bootstrap lower bound >= 0.40 | pass |
| V2 | call rate on the 1,727 CoT-NEG bends <= 0.10 AND bootstrap upper bound <= 0.15 | pass |
| V3 | train4572 clips with >= 1 VLM-EXIT event >= 70 | pass |
| V4 | outside clips with >= 1 VLM-EXIT event >= 40 AND <= 94 | pass |
| V5 | deliberate-regression arm (frames shuffled across the 300 events, prompt unchanged, SAME v2 call rule and SAME frozen content-free vectors): shuffled call rate on the 45 POS <= 0.25 AND <= (v2 real recall V1 point - 0.25) | pass; **RED = the call is not read from the pixels; every other bar is void** |

**ARM PASS = V0 and V1 and V2 and V3 and V4 and V5.** Scorer: `p9vlm_score_v2.py <events_npz> <results_dir> cf_vectors_v2.json <out_json>` (it re-uses v1's constants; the unit tests pin the call rule).

## 4. Both outcomes committed

**PASS (all six).** Report it as a post-hoc-instrument PASS (section 0 honesty statement) beside v1's MISS. The VLM-EXIT labels may become the EXIT token source under v1 prereg section 4's PASS branch (new file names, wiring hops, G-DVB/G-LIVE entries, the PI's GPU go), with the reader warning that the instrument was changed after v1 and the labels are VLM labels checked on the 40 strips, not map truth. Because the events were reused, the PI's 40-strip blind check (v1 section 2 rule, applied to the v2 calls) is REQUIRED before the labels are used.
**MISS.** Say which bar and read it honestly. V5 RED = the call is not read from the pixels: the label is not usable and the debias did not rescue it. A miss with a debiased letter distribution (the diagnostics show the EXIT_R skew gone) means the 8B model's pixel signal is the limit: the next lever is a larger VLM on the same events (a new prereg and a PI go) or **L8, the predicted goal point**, or closing P9 as a token source, as v1 section 4. A miss with the letter skew still present means calibration did not remove the prior and is reported as such. **A v2 MISS does not reopen v1 and v2 is not tuned a second time on this event set**: a v3 would be a further post-hoc change on the same data and would need its own statement.

## 5. Mutation arms (test file `stack/tests/test_p9_exit_vlm_v2.py`, CPU, synthetic; each mutant must go RED)

The 4 shifts are a Latin square and shift 0 is canonical; v1's perms/prompt/un-mapping are unchanged by the design flag; v2 un-mapping follows the shift; a pure letter bias cancels exactly in the 4-shift average (and a single-shift mutant reads a sure exit); **an option bias that flips the argmax to NONE is restored by calibration** while the uncalibrated rule and an identity-prior mutant miss it; each shift's prior is applied to its own shift (a wrong-shift prior gives a different answer); the floor bounds the boost; the content-free record round-trip.

## 6. Dry-run record and frozen content-free vectors (no bar read)

Dry run 2026-12-06 on the shared A5000 pod (flock held), design v2, prompt version `p9vlm-2026-12-06-a` (text unchanged, letter orders changed): 20 sealed dry-run ids (seed 20261207) x 4 shifts = 80 main passes, plus 12 content-free passes. Parse mass (sum of the 4 letter probabilities): median 0.99999, min 0.99798 (bar for sealing: median >= 0.5); content-free mass median 0.99921. s/pass median 0.423, mean 0.465, max 1.689; median prompt 788 tokens. 2 of 20 dry events called EXIT by the calibrated rule (0 by the uncalibrated shift average). No bar was read. Passes for the full run: 9,648; ESTIMATED GPU time at the measured median 0.423 s/pass = 1.13 GPU-h (cap 2.0).

**Frozen content-free vectors** (canonical order EXIT_L, EXIT_R, NONE, UNSURE; mean over grey/black/white; per shift), file `cf_vectors_v2.json` md5 `c7f477860d91640d7b505b4e32997b64`:

| shift | EXIT_L | EXIT_R | NONE | UNSURE |
|---|---|---|---|---|
| shift 0 | 0.0009 | 0.0009 | 0.7279 | 0.2703 |
| shift 1 | 0.0098 | 0.0043 | 0.9505 | 0.0354 |
| shift 2 | 0.8587 | 0.0925 | 0.0014 | 0.0475 |
| shift 3 | 0.0156 | 0.0852 | 0.7751 | 0.1241 |

These four vectors are final. Artifacts: pod:/workspace/p9vlm/out/dry_v2/results_cf.jsonl and results_main.jsonl.

## 7. Code frozen with the seal, and what this does NOT claim

`p9vlm_lib.py` (adds `PERMS_V2`, `calibrate`, `event_call_v2`, `cf_vectors_from_records`; v1 functions unchanged, v1 tests green), `p9vlm_run.py` (flag `--design v2`, arm `cf`), `p9vlm_score_v2.py`, `pod_chunk.sh` (a `--design v2` argument passes through `"$@"`), `pod_dry_v2.sh`, `cf_vectors_v2.json`, `stack/tests/test_p9_exit_vlm.py` and `test_p9_exit_vlm_v2.py`. Bug fixes that change no formula, constant, grid or bar are allowed and logged with md5.
Not semantic exit truth, not deployability, not a driving result. No CoT or VLM label enters at inference. No bar is edited after the first full-run number exists.

## SEAL

(appended by `p9vlm_lib.seal_file`)
sha256: 54d61f51bef4b2388f5247b1ac517436c24eb6e216587dbd052a0333910ef03b
