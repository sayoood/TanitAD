# PREREG P9-EXIT-VLM (DRAFT, NOT SEALED): an offline VLM exit label on the held front-wide pixels

STATUS: DRAFT written 2026-12-06 by the L-VLM data agent. It is NOT sealed because (1) no VLM weights are cached on the dev box and the download needs a go (HANDOFF_P9VLM.md),
and (2) the dry run on <= 20 events, which fixes the exact prompt and the output format, has not run. After the dry run: fill the two `FILL` fields in section 1, rename this file to
`PREREG_P9_EXIT_VLM.md`, and seal it with `p9vlm_lib.seal_file(path)` BEFORE the full run. No bar below is read on the dry run.
`PREREG_P9_EXIT.md`, `PREREG_P9_EXIT_V2.md` and `PREREG_P9_EXIT_GEOM.md` (sha256 31f46b3d...9b4a) stay sealed and untouched. This is the named MISS-branch arm of GEOM (section 5, "L-VLM"); PI go 2026-12-06 "go for the VLM exit labels".
Labels may use anything offline. The VLM label is NEVER an inference input (vision-only inference; the label only builds the EXIT token source and the exit eval set).

## 0. Facts read before this draft (evidence class in brackets)

* MEASURED (`p9geom_results.json`, `P9_GEOM_RESULT.md`): EXIT-GEOM path-only turn-excluded events: train4572 1,817 events on 1,416 clips (reference POS 45 on 44 clips, NEG 1,727, UNLABELED 45); outside 470 clips: 295 events on 239 clips (50.9 % of the outside clips are candidates, "mostly bends" is the v2 author's reading, not measured). Re-counted by `p9vlm_events.py` 2026-12-06: 2,112 events, 0 without a local mp4.
* MEASURED: path-shape features separate poorly (SCORE AUC 0.671, 0 of 470 outside clips pass the GEOM threshold). So GEOM's reference-noise caveats stand: NEG is contaminated by CoT misses, POS by CoT over-calls. A VLM label is a THIRD reading, not ground truth.
* Bars carried over from the v2 sealed prereg: the X1/G5 analog (train clips >= 70) and the decision-grade outside n (>= 40; and <= 94, the GEOM G4 rate bound 0.20 that says "no longer mostly bends").
* Pixels: front-wide mp4 on C: (`camera_front_wide_120fov` 4,719 clips; r0 500 clips), timestamps parquet per clip, same clock as `row__now_s` (checked on one clip: video -0.133 s..20.0 s, now_s 0.26..20.2 s).

## 1. (a) The question per event

* **Population**: all 2,112 candidate events (1,817 train4572 + 295 outside). Event = (clip, side, run start t0, run end t1) of R-EXIT-2P exactly as GEOM section 1.
* **Frames** (front-wide, 4 per event, GEOM section 5): times t0, t0 + 2.0 s, t1, t1 + 4.0 s, each clamped to the video span, nearest timestamp, resized to 512 x 288 (JPEG q90). Code: `p9vlm_frames.py`.
* **Model**: FILL (model id, source, size, quantisation, revision hash; chosen by the PI's download go). Runs at the loader defaults, bf16 compute, greedy (no sampling exists: the answer is a logit read, section below).
* **Prompt**: `p9vlm_lib.build_prompt` version `p9vlm-2026-12-06-a`, one user turn = the 4 images then the text: the 4 time labels, "During this time the car's path turned away from its previous heading.", the 4 lettered statements
  (A exit LEFT onto an exit / slip road / ramp; B exit RIGHT; C stays on its road: bend, curve, lane change, ordinary junction or side-street turn; D cannot be told), "Answer with one letter only."
  The side is NOT given to the model. FILL: final prompt bytes md5 after the dry run (a format-only fix found on the dry run is allowed here and is the only edit allowed).
* **Answer parse**: no generation. One forward pass; the log-probabilities of the first-token ids of "A", "B", "C", "D" at the answer position, renormalised over the four (the unrenormalised mass is stored; dry run must show mass >= 0.5 on the median event, else the format is fixed before sealing).
* **Two letter assignments** (canonical and reversed, `PERMS`), because option order is not inert (`vlm_semantic_labels.py` measured +8.9 pp turn recall from order). Probabilities are mapped back to the canonical options (EXIT_L, EXIT_R, NONE, UNSURE) and averaged over the two passes.
* **Call rule** (`p9vlm_lib.event_call`): the event is a **VLM-EXIT** iff the argmax of the averaged canonical probabilities is EXIT_L or EXIT_R. A VLM-exit **clip** has at least one VLM-exit event. `p_exit` = averaged P(EXIT_L) + P(EXIT_R) is stored (diagnostic AUC against the reference; no bar on it).
* Resumable JSONL, one line per (event, pass); STATUS json; GPU only under `devbox_gpu.lock`; a throughput stop if 10 of the first 20 passes exceed 15 s (WDDM spill guard).

## 2. (b) The reference and its noise, and the hand-checkable control

* Reference = the GEOM labels: POS 45 (CoT-confirmed exit, 44 clips), NEG 1,727 (clip has no CoT exit anywhere), UNLABELED 45 (never scored). The CoT is a teacher read of ~20 % of the rows: a true exit it missed sits in NEG (so NEG call rate over-states the false-call rate), and its over-calls sit in POS (so recall is a mixed quantity). The reference is agreement, not truth.
* **Control strips (for the PI's visual check; the sampling RULE is sealed, not the result)**: after the main arm, 20 events the VLM calls EXIT and 20 it calls NONE/UNSURE, chosen by the smallest `sha256(b"P9VLM_CTRL_V1|" + event_index)` within each call class (`p9vlm_lib.control_ids`). One 2 x 2 JPEG strip per event (the 4 frames), named by event index (no clip id), kept local; 40 strips. A reviewer marks each "exit / not exit / cannot tell" blind to the VLM call (the call is in a separate key file). No bar is attached to the PI's marks; they are reported as the human check of the label noise.

## 3. (c) Bars, both outcomes committed

Estimator: clip-cluster bootstrap (resample clips with replacement, 2000 replicates, `default_rng(20261207)`, percentile 95 %): answers "would another draw of CLIPS say this". It is blind to the VLM's inference variance; that is probed by the second letter pass (V6, diagnostic) and a rerun is NOT part of this prereg.

| id | bar | PASS | MISS |
|---|---|---|---|
| V0 | pipeline sanity: >= 95 % of the (event, pass) records are present, parse mass (sum of the 4 letter probabilities) median >= 0.5, and no WDDM-spill stop | bars below are read | **VOID**: fix and rerun, no verdict |
| V1 | **recall on the 45 POS events**: VLM-EXIT call rate >= 0.60 (point) AND bootstrap lower bound >= 0.40 | pass | MISS |
| V2 | **call rate on the 1,727 CoT-NEG bends** <= 0.10 (point) AND bootstrap upper bound <= 0.15 | the VLM separates exits from bends on the reference | MISS: it calls bends exits (or the CoT missed many true exits; reported with the strips) |
| V3 | **train yield**: train4572 clips with >= 1 VLM-EXIT event >= 70 (the X1/G5 analog) | token source at least the CoT size | MISS |
| V4 | **outside yield**: outside clips with >= 1 VLM-EXIT event >= 40 AND <= 94 (rate <= 0.20 of 470) | decision-grade and no longer mostly bends | < 40: not decision-grade; > 94: still mostly bends |
| V5 | **deliberate-regression arm (frames shuffled across events)**: `p9vlm_run.py --arm shuffle`: 300 events = all 45 POS + the 255 NEG of smallest `sha256(b"P9VLM_SHUF_V1|" + id)`; event i is shown the frames of the partner in a fixed derangement (seed 20261208), prompt unchanged. It must read chance: shuffled call rate on the 45 POS <= 0.25 AND <= (real recall V1 point - 0.25) | the instrument measures the frames | **RED: the call is not read from the pixels of the event; every other bar is void** |

**ARM PASS = V0 and V1 and V2 and V3 and V4 and V5.** Each bar is reported PASS / MISS with its interval; the verdict is the conjunction.
Diagnostics, no bar: AUC of `p_exit` vs reference (POS vs NEG) with interval; side agreement (VLM side vs the event's departure side) on the VLM-EXIT events; the "question removed" arm (`--arm noq`, same 300 events, letters only, no statements) call rate; letter-order sensitivity (share of events whose call flips between the two passes); calls on UNLABELED; the 40 strips and the PI's marks.

## 4. (d) Named next arms, both outcomes

**PASS.** VLM-EXIT labels become the EXIT token source: patch store v3 under NEW names (`exit_nav_patch_vlm_train4572.npz`, `exit_eval_outside_vlm.npz`; v1/v2/GEOM files are never overwritten; per-clip stores stay local, no clip id in git), token interval `[t_r0 - PRE_S, t_r1]` with EXIT winning over TURN (v2 section 1(b)); the outside VLM-EXIT clips are the exit eval set.
Wiring hops unchanged from `P9_V2_BUILD.md` (nav vocab 3 -> 5, non-zero init of rows 3 and 4, G-DVB entry, G-LIVE non-zero gradient on rows 3 and 4 with a zero control, G-EVAL twin, patch-ignored regression arm, loader checks `base_npz_md5` / `row_k_sha256` / this prereg's sha256, eval twin on the outside clips). Then EXIT-ON vs EXIT-OFF plus a replicate on the outside set needs the PI's GPU go. A reader warning goes with the labels: they are VLM labels checked on 40 strips and the 45 CoT exits, not map truth.
**MISS.** Say which bar and read it honestly: V5 RED = the label is not usable; V1 miss with V2 pass = the VLM does not reproduce the CoT exits (CoT over-calls or VLM blind); V2 miss = bends read as exits (read the strips: if the PI's marks say the "bends" are exits, the CoT reference missed them and the VLM may be right: then the PI decides); V3/V4 miss = no yield. The next lever is **L8, the predicted goal point** (`REFCV10_PLAN.md` L8, GPU-days, an architecture go and G-DVB entries, the plan's own measured prior 0) or **close P9 as a token source**. A larger VLM (pod GPU) on the same 2,112 events is the only cheap rerun, and it is a new prereg.

## 5. Mutation arms (test file `stack/tests/test_p9_exit_vlm.py`, CPU, synthetic; each mutant must go RED)

Option un-mapping ignored (the identity un-mapping must differ from `probs_to_canonical` on the reversed pass); a single letter pass (a pure "always A" bias must not become an exit call under two passes); the shuffle partner map with fixed points (must not be a derangement); the "question removed" prompt must differ from the full prompt; the control-sample rule deterministic, disjoint and a function of the index only; the seal tamper test.

## 6. What this does NOT claim

Not semantic exit truth, not deployability, not a driving result. No bar is edited after the first full-run number exists. No CoT or VLM label enters at inference.

## 7. Code frozen with the seal

`p9vlm_events.py`, `p9vlm_frames.py`, `p9vlm_lib.py`, `p9vlm_run.py`, `stack/tests/test_p9_exit_vlm.py` (md5 written into the results JSON at the verdict). Bug fixes that change no formula, constant, grid or bar are allowed and logged with before/after md5.

## SEAL

(pending: appended by `p9vlm_lib.seal_file` after the dry run and the FILL fields)
