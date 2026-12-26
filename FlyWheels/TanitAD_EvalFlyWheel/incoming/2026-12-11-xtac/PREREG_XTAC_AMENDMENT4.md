# PREREG_XTAC -- Amendment 4 (R10S3-MECH): the S3 mechanism check, on Thor -- SEALED 2026-12-13 by the Master Mind

* **Pre-data:** no S3 arm is bound, trained or rolled; no X-TAC roll of any mode exists on any machine. `PREREG_XTAC.md` (sha256 `d040fd3e3741a50fcda1d104f848709d4832856d6e8a8a627cfda6b1462866ef`) is not touched.
* **Made of:** sections A4.1 to A4.7 of `PREREG_XTAC_AMENDMENT4_DRAFT.md` (WP11, 2026-12-11; sha256 of the draft's bytes `c189abf8f1c1af1183c492db1a0660e74ffc6869afc13d58e618ce5674e1ce29`), verbatim except two wordings (backend; "not launched" in the stop rule, because the check now runs before R10-F s0 starts), plus A4.8 (answers) and A4.9 (Thor).
* **Scope.** ONLY a read with `tac_probe.py --s3-tgp` / `xtac_read.py read --s3-tgp` on R10-H s0 EMA-21,837. Every A1 read is unchanged.
* **The go.** One PI read go, recorded by the MM as `/home/nvidia/r8ns/nt/AMENDMENT_ACK_THOR_R10S3MECH.txt`. No script writes it. This seal is not a go.

## A4.1 Setting (S3 mechanism check; PREREG_R10S3 sec. 2.3 re-points PREREG_XTAC sec. 2-7)

| item | value |
|---|---|
| checkpoint | R10-H s0 `ckpt_ema_21837.pt`, built from the arm's OWN `config.json` under its launch-commit tree (rulings D8 / D9 pattern; the MM pins the commit) |
| tokens, seeds, backend, estimator | as PREREG_XTAC sec. 2 and sec. 6: the 2,089-token held-out navtrain sample (30 logs), inference seeds 0 and 1, **THOR (A4.9)**, paired log-cluster bootstrap B 2000 seed 0, every arm paired to OWN at the same inference seed |
| go | its own PI read go (PREREG_R10S3 Q5) |

## A4.2 Arms (opt-in; `ARMS_SCORED_S3 = (OWN, K-SHUF, O-TGP4)`, SELF on its subset for C2)

* **OWN**: no edit; dumps every feed incl. F6 (A4.3).
* **SELF**: as sealed (`set_r8_force(cons = NaN x4, ...)`), must equal OWN bit for bit.
* **K-SHUF**: as sealed, **plus F6**: the TGP feed of token `t` is replaced by the donor token `pi(t)`'s from OWN at the same inference seed (same derangement `pi`, seed 0, C5). It fires 13 replacements per forward (the 10 of PREREG_XTAC + `tgp_xy`, `tgp_b`, `tgp_valid`), each exactly once.
* **O-TGP4** (new; T0): the oracle 4 s tactical goal point is written into the TGP feed in place of the prediction.
* **Not run in S3:** K-CUT (refused: its const table is A1's F1-F5; R10-F's const feed is its own arm), O-SHARP, O-HYP, O-GOAL2, O-ALL. Nothing here forbids reading them beside later; none decides the stop rule.

## A4.3 The TGP feed F6 (`FEED_NAMES_S3 = FEED_NAMES + (tgp_xy, tgp_b, tgp_valid)`)

* Read off the scene hook's return `out["r8"]["tgp"]["feed"]` (`refc_v3.py` `_r10_scene_feeds`: `r8_feed["tgp"] = {"feed": Feed, "slot": ...}`), a frozen `refcv10_tgp.Feed`: `goal` [B, 2] m at t_g = 4.0 s (= **`tgp_xy`**, the seam field of MM Q11), `b` [B, 2] (= `tgp_b`), `valid` [B] (= `tgp_valid`; 1 on every row in eval).
* `tac_probe.py` replaces `r8["tgp"]` by a NEW dict holding a NEW frozen Feed (`dataclasses.replace`); the model's objects are never mutated.
* **S3 mode refuses** a scene hook with no `tgp` (the edit would silently do nothing); **A1 mode refuses** one that carries `tgp` (F6 would be neither dumped nor shuffled).
* `FEED_NAMES` itself is NOT extended (sealed A1 read); `FEED_NAMES_S3` is the S3 tuple. This reads the brief's "TGP feed in `FEED_NAMES`" as: in the S3 feed set, which K-SHUF shuffles.

## A4.4 O-TGP4, exactly

* GT: `build_xtac_gt.py --goal4` adds `goal4` (N, 2) = `human_future_poses[7, :2]`: 0.5 s spacing, row 7 = **4.0 s**, ego frame (x fwd, y left); NaN where the future is absent/non-finite. Without `--goal4` the npz is byte-identical to today's. `GT_RECORD.json` gains `goal4_row`, `n_goal4_finite` only with the flag.
* Edit: `goal := goal4[token]`, `valid := 1`, **`b` := the model's own** (it only scales the selection term, `max(b, 0.5 m)`; PROPOSED: the oracle supplies a position, not a confidence). A token with no finite `goal4` is NOT edited and is counted (`tgp4_untagged`); its fire count is declared 0.
* C4 read-back: the fed `goal` equals the float32 cast of `goal4` exactly and `valid` is exactly 1, else the roll aborts on the first token. Zero fires on a token that declares one = REFUSED (unreachable), never a silent no-op.
* **Tier:** T0 (conditioned on the human future): a ceiling, never driving performance (PREREG_R10S3 sec. 6.4).

## A4.5 The stop rule, operationally (PREREG_R10S3 sec. 2.3 + MM sec. 9 item 1; `xtac_read.s3_stop_rule`)

STOP (R10-F s0 **not launched**, seed-1 pair not launched, L8 redesigned) **iff both**:
1. **K-SHUF DECORATIVE at BOTH inference seeds**: the cost OWN − K-SHUF has a log-cluster CI that includes 0 at seed 0 AND at seed 1. (`decide_tack`'s pooled verdict, DECORATIVE at EITHER seed, is NOT the stop reading; the per-seed `ci_includes_0` is.)
2. **O-TGP4 < 1.0 PDMS headroom at both seeds**: the paired mean O-TGP4 − OWN `< 1.0` (strict) at seed 0 AND seed 1 (`decide_tgp4`; the CI is reported, not used).

Otherwise the chain continues. **A split across inference seeds** (decorative at exactly one) is reported to the PI and the chain continues (`split_across_inference_seeds_report_to_PI`). A missing/UNAVAILABLE interval refuses a verdict (no CI = no verdict).

## A4.6 Controls added in S3 mode (a failed control is reported, never dropped)

* C1-C5 as sealed (C2 needs SELF; C3 adds O-TGP4: `readbacks_ok == tgp4_edits`; C5 unchanged); `C4_tgp4_untagged` (n) is reported beside.
* `C4_kshuf_fed_equals_donor` covers the three F6 keys (the donor's row, bit for bit); a K-SHUF dump whose F6 rows are OWN's own turns it RED.
* **C6c** (mutation): the stop rule fed OWN as K-SHUF and as O-TGP4 (every Δ 0, CI [0, 0]) must STOP; it must NOT stop on a load-bearing cost, on a cost decorative at one seed only, or on O-TGP4 ≥ 1.0 at one seed. A rule that always/never stops, or reads "either seed", turns it RED.
* K-CUT's D-1 (C4) is not run in S3; the trained-R10-F D-1 (card C-D1) is the read kit's, not this kit's.

## A4.7 What does not change

PREREG_XTAC sec. 1-11 for A1 (arms, outcome rows, estimator, GT definition O-HYP4, answers 1-8, Amendments 1-3), the A1 chain `pod/xtac_chain.sh`, `D1_PREFIXES`.

## A4.8 The draft's open questions, answered by the MM (pre-data)

* **`b` in O-TGP4 stays the model's own: CONFIRMED.** The oracle supplies a position, not a confidence.
* **No X-TACO in S3 mode: CONFIRMED.** There is no O-ALL arm, so none is computed.
* **The chain** is the Thor runner `thor_s3_mech.sh` (`FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10s3-thor-read/`), with the arm's own launch-commit tree, config and reach check (ruling D8).

## A4.9 Thor (the A5000 pod ended 2026-12-13; nothing but the machine, C1 and the order changes)

| item | value |
|---|---|
| backend | **THOR**: Jetson Thor CUDA roll, Thor CPU harness scorer; NAVSIM v1.1 PDMS, non-reactive open loop. Tier stamps as before (T1-family; O-TGP4 is T0). `AMENDMENT_XTAC_THOR.md` sec. 1-2 applies wherever this text is silent. |
| order | **R10-H s0 ends -> this check -> R10-F s0 starts.** One machine: the total time is the same in either order, and only this one keeps the stop rule's full saving. |
| **C1-THOR** (replaces C1, whose reference rows were the pod's) | `OWNREP` = OWN rolled a second time (same checkpoint, tokens, flags, both inference seeds). PASS iff the per-token PDMS differs by at most **1e-5** at BOTH seeds. Failure = NOT-ANCHORED, reported, never a stop. |
| what C1-THOR cannot see | a consistently wrong configuration: it only detects run-to-run instability. What covers part of that: the checkpoint md5 recorded by the run itself and the arm's reach check. |
| C-D1 (card R10-S3) | the first 20 tokens of the 2,089-token sample, `--d1-scale 2.0` on OWN: R10-F bit-identical, R10-H moves, a mutated arm goes RED. Covered by the go file `AMENDMENT_ACK_THOR_R10S3SAMPLE.txt`. |
| pod numbers | none enters a delta |
| cost | ~2.1 to 2.4 h of Thor (ESTIMATED from 0.179 s/forward and 396 s per seed, the figures of `AMENDMENT_XTAC_THOR.md` sec. 3) |
| invalid if | a failed Thor K0 at any roll; the checkpoint md5 is not the run's own; a partial seam or a constant-velocity stand-in row; C2 fails; the run-finished check refuses |
