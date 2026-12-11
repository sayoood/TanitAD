# PREREG_XTAC — Amendment 4 (R10S3-MECH) — **DRAFT for the MM to seal. NOT SEALED.**

* **Drafted** 2026-12-11 by WP11 (MM 4a3d05; brief `C:/Users/Admin/wp11/BRIEF.md`). Pre-data: no S3 arm exists, no X-TAC roll has run.
* **The sealed card is not touched.** `PREREG_XTAC.md` keeps sha256 `d040fd3e3741a50fcda1d104f848709d4832856d6e8a8a627cfda6b1462866ef` (`PREREG_XTAC.sha256.txt`). This file registers what the card does not: an **opt-in S3 mode** of the same kit. The MM seals it (sha256 beside it) the same way as Amendments 1-3.
* **Scope.** Applies ONLY to a read with `tac_probe.py --s3-tgp` / `xtac_read.py read --s3-tgp`, on an S3 checkpoint (R10-H s0 EMA-21,837, `PREREG_R10S3.md` sec. 2.3, MM sec. 9 item 1). **Every A1 read is unchanged**: the A1 arms, `FEED_NAMES` (10 names), the A1 dump keys, the A1 record, `build_xtac_gt.py`'s default output and `analyse`'s A1 result are byte-identical (pinned by `tests/test_s3_mech.py::test_OFF_*`).

## A4.1 Setting (S3 mechanism check; PREREG_R10S3 sec. 2.3 re-points PREREG_XTAC sec. 2-7)

| item | value |
|---|---|
| checkpoint | R10-H s0 `ckpt_ema_21837.pt`, built from the arm's OWN `config.json` under its launch-commit tree (rulings D8 / D9 pattern; the MM pins the commit) |
| tokens, seeds, backend, estimator | as PREREG_XTAC sec. 2 and sec. 6: the 2,089-token held-out navtrain sample (30 logs), inference seeds 0 and 1, B_POD, paired log-cluster bootstrap B 2000 seed 0, every arm paired to OWN at the same inference seed |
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

STOP (R10-F s0 stopped, seed-1 pair not launched, L8 redesigned) **iff both**:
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

## A4.8 Not built / MM questions

* **No S3 pod chain** (`xtac_chain.sh` is A1's: A1 checkpoint md5, A1 config, A1 arms). An S3 chain needs the arm's tree, config and commit pins (unknown until the S3 gate) — MM question.
* `b` kept in O-TGP4 (A4.4): confirm or specify.
* `xtac_read.py` computes **no X-TACO** in S3 mode (no O-ALL arm; it would be invented). Confirm.
* Tests: `tests/test_s3_mech.py` (30; real tiny L8-live `RefCV3Model`, WP7's builders), each arm/mode with a RED arm, OFF-identity pinned.
