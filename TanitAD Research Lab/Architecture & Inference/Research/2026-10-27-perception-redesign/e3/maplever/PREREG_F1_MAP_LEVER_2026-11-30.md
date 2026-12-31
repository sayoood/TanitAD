# PRE-REGISTRATION: the committed next map lever if E3 fails MAP-2 (F1) and the reading when MAP-1 and MAP-2 both fail

**MM 4a3d05, 2026-11-30 ~01:00Z.** Written BEFORE E3's final read; no E3 HOLD number exists. Register row: `H-R9-F1-LEVER-1` in `Project Steering/GOALS_AND_CLAIMS.md`. Companion: `e3/boxlever/PREREG_BOX1_LEVER_2026-11-30.md`.

## 1. Why

* **MAP-2** (`REFCV9_DESIGN.md` §5.2 + the PI's 2026-11-08 amendment) requires sidewalk-only corridor precision of **≥ 0.90** at 5-10 m and at 10-20 m, ≥ 0.60 at 0-5 m on lift-valid cells, and 20-40 m separated above refcv8.
* **The risk is high.** Every interval read so far sits below 0.90, as the seal note states. The D1 early branch reads the E1 map primary `nf_swedge_prec_lv_5_20` at **0.4954** vs K2 0.4066 (`e3/d1read/result/read/D1_VERDICT.md:14`; T0, DEV).
* **§5.4** commits *"MAP-2 FAIL at 5-40 m → the next Q1-branch lever not yet in the run (§3)"* but does not name it. This document names it, from the measured Q1 branch.
* **§5.4 also has no row for MAP-1 and MAP-2 failing together.** That is the likely joint outcome: D1's S6c-DEV sidewalk rate is 0.17 / 0.17, against MAP-1's ≤ 0.098. §4 below commits the reading for that case.

## 2. Which lever, from the measured Q1 branch

* **Q1 = (b2) O2 FEATURE-LIMITED, the trunk is the ceiling, plus A0 VISIBILITY-LIMITED.** Source: `Research/2026-10-27-perception-bottleneck/RESULT.md` §Q1, `raw/RESULT_Q1.json`.
  * Best probe − head: −0.115 [−0.157, −0.077] at 0-20 m and −0.070 [−0.107, −0.039] at 5-40 m.
  * `img` − `enc`: −0.151 and −0.144, against the (b1) threshold of +0.05.
  * 93.6 % of the head's 0-5 m flags sit on lift-invalid cells. Controls C1 and C4 PASS, so the outcome is not WITHHELD.
* **The (b2) order** (§3, line 265): (1) M2 gradient share; (2) **F1**; (3) B1 depth supervision; (4) T1 temporal; (5) trunk re-init / swap (R13).
* **Already in E3** (`stack/ops/runs.d/r9e3_K2DC02.argv.json`):
  * M1N20, the banded head with near band 20 m, the `unobs` channel and the R7 losses;
  * M2 as the share controller (target 0.02, group trunk, bounds 0.1..25);
  * T1v (`--r9-hist-supervise-geom`);
  * W-MAP-1 / W-MAP-2 / W-BOX.
* ⇒ **The next lever not yet in the run is F1.** M3 (the b1 lever) is closed: `H-R9-E1-M3` dropped it, +0.0046 [−0.0108, +0.022].
* **F1 (R12, §2 line 98):**
  * an **FPN map tap**: layer2 + up(layer3) + up(layer4) of the image trunk into the map lift;
  * plus an **image-plane auxiliary** on the GT world map re-projected into the camera frame.
  * Literature (PUBLISHED-SECONDARY, not banked): MapTRv2 PV+BEV aux +2.6..+4.9 mAP.
* **Status at tip 090ee1c8: NOT BUILT.** No trainer flag exists. `r9_e1_verdict.py:348` holds an arm stub, and E1 never ran it (`H-R9-E1-TRIM`).

## 3. The experiment (E1 rig, on E3's map head)

* **Arm F1N20** = `stack/ops/runs.d/r9e1_M1N20.argv.json` + the F1 flags (names fixed by the build), with nothing else changed.
  * Warm start, steps, lr and seed are those of M1N20 (4,000 steps, seed 0).
  * **Reference = the banked M1N20 arm**, the map head E3 actually trains, NOT C0. A read against C0 would answer a question about refcv8's head.
* **Build rules** (`TanitAD_ValidateAIDesign`):
  * The new tap's fusion projection and the aux head are ZERO-INITIALISED, so step 0 reproduces M1N20's forward exactly (an identity test pins it).
  * The re-projection uses the SAME camera geometry the lift uses, not a pinhole re-derivation (the cylindrical-FOV trap).
  * Reachability is proven before launch: a non-zero gradient on every new parameter, with a zero control.
  * The gate needs its own G-DVB entry and its own map overfit record: F1 changes the map head's input, so `E1-MAP-OWN-RECORD` applies.
* **Read:** M1N20's decisive protocol (read_v3, pswpedgeF, each arm at its own FIT levels, FLOOR v3 lift-valid mask), paired episode-cluster bootstrap B 2000 seed 0 over the same 2,308 DEV windows / 70 episodes, beyond **2 × the C0/C1 floor**.
* **Bars (all vs M1N20):**
  * **(1) primary:** `nf_swedge_prec_lv_5_20` separated HIGHER, beyond 2 × floor.
  * **(2) MAP-2-shaped clause:** sidewalk-only `nf_prec` at 5-10 m and 10-20 m, both NOT separated worse, and at least one separated better.
  * **(3) VETO:** none of these separated worse:
    * `nf_prec_0_10`;
    * `drv` IoU in any band (MAP-4's instrument);
    * box `ap2m_all`;
    * `boxes_per_object_noNMS`.
  * Beside, never deciding: threshold-free sidewalk AP by band (`m1_calib.py`), lane tolerance-IoU 0-20 m, drivable-boundary recall @0.3 m.
* **Committed outcomes:**
  * **PASS (1-3).**
    * F1 enters a decayed branch from E3's final checkpoint (the D1 schedule), read on MAP-2 and MAP-1 with the sealed instrument on HOLD.
    * ⛔ That branch is new compute and needs a PI go.
  * **FAIL on (1) with (3) clean.** The next (b2) lever is (3) B1 depth supervision (`--r9-box-depth-aux`, built, never run: `H-R9-E1-TRIM`), then (4) full T1 (`--r9-bev-warp`, which FAILED as built: `H-R9-E1-T1`; T1v is already in).
  * **After those:** (5) the trunk swap / foundation encoder (R13) is an ARCHITECTURE change outside refcv9 (§2 line 99, "not in refcv9"). ⛔ It is a named PI decision, not an MM lever.
* **The gap, stated so a PASS is not over-read.** MAP-2 asks for 0.90. The E1 DEV reads are M1N20 0.646 [0.530, 0.752] at 5-10 m and 0.662 [0.542, 0.762] at 10-20 m, and C0 0.622 / 0.633. refcv8 reads 0.733 / 0.716 on all eval139 (INHERITED until its HOLD read). All are quoted in `e3/SEAL_DECISIONS_PRE_DATA_2026-11-08.md:10,19`. So 0.90 sits about 0.17-0.25 above every point estimate.
  * The published F1 effect is a few mAP points.
  * M1N20 moved the E1 primary by +0.0221 [+0.00004, +0.0438].
  * ⇒ **F1 passing its E1 bar is not evidence that MAP-2 will pass.** The E1 read ranks the lever; only the HOLD read of a branch decides MAP-2.

## 3a. AMENDMENT, BEFORE ANY F1 DATA (MM 4a3d05, 2026-11-30 ~02:30Z): the committed aux weight, the dose arm and the drv-IoU veto

* **Flags as built** (phase 1, `hold_r9_f1_build`): `--r9-map-fpn`, `--r9-map-pv-aux`, `--w-map-pv-aux`.
  * `map_f1_flag.pin_args` refuses `--r9-map-pv-aux` at weight 0, so the arm must name a weight. §3 did not fix one.
* **Committed: `--w-map-pv-aux 1.0`**, the weight the E1 rig gives the map head the aux supports (M1N20 runs `--w-map-hires 1.0`).
  * This is a parity choice with no tuning.
  * The aux is one mean CE over the head's classes per labelled pixel. The banded term sums 10 channels × 3 bands, so 1.0 keeps the aux an aid, not a rival. (The build's 0.1 placeholder is NOT used.)
* **Committed next arm, before B1:** if F1N20 FAILS bar (1) while every veto (3) is clean, ONE dose arm **F1N20W10** (`--w-map-pv-aux 10`, nothing else changed) runs next, against the same reference and bars.
  * Reason: an under-dosed aux is the cheapest explanation of a null.
  * Only if F1N20W10 also fails (1) does the (b2) order continue to B1.
  * A veto hit in F1N20 does NOT trigger the dose arm: more weight cannot cure a regression.
* **The drv-IoU veto.** The E1 evaluator has no `drv` IoU row (build hand-back), so the veto as written is NOT-COMPUTABLE on the E1 read.
  * Committed: the phase-2 build wires MAP-4's instrument (`stack/ops/r9e3_read/r9e3_map_paired.py`, fixed level 128) onto the E1 dumps of both arms.
  * If that cannot be done, the veto is reported NOT-COMPUTABLE with the reason and the n, per the four-family rule. It is never dropped silently and never read as clean.
* **Clause (2)** ("not worse at 5-10 and 10-20 m, and at least one separated better") gets its own spec role in the verdict: a conjunction over the two bands. It is not two independent bars.

## 4. MAP-1 when MAP-2 also fails (the missing §5.4 row)

* **E0h, MEASURED (the seal note):** with GT-recall-1 maps carrying calibrated false sidewalk flags, MAP-1's ≤ 0.098 is met only at corridor precision **≈ 0.99**, and reads 0.1332 at p 0.90.
  * ⇒ MAP-1 cannot pass through the own map while MAP-2's precision is below 0.90.
* **The planner-side levers (§5.4 row 1: critic weight / candidate generation filtered by own `drv_sdf`) are NOT run while MAP-2 fails.** Five banked reads show an own-map planner cost cannot beat a deranged map at refcv8-grade precision:
  * `H-R9-MAPEDGE-Q2-1`;
  * `H-R9-MAPSOFT-1`;
  * `H-R9-MAPSOFT-G-1` (a deranged map lowers the rates by the same amount);
  * `H-R9-MAPSOFT-G2-1`;
  * `H-R9-MAPPATH-1`.
  * ⇒ Running them on a map that fails MAP-2 would re-measure a known null.
* **Committed:** for MAP-1 + MAP-2 FAIL, MAP-1 is reported FAILED as written, and the lever is the **MAP-2 chain of §3**.
  * The §5.4 row-1 planner lever runs as soon as some branch's HOLD read passes MAP-2, dosed from E0h.
  * **Re-entry test:** that planner lever must ALSO be read against a deranged-map control. A rate drop that the deranged map reproduces is not a map effect.

## 5. Compute and when

* **Cost.** About 5.0 Thor-h train + gate for one E1 arm (MEASURED on C0 and C1, `H-R9-E1-TRIM`), plus about 0.1-0.2 s/step for the FPN (ESTIMATED, §4.5) ⇒ ≈ 5.5 Thor-h.
* **When.** After E3's final read; Thor is busy with E3 until then.
* ⛔ **NOT launched and not authorised.** It triggers on an E3 MAP-2 FAIL, and then needs the PI's go.
* **The 0-GPU work runs now:**
  * the F1 build (model + trainer flags + tests);
  * the argv, verdict and gate entries, after `hold_r9_bx_arms` lands, because both touch `r9_e1_make_argv.py` / `r9_e1_verdict.py` / `launch_gate.py`.

## 6. Evidence class

* **MEASURED:** Q1, every E1 number (T0 label level, DEV, one training run per arm, read against the C0/C1 floor) and the D1 read (T0 / T1-DEV).
* **PUBLISHED-SECONDARY:** MapTRv2's effect. Inadmissible as a result; used only to rank.
