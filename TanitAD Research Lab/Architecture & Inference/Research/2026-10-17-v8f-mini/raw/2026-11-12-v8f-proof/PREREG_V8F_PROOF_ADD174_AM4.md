# PREREG ADD174 AM4 — AXRK4: the dose x 4, both bases, 2 runs

**Status: frozen by the coordinator 2026-12-06, after rows 224-226 and 251 landed and before any AXRK4 selfcheck, step or read. Drafted by a preparation agent and edited by the coordinator in sections 1 and 7 only.** It amends `PREREG_V8F_PROOF_ADD174.md` (sha256 74af68d2…) section 8, bullet FAIL-NOTLEARNED, which names the arm ("the dose AXRK4 (W x 4, the auxiliary equal to the world model's contribution at step 0), both bases, 2 runs") but not its argv, its bar, its names, its budget or its reads. Everything in the card, AM1, AM2 and AM3 not named here stands.

## 1. Trigger (MEASURED, `C:/Users/Admin/v8proof_reads/READ_A3A4.json`, T0 near bin)
AXRK reads bar 2 failing: L1 k10 `lead_gap` WORSE-THAN-COPY, no cell IMAGINES at L1 k10 or L2 k5, `lead_closing` UNREADABLE at both; bar 1 WRONG-SIGN at both cells; bar 4 not above the floor (A4 L1 slope difference +0.2234 against floor 0.2272). Family bar 3 PASS (row 251, T1-kin/hb0.2, box 2: no family cell separated worse for AXRK - CTL, AX1 - CTL or AXRK - RKHI; `anticopy/b2fam/read/VERDICT_ACFAM.md`). The card's name is AUXIMAG-FAIL-NOTLEARNED for AXRK and AX1. The card's committed next arm for NOTLEARNED is AXRK4.

## 2. The arm
* Names: `AXRK4_s0` (init RH_s0, seed 0), `AXRK4_s1` (init RH_s1, seed 1). Reach `--wm-rollout-k 10 7 3`, `--wm-aux lead30`.
* **Weight:** `--w-wm-aux 22.01` = 4 x W, W = 5.503110062667928 (`b2/REAL_CHECKS.json`) rounded to 4 significant digits as in the card's W rule. AXRK used 5.503. At step 0 the auxiliary term then equals 1.00 x the world model's contribution (card: 0.25 x for AXRK).
* **Argv = the pod's AXRK_s<b> argv, token for token, with exactly two tokens changed:** `--w-wm-aux 5.503 -> 22.01` and `--out /workspace/v8proof/run_axrk4/runs/AXRK4_s<b>/train`. Audited in `axrk4_chain.py` (the render asserts that the set of differing token positions is exactly those two) and in `next_arms/dry_render/AXRK4_RENDER.json`. Banks, seeds, steps, lr, init checkpoints, data, tree (`tree_b2`, shas bound by AXRK_s0's PASS.json) are AXRK's.
* Reused for comparison, no new runs: CTL, CTLb, RKHI, AXRK, AX1 (all on the same pod and GPU).

## 3. Gate (the route of ADD174 section 10 A1, unchanged)
Per run, real-data CPU selfcheck before its GPU step: SELFCHECK PASS, declared-vs-built PASS, G-LIVE, `wm_aux_probe` with predictor gradient difference > 0 at every level, every control exactly 0.0, i2 true, measured weight in total within 1 % of 22.01. Added for the dose: the selfcheck's own `w_wm_aux_for_quarter_wm_share` x 4 equals 22.01 within 3 % (the arm really is the x 4 dose on this base). The PASS record binds the run's argv sha256 and the tree sha list. Controls g1 to g5 and p1, p2 are properties of the port and the flag-off path, both unchanged; they are not re-run. i1 to i3 run on each AXRK4 checkpoint.

## 4. Reads, bar and names (the card's bar of section 7, with AXRK4 in AXRK's place)
Same readers, bins and estimators as the AXRK read (A3 / A4 near bin, T0; four families T1-kin/hb0.2 on box 2 when `BOX2_BUSY.txt` is absent). Bar 1 to 3 as card section 7 for AXRK, on both bases. Bar 4 above the floor: AXRK4 - RKHI at RH_s0 exceeds |CTLb - CTL| on the A4 L1 near slope AND on the A3 L1 k10 near `lead_gap` skill (the floor is read from the same CTLb and CTL runs). Names, first failing in the card's order: `AUXIMAG4-PASS`, `AUXIMAG4-INVALID`, `AUXIMAG4-FAIL-COST` (3), `AUXIMAG4-FAIL-NOTLEARNED` (2), `AUXIMAG4-FAIL-A4` (1 or 4). Beside, deciding nothing: AXRK4 - AXRK per cell (the dose effect), the head's own read, unbinned cells.

## 5. Consequence, committed for each name
* **PASS:** AXRK4's recipe is ADD157's world-model factor in place of RKHI; ADD155's A5 and the B5 route follow (card section 8 PASS).
* **FAIL-A4** (learned, wrong response): ADD157's consistency term on AXRK4's base, read through ADD157's own frozen probe (card section 10 A3).
* **FAIL-COST:** the card's FAIL-COST rule with AXRK4 in AXRK's place: if AX1 clears bar 3, next arm AXRKLO with the auxiliary at AXRK's weight 5.503, 2 runs; if AX1 also fails 3, the dose W / 4 on AXRK, 2 runs.
* **FAIL-NOTLEARNED:** the head's own read decides, rule fixed now. Instrument needed first (does not exist yet, CPU, unstripped checkpoints on the pod): the trained head's R^2 on eval-141 near imagined states at L1 k10 and L2 k5, clip-cluster bootstrap. If the head reads IMAGINES there (lower bound > 0 at both bases) while the ridge A3 does not: "the probe reads another direction", next card A3 through a probe fitted on imagined states. Otherwise: "the imagined states do not carry it", next arm the auxiliary on context-1 rollouts (the readers' form).

## 6. Compute and stop
Shared RTX A5000 pod, `flock /workspace/locks/gpu.lock`, yields to `PRIORITY_refcv9`, resumes from `ckpt_last.pt`; own folder `/workspace/v8proof/run_axrk4`. Pace is the measured AXRK pace (smoke 0.3216 s/step, train 880 s per run, 1,240 to 1,300 GPU-s per run with start-up), so no new smoke: ESTIMATED 2 x 1,300 = 2,600 GPU-s = 0.72 h. Stop: realised AXRK4 GPU time above 1.5 h. The card's 4 GPU-h budget has 2.73 h left (4,560 s used by the four ADD174 runs, `run/GPU_USED_S.json`). Post the start and end of each GPU hold in `/workspace/SHARING.md`.

## 7. Coordinator answers (fixed at freezing)
* Q1: the name prefix `AUXIMAG4-` and the 1.5 GPU-h stop are adopted as written.
* Q2: AXRK's family cells were read before this freeze (row 251): bar 3 passes at x 1, so FAIL-COST is not live at x 1.
* Q3: the head's own read instrument (section 5) is built on CPU while AXRK4 trains, before any AXRK4 read, and frozen with its sha256 in a note to this amendment.
