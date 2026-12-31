# PREREG ADD174 AM5 — AXRK4's dose is 4 x AXRK's weight on both bases; the per-base share check is read beside

**Status: frozen by the coordinator 2026-12-06, after the AXRK4 chain stopped at its CPU selfcheck and before any AXRK4 training step, smoke or read.** Amends AM4 (`PREREG_V8F_PROOF_ADD174_AM4.md`, sha256 d7f82757…) section 3, last-but-one sentence only. Everything else in the card and in AM1 to AM4 stands.

## 1. What happened (MEASURED, pod `run_axrk4/logs/chain.log`, `run_axrk4/STOP.txt`)
* AM4 section 3 added a per-base check: 4 x the selfcheck's own `w_wm_aux_for_quarter_wm_share` within 3 % of 22.01.
* AXRK4_s0 passed it (quarter-share W 5.5031, 4 x = 22.01).
* AXRK4_s1 failed it: 4 x its quarter-share W = 20.516 against 22.01, a gap of 7.3 %. The chain stopped at 2026-12-06T06:49:43Z before any GPU step.

## 2. Why the check is changed, not the weight
* The card's W rule fixes one W, measured on base 0 (5.503), and applies it to both bases. AXRK_s1 trained at 5.503, which is 1.073 x its own quarter-share W (5.503 / 5.129).
* AXRK4 is read against AXRK (the dose effect, AM4 section 4). So the contrast is clean only if AXRK4 carries exactly 4 x AXRK's weight on each base.
* Re-fitting W on base 1 alone would make AXRK4_s1 a dose of 3.73 x AXRK_s1, not 4 x.

## 3. The rule, replacing AM4's per-base dose check
* **Gate:** the declared and measured `--w-wm-aux` equal 4 x AXRK's argv weight, 22.01 (4 x 5.503, 4 significant digits), within 1 % on each base. This is AM4's existing weight-in-total check, unchanged.
* **Beside, deciding nothing:** each base's ratio W4 / (4 x its own quarter-share W). s0 reads 1.000 and s1 reads 1.073 (MEASURED in the stopped selfchecks). At step 0 the auxiliary is therefore 1.00 x and 1.07 x the world model's contribution on the two bases.
* **Run order unchanged:** AXRK4_s0, then AXRK4_s1. AXRK4_s0's selfcheck PASS stands and is not re-run.
