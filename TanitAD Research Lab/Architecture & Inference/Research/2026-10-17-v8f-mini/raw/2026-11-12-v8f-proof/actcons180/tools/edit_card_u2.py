import io, sys
P = "F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD180_DRAFT.md"
s = io.open(P, encoding="utf-8").read()
R = []


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:80])
    s = s.replace(old, new)


rep("# PREREG ADD180 (DRAFT, NOT FROZEN) — ACTCONS-L1: the level-1 probe form of the action-consistency term, beside one pre-registered coefficient arm at level 2",
    "# PREREG ADD180 (DRAFT, NOT FROZEN) — ACTCONS-L1: the level-1 probe form of the action-consistency term, beside one pre-registered encoder-response-direction probe arm (U2) at level 2")
rep("Result rows would be 263+ in hold 191 (HANDOFF_A179 numbering).",
    "Result rows would be 263+ in hold 191 (HANDOFF_A179 numbering). **Revision 2026-12-08 (second build agent, coordinator decisions Q1 and Q4):** the coefficient arm C1PX_s0 is DROPPED (the term already reaches its own target, section 1); its slot goes to **U2_s0**, a level-2 arm whose probe is the encoder's own mean response direction to a gap change (section 2.2). L1F_s0 stays, and has no level-1 regression arm, so its names carry the suffix `-NOREG`. Every new arm declares `--act-cons-level` explicitly.")

# section 1: new fact after the level-1 probe bullet
anchor = "(`actcons180/probe/L2REPRO180_s0.json`).\n"
assert s.count(anchor) == 1
fact = anchor + """* **The encoder-response direction u and its probe (this build; `actcons180/probe/U2PROBE180_s0.json`, tool `actcons180/tools/u2_probe180.py` sha256 in that file; CPU, no training).** On the same 22,807 train-split real 2.0 s pairs / 388 clips as c_r (states cache `actcons179/diag/states_s0_every4.npz`, the probes' own fit clips excluded), u = Σ Δz·Δg / Σ Δg² is the regression through the origin of the level-2 state change on the gap change (a wm_dim vector, |u| 0.0859). The probe is w_u = u / |u|², b = 0, which reads slope 1.0000 on those pairs in-sample by construction; the held-out reading splits the 388 clips in two by clip (seed 180), fits u on one half and reads the other: **c_u = 0.938 [0.771, 1.127] pooled** (halves 0.744 [0.577, 0.956] and 1.190 [0.907, 1.515]; clip-cluster bootstrap B 2,000), c_u_r = 0.938. The ADD157 raw probe g0 reads 0.2361 [0.1998, 0.2781] on the same pairs. **cos(u, w_g0) = 0.133** (u fitted on the two halves: cos(u_A, u_B) 0.941, so u is stable and w_g0 points elsewhere). This is the quantitative form of the direction mismatch measured at A4 (`C:/Users/Admin/v8proof_reads_a157/PROBE_DIRECTION_DIAG_A157.json`: out-of-fold reader directions cos 0.01 to 0.25 against w). Evidence class: MEASURED (ours, the artifact above); the A4 reader ceiling is a property of the base and is not recomputed.
"""
s = s.replace(anchor, fact)

# section 2.2
i0 = s.index("### 2.2 C1PX")
i1 = s.index("## 3. Arms")
new22 = """### 2.2 U2 — the encoder-response-direction probe at level 2 (no trainer change)

The ADD179 C1P_s0 recipe unchanged (level 2, declared `--act-cons-level 2`, R0, seed 0, RH_s0, 3,000 steps) with ONE lever swapped: the probe. `PROBE180_U2_RH_s0.pt` (sha256 03c9abe3…, `meta.base_sha256` = RH_s0's, same file format as `PROBE179_RH_s0.pt`) = w_u / c_u_r with b = 0 (section 1): the term's zero is the probe's own slope 1 on real changes, held-out slope c_u / c_u_r = 1 within the interval above. **Reason:** if the imagined state change equals u · Δg, ANY linear reader of real changes, including A4's out-of-fold models, reads exactly its own ceiling c* on it, by construction; ADD179's probe pushes the imagined change along w_g0, which has cos 0.133 with u, and the A4 reader saw about a quarter of that move (section 1).
* **Weight:** W_u = W_C1P · |w_PROBE179_RH_s0| / |w_U2| = 2.36e-05 · 87.659 / 12.409 = **1.66717e-04** (PROBES_ADD180.json "0.000166717"): the per-metre gradient stiffness of C1P_s0 is matched (W · |w| 2.0687e-03 for both). It is NOT a dose arm: no number in the card moves the coefficient from a measured shift.
* **What gets gradient / must read exactly 0.0:** as ADD179 level 2 (predictor_L2, macro_L2, act_embed; everything else exactly 0.0).
* **Beside, deciding nothing (CPU, banked before any run):** (a) cos(u, w_g0) = 0.133 (section 1); (b) the A4 reader ceiling is unchanged (a property of the base, c* 0.169 at C0R0_s0, ADD179); (c) no imagination predictor is built; the pre-run expectation is therefore a direction statement only: if the term acts along u, A4 reads c*_X (ratio about 1); if the encoder satisfies the term some other way, the own-probe reading (section 4) says so.

"""
s = s[:i0] + new22 + s[i1:]

rep("(reused C0R0_s0, C0R0b_s0, NEG3_s0)", "(reused C0R0_s0, C0R0b_s0, NEG3_s0)", 0) if False else None
rep("| NEG3_s0 (level-2 regression arm) | PROBE179_RH_s0_N3, W 0.0003, level 2 | REUSED from ADD179 (s9030): bar 5 of C1PX |",
    "| NEG3_s0 (level-2 regression arm) | PROBE179_RH_s0_N3, W 0.0003, level 2 | REUSED from ADD179 (s9030): bar 5 of U2 (same cell, A4 L2 k5) |")
rep("| **L1F_s0 (named arm)** |", "| **L1F_s0-NOREG (named arm)** |")
rep("| **C1PX_s0 (coefficient arm)** | PROBE179_RH_s0, W 8.024e-05, level 2 | NEW |",
    "| **U2_s0 (encoder-response-direction arm)** | PROBE180_U2_RH_s0 (sha 03c9abe3…), W 1.66717e-04, level 2 | NEW |")
rep("then L1F_s0, C1PX_s0.", "then L1F_s0, U2_s0.")
rep("new pseudo seeds 9034 (L1F_s0) and 9035 (C1PX_s0).", "new pseudo seeds 9034 (L1F_s0) and 9035 (U2_s0); both grep-confirmed unused in every frozen and draft card ADD1 to ADD180.")
rep("(L1F: `--level 1`, cell L1 k10; C1PX: `--level 2`, cell L2 k5)", "(L1F: `--level 1`, cell L1 k10; U2: `--level 2`, cell L2 k5)")
rep("(target: c_r1 0.245 for L1F, c_r 0.236 for C1PX)", "(target: c_r1 0.245 for L1F, c_r 0.236 for U2; plus U2's own u-probe, target slope 1, `own_probe_read180.py` pointed at `PROBE180_U2_RH_s0.pt`)")
rep("For X ∈ {L1F_s0 at level 1 (cell L1 k10), C1PX_s0 at level 2 (cell L2 k5)}", "For X ∈ {L1F_s0-NOREG at level 1 (cell L1 k10), U2_s0 at level 2 (cell L2 k5)}")
rep("C1PX: NEG3_s0's A4 L2 k5 slope", "U2: NEG3_s0's A4 L2 k5 slope")
rep("**L1F names:** `ACTCONS-L1-PASS-PENDING-NEG`", "**L1F names (all carry the suffix `-NOREG`: no level-1 regression arm runs in this card):** `ACTCONS-L1-PASS-PENDING-NEG-NOREG`")
rep("(a pass cannot be promoted until NEG1_s0 reads below C0R0_s0 at L1 k10 by more than 0.422 in its own note). Otherwise exactly one, first failing in this order: `ACTCONS-L1-INVALID` (any control of section 6), `ACTCONS-L1-FAIL-COST` (3), `ACTCONS-L1-FAIL-LEVEL` (2), `ACTCONS-L1-FAIL-RESPONSE` (1 or 4), suffix `-WRONG-SIGN` when s_X < 0.",
    "(a pass cannot be promoted until NEG1_s0 reads below C0R0_s0 at L1 k10 by more than 0.422 in its own note). Otherwise exactly one, first failing in this order: `ACTCONS-L1-INVALID-NOREG` (any control of section 6), `ACTCONS-L1-FAIL-COST-NOREG` (3), `ACTCONS-L1-FAIL-LEVEL-NOREG` (2), `ACTCONS-L1-FAIL-RESPONSE-NOREG` (1 or 4), suffix `-WRONG-SIGN` after `-NOREG` when s_X < 0.")
rep("**C1PX names:** `ACTCONS-DOSE-PASS` if 1 to 5 and the controls hold; else `ACTCONS-DOSE-INVALID`, `-FAIL-COST`, `-FAIL-LEVEL`, `-FAIL-RESPONSE` in that order, suffix `-WRONG-SIGN` when s_X < 0.",
    "**U2 names:** `ACTCONS-U2-PASS` if 1 to 5 and the controls hold; else `ACTCONS-U2-INVALID`, `-FAIL-COST`, `-FAIL-LEVEL`, `-FAIL-RESPONSE` in that order, suffix `-WRONG-SIGN` when s_X < 0.")
rep("* L1F FAIL-RESPONSE with the right sign", "* L1F FAIL-RESPONSE-NOREG with the right sign")
rep("if the own probe sits at its target, the next lever is the direction-target form (section 8, Q2), own card; if it does not, the coefficient × (needed / measured shift), own note.",
    "if the own probe sits at its target, the next lever is the direction-target form (section 8, Q2), own card, with U2's result as its first evidence; if it does not, the coefficient × (needed / measured shift), own note.")
rep("* L1F FAIL-RESPONSE-WRONG-SIGN, or C1PX FAIL-RESPONSE → the term moves its own probe and not the reader at either level: the next lever is the direction-target form (section 8, Q2), own card; no further coefficient arm of the probe form.",
    "* U2 PASS → the u-probe form replaces the forward-ridge probe for the level-2 term; replication at RH_s1 / RH_s2 (u fitted per base) in its own note. U2 FAIL-RESPONSE (own u-probe at its target, A4 still short) → the imagined change is not u-aligned even when pushed along u: the next lever is the full vector target of section 8, Q2, own card. L1F FAIL-RESPONSE-NOREG-WRONG-SIGN → read both own probes first; no further coefficient arm of the probe form.")
rep("* C1PX DOSE-PASS → the coefficient 0.00034 replaces 0.0001 for the level-2 term; replication at RH_s1 / RH_s2 in its own note.\n", "")
rep("C1PX: the ADD179 level-2 reach set > 0", "U2: the ADD179 level-2 reach set > 0")
rep("`levers.w_act_cons` and the probe sha equal `PROBES_ADD180.json`.", "`levers.w_act_cons` and the probe sha equal `PROBES_ADD180.json`; U2 additionally: its probe file's sha equals 03c9abe3… and `meta.base_sha256` = RH_s0's.")
rep("The C1PX dose is set from a post-hoc ratio of one paired move, and its mechanism is contradicted by the own-probe measurement (section 1).",
    "U2's u is fitted on the BASE's train-split states and held fixed while the encoder drifts; c_u has a wide interval (0.771 to 1.127, halves 0.744 and 1.190), so the probe's slope on held-out real changes is known to about ±0.2; U2 changes one lever (the probe direction) and moves W only to hold the gradient stiffness, so a PASS names the direction, not a dose. L1F has no level-1 regression arm (`-NOREG`).")
rep("* **Q1 — second arm.** Keep C1PX_s0 (requested; predicted to fail by the own-probe measurement) or spend its ~940 GPU-s on **NEG1_s0**",
    "* **Q1 — DECIDED (coordinator): C1PX_s0 dropped, U2_s0 takes its slot.** Open sub-question: should a later card spend ~940 GPU-s on **NEG1_s0**")
rep("which makes bar 5 decidable for L1F inside this card. NEG1 needs", "which would make bar 5 decidable for L1F. NEG1 needs")
rep("* **Q4 — the C1PX argv declares `--act-cons-level 2` ** (the default) explicitly;", "XX", 0) if False else None
s = s.replace("* **Q4 — the C1PX argv declares `--act-cons-level 2` ** ", "* **Q4 — DECIDED (yes): the U2 argv declares `--act-cons-level 2` ** ")
s = s.replace("* **Q4 — the C1PX argv declares `--act-cons-level 2`**", "* **Q4 — DECIDED (yes): the U2 argv declares `--act-cons-level 2`**")
s = s.replace("Accept (the chain test pins that this and the weight and the run dir are the only differences from C1P_s0).",
              "The chain test pins that the probe path, probe sha256, weight, this flag and the run dir are the only differences from ADD179 C1P_s0.")
s = s.replace("It needs a code change", "It needs a code change")
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
import re
print("C1PX left:", [m.start() for m in re.finditer("C1PX", s)])
