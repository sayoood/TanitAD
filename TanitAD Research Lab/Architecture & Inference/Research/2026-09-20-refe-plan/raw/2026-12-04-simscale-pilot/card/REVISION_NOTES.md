# REVISION_NOTES: PREREG_SSPOOL_DRAFT -> PREREG_SSPOOL (MM rulings R1-R8, 2026-12-04)

## Sections changed (old -> new)
- **Title / Status:** "DRAFT, not frozen" -> "REVISED with R1-R8, not frozen"; title adds "trained on the same device".
- **What exists:** + Level 2 seed 1 not started; + pod runs Level 3 s0 (to ~12-07/08) and the SimScale C1 dump; + no L2p arm; + still no OOF/CV/navtest number.
- **§0:** "SS - L2 isolates the data" -> "SS_s0 - L2p_s0 isolates the data, not the device".
- **§1:** comparator "L2_s0 / C1 if Level 2 NULL-CV" -> "L2p_s0 on the same device / C1 if L2p_s0 NULL-CV".
- **§3 numerics:** + device rule (all on the pod A5000; CTRL-REPRO on the pod first; one device model per seed; model recorded) from PREREG_LEVEL3 A1 §2, §4.
- **§3 matched steps:** "Objection 1" ref -> R1 (design unchanged).
- **§3 arms:** + L2p_s0, L2p_red, L2p_s1; SS_s1 conditional; "both seeds unconditional" -> R7 rule incl. what happens when s1 is not trained.
- **§3 operational:** dev-box venv -> pod venv (path U); resume wording (see inconsistency 1); comparator arms L2_sk reused -> L2p new, L2_sk only for D_dev / F_L2 / CTRL-COMP.
- **§4.1:** paired OOF delta vs L2_sk -> vs L2p_sk, printed before navtest (R8); CV gate stays vs C1.
- **§4.2:** comparator by Level 2's CV outcome -> by L2p's own CV outcome; the "waits for Level 2's read" rule -> only for D_dev's navtest form.
- **§4.3:** seam pass scorers: L2 comparator -> L2p (+ L2_sk for D_dev, CTRL-COMP); variance list + device.
- **§5 P2/F:** comp=Level 2: max(F_SS, F_L2) -> F = max(F_SS, F_L2, D_dev), D_dev defined, navtest else OOF analogue (R3, R5).
- **§5 R:** SS_s1 vs L2_s1 -> vs L2p_s1; exists only if s1 trained.
- **§5 D:** "drafter's addition" -> adopted (R2); comparator named L2p_s0. **§5 T:** + "binds on navtest (R6)". Closing line + device and F rules.
- **§6:** CTRL-REPRO on the pod; CTRL-REPRO-SS device re-read; CTRL-COMP re-scoped to Level 2's scorers; + CTRL-L2P; CTRL-LABEL-ID adopted (R4).
- **§6 launch gate:** + pod profile, + `refe_l2p_*` dicts, + device pin, + L2p index sha; fold-check change named as owed build.
- **§7 (f):** + training device is the pod.
- **§8:** + pod GPU protocol; row 6 (23 GB frame copy) removed; rows 7-12 now pod; + L2p rows, conditional s1 row; totals ~16-32 (no s1) / ~27-50 (with s1) pod GPU-h (E); owed builds (a) pod gate profile, (b) `l2_gate.py` fold-check change; disk blocker narrowed.
- **§10:** registration text -> L2p comparator, F with D_dev, conditional s1, new OPEN status.
- **Objections -> "MM rulings (2026-12-04)" R1-R8; manifest paths.** §9 untouched (R1 keeps rule 1 as written).

## Inconsistencies found, NOT resolved (no design invented)
1. **No-resume vs resumable.** Level 2 A1 §2.7 says no resume (crash = restart from step 0); R5's pod protocol says units <= ~1 h, resumable. §3 states both and cites A1 §4 for devices; the MM must say whether A1 §2.7 is amended.
2. **Pod time is not a measured scaling.** Level 3's 124 s/step (12 models, A5000, setting b) is a different recipe from Level 2's 18.7 s/step on the 4060, so no measured A5000/4060 ratio exists. The 0.55-1.0 factor is my fp32-throughput guess (E, U); a pod smoke should replace it.
3. **L2p_red.** R5 says "Level 2's exact recipe", so I added L2p_red (a pass `s0,red`) to give L2p a CTRL-RED and a CV outcome by Level 2's rule. Not stated in R5; confirm or drop (saves ~half of one pass).
4. **L2p_s1 when comp = C1.** R7 says the seed-1 arms are trained if SS_s0 is eligible; if L2p_s0 is NULL-CV the comparator is C1 and L2p_s1 has no use. I made L2p_s1 conditional on both. Confirm.
5. **F_L2 vs L2p's own replicate gap.** R5 fixes F_L2 as Level 2's dev-box gap; L2p_s1 gives a pod gap (|L2p_s0 - L2p_s1|) that is the more direct floor but is not in F. Not added.
6. **Bar D when Level 2 DID adopt L2_s0.** Then the deployed read-out is L2_s0 (dev box), yet the comparator is L2p and D is silent. Unspecified.
7. **CTRL-COMP across devices.** "Reproduce banked picks exactly" for dev-box L2_s0/L2_s1 re-scored in a pod seam pass may not hold across devices; also the navtest seam device (dev box vs pod) is not ruled. Fallback: D_dev takes its pool form.
8. **CTRL-REPRO-SS** (dev box vs pod-dumped logits) loses its meaning when training is on the pod; I re-read it as a determinism check of the dump's own path. Confirm.
9. **Index paths on the pod.** `index_l2.csv` (sha `55b07a8e…`, CTRL-UNION byte-identity) and `index_ss` carry `frames` paths; the pod's frame paths for the real pool and SimScale (U) may differ from the sealed dev-box index. Whether the pod uses a path-rewritten copy (breaking the sha binding) is unresolved.
10. **§9 rule 1 cost** still says "~37 h on the 4060"; the training device is now the pod. Left verbatim per R1.
11. **Pod disk and venv:** pod free space for 4 passes of checkpoints (U, must be a `dd` test), the pod venv path (U), and the frames' real size (3.9 GB vs 23 GB) remain open.
