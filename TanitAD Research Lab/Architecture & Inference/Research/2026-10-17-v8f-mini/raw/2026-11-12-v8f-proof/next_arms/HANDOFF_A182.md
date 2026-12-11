# HANDOFF ADD182 (ACTCONS-U2-LOWDOSE) -- coordinator, 2026-12-09

State: DRAFT card `F:/TanitAD-scratch/v8proof/DRAFT_PREREG_V8F_PROOF_ADD182.md` (not frozen). Waiting on the PI's go for a 2,400 GPU-s pod line (asked 2026-12-09).
Built (0 GPU): `next_arms/make_a182.py` -> `a182_chain.py` (from a181_chain.py by counted replacements) + `a182code/PROBES_ADD182.json` (W 1.66717e-05 / 5.55723e-06);
`test_a182_chain.py` 7 pass; `render_add182.py` -> `dry_add182/` (render differs from ADD180 U2_s0 only in W and run dir, asserted by the test).
Next on the go: copy freeze181.py -> freeze182.py and ship181.sh -> ship182.sh (sed 181->182, U2M77->U2D10, U2D3->U2D30), re-grep seeds 9038/9039, freeze, land hold 195 (card + build + row 270 HYPOTHESIS), ship, launch after the pod's GPU lock allows (ADD176 AM3 shares it).
Reads: derive the a181 reads stack (anticopy/read2/*_a181.py, b2fam/*a181*, wua_a181.py, run/watch scripts) to a182; remember mk_a182_sha.py --write after the pull (the a181 driver stalled 1.5 h on that).
Numbering next free: ADD183 / row 270 / hold 195.

## 2026-12-10 GO and launch
PI: "Yes, run ADD182". Frozen 97a9b17d; hold 195 landed d0157efe (row 270). Chain launched 06:02:54Z pid 2796810 on the pod, watcher watch_a182.sh (SMOKE_DONE first; for the second watch use --skip-smoke).
Reads stack: Sonnet build agent deriving the a182 copies (pull_a182.sh, run_a182_reads.sh, watch_a182_reads.sh, run_assemble_a182.sh, adam_sat182.py); check its hand-back before launching reads.
After DONE: pull_a182.sh -> run_a182_reads.sh -> watch_a182_reads.sh -> run_assemble_a182.sh; adam_sat182.py beside; land result row 271 / hold 196.
Numbering next free: ADD183 / row 271 / hold 196.

## 2026-12-10 AM1 (3,000 GPU-s) and relaunch
PI "Yes" to the 3,000 GPU-s line. AM1 frozen 6ac8cd1f; a182b_chain.py 2c59973c (only BUDGET_H differs), test_a182b_chain.py 7 pass (dev box; the pod cannot run either test file: dev-box layout). Hold 196 LANDED ebc29733 (ls-remote verified; row 270 AM1 line). On the pod: STOP set aside as run_a182/STOP_20261210T061742Z_smoke_contended.txt; old smoke folder as run_a182/smoke_20261210T061742Z_contended/U2D10_s0; ship182b.sh OK (3 files); a182b_chain.py launched 13:46:36Z pid 3632424, log run_a182/chain.out; smoke started. Watcher watch_a182.sh (first watch, SMOKE_DONE event).
Result lands as row 271 / hold 197. Next free: ADD183 / row 271 / hold 197.
