# R10-RL pilot code, banked as patches (NOT integrated into `stack/`)

MM 4a3d05, 2026-12-15. Two builds of the R10-RL pilot, each tested in its own scratch tree, banked here so they no longer live on one disk. They are patches, not live code: nothing under `stack/` changes until they are integrated.

| patch | base | what | tests (MEASURED, dev box, CPU) |
|---|---|---|---|
| `r10rl_wpb_vs_ab251289.patch` | ab251289 | WP-B part: `k2_out_of_box_share` + `halt_check_r10` (K1, K2 floor 0.02, K3 armed at update 40 with a K3-UNARMED halt when d(40) is 0 or NaN, PACE 8.5 s over micro-steps 200..1,200; refuses a missing or zero literal) in `stack/tanitad/rl/ddv2_refcv10.py`; `stack/ops/sup_refcv7.sh` halts on `<out>/HALT.json` at startup and after exit, writes `HALTED.json`, exit 8 | `test_r10rl_halt_check.py` 37, `test_sup_halt_latch.py` 9; unchanged `test_ddv2_refcv7` 55, `test_ddv2_refcv10` 42, `test_sup_stop_at_step` 18, `test_sup_refcv7_zerograd` 17, `test_sup_pause_at_step` 30; 9 mutations RED. Report `WPB_REPORT.md` |
| `r10rl_wpa1_vs_9887c2a1.patch` | 9887c2a1 | WP-A1: the gen / rank split of the last decoder layer (PI 2026-12-15 "Yes allow it", `D-R10RL-PI-Q2-1`) behind `--r10-rl-split`, default OFF, pinned onto `DecoderConfig.r10_rl_split`; warm start `refcv10_rl_resume.py`; trainable list `refcv10_rl.py`; one G-DVB entry | `test_refcv10_rl_split.py` 21 (MM re-ran: 21 passed): default-off no-op vs a digest of the unmodified tree, parity, reachability, isolation, trainable list, real loader, box-harness replay; 3 mutations RED; unchanged `test_ddv2_refcv10` 42, both census tests, `test_declared_vs_built` 40. Report `WPA1_REPORT.md` |

Both apply cleanly to their bases and together onto 9887c2a1 and onto 4cb9ee52 (`git apply --check -p2`, MEASURED).

**Launch-gate comparison on Thor (MM 2026-12-15, `thor_lg_cmp.sh`, `lg_compare_summary.tsv`):** all 30 `stack/tests/test_launch_gate*.py` files run on TIP (4cb9ee52) and on CAND (TIP + both patches): identical pass counts in every file (e.g. `test_launch_gate.py` 150 passed, 2 skipped on both), so the patches move no launch-gate pin. In CAND on Thor: `test_r10rl_halt_check` 37, `test_sup_halt_latch` 9, `test_declared_vs_built` 40, `test_ddv2_refcv10` 42, both census tests 4 each.
**Fixed after that run (patch v2):** `test_refcv10_rl_split.py` failed 5 of 21 on Thor and passed on the dev box. Causes: (a) its mutation runner REPLACED `PYTHONPATH`, and Thor's pytest lives only on `PYTHONPATH` (side folder): now extended, not replaced; (b) its default-off digest was measured on the dev box (x86, torch 2.11), and float results differ on Thor (aarch64, torch 2.13): now one golden per (machine, torch version), each measured twice on the UNMODIFIED tree (`golden_thor.py`): dev box e18d0a67... (equals the agent's), Thor 702915b0.... After the fix: 21 passed on the dev box AND on Thor. `refcv10_rl_resume.py` converted to LF like the other new files (the repo's existing files keep their own line endings).

**Not yet done before integration:** the pinned suite on the integrated commit; WP-A2 (loss, KL: waits on the PI's Q3), WP-C (trainer mode, G-DVB literal-list entry, G-LIVE arms, kit, in-run probe, reader).

**Caveats found in the build (for the card):**
1. The rank copy is frozen as a FUNCTION; its INPUT is not. In the 2-pass sampler, pass 2's confidence reads pass 1's plan, which the gen copy makes. The attribution in DESIGN sec. 3 holds per pass on fixed inputs, not across the ladder.
2. The trunk is reachable by gradient through `kv`; only `requires_grad False` keeps it frozen. The trainable-list check is what guards it.
3. `time_mlp` is not in the gen list: it also feeds the rank copy.

Apply: `git apply -p2 <patch>` from the directory that holds `stack/`.
