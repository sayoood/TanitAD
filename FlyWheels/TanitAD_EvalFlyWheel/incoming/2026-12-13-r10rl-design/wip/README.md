# R10-RL pilot code, banked as patches (NOT integrated into `stack/`)

MM 4a3d05, 2026-12-15. Two builds of the R10-RL pilot, each tested in its own scratch tree, banked here so they no longer live on one disk. They are patches, not live code: nothing under `stack/` changes until they are integrated.

| patch | base | what | tests (MEASURED, dev box, CPU) |
|---|---|---|---|
| `r10rl_wpb_vs_ab251289.patch` | ab251289 | WP-B part: `k2_out_of_box_share` + `halt_check_r10` (K1, K2 floor 0.02, K3 armed at update 40 with a K3-UNARMED halt when d(40) is 0 or NaN, PACE 8.5 s over micro-steps 200..1,200; refuses a missing or zero literal) in `stack/tanitad/rl/ddv2_refcv10.py`; `stack/ops/sup_refcv7.sh` halts on `<out>/HALT.json` at startup and after exit, writes `HALTED.json`, exit 8 | `test_r10rl_halt_check.py` 37, `test_sup_halt_latch.py` 9; unchanged `test_ddv2_refcv7` 55, `test_ddv2_refcv10` 42, `test_sup_stop_at_step` 18, `test_sup_refcv7_zerograd` 17, `test_sup_pause_at_step` 30; 9 mutations RED. Report `WPB_REPORT.md` |
| `r10rl_wpa1_vs_9887c2a1.patch` | 9887c2a1 | WP-A1: the gen / rank split of the last decoder layer (PI 2026-12-15 "Yes allow it", `D-R10RL-PI-Q2-1`) behind `--r10-rl-split`, default OFF, pinned onto `DecoderConfig.r10_rl_split`; warm start `refcv10_rl_resume.py`; trainable list `refcv10_rl.py`; one G-DVB entry | `test_refcv10_rl_split.py` 21 (MM re-ran: 21 passed): default-off no-op vs a digest of the unmodified tree, parity, reachability, isolation, trainable list, real loader, box-harness replay; 3 mutations RED; unchanged `test_ddv2_refcv10` 42, both census tests, `test_declared_vs_built` 40. Report `WPA1_REPORT.md` |

Both apply cleanly to their bases and together onto 9887c2a1 (`git apply --check -p2`, MEASURED).

**Not yet done before integration:** the launch-gate tests and the pinned suite (both patches touch modules whose blobs the gate pins); WP-A2 (loss, KL: waits on the PI's Q3), WP-C (trainer mode, G-DVB literal-list entry, G-LIVE arms, kit, in-run probe, reader).

**Caveats found in the build (for the card):**
1. The rank copy is frozen as a FUNCTION; its INPUT is not. In the 2-pass sampler, pass 2's confidence reads pass 1's plan, which the gen copy makes. The attribution in DESIGN sec. 3 holds per pass on fixed inputs, not across the ladder.
2. The trunk is reachable by gradient through `kv`; only `requires_grad False` keeps it frozen. The trainable-list check is what guards it.
3. `time_mlp` is not in the gen list: it also feeds the rank copy.

Apply: `git apply -p2 <patch>` from the directory that holds `stack/`.
