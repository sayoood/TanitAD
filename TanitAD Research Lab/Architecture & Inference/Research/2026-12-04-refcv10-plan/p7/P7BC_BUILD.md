# P7(b)+(c) R10-REDHOLD build (PhysicalAI line) - finisher, 2026-12-06

Censored HOLD at a red standstill: windows in the store get `lon_allowed_v7 = {HOLD}` (partial label; the exact label stays IGNORE). Labels only; adds labels, never overwrites one.

## Gate and store
- Rule (c) + red_propagated on the v9 train release (md5 83e30bd3791f0767707eade5f4671759, 4,572 clips, 909,651 rows): 10,566 candidates -> **3,437** rows, 69 clips. All 3,437 had an empty allowed set (0 overwrites); 0 candidates with horizon >= 8 s.
- Store `F:/p7bc2/out/r10_redhold_physicalai.npz`, md5 **5383078c417dfb1502869d5c0bd30823**, 71,132 bytes; counts JSON `r10_redhold_counts_physicalai.json` beside it. Store is NOT in the repo; bank it (repo or HF) before launch.

## Flags (all defaults disable it)
- `--r10-redhold-labels <npz>` default None; `--r10-redhold-labels-md5 <md5>` default None (mutually required); `--r10-redhold-oversample K` default 0 (rule b, K>=2, needs labels).
- Needs `--tac-decoder-v6`, `--w-tac-v6 > 0`, `--refcv8 --r8-v9-labels`. pin_args refuses orphan flags both ways.
- G-DVB registry 365 -> 368 (+r10_redhold_labels `built`, r10_redhold_oversample `built`, md5 `elsewhere`); pinned in test_declared_vs_built and test_r9_e1_bx_arms (same pattern as P1 096d3ea4). G-LIVE: `r10redhold_live_reasons` wired into launch_gate.

## Reachability (argparse -> loss)
add_arguments(g8) -> pin_args(args) -> attach_dataset(ds,...) at the v9 join -> `ds._r10_redhold` -> `__getitem__` override_lon on `lon_allowed_v7` -> attach_model -> model._r10_redhold (G-DVB) -> telemetry on every logged row (G-LIVE) -> stamp in the run record -> eval twin attach_model_from_stamp (refcv7_loader). Pinned by test_the_trainer_carries_every_hop_in_order; non-zero HOLD-logit gradient on a patched row and an EXACTLY-zero control in test_GREEN_a_patched_row_has_a_nonzero_gradient_....

## Tests (conversion-free export of tip 39718a2a, baseline vs patched)
test_r10_redhold 38 (new); test_r9_e1_bx_arms 42/42; test_declared_vs_built 40/40; test_r10_light_labels 37/37; all 29 test_launch_gate*.py files identical counts, all green (e.g. test_launch_gate 150 pass 2 skip; e1rig 99; e1rec2 43; e1rec3 58; e1rig_reuse 49; v8f 56). **0 failures.**
The previous agent's failures were an export artifact (git archive with autocrlf), not the edits; the repo blobs are CRLF throughout, patched files are CRLF-consistent and diffs vs the tip blobs are additions only (+18 train, +36 launch_gate, +2 loader, 1-line pin change in two tests).

## Mutation arms (scripts/r10_redhold_mutations.py, 8/8 RED for their own named tests, tree restored byte-for-byte, GREEN after)
delete_patch_line 3 failed, md5_check_off 2, count_check_off 1, gate_entry_unwired 1, dvb_registration_unwired 2, attach_dataset_deleted 1, override_ignores_existing_label 1, hold_id_wrong 3. Runner fixed: it previously ran test_r10_light_labels instead of test_r10_redhold, and used `-I`; now it runs through a sys.path wrapper asserting tanitad.__file__ is under the tree. Logs: F:/p7fin/mut.

## NAVSIM line
Red-light labels there are P7(d), already landed in c3dbc0ea. Rule (c) is a PhysicalAI clip-end rule, so no NAVSIM (b)/(c) set is needed. The full (d) store waits on the metric cache.
