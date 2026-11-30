# MM decision on the five pre-existing tip failures (2026-11-30)

Diagnosis: `TESTFIX_REPORT.md` (Sonnet agent, tip 3b8b6aeb). MM spot checks on 69bd015d:
- `test_aux_s1_wiring.py:287-289` excludes `preflight_mem` / `preflight_mem_fail` rows, the same exclusion the proposed diffs add.
- `aux_hb.py` writes `preflight_mem` (3 hits).
- `p7_ship_list.json` names the edited test files (4 hits).

| test | class | decision |
|---|---|---|
| `test_carve_feed.py` | stale test (B8 MemGates rows) | ACCEPT the diff, which narrows the identity check by exactly the allocator readings its sibling already excludes; tensors, sft rows and gates stay exact. LAND DEFERRED (pinned) |
| `test_s1z_preflight.py`, `test_s1zsm_preflight.py` | same | same |
| `test_rls1_chain.py` | environment, not a defect: passes unmodified (522) with its fixtures | CLOSED. Cause of the earlier sandbox failure UNVERIFIED (likely a missing `MODEL_REGISTRY.md` in the export) |
| `test_vdac_stage0_forward.py` | real lookup-order bug in `eval/s1_read_v2.py find_v1()` | ⛔ do NOT edit the frozen reader (pinned by `PREREG_VDAC_P6_A5.md` / `READER_FREEZE_A5.md`; its read is finished). Fix it in the TEST instead: set `S1_READ_V1` to the frozen file (verified rc 0). LAND DEFERRED |

**Why the land is deferred, not dropped.** Every edited file is sha-pinned (`p7_ship_list.json`, `vdac_ship_list_a01be4a4.json`, teacher-fidelity N2/N4 PINS). A pin edit moves profile fingerprints, so the full launch_gate closure sweep (~69 test files, hours of CPU and RAM) must run first. That sweep would compete with the ENS1 and VDAC-TRK jobs for this box's memory. These failures are already in every G-SUITE baseline, so leaving them costs no regression. ⇒ BACKLOG: land the three test diffs and the env-var test fix, with re-issued pins, after VAGT `CHAIN.DONE` (between campaigns).
