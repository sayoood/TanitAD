# P3 part 1 (`--wp-index on`): the MM's pre-land test verdict (2026-12-06)

**Verdict: 0 regressions. The package is safe to land.** Every failure on the P3 tree also fails on the untouched base, and every one is a property of the stack + taniteval export, not of P3.

## What ran
* **Tree:** `git archive 68e9a8e8 stack taniteval` with the P3 overlay `repo/stack/` copied on top.
* **Files:** every test file that reads `launch_gate` (`grep -l -E "launch_gate|LG\." tests/*.py`), plus the three P3 test files and `test_refc_v3_agent_provenance.py`, **117 files** in all. This is wider than the agent's `test_launch_gate*` run, because a pin edit moves the profile fingerprints that other files read by value.
* **Result:** 3,279 passed, 93 skipped, 19 failed, 1 collection error, in 2,553 s. The log is `logs/mm_launch_gate_suite.log`.

## Every failure, with its cause
| failing | count | cause (MEASURED from the log) | on base 68e9a8e8? |
|---|---|---|---|
| `test_v8f_lora.py` | 14 | 7 fail with `FileNotFoundError`: `pull_encode_pooled.py` is not in a stack + taniteval export. 7 fail with `ValueError: codec png / frame (64, 160) is not the cache builder's png (256, 640)`, which follows from that builder being absent | **same set** (re-run with base `launch_gate.py` + `refc_v3_train.py` swapped in) |
| `test_ra1_hjepa.py` | 4 | `AssertionError: []`: the ra1 queue files are not in the export | **same set** |
| `test_secret_scan.py` | 1 error | `ModuleNotFoundError: secret_scan`: `tools/` is not in the export | same (collection) |
| `test_refc_v3_agent_provenance.py::test_P2_every_knob...` | 1 | `--w-r10-wps` had no enabler row; RED on the tip since `096d3ea4` | same. **Fixed and landed separately (`d5ea1d57`)** |

Between 68e9a8e8 and the land tip, the only change under `stack/` is that test fix (`git diff --name-only`), so this land reverts nothing.
