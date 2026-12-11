# PREREG_V8F_LEVER3_V2 Amendment 5, note 2: an import path in `l3_aged.py`

**Written 2026-11-30 13:47Z, after read attempt 2 stopped at its plumbing step and before any rollout or read of D3K or D9K.** What is read, the pairs, the controls and the names of Amendment 5 do not change. Two of its files change bytes, below.

## What happened (MEASURED, `read/READ_SEQ_attempt2.json`, `read/read_seq_plumb_attempt2.log`)
* The read driver's first step ran the whole test file at 14.47 GiB free commit: **78 passed, 0 skipped**.
* Its second step, `plumb_rh.py` (RH standing in for every arm, no D3K or D9K rollout), stopped after 265 s: `ModuleNotFoundError: No module named 'rh_read'`, raised in `l3_aged.strat_decide`.
* Cause: `l3_aged.py` imports `rh_read` lazily (in `named_cells` and `strat_decide`) and never puts its folder, `l3_read_common.RH_READ`, on `sys.path`. `l3_read.py` does, at import. `test_l3_read.py` imports `l3_read` before `l3_aged`, so every test found `rh_read`; `plumb_rh.py` imports `l3_aged` alone, so it did not. The read's own steps call `l3_aged` through `l3_read.py` and were not exposed; the plumbing step was, and it stopped the sequence before any rollout, which is its job.

## The change
* `read/l3_aged.py`: after `import l3_read_common as C`, it adds `C.RH_READ` to `sys.path` when absent. No module name is shared between that folder and the package's other import folders (`read/`, `read/ref/`, `code/headway`, `code/q3`), so the order cannot shadow a module.
* `read/test_l3_read.py`: `test_l3_aged_imports_rh_read_on_its_own` runs a fresh `python -I` with its working directory outside the package, imports `l3_aged` only (it asserts `l3_read` is not loaded), calls `strat_decide` on a planted pair and checks that `rh_read` resolves to `RH_READ/rh_read.py`. Mutant without the two added lines: **1 failed**. Restored file sha256 re-checked.
* Whole file at 10.96 GiB free: **76 passed, 3 skipped** (the engine tests behind their 12 GB guard; the driver runs them again at 14 GiB and requires them to pass).

## Read driver
Relaunched 2026-11-30 13:47Z, unchanged (`read_seq.py` sha256 2cb200de...). Attempt 2's records are kept as `read/READ_SEQ_attempt2.*`, `read/read_seq_pytest_attempt2.log` and `read/read_seq_plumb_attempt2.log`.

## Files (sha256)
| file | Amendment 5 | now |
|---|---|---|
| read/l3_aged.py | cfd06c4e7f43fae653f1b967067fa33b73b095a04b82e4a8416c52ac8cfb584a | a1b21b42d3c50810c7f52c6cde4e2185284b00a43a300271089d630653fece47 |
| read/test_l3_read.py | 4bd1bbed425e7ffae2e368d702bff116abd7f63c7e60fb34c8dc91e682b3c951 | 12a34ede101b2dca8436849066b505cfaf913bfbe033a7c91dfaa917483cd846 |
