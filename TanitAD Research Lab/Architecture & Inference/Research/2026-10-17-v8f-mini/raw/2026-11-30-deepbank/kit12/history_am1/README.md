# kit12 history (MM, 2026-12-11)
The kit12 files as they stood before each in-flight fix, kept as the record of what the earlier chain attempts ran.
* `*.before_am1.*`: before PREREG_L2_BS_AM1 (tree manifest d5ed2cac, the t2bank source pin verbatim).
* `bs_suite.before_lowf.py`: basetemp on F: with the 20 GB floor (the suite stalled on F: free space).
* `test_bs_gate.before_dashI_fix.py`: the bare `run_bs_chain.py` entry check that started the real chain once the go existed.
* `test_bs_gate.before_mutgap_fix.py`: before the six tests for the seven mutants chain attempt 2 left green
  (`MUTANTS_RESULT_BS.chain_attempt2_94of101.txt`).
* `TREE_OK_BS.before_am1.json`, `gsuite_bs.before_am1.json`, `after_suite.rc.before_am1`: the records of the first G-SUITE read
  (one regression: test_v8f_t2bank).
The current files sit one folder up; the MM's check scripts for AM1 are in `mm_bs/am1_check/`.
