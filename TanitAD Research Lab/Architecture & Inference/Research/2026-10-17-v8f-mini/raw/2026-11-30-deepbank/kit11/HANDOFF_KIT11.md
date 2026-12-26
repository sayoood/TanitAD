# HANDOFF_KIT11 (written 2026-12-10)

State: kit11 is BUILT and TESTED (KIT11_LAUNCH.md has the MEASURED table). No detached job of mine is alive. The BHD go does not exist; nothing trained, minted, or took the GPU lock.

## Open item before the chain can run (MM decision)
kit7/8/9 gate tests need the deleted C: trees (tree_recov, tree_db), so the chain's `t7_/t8_/t9_gate_on_bhd_checker` steps fail as written. The shimmed differential run is green (16/22/25 passed on both the control kit checker and the BHD checker; `SHIM_T*_*.txt`). Choose: (a) retarget those 3 steps to `kit11/shim_tests/test_t{7,8,9}_gate.py` (recreate the shim tree first: `python -I kit11/shim_gate_tests.py --copy-tree`, ~460 MB on F:), or (b) delete the 3 steps from `plan()` and the matching pins in `test_bhd_chain_dry.py`. Then re-run `test_bhd_chain_dry.py` and `test_bhd_chain_dry.py --mutants`.

## Then
1. MM writes `kit11/records/PI_GO_BHD.json` after the PI go (format in KIT11_LAUNCH.md).
2. `python -I kit11/launch_wmi.py kit11/run_bhd_chain.cmd`; watch `C:/Users/Admin/deepbank/bhd_chain.out` / `bhd_chain.rc`.
3. If tree_l2b changes at all, `records_gate` refuses (kit10's records would have to be redone).

## Deletions (own temp, logged in deepbank/DELETIONS.log)
F:/TanitAD-scratch/kit11_tmp/{bt_*, dry_plumbing, shim (copy of tree_recov_f, 463 MB)} plus the mutant runner's own mut / mut2 copies. All re-creatable. Nothing else removed.
