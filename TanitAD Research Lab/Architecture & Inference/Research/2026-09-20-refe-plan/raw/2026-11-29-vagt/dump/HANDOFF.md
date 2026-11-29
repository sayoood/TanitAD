# HANDOFF: VAGT B2 dump (done, not launched)

State: `vagt_dump.py`, `run_vagt_dump.sh/.cmd`, `tests/` (18 passed), `DUMP_REPORT.md` complete. Not integrated, not launched.

Next (MM): land `vagt/dump/*` next to `vagt_train.py` (or keep at `ART/vagt/dump`; the module finds `agent_head` via `vagt/build` fallback); launch `run_vagt_dump.cmd` by WMI (CreateFlags 0x08000200) after the chain writes `F:/vagt_run/markers/CHAIN.DONE`. Test: `CUDA_VISIBLE_DEVICES=-1 VAGT_DUMP_FIXTURE=1 python -m pytest vagt/dump/tests -q`.
Outputs: `$RUN/dumps/{hc40,navtest,navtest_det}__{s0,s1,shuf}.npz`; markers `DUMP_*.DONE/.FAILED`; log `$RUN/DUMP.log`.
Exit 4 = CTRL-PLAN not bit-identical (failed log in `dump_*/failed/`).
Scratch: `dump/dry/`, `dump/logs/` are mine; delete when verified.
