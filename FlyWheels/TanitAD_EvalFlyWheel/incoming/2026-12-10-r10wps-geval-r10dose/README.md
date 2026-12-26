# R10-WPS launch gate at 7f637476: G-EVAL refusal and its re-judge (MM, 2026-12-10)

Evidence class: MEASURED on Thor, CPU, nothing training.

* `G-EVAL_refused_7f637476.json`: the launch gate `gate_7f637476e557_nt-r10wps-s0` (profile `r10wps`). G-EVAL **FAIL**: the eval loader's
  G-DVB refused because `--r10-dose-terms: declared ('r10_wps',) but BUILT None (read from model._r10_dose_ctl)`. Every other check
  passed: G-BOX-OVERFIT, G-CKPT, G-CLOCK, G-DVB, G-HYG, G-MAP-OVERFIT and G-SUITE.
* `G-EVAL_rejudge_fixedloader.json` + `rejudge_check.out`: `launch_gate.py check --checks G-EVAL`, re-run alone. It used a scratch copy of the
  same launch tree with `stack/tanitad/eval/refcv7_loader.py` replaced by the fixed loader (md5 c8429d95, CRLF), against the refused gate's
  OWN smoke `20261210T081003`, which was hardlinked. Result: **PASS**, `reasons: []`, build 19.5 s, 100,699,570 parameters. The refused gate
  is the RED arm (same smoke, unfixed loader).

Cause: `train()` builds the Amendment-2 generic R10 dose controller with `_r10d.controller_for(args, TRAJ_WEIGHT)` and attaches it as
`model._r10_dose_ctl` (`refc_v3_train.py:11462`). The loader replayed the K2DC (`_mdc`) and R10-BEV (`_bdc`) controllers but not this one.
This is the class of the K2DC replay defect of 2026-11-13. The fix adds the same 4-line replay after the R10-BEV block. The unit test is
`stack/tests/test_r10_dose_replay_builds_controller.py`: ON, OFF, and a mutation that reproduces the measured line.

The loader is in neither bind closure (`refcv7_loader` grep count 0 in `bind_7f637476e557_nt-r10wps-s0/{map,box}_closure.json`), and no
`stack/` or `taniteval/` file changed from 7f637476 to 7723280d. So the fix commit is closure-neutral for the R10-WPS bind records.
