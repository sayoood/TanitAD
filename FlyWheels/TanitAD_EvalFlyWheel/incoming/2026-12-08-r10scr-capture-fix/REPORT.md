# R10-SCR gate-capture fix

**Cause confirmed:** heads and labeller were attached after the DataLoader, past the gate's capture stop. This one defect gave both the G-DVB and G-EVAL FAILs. I did not open launch_gate's G-EVAL checkpoint source; the new test reproduces the same missing keys instead.

**Diff (`stack/scripts/refc_v3_train.py`, CRLF preserved, 14,734 = 14,734; +12 lines):**
* `_r10_setup` (:3295) builds only the labeller object and `_w_r10`; no file read.
* New `_r10_attach_resolver` (:3307) holds the unchanged data reads and sets `_r10_resolver`.
* `_pin_r10`, `_r10s.attach` and `_r10_setup` now sit at :10633-10636, before the data-source block. The resolver call stays at :11432, before `build_optimizer`.

**Audit of the span between the two sites:** nothing reads params or state. The `_mof` freeze runs before both sites (unchanged). The EMA, optimiser, warm restart (6 new keys), resume guard and the trainer's own G-DVB all come later and still see the heads. `_apply_withheld_bank` only touches anchors. The head init has its own RNG stream. `_pin_r10` now fires before the data-source check; it only reads args.

**New test `tests/test_r10scr_gate_capture.py`: 5/5 green.**
* GREEN: the capture holds the heads, the labeller (pdm, 8 workers, `_ex is None`) and `_w_r10 == 1.0`; the 5 G-DVB rows read `[]`.
* MUTATION, RED as expected: attach no-op gives 2 rows. Attach and setup both no-ops give the 5 measured rows plus missing `r10_scr` keys. The source-order check flips RED on a text copy.
* CONTROL: nothing is built without the switch.
* Against the UNFIXED trainer, 3 of 5 fail.
* (d) The gate's own G-DVB / G-EVAL functions were not called (full profile needed). I used `declared_vs_built` rows and a strict-style load instead.

**Runbook:** `RUNBOOK_R10SCR_LAUNCH.md` pinned the warm-restart line at :11483, now :11495. `test_r10scr_prelaunch` fails without this update.

**Counts, before and after, identical:** scorer 28, box_r10scr_build 6, declared_vs_built 40, r10_gate 14, r10scr_prelaunch 54, r10_wps 40, trainonly 7, agent_provenance 38 (+1 skip), warm_exemptions 8, r10wps_prelaunch 37, r10bev_prelaunch 18 (+1 skip). The new file adds 5.

**Not verified:** the Thor gate, the full suite, and G-EVAL on a real checkpoint. Comments in `g_box_overfit.py` and `refcv7_loader.py` cite old line numbers; left alone because of a possible harness hash pin.

**Caveat:** `python -I` drops PYTHONPATH and imports the G: tree's `tanitad`. Run without it.

**Cleanup:** deleted `x/` (165M), `x0/` (165M), `bt/` (108M) and my helper scripts.

**Manifest (`C:/Users/Admin/r10scr_fix/out/stack/`):** `scripts/refc_v3_train.py`, `tests/test_r10scr_gate_capture.py`, `ops/r10_cal/RUNBOOK_R10SCR_LAUNCH.md`.
