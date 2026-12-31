# E3 read run 2 abort and run 3 resume: the lift-valid sidecar (MM, 2026-12-04, pre-data)

**What happened.** E3 read run 2 (Thor pid 111719) finished every GPU stage and the on-Thor planner reads, then ABORTED at
2026-12-04T23:32:52Z (`ROLL_ABORTED.run2`): `EVAL-FAILED R9 rc=1`. `eval_R9.err` read:

    [scipy-shim] scipy.ndimage.binary_dilation is the numpy shim (the venv has no scipy)
    [r9-e1-eval] lift-valid mask refused: no lift-valid mask for episode e2 (raster e002_w0010.npz) in sidecar:LIFT_VALID_M1.npz

**Root cause (MEASURED on Thor).**
- The pinned `R9E3_LIFT_VALID=/home/nvidia/r8ns/r9e1/read_v3/LIFT_VALID_M1.npz` was harvested from E1's M1 dump: 70 episodes {0, 1, 4, 5, 7, …}.
- E3's HOLD dumps cover **69 episodes {2, 3, 6, 8, 11, …}**, which are **disjoint** from those 70. E3 is the fresh-episode read.
- The 11-29 D1 read used the same sidecar and passed, because its dumps were exactly the sidecar's 70 episodes.
- ⇒ The pin could never have covered E3.
- The roll's INPUTS check only tests that the sidecar *exists*, not that it covers the split's episodes. That is the defect class, and the guard is a kit item.

**Fix (pre-data: the eval refused before it wrote any MAP or near-field number).**
- `harvest_e3_lv.py` builds E3's sidecar with the **same procedure** that built LIFT_VALID_M1: `r9_e1_eval.harvest_lift_valid` over a refcv9-family dump's `unobs` planes.
  - The harvester refuses if any two windows of one episode disagree.
  - The source is E3's own R9 dump (`read/dump_R9/rast`).
- The mask is the lift's per-clip geometry, so it does not depend on the arm's predictions.
- Record `LIFT_VALID_E3HOLD_R9.record.json`:
  - 2,357 rasters, 69 episodes, mask sha256 `a461d1da…`, npz sha256 `fe61cadb…`;
  - observed fraction at 0–5 m **0.430**, against M1's 0.428;
  - disjoint from the M1 sidecar; reload equal.
- R8's rasters carry no `unobs` plane (refcv8 has no lift), so no cross-arm check is possible. The same was true for the M1 sidecar.

**Resume (run 3, pid 122846, launched 2026-12-04T23:37:38Z).**
- `e3read_go_lv.sh` is `e3read_go.sh` (Thor copy sha256 `80bd2608…`, equal to the dev box's) plus ONE line after the env source: `export R9E3_LIFT_VALID=…/LIFT_VALID_E3HOLD_R9.npz`.
- The dry run named the new sidecar in all 3 consumers (EVAL_R9, EVAL_R8, MAP_PAIRED) and the M1 one in none.
- All GPU stages were skipped as complete. Run 2's log and abort marker were set aside as `E3_READ.run2.log` and `ROLL_ABORTED.run2`.
