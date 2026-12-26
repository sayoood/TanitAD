"""PREREG_R10BEV_AMENDMENT1 A1: re-derive R10-BEV's w_cal and clamp from the SAME six banked readings with the amended outer bound (MM, 2026-12-06).

No new GPU reading. The derivation is the UNCHANGED `r10bev_calibrate.calibrate()` (the sealed solve at target 0.10, and the sealed clamp
[0.833, 1.167] x w_cal at 3 significant digits), called on the banked record's own `readings` with `outer=(0.1, 1000)` instead of the
sealed `(0.1, 10)`.
CONTROL (must read its known value first, or nothing is written): the same call with the SEALED outer bound must reproduce the banked record
exactly (w_cal 0.1, clipped lo, the same launch_gate__R10B_DOSE_CAL), which proves the readings and the tool are the ones that produced it.
Usage:  python -I r10bev_rederive.py <stack dir> <banked r10bev_cal_record.json> <out derived record.json>
"""
import hashlib
import json
import math
import sys
from pathlib import Path

stack, rec_p, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
for p in (stack, stack / "scripts"):
    sys.path.insert(0, str(p))
import r10bev_calibrate as C  # noqa: E402

AMENDED_OUTER = (C.OUTER[0], 1000.0)
raw = rec_p.read_bytes()
rec = json.loads(raw)
readings = rec["readings"]
assert len(readings) == rec["n_readings"] == 6, len(readings)

ctl = C.calibrate(readings, target=rec["target"], outer=C.OUTER, w0=rec["w_fixed"])
for k in ("w_cal", "clipped_to_outer_bounds", "clip_edge", "w_argv", "bounds_argv", "launch_gate__R10B_DOSE_CAL", "share_mean_s_cal",
          "recovered_mean"):
    assert ctl[k] == rec[k], ("CONTROL FAILED: the sealed bound does not reproduce the banked record", k, ctl[k], rec[k])
print("CONTROL OK: sealed outer", C.OUTER, "-> w_cal", ctl["w_cal"], "clipped", ctl["clip_edge"])

der = C.calibrate(readings, target=rec["target"], outer=AMENDED_OUTER, w0=rec["w_fixed"])
assert not der["clipped_to_outer_bounds"], der["clip_edge"]
assert math.isclose(der["share_pred_at_w_cal"], rec["target"], rel_tol=1e-6), der["share_pred_at_w_cal"]
der["readings"] = readings
der["provenance"] = dict(rec["provenance"])
der["derivation"] = {"amendment": "PREREG_R10BEV_AMENDMENT1.md A1", "from_record_sha256": hashlib.sha256(raw).hexdigest(),
                     "sealed_outer": list(C.OUTER), "amended_outer": list(AMENDED_OUTER), "new_gpu_readings": 0,
                     "control_sealed_outer_reproduces_banked": True}
out_p.write_text(json.dumps(der, indent=1), encoding="utf-8", newline="\n")
print("DERIVED w_cal", der["w_cal"], "launch_gate__R10B_DOSE_CAL", json.dumps(der["launch_gate__R10B_DOSE_CAL"]),
      "pred share", round(der["share_pred_at_w_cal"], 6))
