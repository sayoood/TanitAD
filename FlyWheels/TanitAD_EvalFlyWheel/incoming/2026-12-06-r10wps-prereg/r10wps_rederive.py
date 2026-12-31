"""PREREG_R10WPS_AMENDMENT1 A1: re-derive R10-WPS's w_cal from the SAME six banked readings with the amended outer bound (MM, 2026-12-06).

No new GPU reading. The derivation is the UNCHANGED `r10wps_calibrate.calibrate()` (the sealed solve, target 0.10), called on the banked
record's own `readings` with `outer=(0.01, 1000)` instead of the sealed `(0.01, 10)`.
CONTROL (must read its known value first, or nothing is written): the same call with the SEALED outer bound must reproduce the banked record
exactly (w_cal 10.0, clipped hi, the same launch_gate__R10W_DOSE_CAL), which proves the readings and the tool are the ones that produced it.
Usage (repo root on PYTHONPATH via the stack dir):
  python -I r10wps_rederive.py <stack dir> <banked r10wps_cal_record.json> <out derived record.json>
"""
import hashlib
import json
import math
import sys
from pathlib import Path

stack, rec_p, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
for p in (stack, stack / "scripts"):
    sys.path.insert(0, str(p))
import r10wps_calibrate as C  # noqa: E402

AMENDED_OUTER = (C.OUTER[0], 1000.0)
raw = rec_p.read_bytes()
rec = json.loads(raw)
readings = rec["readings"]
assert len(readings) == rec["n_readings"] == 6, len(readings)

# control: the sealed bound reproduces the banked record
ctl = C.calibrate(readings, target=rec["target"], outer=C.OUTER, w0=rec["w_fixed"])
for k in ("w_cal", "clipped_to_outer_bounds", "clip_edge", "w_argv", "launch_gate__R10W_DOSE_CAL", "share_mean_s_cal", "recovered_mean"):
    assert ctl[k] == rec[k], ("CONTROL FAILED: the sealed bound does not reproduce the banked record", k, ctl[k], rec[k])
print("CONTROL OK: sealed outer", C.OUTER, "-> w_cal", ctl["w_cal"], "clipped", ctl["clip_edge"])

der = C.calibrate(readings, target=rec["target"], outer=AMENDED_OUTER, w0=rec["w_fixed"])
assert not der["clipped_to_outer_bounds"], der["clip_edge"]
assert math.isclose(der["share_pred_at_w_cal"], rec["target"], rel_tol=1e-6), der["share_pred_at_w_cal"]
der["readings"] = readings
der["provenance"] = dict(rec["provenance"])
der["derivation"] = {"amendment": "PREREG_R10WPS_AMENDMENT1.md A1", "from_record_sha256": hashlib.sha256(raw).hexdigest(),
                     "sealed_outer": list(C.OUTER), "amended_outer": list(AMENDED_OUTER), "new_gpu_readings": 0,
                     "control_sealed_outer_reproduces_banked": True}
out_p.write_text(json.dumps(der, indent=1), encoding="utf-8", newline="\n")
print("DERIVED w_cal", der["w_cal"], "w_argv", der["w_argv"], "pred share", round(der["share_pred_at_w_cal"], 6),
      "launch_gate__R10W_DOSE_CAL", json.dumps(der["launch_gate__R10W_DOSE_CAL"]))
