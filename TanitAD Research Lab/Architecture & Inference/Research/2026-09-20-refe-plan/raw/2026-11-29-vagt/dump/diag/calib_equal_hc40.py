"""MM 2026-12-02 ~23:05Z. For all 40 HC40 logs: the trainer's CalibTable row (calib_table_564.json) vs the planner's per-log calib on the metadata route
(b6_lib.vectors_of(b6_lib.load_calib(), log), what Hc40Source puts in planner._calib_cache).  Exact equality expected (cpu diag: tap == trainer ctx EXACTLY on 2 logs).
Also: how many of the 136 navtest logs the table holds (expected 0: why the route falls back to the planner's calib there).  CPU only, no model."""
import json, sys
import numpy as np
sys.path.insert(0, "E:/Projects/TanitAD-artifacts/vagt/dump")
sys.path.insert(0, "E:/Projects/TanitAD-artifacts/vdactrk/build/b6")
import vagt_dump as D
import b6_lib as B

_, VT, _ = D._boot()
B.pk_paths()
job = json.load(open("F:/vdactrk_run/plan/job_hc40.json", encoding="utf-8"))
nt = json.load(open("F:/vdactrk_run/plan/job_navtest.json", encoding="utf-8"))
tab = json.load(open("F:/vdactrk_meta/calib_table_564.json", encoding="utf-8"))
from model import REFeConfig  # noqa: E402  (on the path after _boot)
cams = tuple(REFeConfig.for_backbone("vitl16").cameras)
ct = VT.CalibTable("F:/vdactrk_meta/calib_table_564.json", cams)
cal = B.load_calib()
rows, n_eq = [], 0
for e in job["logs"]:
    lg = e["log"]
    a = ct.get(lg)
    b = np.asarray(B.vectors_of(cal, lg), dtype=np.float64)
    eq = a.shape == b.shape and bool(np.array_equal(a, b))
    n_eq += eq
    rows.append({"log": lg, "shape_table": list(a.shape), "shape_planner": list(b.shape), "equal": eq,
                 "max_abs": float(np.abs(a - b).max()) if a.shape == b.shape else None})
out = {"cams": list(cams), "hc40_logs": len(rows), "hc40_equal": n_eq, "navtest_logs": len(nt["logs"]),
       "navtest_in_table": sum(1 for e in nt["logs"] if e["log"] in tab["logs"]), "rows": rows}
json.dump(out, open("E:/Projects/TanitAD-artifacts/vagt/dump/diag/calib_equal_hc40.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "rows"})
