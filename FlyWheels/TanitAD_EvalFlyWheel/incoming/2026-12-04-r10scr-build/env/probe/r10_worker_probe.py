#!/usr/bin/env python3
"""R10-LABEL-ENV probe (MM 2026-12-04): the PRODUCTION path, end to end, on Thor.
Trainer interpreter (tanitad-train, py3.12) -> refcv10_labeller._SubprocPool -> refcv10_label_worker.py under the
navsim-cpu venv (py3.9) with code_dir = a staging dir holding REFe's navsim_pdm_targets.py + navsim_dac.py, a `navsim`
symlink to the v1.1 tree and a pinned `taniteval` package copy (no PYTHONPATH, no code edit).
Controls with known values:
  K1 a candidate driving 5 m/s sideways (y = 20 m at 4 s) must read DAC-ish term == 0 (off the drivable area);
  K2 a missing metric-cache path must come back reason == 'no_parts' with labels None (never a fake label);
  K3 the same knots submitted twice must give bit-identical labels (the labeller is deterministic).
Measured: per-set CPU seconds for N = 3 and N = 149 candidates (A1's fan size).
argv: probe_dir code_dir navsim_python metric_cache_pkl out_json"""
import importlib.util
import json
import sys
import time

import numpy as np

probe_dir, code_dir, nav_py, mc, out = sys.argv[1:6]
spec = importlib.util.spec_from_file_location("refcv10_labeller", f"{probe_dir}/refcv10_labeller.py")
L = importlib.util.module_from_spec(spec)
sys.modules["refcv10_labeller"] = L
spec.loader.exec_module(L)

T = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0])
v = 8.0
straight = np.stack([v * T, 0 * T], -1)
slow = np.stack([2.0 * T, 0 * T], -1)
sideways = np.stack([v * T, 5.0 * T], -1)
k3 = np.stack([straight, slow, sideways]).astype(np.float64)
rng = np.random.default_rng(0)
k149 = np.stack([np.stack([rng.uniform(0, 14) * T, rng.uniform(-1.5, 1.5) * T ** 2 / 6], -1) for _ in range(149)])

rep = {"probe": "r10_worker_probe", "metric_cache": mc, "code_dir": code_dir, "navsim_python": nav_py}
pool = L._SubprocPool(nav_py, 1, code_dir)
try:
    t0 = time.time()
    r1 = pool.submit(None, "pdm", {"path": mc}, k3).result(timeout=900)
    rep["first_set_wall_s_incl_worker_start"] = round(time.time() - t0, 2)
    rep["n3_labels"] = None if r1["labels"] is None else np.round(r1["labels"], 4).tolist()
    rep["n3_reason"], rep["n3_cpu_s"] = r1.get("reason"), r1.get("cpu_s")
    r1b = pool.submit(None, "pdm", {"path": mc}, k3).result(timeout=900)
    rep["K3_bit_identical"] = bool(r1["labels"] is not None and r1b["labels"] is not None
                                   and np.array_equal(r1["labels"], r1b["labels"]))
    r2 = pool.submit(None, "pdm", {"path": mc + ".absent"}, k3).result(timeout=900)
    rep["K2_reason"], rep["K2_labels_none"] = r2.get("reason"), r2.get("labels") is None
    t0 = time.time()
    r3 = pool.submit(None, "pdm", {"path": mc}, k149).result(timeout=1800)
    rep["n149_wall_s"], rep["n149_cpu_s"] = round(time.time() - t0, 2), r3.get("cpu_s")
    rep["n149_labels_shape"] = None if r3["labels"] is None else list(r3["labels"].shape)
    if r3["labels"] is not None:
        lab = r3["labels"]
        rep["n149_col_mean"] = np.round(lab.mean(0), 4).tolist()
        rep["n149_col_min"] = np.round(lab.min(0), 4).tolist()
        rep["n149_col_max"] = np.round(lab.max(0), 4).tolist()
    rep["ok"] = True
except Exception as e:  # noqa: BLE001
    rep["ok"], rep["error"] = False, repr(e)[-1500:]
finally:
    pool.shutdown()
json.dump(rep, open(out, "w"), indent=1)
print(json.dumps(rep, indent=1))
