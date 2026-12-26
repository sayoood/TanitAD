#!/bin/bash
cd /home/nvidia/hact; . ./env.sh; mkdir -p work2/drive; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY - <<'E'
import sys, numpy as np
H = "/home/nvidia/hact"; T0 = f"{H}/tree_d6e325d1e70c/stack"; sys.path[:0] = [T0, T0 + "/scripts"]
import hact_read as R1
z = np.load(f"{H}/work2/pack2_d.npz"); n = np.arange(len(z["key"])); b = [n[z["terms"][n, R1.pick(z["key"], np.load(f"{H}/work2/infer/{a}_d.npz")["res"]), 2] < 1] for a in ("Ma0", "PL0")]
I = np.unique(np.concatenate(b + [np.random.default_rng(0).choice(len(n), 500, False)])); np.save(f"{H}/work2/drive/sample_d.npy", I); print("scenes", len(I))
E
nice -n 10 $LPY drive.py work2/pack2_d.npz work2/drive/sample_d.npz 3 $MC work2/drive/sample_d.npy
