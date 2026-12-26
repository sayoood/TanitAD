#!/usr/bin/env python3
"""MM 2026-12-04 (pre-data: the E3 R9 eval refused BEFORE any MAP number existed). E3 reads 69 HOLD episodes that are DISJOINT
from the 70 of LIFT_VALID_M1.npz (E1/D1's), so the pinned sidecar can never cover E3. Build E3's sidecar by the SAME procedure
that built LIFT_VALID_M1 (r9_e1_eval.harvest_lift_valid over a refcv9-family dump's `unobs` planes; it refuses if any two
windows of one episode disagree), from E3's own R9 dump, and cross-check against the R8 dump's planes if they carry them.
argv: read_tree out_npz out_record_json r9_rast_dir r8_rast_dir"""
import glob
import hashlib
import importlib.util
import json
import sys

import numpy as np

tree, out_npz, out_rec, r9d, r8d = sys.argv[1:6]
spec = importlib.util.spec_from_file_location("r9_e1_eval", f"{tree}/stack/scripts/r9_e1_eval.py")
E = importlib.util.module_from_spec(spec)
sys.modules["r9_e1_eval"] = E
spec.loader.exec_module(E)

lv9 = E.harvest_lift_valid(sorted(glob.glob(r9d + "/*.npz")), "harvest:%s" % r9d)
rec = dict(lv9.record(), harvested_from=r9d, built_by="MM 2026-12-04 harvest_e3_lv.py (pre-data)",
           reason="E3 HOLD = 69 episodes disjoint from LIFT_VALID_M1.npz's 70 (E1/D1); eval_R9 refused on e2 at 23:32:52Z")
try:
    lv8 = E.harvest_lift_valid(sorted(glob.glob(r8d + "/*.npz")), "harvest:%s" % r8d)
    same_keys = sorted(lv8.masks) == sorted(lv9.masks)
    n_diff = {k: int((lv8.masks[k] != lv9.masks[k]).sum()) for k in lv9.masks if k in lv8.masks}
    rec["r8_crosscheck"] = {"r8_sha256": lv8.sha256, "same_episode_set": same_keys,
                            "episodes_with_any_cell_diff": sum(1 for v in n_diff.values() if v), "total_cell_diff": sum(n_diff.values()),
                            "identical": bool(same_keys and lv8.sha256 == lv9.sha256)}
except Exception as ex:  # noqa: BLE001
    rec["r8_crosscheck"] = {"error": repr(ex)[:400]}
m1 = np.load("/home/nvidia/r8ns/r9e1/read_v3/LIFT_VALID_M1.npz")
rec["disjoint_from_M1_sidecar"] = not (set(int(k[1:]) for k in m1.files) & set(lv9.masks))
E.save_lift_valid(lv9, out_npz)
rec["npz_sha256"] = hashlib.sha256(open(out_npz, "rb").read()).hexdigest()
back = E.load_lift_valid(out_npz)
rec["reload_sha256_equal"] = back.sha256 == lv9.sha256
json.dump(rec, open(out_rec, "w"), indent=1)
print(json.dumps(rec, indent=1))
