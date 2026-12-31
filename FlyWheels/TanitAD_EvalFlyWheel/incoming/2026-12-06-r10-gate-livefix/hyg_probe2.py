import sys, importlib.util
from pathlib import Path
sys.path.insert(0, sys.argv[1] + "/stack/scripts")
import launch_gate as L
_orig = importlib.util.find_spec
importlib.util.find_spec = lambda name, *a, **k: None if name.split(".")[0] == "scipy" else _orig(name, *a, **k)
clo = L.import_closure(Path(sys.argv[1]), "stack/scripts/refc_v3_train.py")
reasons, det = L.judge_import_closure(clo)
print("reasons", reasons)
print("detail", {k: (sorted(v) if isinstance(v, dict) else v) for k, v in det.items()})
