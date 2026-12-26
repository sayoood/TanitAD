"""MM 2026-12-08: file-level mutation check for test_w_attr_parity.py on the minimal tip tree (x/stack).
Prints the census of both files, then runs test_a on (1) the loader with its `_w_r10` line replaced by `pass`, (2) the trainer with a
new `model._w_new_term = 1.0`; each must FAIL; files are restored byte-identical after each arm. Usage: python -I mutate_check.py <x/stack>"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

st = Path(sys.argv[1])
sys.path.insert(0, str(st / "tests"))
import test_w_attr_parity as T  # noqa: E402

out = {"trainer": sorted(T._w_census(T._src(T.TRAINER))), "loader": sorted(T._w_census(T._src(T.LOADER)))}
out["n"] = [len(out["trainer"]), len(out["loader"])]
py = sys.executable


def run_a():
    r = subprocess.run([py, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_w_attr_parity.py::test_a_trainer_and_loader_set_the_same_w_names"],
                       cwd=st, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout.strip().splitlines()[-1]


def arm(path, mutate):
    raw = path.read_bytes()
    h0 = hashlib.md5(raw).hexdigest()
    try:
        path.write_bytes(mutate(raw.decode("utf-8")).encode("utf-8"))
        rc, last = run_a()
    finally:
        path.write_bytes(raw)
    return {"rc": rc, "last": last, "restored": hashlib.md5(path.read_bytes()).hexdigest() == h0}


out["baseline"] = dict(zip(("rc", "last"), run_a()))
out["mut_loader_no_w_r10"] = arm(T.LOADER, lambda s: s.replace("model._w_r10 = float(_r10_cfg.w)", "pass"))
out["mut_trainer_new_w"] = arm(T.TRAINER, lambda s: s + "\n\ndef _mutant(model):\n    model._w_new_term = 1.0\n")
out["ok"] = (out["baseline"]["rc"] == 0 and out["mut_loader_no_w_r10"]["rc"] == 1 and out["mut_trainer_new_w"]["rc"] == 1
             and out["mut_loader_no_w_r10"]["restored"] and out["mut_trainer_new_w"]["restored"])
print(json.dumps(out, indent=1))
