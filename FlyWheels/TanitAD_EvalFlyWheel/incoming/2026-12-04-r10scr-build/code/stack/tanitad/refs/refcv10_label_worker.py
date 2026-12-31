#!/usr/bin/env python3
"""One R10-SCR labeller worker (REFe's `label_worker.py` pattern): pickle frames on stdin/stdout, launched by
`refcv10_labeller._SubprocPool` when the NAVSIM v1.1 venv is not the trainer's interpreter. argv[1] = the code dir holding
REFe's `navsim_pdm_targets.py` (+ `navsim_dac.py`). EOF on stdin ends the worker."""
import importlib.util
import os
import pickle
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_labeller():
    # loaded BY PATH: this worker runs under the NAVSIM venv, which has no `tanitad` package
    spec = importlib.util.spec_from_file_location("refcv10_labeller_w", os.path.join(HERE, "refcv10_labeller.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["refcv10_labeller_w"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    out = sys.stdout.buffer
    sys.stdout = sys.stderr                        # nothing a library prints may corrupt the frame stream
    inp = sys.stdin.buffer
    OL = _load_labeller()
    OL._pdm_init(sys.argv[1] if len(sys.argv) > 1 else "")
    import numpy as np
    while True:
        try:
            meta, shape, raw = pickle.load(inp)
            knots = np.frombuffer(raw, dtype=np.float64).reshape(shape).copy()
        except EOFError:
            return 0
        try:
            res = OL._job("pdm", meta, knots)
            if res.get("labels") is not None:
                res["labels_shape"] = tuple(res["labels"].shape)
                res["labels"] = np.ascontiguousarray(res["labels"], dtype=np.float32).tobytes()
        except Exception:                          # noqa: BLE001 -- reported to the parent, which counts it and guards the rate
            res = {"error": traceback.format_exc()[-600:]}
        pickle.dump(res, out, protocol=4)
        out.flush()


if __name__ == "__main__":
    sys.exit(main())
