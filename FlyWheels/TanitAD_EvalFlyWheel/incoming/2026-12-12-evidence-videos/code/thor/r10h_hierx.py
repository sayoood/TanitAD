#!/usr/bin/env python3
"""r10h_hierx.py -- MM 4a3d05, 2026-12-21. DIAGNOSTIC export of R10-H's hierarchy outputs for the evidence reel (PI, 2026-12-21: "Yes, run it").

NOT a sealed read and not a new result: it re-rolls R10-H s0 (EMA 21,837) with the SAME bridge argv as the sealed navtest roll, on the 276 clip scenes
only (--tokens-file), and adds three forward outputs to each row's diag. The plans must equal the sealed roll's plans for the same scenes (checked after).

Wrapping, in the style of r10_s3_tgpseam.py (which is installed first, unchanged, so tgp_xy is exported exactly as in the sealed roll):
  * ``refcv8_bridge.run_model8`` -- the original (tgpseam-patched) runs; a forward hook on the model copies, from that one forward's output dict,
      ``g_str``        [1, 3]  the STRATEGIC code: bearing (cos, sin) of the ego's position 10 s ahead + tanh(distance / 100 m)
                                (refcv10_str.py: the label is the ego position at T_s = 10 s, t0 ego frame, x forward / y left; refc_v3.py:1902-1905)
      ``r8_logp_lat3`` [1, 3]  the TACTICAL lateral posterior over (LANE_KEEP, TURN_L, TURN_R)                     (refcv8_conditioning.LAT3; refc_v3.py:2228)
      ``r8_logp_lon6`` [1, 6]  the TACTICAL longitudinal posterior over (FOLLOW, CRUISE, BRAKE_TO, CREEP, HOLD, ACCELERATE)   (refcv8_conditioning.LON6)
    into ``res["diag"]["hx_<key>"]`` (raw values, float lists). The run_bridge8 rows carry ``diag`` verbatim, so the values ride rows_<arm>.jsonl.
  A missing key or a wrong shape REFUSES (no silent empty export).
usage: r10h_hierx.py <kit dir holding r10_s3_tgpseam.py> <r8ns_bridge_wrap.py> <pkg_code_dir> -- <run_bridge8 argv ...>
"""
from __future__ import annotations

import json
import os
import runpy
import sys

SCHEMA = "r10h_hierx-1"
KEYS = {"g_str": 3, "r8_logp_lat3": 3, "r8_logp_lon6": 6}


def install(RB8) -> None:
    B = RB8.B
    inner = B.run_model8

    def run_model8_h(model, *a, **k):
        store: dict = {}

        def hook(_m, _i, out):
            if isinstance(out, dict):
                for key in KEYS:
                    v = out.get(key)
                    if v is not None:
                        store[key] = v.detach().float().cpu().numpy()

        h = model.register_forward_hook(hook)
        try:
            res = inner(model, *a, **k)
        finally:
            h.remove()
        miss = [key for key in KEYS if key not in store]
        if miss:
            raise RuntimeError(f"[hierx] the forward returned no {miss}")
        res = dict(res)
        diag = dict(res.get("diag") or {})
        for key, n in KEYS.items():
            v = store[key]
            if tuple(v.shape) != (1, n):
                raise RuntimeError(f"[hierx] {key} has shape {list(v.shape)}, not [1, {n}]")
            diag["hx_" + key] = [float(x) for x in v[0]]
        res["diag"] = diag
        return res

    B.run_model8 = run_model8_h


def main() -> int:
    argv = sys.argv[1:]
    if len(argv) < 5 or argv[3] != "--":
        sys.exit(__doc__.split("usage: ")[1])
    kit, wrap, code, rest = argv[0], argv[1], argv[2], argv[4:]
    sys.path.insert(0, code)
    sys.path.insert(0, kit)
    import run_bridge8 as RB8
    import r10_s3_tgpseam as TS
    TS.install(RB8)
    install(RB8)
    out = rest[rest.index("--out") + 1]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "hierx_record.json"), "w", encoding="utf-8") as fh:
        json.dump({"schema": SCHEMA, "wrapped": wrap, "pkg_code": code, "tgpseam": TS.SCHEMA, "keys": KEYS, "diag_prefix": "hx_"}, fh, indent=1)
    sys.argv = [wrap, code, "--"] + rest
    runpy.run_path(wrap, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
