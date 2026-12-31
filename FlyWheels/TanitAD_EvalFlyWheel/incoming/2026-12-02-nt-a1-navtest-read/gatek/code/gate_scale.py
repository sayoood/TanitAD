#!/usr/bin/env python3
"""gate_scale -- E-GATE-K (PREREG_A1_GATE_SCALE.md, sha256 d449a8fb...): scale refc's four trained ``bev_wp.gate`` scalars by k at LOAD time.

The sibling of ``gate_knockout.py`` (X3; the knockout is the special case k = 0).  Same hook, same discipline::

    python gate_scale.py <pkg_code_dir> --gate-scale <k> [--expect-layers 4] -- <run_bridge8 argv ...>
    python gate_scale.py --check-record <gatek_record.json> --gate-scale <k> [--expect-layers 4] [--mutate]

It imports ``refcv8_bridge`` from ``<pkg_code_dir>``, replaces ``load_refcv8`` by a wrapper that calls the ORIGINAL (strict load, G-DVB,
premise checks all run) and then multiplies every ``bev_wp.gate`` by k, and finally calls ``run_bridge8.main(argv)`` unchanged.  Nothing is
trained and nothing on disk changes.  ``--gate-scale`` has NO default.  k = 1 runs the SAME multiply (``param.mul_(1.0)``, an identity in
IEEE754 for every finite value) so the identity arm and the scaled arms differ in that one number and nothing else.

PREREG sec. 5 G1 record: per arm, 4 gates; after load = k x before EXACTLY (float32), unchanged at the end of the roll, rc 0.  ``verify_record``
is that check, a pure function over the JSON record, so the pod runner, the reader and the unit tests all call the one implementation.
G1-MUT: scaling only 3 of the 4 gates must FAIL ``verify_record`` (``--mutate`` on the CLI; ``skip_last`` on ``scale_gates``).

Every model load is recorded (``loads``): a harness that loads the model once per arm is checked for EVERY load, not only the last.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

GATE_SUFFIX = "bev_wp.gate"
RECORD_NAME = "gatek_record.json"
EXPECT_LAYERS_DEFAULT = 4


class GateScaleRefused(RuntimeError):
    """The scaling would silently do nothing, or did not take effect.  Never caught by the harness."""


def find_bev_gates(model) -> list:
    """``[(name, Parameter)]`` for every ``...bev_wp.gate`` of the model, in module order."""
    return [(n, p) for n, p in model.named_parameters() if n == GATE_SUFFIX or n.endswith("." + GATE_SUFFIX)]


def ckpt_has_bev_wp(state_dict_keys) -> bool:
    return any(k == GATE_SUFFIX or k.endswith("." + GATE_SUFFIX) for k in state_dict_keys)


def check_k(k) -> float:
    """k must be a finite, strictly positive float (k = 0 is X3's knockout; a negative k flips the branch's sign: both are other experiments)."""
    try:
        kf = float(k)
    except (TypeError, ValueError) as e:
        raise GateScaleRefused(f"--gate-scale {k!r} is not a number") from e
    if not math.isfinite(kf) or kf <= 0.0:
        raise GateScaleRefused(f"--gate-scale {k!r}: k must be finite and > 0")
    return kf


def _gate_values(gates) -> dict:
    return {n: [float(x) for x in p.detach().float().reshape(-1).cpu()] for n, p in gates}


def _gate_dtypes(gates) -> dict:
    return {n: str(p.dtype) for n, p in gates}


def _scale_one(param, k: float) -> None:
    import torch
    with torch.no_grad():
        param.mul_(k)  # GK-SCALE-LINE  (the mutation test neutralises exactly this line)


def expected_after(before: dict, k: float) -> dict:
    """k x before in float32 (numpy float32 multiply == torch float32 multiply by a float32-cast scalar)."""
    import numpy as np
    kk = np.float32(k)
    return {n: [float(np.float32(x) * kk) for x in v] for n, v in before.items()}


def scale_gates(model, k, *, expect_layers: int | None = None, skip_last: int = 0) -> dict:
    """Multiply every ``bev_wp.gate`` by k.  Refuses when there is no gate, when the count differs from ``expect_layers``, or when a gate is not
    float32 (the prereg's exactness is a float32 statement).  ``skip_last`` is the G1-MUT arm ONLY: it leaves the last N gates unscaled so that
    ``verify_record`` can be shown to go RED; no real arm passes it.  Returns the before / after record (the check is ``verify_record``)."""
    kf = check_k(k)
    gates = find_bev_gates(model)
    if not gates:
        raise GateScaleRefused("the model has NO bev_wp.gate parameter: the scaling would silently do nothing (checkpoint without the "
                               "refcv6 coupling-(1) seam?)")
    if expect_layers is not None and len(gates) != int(expect_layers):
        raise GateScaleRefused(f"expected {expect_layers} bev_wp gates, found {len(gates)}: {[n for n, _ in gates]}")
    dts = _gate_dtypes(gates)
    if any(d != "torch.float32" for d in dts.values()):
        raise GateScaleRefused(f"bev_wp gates are not float32 ({dts}): the PREREG sec. 5 exactness statement is float32")
    before = _gate_values(gates)
    todo = gates[:len(gates) - int(skip_last)] if skip_last else gates
    for _, p in todo:
        _scale_one(p, kf)
    after = _gate_values(gates)
    return {"mode": "scale", "k": kf, "n_gates": len(gates), "gates_before": before, "gates_after": after, "dtypes": dts}


def _flat(d) -> list:
    return [float(v) for vs in (d or {}).values() for v in vs]


def verify_record(rec: dict, k, *, expect_layers: int | None = EXPECT_LAYERS_DEFAULT) -> list:
    """PREREG sec. 5 G1 over a record.  Returns the list of violations (empty = PASS).  Pure: no torch needed."""
    bad = []
    try:
        kf = check_k(k)
    except GateScaleRefused as e:
        return [str(e)]
    if rec.get("mode") != "scale":
        bad.append(f"mode {rec.get('mode')!r} != 'scale'")
    if rec.get("k") != kf:
        bad.append(f"record k {rec.get('k')!r} != declared k {kf}")
    if rec.get("rc") != 0:
        bad.append(f"rc {rec.get('rc')!r} != 0")
    before, after, end = rec.get("gates_before") or {}, rec.get("gates_after") or {}, rec.get("gates_at_end") or {}
    n = len(_flat(before))
    if expect_layers is not None and (n != int(expect_layers) or rec.get("n_gates") != int(expect_layers)):
        bad.append(f"gate count {n} / n_gates {rec.get('n_gates')} != {expect_layers}")
    if not (set(before) == set(after) == set(end)) or n == 0:
        bad.append("gate name sets differ between before / after / at_end (or empty)")
        return bad
    if not any(v != 0.0 for v in _flat(before)):
        bad.append("every gate reads 0.0 before the scaling: a scale of an all-zero branch is not a test")
    if after != expected_after(before, kf):
        bad.append(f"gates_after != k x gates_before exactly (float32): after {after} expected {expected_after(before, kf)}")
    if end != after:
        bad.append("gates changed during the roll (at_end != after)")
    dts = rec.get("dtypes") or {}
    if any(d != "torch.float32" for d in dts.values()):
        bad.append(f"non-float32 gate dtype {dts}")
    return bad


def mutate_record_skip_last(rec: dict, k) -> dict:
    """The G1-MUT arm over a REAL record: the same record as if only 3 of the 4 gates had been scaled (the last left at its before value)."""
    kf = check_k(k)
    names = list(rec["gates_before"])
    m = json.loads(json.dumps(rec))
    exp = expected_after(rec["gates_before"], kf)
    m["gates_after"] = {n: (exp[n] if i < len(names) - 1 else list(rec["gates_before"][n])) for i, n in enumerate(names)}
    m["gates_at_end"] = json.loads(json.dumps(m["gates_after"]))
    return m


def wrap_loader(orig, *, k: float, expect_layers: int | None, holder: dict, skip_last: int = 0):
    """A drop-in for ``refcv8_bridge.load_refcv8`` (same signature and return tuple) that scales the gates of every model it returns."""
    def load_refcv8_gk(ckpt, config, device="cpu", precision="auto"):
        out = orig(ckpt, config, device, precision)
        model = out[0]
        rec = scale_gates(model, k, expect_layers=expect_layers, skip_last=skip_last)
        rec["ckpt"] = str(ckpt)
        holder.setdefault("loads", []).append({"rec": rec, "model_ref": model})
        return out
    return load_refcv8_gk


def verify_at_end(holder: dict) -> list:
    """After the roll: every loaded model's gates must still read what the scaling declared.  Returns the at-end values per load."""
    loads = holder.get("loads") or []
    if not loads:
        raise GateScaleRefused("the loader wrapper never ran: the harness did not call refcv8_bridge.load_refcv8")
    ends = []
    for i, ld in enumerate(loads):
        now = _gate_values(find_bev_gates(ld["model_ref"]))
        if now != ld["rec"]["gates_after"]:
            raise GateScaleRefused(f"load {i}: a gate differs from its post-scaling value at the end of the roll: {now}")
        ends.append(now)
    return ends


def build_record(holder: dict, *, k: float, expect: int | None, rc, ends: list, bargv: list, wall_s: float) -> dict:
    loads = holder.get("loads") or []
    first = loads[0]["rec"] if loads else {}
    same = all(ld["rec"]["gates_before"] == first["gates_before"] and ld["rec"]["gates_after"] == first["gates_after"] for ld in loads)
    rec = {"mode": first.get("mode"), "k": k, "n_gates": first.get("n_gates"), "gates_before": first.get("gates_before"),
           "gates_after": first.get("gates_after"), "gates_at_end": ends[0] if ends else None, "dtypes": first.get("dtypes"),
           "ckpt": first.get("ckpt"), "n_loads": len(loads), "all_loads_identical": bool(same), "expect_layers": expect, "rc": rc,
           "wall_s": round(wall_s, 2), "bridge_argv": bargv, "tool": "gate_scale.py"}
    rec["g1_violations"] = verify_record(rec, k, expect_layers=expect) if loads else ["no load"]
    if loads and not same:
        rec["g1_violations"].append("the harness's loads disagree on the gates")
    rec["g1_pass"] = not rec["g1_violations"]
    return rec


def _argv_value(argv: list, flag: str) -> str:
    return argv[argv.index(flag) + 1]


def _check_record_cli(head: list) -> int:
    path = _argv_value(head, "--check-record")
    k = _argv_value(head, "--gate-scale")
    expect = int(_argv_value(head, "--expect-layers")) if "--expect-layers" in head else EXPECT_LAYERS_DEFAULT
    rec = json.load(open(path, encoding="utf-8"))
    mutate = "--mutate" in head
    if mutate:
        rec = mutate_record_skip_last(rec, k)
    bad = verify_record(rec, k, expect_layers=expect)
    if not mutate and not rec.get("all_loads_identical", True):
        bad.append("the harness's loads disagree on the gates")
    print("ZZGKREC_" + ("PASS" if not bad else "FAIL") + (" mutate" if mutate else ""), json.dumps({"k": k, "violations": bad})[:600])
    return 0 if not bad else 3


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--check-record" in argv:
        if "--gate-scale" not in argv:
            print("ZZREFUSE_gk_flag: --gate-scale <k> is mandatory (no default)", file=sys.stderr)
            return 2
        return _check_record_cli(argv)
    if "--" not in argv:
        print("usage: gate_scale.py <pkg_code_dir> --gate-scale k [--expect-layers N] -- <run_bridge8 argv>", file=sys.stderr)
        return 2
    cut = argv.index("--")
    head, bargv = argv[:cut], argv[cut + 1:]
    if not head or "--gate-scale" not in head:
        print("ZZREFUSE_gk_flag: --gate-scale <k> is mandatory (no default)", file=sys.stderr)
        return 2
    code = head[0]
    try:
        k = check_k(_argv_value(head, "--gate-scale"))
    except GateScaleRefused as e:
        print(f"ZZREFUSE_gk_flag: {e}", file=sys.stderr)
        return 2
    expect = int(_argv_value(head, "--expect-layers")) if "--expect-layers" in head else None
    out = _argv_value(bargv, "--out")
    sys.path.insert(0, code)
    t0 = time.time()
    import refcv8_bridge as B  # noqa: E402  (the banked bridge, unedited)
    import run_bridge8 as RB8  # noqa: E402  (imports the same module object, so the patched attribute is what it calls)
    holder: dict = {}
    B.load_refcv8 = wrap_loader(B.load_refcv8, k=k, expect_layers=expect, holder=holder)
    rc = RB8.main(bargv)
    err = None
    try:
        ends = verify_at_end(holder)
    except GateScaleRefused as e:
        ends, err = [], str(e)
    rec = build_record(holder, k=k, expect=expect, rc=rc, ends=ends, bargv=bargv, wall_s=time.time() - t0)
    if err:
        rec["refused"] = err
        rec["g1_pass"] = False
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, RECORD_NAME), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    print("ZZGK " + json.dumps({"k": k, "n_gates": rec.get("n_gates"), "g1_pass": rec["g1_pass"], "rc": rc}), flush=True)
    if err:
        raise GateScaleRefused(err)
    return rc


if __name__ == "__main__":
    sys.exit(main())
