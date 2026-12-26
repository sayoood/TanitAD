#!/usr/bin/env python3
"""gate_knockout -- X3 (D-REFC-DDGAP-1): an INFERENCE-ONLY knockout of refc's DiffusionDrive-style grounded attention.

``refcv6 coupling (1)`` (``stack/tanitad/models/refc_bev_coupling.py``, ``BEVWaypointSampler``) returns ``queries + gate * out``
with ``gate`` a zero-init scalar per decoder layer.  Every shipped checkpoint holds |gate| 0.016-0.081 (MEASURED 2026-12-02,
``Research/2026-12-02-refc-vs-diffusiondrive-gap/gates_all.json``).  This module forces every ``bev_wp.gate`` to exactly 0.0 at
LOAD time, so the read harness scores the same weights with the branch removed.  Nothing is trained and nothing on disk changes.

HOW IT HOOKS IN (the trainer and the historical banked bridge are NEVER edited)::

    python gate_knockout.py <pkg_code_dir> --x3-knockout on|off [--expect-layers 4] -- <run_bridge8 argv ...>

It imports ``refcv8_bridge`` from ``<pkg_code_dir>``, replaces the module attribute ``load_refcv8`` by a wrapper that calls the
ORIGINAL (strict load, G-DVB, premise checks all run) and then knocks the gates out of the returned model, and finally calls
``run_bridge8.main(argv)`` unchanged (the same call ``r8ns_bridge_wrap.py`` makes).  ``--x3-knockout`` has NO default: ``off``
runs the same wrapper with the gates only READ and asserted unchanged (the identity control, runbook X3-0), so the two arms
differ in that one flag and nothing else.  A record of the gates before / after is written to ``<out>/x3_knockout_record.json``.

WHAT "EXACTLY INERT" MEANS (and what it does not).  With ``gate == 0`` the sampler still runs ``grid_sample`` (it short-circuits
only on ``enable`` / ``bev is None``), then returns ``queries + 0 * out``.  For finite ``out`` that is ``queries`` bit-for-bit
(``x + (+0.0) == x`` in IEEE754 for every finite ``x``; the one exception is the sign of a zero, ``-0.0 + 0.0 = +0.0``, which
``torch.equal`` treats as equal).  If ``out`` were inf/NaN the product would be NaN and the knockout would NOT be inert;
``tests/test_gate_knockout_x3.py`` pins the finite case, and the harness's own row sanity (finite plan) guards the rest.
"""
from __future__ import annotations

import json
import os
import sys
import time

GATE_SUFFIX = "bev_wp.gate"
RECORD_NAME = "x3_knockout_record.json"


class KnockoutRefused(RuntimeError):
    """The knockout would silently do nothing, or did not take effect.  Never caught by the harness."""


def find_bev_gates(model) -> list:
    """``[(name, Parameter)]`` for every ``...bev_wp.gate`` of the model, in module order."""
    return [(n, p) for n, p in model.named_parameters() if n == GATE_SUFFIX or n.endswith("." + GATE_SUFFIX)]


def ckpt_has_bev_wp(state_dict_keys) -> bool:
    """True iff a checkpoint's state-dict keys carry at least one ``bev_wp.gate`` (pure function over key strings)."""
    return any(k == GATE_SUFFIX or k.endswith("." + GATE_SUFFIX) for k in state_dict_keys)


def _gate_values(gates) -> dict:
    return {n: [float(x) for x in p.detach().float().reshape(-1).cpu()] for n, p in gates}


def _zero_gate(param) -> None:
    import torch
    with torch.no_grad():
        param.zero_()  # X3-ZERO-LINE  (the mutation test neutralises exactly this line)


def knock_out(model, *, expect_layers: int | None = None) -> dict:
    """Force every ``bev_wp.gate`` to 0.0.  Refuses (``KnockoutRefused``) when there is no ``bev_wp`` gate at all, when the count
    differs from ``expect_layers``, or when any gate does not read exactly 0.0 afterwards.  Returns the before / after record."""
    gates = find_bev_gates(model)
    if not gates:
        raise KnockoutRefused("the model has NO bev_wp.gate parameter: the knockout would silently do nothing (checkpoint without "
                              "the refcv6 coupling-(1) seam?)")
    if expect_layers is not None and len(gates) != int(expect_layers):
        raise KnockoutRefused(f"expected {expect_layers} bev_wp gates, found {len(gates)}: {[n for n, _ in gates]}")
    before = _gate_values(gates)
    for _, p in gates:
        _zero_gate(p)
    after = _gate_values(gates)
    bad = {n: v for n, v in after.items() if any(x != 0.0 for x in v)}
    if bad:
        raise KnockoutRefused(f"gates are not exactly 0.0 after the knockout: {bad}")
    return {"mode": "knockout", "n_gates": len(gates), "gates_before": before, "gates_after": after}


def observe(model, *, expect_layers: int | None = None) -> dict:
    """The ``off`` arm: read the gates, assert there are some, change nothing."""
    gates = find_bev_gates(model)
    if not gates:
        raise KnockoutRefused("the model has NO bev_wp.gate parameter (off arm): a control must see the branch it is a control for")
    if expect_layers is not None and len(gates) != int(expect_layers):
        raise KnockoutRefused(f"expected {expect_layers} bev_wp gates, found {len(gates)}")
    vals = _gate_values(gates)
    return {"mode": "observe", "n_gates": len(gates), "gates_before": vals, "gates_after": vals}


def wrap_loader(orig, *, enabled: bool, expect_layers: int | None, holder: dict):
    """Return a drop-in for ``refcv8_bridge.load_refcv8`` (same signature and return tuple) that post-processes its model."""
    def load_refcv8_x3(ckpt, config, device="cpu", precision="auto"):
        out = orig(ckpt, config, device, precision)
        model = out[0]
        rec = knock_out(model, expect_layers=expect_layers) if enabled else observe(model, expect_layers=expect_layers)
        holder.update(rec)
        holder["model_ref"] = model
        holder["ckpt"] = str(ckpt)
        return out
    return load_refcv8_x3


def verify_at_end(holder: dict, enabled: bool) -> dict:
    """After the roll: the gates must still read what the arm declares (a later reload would silently undo the knockout)."""
    model = holder.get("model_ref")
    if model is None:
        raise KnockoutRefused("the loader wrapper never ran: the harness did not call refcv8_bridge.load_refcv8")
    now = _gate_values(find_bev_gates(model))
    if enabled and any(x != 0.0 for v in now.values() for x in v):
        raise KnockoutRefused(f"a gate is non-zero at the end of the roll: {now}")
    if not enabled and now != holder["gates_before"]:
        raise KnockoutRefused("the off arm's gates changed during the roll")
    return now


def _argv_value(argv: list, flag: str) -> str:
    return argv[argv.index(flag) + 1]


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: gate_knockout.py <pkg_code_dir> --x3-knockout on|off [--expect-layers N] -- <run_bridge8 argv>", file=sys.stderr)
        return 2
    cut = argv.index("--")
    head, bargv = argv[:cut], argv[cut + 1:]
    if not head or "--x3-knockout" not in head:
        print("ZZREFUSE_x3_flag: --x3-knockout on|off is mandatory (no default)", file=sys.stderr)
        return 2
    code = head[0]
    flag = _argv_value(head, "--x3-knockout")
    if flag not in ("on", "off"):
        print(f"ZZREFUSE_x3_flag: {flag!r}", file=sys.stderr)
        return 2
    enabled = flag == "on"
    expect = int(_argv_value(head, "--expect-layers")) if "--expect-layers" in head else None
    out = _argv_value(bargv, "--out")
    sys.path.insert(0, code)
    t0 = time.time()
    import refcv8_bridge as B  # noqa: E402  (the banked bridge, unedited)
    import run_bridge8 as RB8  # noqa: E402  (imports the same module object, so the patched attribute is what it calls)
    holder: dict = {}
    B.load_refcv8 = wrap_loader(B.load_refcv8, enabled=enabled, expect_layers=expect, holder=holder)
    rc = RB8.main(bargv)
    final = verify_at_end(holder, enabled)
    rec = {k: v for k, v in holder.items() if k != "model_ref"}
    rec.update({"x3_knockout_flag": flag, "expect_layers": expect, "gates_at_end": final, "rc": rc, "wall_s": round(time.time() - t0, 2),
                "bridge_argv": bargv, "tool": "gate_knockout.py"})
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, RECORD_NAME), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    print("ZZX3 " + json.dumps({"flag": flag, "n_gates": rec.get("n_gates"), "rc": rc}), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
