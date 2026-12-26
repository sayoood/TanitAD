"""R10-WPS dose calibration (PREREG_R10WPS.md sec. 2 DOSE / open item R10W-CALIBRATION): the pre-launch measurement of the FIXED weight `w_cal`.

THIS IS THE ANALOGUE OF `r10bev_calibrate.py`, NOT A PARAMETERISATION OF IT. `r10bev_calibrate.read_share` is hard-wired to `bev_dose_ctl` (its TERM, its weight attribute,
its `dcbp_` prefix, its model-attribute refusal) and its record is the R10-BEV one (bounds, the four `--r10-bev-*` argv strings). Making it term-generic would have touched a
sealed tool whose tests and output are pinned; this file therefore REUSES its pieces unchanged (`Provider`, `sig`, `sig_str`, `N_READINGS`, `TARGET`, `GROUP`, `W_FIXED`, `PENDING`)
and re-states only what names the term. `r10bev_calibrate.py` is byte-identical to the tip (its 10 tests are unchanged).

THE PROCEDURE (PREREG_R10WPS sec. 2):
  1. A1's step-12,478 `ckpt.pt`, the minted argv and code, every dose controller OFF, the `r10_wps` weight FIXED at 1.0.
  2. N = 6 share readings on 6 different batches: `grad_share.measure`, group `trunk`, on the fp32 REPLAY of the very step when the trunk is bf16 (else on the step's own graph),
     only `r10_wps` separated. Prefix `dosep_` (the P4 generic controller's own probe prefix, `r10_dose_wire.PROBE_PREFIX`: the alternative the prereg names, and the one the
     MM would switch to if it overruled the fixed weight, reads the same row).
  3. s_cal = the MEAN of the six shares. w_cal = THE SOLVE: `map_dose_ctl.solve` (the ONE function; `bev_dose_ctl` calls it as `_m.solve`, `refcv10_dose` as `_m.solve`, and
     `r10bev_calibrate.calibrate` as `_m.solve` -- tests/test_r10wps_calibrate.py pins that they are the same object and agree on planted triples), at the target 0.10, over
     [0.01, 10] (`r10_dose_wire.W_LO` .. 10; the prereg's range), from the MEAN of the six recovered `(a1sq, a1b, B2)` triples (`map_dose_ctl.recover` at the fixed weight 1.0). One
     deterministic call. `solve` clamps to the nearer end when no root lies inside: that IS the "clip into [0.01, 10]" and is reported (`clipped_to_outer_bounds`, `clip_edge`).
  4. w_cal at 3 significant digits is the argv string. There is NO band and NO bounds: the dose is a FIXED weight (P4 controller OFF), so nothing but `w_cal` is written.

WHY the mean of the recovered triples and not a function of s_cal alone: see `r10bev_calibrate`'s docstring (identical reasoning). s_cal and the share the mean triple predicts at
w = 1.0 are both reported.

OUTPUT: one JSON (`--out`): all six readings (share, the three norms, the linearity error, the recovered triple), the sd (sample, ddof 1), min / max, s_cal, w_cal, the clip,
the predicted share at w_cal, the argv string, the provenance. It PRINTS the value to write into `launch_gate._R10W_DOSE_CAL` and `nt-r10wps-s0.argv.json` (both are
`PENDING-CALIBRATION` until then). ⛔ THIS TOOL NEVER WRITES AN ARGV: `--argv-json` is opened for READING (its sha256 is banked); the fixed reading weight 1.0 is substituted
IN MEMORY by `r10wps_provider.trainer_argv`; the minted argv keeps `PENDING-CALIBRATION` until the MM lands the reviewed edit.

THE BATCH / MODEL SIDE IS A PROVIDER (`r10wps_provider:provide`), exactly as for R10-BEV. The maths and the plumbing here are CPU-tested on a toy and on the REAL
`compute_losses_v3` tiny rig (tests/test_r10wps_calibrate.py); the trainer-bound provider has NOT been run on real data.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Callable, Mapping

_STACK = Path(__file__).resolve().parents[1]
_HERE = Path(__file__).resolve().parent
for _p in (str(_STACK), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tanitad.train import bev_dose_ctl as _bdc  # noqa: E402
from tanitad.train import grad_share as _gs  # noqa: E402
from tanitad.train import map_dose_ctl as _m  # noqa: E402
from tanitad.train import r10_dose_wire as _dw  # noqa: E402
from r10bev_calibrate import GROUP, N_READINGS, PENDING, TARGET, W_FIXED, Provider, sig, sig_str  # noqa: E402,F401  (the sealed R10-BEV tool's own pieces, unchanged)

TERM = "r10_wps"
WEIGHT_ATTR = _dw.WEIGHT_ATTR[TERM]                 # _w_r10_wps (the attribute `refcv10_wps.loss_term` multiplies by)
PREFIX = _dw.PROBE_PREFIX                           # dosep_
OUTER = (_dw.W_LO, 10.0)                            # PREREG_R10WPS sec. 2: clipped to [0.01, 10]
CTL_ATTRS = (_dw.MODEL_ATTR, _bdc.MODEL_ATTR, "_map_dose_ctl")   # P4 generic, R10-BEV, K2DC: none may be attached
assert TERM in _gs.TERMS and GROUP == _dw.GROUP == "trunk"
#: test-only mutation seam (the `r10bev_provider.MUTATE` pattern): "other_term" | "skip_replay" | "other_group" | "no_weight". Each must turn tests/test_r10wps_calibrate.py RED.
MUTATE = os.environ.get("R10WPS_CAL_MUTATE", "")


def raw_probe(model, run_losses: Callable[[], dict], groups: Mapping[str, list], traj_weight: float, *, w: float = W_FIXED, group: str = GROUP) -> dict:
    """The instrument WITHOUT the refusals: ONE reading at the fixed weight `w` -> `{share, norm_term, norm_total, lin_rel_err, fp32_replay}` (NaN where the probe row has no
    entry: a term at weight 0 / absent / detached is "not a term" in `grad_share.term_tensors`). `read_share` is this plus the refusals; the zero controls read THIS."""
    term = "traj" if MUTATE == "other_term" else TERM
    grp = "layer2" if MUTATE == "other_group" else group
    if MUTATE != "no_weight":
        setattr(model, WEIGHT_ATTR, float(w))
    weights = _gs.weights_of(model, traj_weight)
    use_replay = bool(_gs.bf16_levers(model)) and MUTATE != "skip_replay"
    if use_replay:
        probe = _gs.fp32_replay(model, run_losses, groups, weights, prefix=PREFIX, keep=(term,))
    else:
        losses = run_losses()
        probe = _gs.measure(_gs.term_tensors(losses, weights, (term,)), losses["loss"], groups, prefix=PREFIX)
    p = PREFIX + grp
    nan = float("nan")
    return {"w": float(w), "share": float(probe.get(f"{p}_proj_{term}", nan)), "norm_term": float(probe.get(f"{p}_norm_{term}", nan)),
            "norm_total": float(probe.get(f"{p}_norm_total", nan)), "lin_rel_err": float(probe.get(f"{p}_lin_rel_err", nan)),
            "fp32_replay": bool(probe.get(f"{PREFIX}fp32_replay", 0.0)), "_weights": weights, "_keys": sorted(probe)}


def read_share(model, run_losses: Callable[[], dict], groups: Mapping[str, list], traj_weight: float, *, w: float = W_FIXED, group: str = GROUP) -> dict:
    """ONE reading at the FIXED weight `w`, exactly as the controllers take it (replay when bf16, else the step's own graph), every controller OFF, REFUSING on nothing."""
    for a in CTL_ATTRS:
        if getattr(model, a, None) is not None:
            raise SystemExit(f"[r10wps-cal] the model carries a dose controller (`{a}`): the calibration reads with every controller OFF (PREREG_R10WPS sec. 2)")
    r = raw_probe(model, run_losses, groups, traj_weight, w=w, group=group)
    wts = r.pop("_weights")
    keys = r.pop("_keys")
    if not (wts.get(TERM, 0.0) == float(w) and float(w) > 0.0):
        raise SystemExit(f"[r10wps-cal] the term weight read back as {wts.get(TERM)!r}, not {w!r}: the reading would not be at the fixed weight")
    if float(getattr(model, WEIGHT_ATTR)) != float(w):
        raise SystemExit("[r10wps-cal] the weight moved during the reading")
    na, nt, pr = r["norm_term"], r["norm_total"], r["share"]
    if any(math.isnan(v) for v in (na, nt, pr)):
        raise SystemExit(f"[r10wps-cal] the probe row carries no `{PREFIX}{group}_{{norm,proj}}_{TERM}` (keys {keys[:8]}...): the group {group!r} or the {TERM} term "
                         f"was not read (weight 0, term absent, or detached) -- refusing to calibrate on nothing")
    if not all(math.isfinite(v) for v in (na, nt, pr)) or na <= 0.0 or nt <= 0.0:
        raise SystemExit(f"[r10wps-cal] a non-finite or zero reading (|a| {na!r}, |g| {nt!r}, share {pr!r}): the term carries no gradient on {group!r} (no labelled window in "
                         f"the batch, or unreachable from the trunk)")
    rec = _m.recover(na, nt, pr, float(w))
    if not (rec["a1sq"] > 0.0 and rec["B2"] >= 0.0):
        raise SystemExit(f"[r10wps-cal] the recovered triple is degenerate ({rec}): the solve would be meaningless")
    r.update({"a1sq": rec["a1sq"], "a1b": rec["a1b"], "B2": rec["B2"]})
    return r


def calibrate(readings: list, *, target: float = TARGET, outer: tuple = OUTER, w0: float = W_FIXED) -> dict:
    """PREREG_R10WPS sec. 2 from the readings (pure, deterministic): -> the record."""
    n = len(readings)
    if n < 2:
        raise ValueError("need >= 2 readings for an sd")
    shares = [float(r["share"]) for r in readings]
    s_cal = sum(shares) / n
    sd = statistics.stdev(shares)
    mean = {k: sum(float(r[k]) for r in readings) / n for k in ("a1sq", "a1b", "B2")}
    lo, hi = outer
    w_cal, clipped = _m.solve(target, mean["a1sq"], mean["a1b"], mean["B2"], lo, hi)
    if not math.isfinite(w_cal):
        raise ValueError(f"the solve returned a non-finite weight from {mean}")
    w_arg = sig(w_cal)
    if not (lo <= w_arg <= hi):
        raise ValueError(f"the 3-significant-digit weight {w_arg} left the outer range [{lo}, {hi}]")
    edge = "lo" if clipped and w_cal <= lo * (1 + 1e-12) else "hi" if clipped and w_cal >= hi * (1 - 1e-12) else None
    return {"n_readings": n, "term": TERM, "w_fixed": float(w0), "target": float(target), "group": GROUP, "outer_bounds": [lo, hi],
            "shares": shares, "share_mean_s_cal": s_cal, "share_sd": sd, "share_min": min(shares), "share_max": max(shares),
            "recovered_mean": mean, "share_pred_at_w_fixed_from_mean_triple": _m.share_at(w0, mean["a1sq"], mean["a1b"], mean["B2"]),
            "w_cal": float(w_cal), "clipped_to_outer_bounds": bool(clipped), "clip_edge": edge,
            "share_pred_at_w_cal": _m.share_at(w_cal, mean["a1sq"], mean["a1b"], mean["B2"]),
            "w_argv": repr(w_arg), "argv": {"--w-r10-wps": repr(w_arg)}, "launch_gate__R10W_DOSE_CAL": {"w": repr(w_arg)}}


def run(provider: Provider, *, n: int = N_READINGS, target: float = TARGET) -> dict:
    """The readings on the provider's first `n` batches, then `calibrate`."""
    readings = []
    for i, run_losses in enumerate(provider.run_losses):
        if i >= n:
            break
        r = read_share(provider.model, run_losses, provider.groups, provider.traj_weight)
        r["batch"] = i
        readings.append(r)
    if len(readings) != n:
        raise SystemExit(f"[r10wps-cal] the provider gave {len(readings)} batches, need {n}")
    rec = calibrate(readings, target=target)
    rec["readings"] = readings
    rec["provenance"] = dict(provider.meta)
    return rec


def _load_provider(spec: str, args) -> Provider:
    mod, _, fn = spec.partition(":")
    if not mod or not fn:
        raise SystemExit(f"--provider {spec!r} is not `module:function`")
    p = getattr(importlib.import_module(mod), fn)(args)
    if not isinstance(p, Provider):
        raise SystemExit(f"{spec} did not return a r10bev_calibrate.Provider (got {type(p).__name__})")
    return p


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--provider", required=True, help="`module:function` -> Provider (r10wps_provider:provide)")
    ap.add_argument("--ckpt", required=True, help="A1's step-12,478 ckpt.pt")
    ap.add_argument("--argv-json", required=True, help="the minted R10-WPS argv json (READ ONLY: its sha256 is banked; never written)")
    ap.add_argument("--out", required=True, help="the calibration record (JSON)")
    ap.add_argument("--n-readings", type=int, default=N_READINGS)
    ap.add_argument("--target", type=float, default=TARGET)
    a = ap.parse_args(argv)
    prov = _load_provider(a.provider, a)
    rec = run(prov, n=a.n_readings, target=a.target)
    rec["provenance"].update({"ckpt": a.ckpt, "argv_json": a.argv_json, "argv_json_sha256": hashlib.sha256(Path(a.argv_json).read_bytes()).hexdigest()})
    Path(a.out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("shares", "share_mean_s_cal", "share_sd", "w_cal", "clipped_to_outer_bounds", "argv")}, indent=1))
    print("write into launch_gate._R10W_DOSE_CAL and the argv:", json.dumps(rec["launch_gate__R10W_DOSE_CAL"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
