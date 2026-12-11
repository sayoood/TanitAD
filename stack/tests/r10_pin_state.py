"""Shared helpers for the R10 launch-gate tests: they must pass BOTH while the two calibration pins are open (`launch_gate._R10B_DOSE_CAL` /
`_R10W_DOSE_CAL` is None, the committed argv carries `PENDING-CALIBRATION`) AND once the Master Mind has written the measured values (pins set, argv carries them).

Rules the helpers serve:
  * a test about the PENDING placeholder PLANTS it into a COPY of the committed argv (`*_pending`), so it is meaningful in both states;
  * a test that needs a numeric dose takes the real pin when it is written and a stand-in otherwise (`*_cal`);
  * a planted wrong value is derived from the real one (`wrong_w`), never a literal that could coincide with a pin.
"""
from __future__ import annotations

PENDING = "PENDING-CALIBRATION"
BEV_STANDIN = ("2.34", "1.95,2.73")                       # w_cal 2.34 -> [0.833, 1.167] x w_cal at 3 sf: tests only, never a measurement
WPS_STANDIN = "0.730"
BEV_FLAGS = ("--w-r10-bev-sem", "--r10-bev-w-bounds")
WPS_FLAG = "--w-r10-wps"


def r3(x) -> str:
    """3 significant figures, formatted exactly as the fill script writes them."""
    return f"{float(f'{float(x):.3g}'):g}"


def bev_bounds(w) -> str:
    return f"{r3(0.833 * float(w))},{r3(1.167 * float(w))}"


def set_vals(argv, mapping):
    """A COPY of `argv` with the value after each flag in `mapping` replaced (the flag must be present once)."""
    out = list(argv)
    for flag, val in mapping.items():
        assert out.count(flag) == 1, flag
        out[out.index(flag) + 1] = val
    return out


def val_of(argv, flag):
    return argv[argv.index(flag) + 1]


def bev_pending(argv):
    return set_vals(argv, {f: PENDING for f in BEV_FLAGS})


def wps_pending(argv):
    return set_vals(argv, {WPS_FLAG: PENDING})


def bev_cal(LG):
    """(w, bounds) strings: the written pin, else the stand-in."""
    p = LG._R10B_DOSE_CAL
    return (str(p["w"]), str(p["bounds"])) if p is not None else BEV_STANDIN


def wps_cal(LG) -> str:
    p = LG._R10W_DOSE_CAL
    return str(p["w"]) if p is not None else WPS_STANDIN


def bev_calibrated(LG, argv):
    w, b = bev_cal(LG)
    return set_vals(argv, {"--w-r10-bev-sem": w, "--r10-bev-w-bounds": b})


def wps_calibrated(LG, argv):
    return set_vals(argv, {WPS_FLAG: wps_cal(LG)})


def wrong_w(w) -> str:
    """A planted wrong dose derived from the real one (1.5x, 3 sf): can never coincide with it."""
    return r3(1.5 * float(w))
