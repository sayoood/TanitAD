"""P9 EXIT-GEOM section 3: the 6 shape features of one path-only event, from the ego log only (PREREG_P9_EXIT_GEOM.md)."""
from __future__ import annotations
import numpy as np

FEATURES = ("peak_deg", "net_turn_deg", "settle_drift_deg", "lat_div_m", "curv_consistency", "dv_ratio")
H_NET, H_A, H_B = 4.0, 2.0, 6.0
STEP_S, STEP_MIN_DEG = 0.5, 0.5
SIGNED_CURV = True        # mutation arm: False counts steps of either sign
NET_H = H_NET             # mutation arm: 0.0 measures the net turn at the run end


def _interp(log_ts, a, u):
    return float(np.interp(u, log_ts, a))


def event_features(side, t0, t1, peak, ts, x, y, yaw, v):
    """side +1 L / -1 R; t0, t1 times of the first and last run row; peak = max(side*theta) over the run;
    ts, x, y, yaw (unwrapped rad), v: the ego log arrays.  Returns the 6 features in FEATURES order."""
    te = float(ts[-1])
    tau = lambda h: min(t1 + h, te)
    yaw0 = _interp(ts, yaw, t0)
    psi = lambda u: side * np.degrees(_interp(ts, yaw, u) - yaw0)
    u = tau(NET_H)
    x0, y0 = _interp(ts, x, t0), _interp(ts, y, t0)
    lat = side * (-(_interp(ts, x, tau(H_NET)) - x0) * np.sin(yaw0) + (_interp(ts, y, tau(H_NET)) - y0) * np.cos(yaw0))
    # F5
    a = np.arange(t0, tau(H_NET) - STEP_S + 1e-9, STEP_S)
    if len(a):
        dp = np.degrees(np.interp(a + STEP_S, ts, yaw) - np.interp(a, ts, yaw))
        dp = side * dp if SIGNED_CURV else np.abs(dp)
        big = np.abs(dp) >= STEP_MIN_DEG
        cons = float((dp[big] > 0).mean()) if big.any() else 0.5
    else:
        cons = 0.5
    v0 = _interp(ts, v, t0)
    dv = (_interp(ts, v, tau(H_NET)) - v0) / max(v0, 1.0)
    return np.array([peak, psi(u), abs(psi(tau(H_B)) - psi(tau(H_A))), lat, cons, dv], np.float64), (t1 + H_B > te)
