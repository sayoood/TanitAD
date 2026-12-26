"""finelabel.py -- card PREREG_V8F_PROOF_ADD172 (FINELABEL): the lead's closing from the 0.1 s lead rows. Labels may use privileged data (the obstacle join);
inference stays vision only (the head reads camera tokens). Tier T0.

  rows_labels(k, has, lead, gap, T, stride, run_max, run_min, step_max, dt)
      rows of one clip (k on the 0.1 s clock) -> presence [T], gap [T], closing [T] at the token frames j (k = 2 j).
      The closing is the least-squares slope of the gap over the trailing rows k = 2j, 2j - stride, ... (at most run_max rows, at least run_min,
      each step between neighbouring rows <= step_max m), on the time axis row * dt.
  fine_labels    the card's fine label: stride 1, 9 rows (0.8 s), at least 5 (0.4 s), step 1.5 m, dt 0.1 s; valid_even [T] (amendment 1, eval clips):
                 the join's own presence at the token frames, so a row at k = 2j counts only where the join has the lead
  join_valid     that flag from join_eval141.npz for one clip
  coarse_labels  the same code at stride 2, 5 rows, at least 3, step 3.0 m, dt 0.2 s; equal to leadspeed.token_labels (control l1)
"""
import numpy as np

GAP_MAX_M = 60.0
FINE = {"stride": 1, "run_max": 9, "run_min": 5, "step_max": 1.5, "dt": 0.1}
COARSE = {"stride": 2, "run_max": 5, "run_min": 3, "step_max": 3.0, "dt": 0.2}


def rows_labels(k, has, lead, gap, T, stride, run_max, run_min, step_max, dt, valid_even=None):
    K = 2 * T                                                     # native rows 0 .. 2T-1 cover the token frames 0 .. T-1
    present = np.zeros(K, bool)
    G = np.full(K, np.nan)
    for kk, hh, ll, gg in zip(k, has, lead, gap):
        kk = int(kk)
        if kk < 0 or kk >= K:
            continue
        ok = hh == 1 and ll == 1 and np.isfinite(gg) and 0.0 <= gg <= GAP_MAX_M
        present[kk] = bool(ok)
        G[kk] = float(gg) if ok else np.nan
    if valid_even is not None:                                    # amendment 1: eval rows at k = 2j count only where the join has the lead
        ve = np.zeros(T, bool)
        ve[:min(T, len(valid_even))] = np.asarray(valid_even, bool)[:T]
        present[0::2][:T] &= ve
        G[~present] = np.nan
    pres = present[0::2][:T].copy()
    g = np.where(pres, G[0::2][:T], np.nan)
    clos = np.full(T, np.nan)
    for j in range(T):
        a = 2 * j
        if not present[a]:
            continue
        idx = [a]
        f = a - stride
        while f >= 0 and len(idx) < run_max and present[f] and abs(G[f + stride] - G[f]) <= step_max:
            idx.append(f)
            f -= stride
        if len(idx) < run_min:
            continue
        idx = idx[::-1]
        Gv = G[idx]
        t = np.arange(len(idx), dtype=np.float64) * dt
        tb = t.mean()
        clos[j] = float(((t - tb) * (Gv - Gv.mean())).sum() / ((t - tb) ** 2).sum())
    return pres, g, clos


def fine_labels(k, has, lead, gap, T, valid_even=None):
    return rows_labels(k, has, lead, gap, T, valid_even=valid_even, **FINE)


def coarse_labels(k, has, lead, gap, T):
    return rows_labels(k, has, lead, gap, T, **COARSE)


def join_valid(J, ci):
    o, n = int(J["off"][ci]), int(J["n"][ci])
    return (np.asarray(J["has"][o:o + n]).astype(int) == 1) & (np.asarray(J["lead_valid"][o:o + n]) == 1)


def rows_by_clip(sha12):
    """-> {sha12: row indices} (stable order)."""
    order = np.argsort(sha12, kind="stable")
    s = sha12[order]
    uniq, start = np.unique(s, return_index=True)
    return {u: order[a:b] for u, a, b in zip(uniq, start, list(start[1:]) + [len(s)])}


def digest(arrs):
    """sha256 of a list of float arrays (NaN written as a fixed bit pattern by tobytes of nan_to_num with a sentinel)."""
    import hashlib
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.nan_to_num(np.asarray(a, np.float64), nan=-1e300).tobytes())
    return h.hexdigest()
