"""feat_a191.py -- card ADD191, numpy-only helpers shared by dump_a191.py (model side, box 2) and test_a191.py (dev box). Nothing here imports torch."""
import numpy as np

H_EGO = 10                  # ego history: frames t-10 .. t (11 frames)
DT = 0.2
N_HOLD = 60                 # transitions of the imagined rollout: 60 frames = 12 s (level 3 at stride 4, k = 15)
HORIZON_S = {1: 2.0, 2: 6.0, 3: 12.0}      # card: L1 at 2 s, L2 at 6 s, L3 at 12 s


def ego_history(v, a, om, t):
    """[33] = speed, acceleration, yaw rate over frames t-10 .. t (edge-padded before the clip start). Reads indices <= t only: a value after t never enters."""
    idx = np.clip(np.arange(t - H_EGO, t + 1), 0, None)
    idx = np.minimum(idx, t)
    return np.concatenate([np.nan_to_num(np.asarray(x, np.float64)[idx]) for x in (v, a, om)])


def hold_actions(acts, total=N_HOLD):
    """acts [n, 2]: the action of transitions t .. t+n-1 (logged action at the tick, then the plan's). Extended to `total` transitions by holding the LAST action (card: L3 at 12 s under the plan held at its last action)."""
    acts = np.asarray(acts, np.float64)
    if len(acts) >= total:
        return acts[:total]
    return np.concatenate([acts, np.repeat(acts[-1:], total - len(acts), 0)], 0)


def horizon_steps(cum_stride):
    """Rollout length k of each level so that it lands at the card's horizon: level l runs k = horizon / (0.2 s * cumulative stride) steps. Raises when that is not an integer."""
    out = {}
    for lv, s in zip((1, 2, 3), cum_stride):
        k = HORIZON_S[lv] / (DT * s)
        if abs(k - round(k)) > 1e-9:
            raise ValueError(f"level {lv}: horizon {HORIZON_S[lv]} s is not a whole number of steps at cumulative stride {s}")
        out[lv] = int(round(k))
    return out


def window_subset(clip_names, every):
    """Rehearsal: every `every`-th clip of the sorted names (the eval-141 join order is kept for the others)."""
    return sorted(range(len(clip_names)))[::every]
