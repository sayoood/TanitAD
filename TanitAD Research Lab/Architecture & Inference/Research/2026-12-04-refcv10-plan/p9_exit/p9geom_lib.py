"""P9 EXIT-GEOM shared code (PREREG_P9_EXIT_GEOM.md).  Stage 1 = candidate events + CoT reference label + split (NO shape feature).
Stage 2 (p9geom_features.py / p9geom_run.py) runs only after the prereg is sealed.  Imports the v2 builder from this folder (or ./ref)."""
from __future__ import annotations
import hashlib, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for d in (HERE, os.path.join(os.path.dirname(HERE), "ref"), "C:/Users/Admin/p9geom_work/ref"):
    if os.path.exists(os.path.join(d, "build_exit_nav_labels_v2.py")):
        sys.path.insert(0, d)
        break
import build_exit_nav_labels_v2 as V   # noqa: E402

SPLIT_SALT = b"P9GEOM_SPLIT_V1|"
W_MATCH_S = 6.0


def split_of(sha12: str) -> str:
    """TUNE / SCORE by a hash of the release clip digest (sha256(clip_id)[:12]); 50 / 50."""
    return "TUNE" if hashlib.sha256(SPLIT_SALT + sha12.encode()).digest()[0] < 128 else "SCORE"


def label_event(side, r0, r1, t, cot_l, cot_r):
    """Reference label of one path-only event: 1 = CoT-confirmed (v2 window rule), 0 = clip CoT says no exit anywhere, -1 = unlabeled
    (CoT exit elsewhere in the clip / other side / both sides)."""
    if cot_l.any() and cot_r.any():
        return -1
    if not (cot_l.any() or cot_r.any()):
        return 0
    s_c = 1 if cot_l.any() else -1
    if side != s_c:
        return -1
    idx = np.flatnonzero(cot_l if s_c == 1 else cot_r)
    c0, c1 = float(t[idx[0]]), float(t[idx[-1]])
    return 1 if (t[r1] >= c0 - W_MATCH_S and t[r0] <= c1 + W_MATCH_S) else -1


def clip_candidates(t, theta, gy, gw, bit_l, bit_r, turn_blocked):
    """R-EXIT-2P events of one clip (path-only, turn-excluded) with their reference labels.
    Returns (events [(side,r0,r1,label)], n_v2_events, n_v2_events_dropped_by_turn_exclusion)."""
    t = np.asarray(t, np.float64)
    gy, gw = np.asarray(gy, np.int64), np.asarray(gw, np.int64)
    cl = ((gy & bit_l) > 0) & ((gw & bit_l) > 0)
    cr = ((gy & bit_r) > 0) & ((gw & bit_r) > 0)
    ev2p, _ = V.clip_events(t, theta, cl, cr, turn_blocked, path_only=True)
    v2, _ = V.clip_events(t, theta, cl, cr, None, path_only=False)
    out = [(s, a, b, label_event(s, a, b, t, cl, cr)) for s, a, b in ev2p]
    kept = {(s, a, b) for s, a, b in ev2p}
    dropped = sum(1 for e in v2 if e not in kept)
    return out, len(v2), dropped


PREREG = os.path.join(HERE, "PREREG_P9_EXIT_GEOM.md")


def seal_digest(path=PREREG):
    """sha256 of every byte above the final `sha256:` line (the v1/v2 scheme)."""
    b = open(path, "rb").read()
    i = b.rstrip(b"\n").rfind(b"\nsha256:")
    return hashlib.sha256(b[:i + 1]).hexdigest() if i >= 0 else None


def verify_seal(path=PREREG, sha_file=None):
    sha_file = sha_file or path.replace(".md", ".sha256")
    want = open(sha_file).read().split()[0]
    got = seal_digest(path)
    last = open(path, "rb").read().rstrip(b"\n").rsplit(b"\n", 1)[-1].decode()
    if got != want or last != "sha256: " + want:
        raise RuntimeError(f"seal mismatch: computed {got} file {want} line {last}")
    return got
