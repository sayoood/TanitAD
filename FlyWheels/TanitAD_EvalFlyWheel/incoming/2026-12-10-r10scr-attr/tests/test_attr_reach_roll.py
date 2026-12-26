"""MM 2026-12-10: the post-roll control `switch_reached_the_roll` (PREREG_R10SCR_ATTR sec. 5).
Same checkpoint + same inference seed => a switch that never reached the roll leaves attr == heads on every token; the control must FAIL then."""
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))

import diag_progress_attr as D  # noqa: E402
import r10_attr_read as RA  # noqa: E402


def _seam(poses):
    return {"token": np.array([f"t{i:04d}" for i in range(len(poses))]), "poses": poses.astype(np.float32)}


def _poses(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.uniform(0.0, 3.0, size=(n, 8, 3)), axis=1)


def test_identical_seams_read_zero_and_the_control_fails():
    p = _poses()
    d = D.summarise(_seam(p), _seam(p.copy()), _seam(p * 1.1))
    assert d["reach_roll"]["frac_tokens_attr_ne_heads_gt_1e-3"] == 0.0
    c = RA.control_roll(d, d)
    assert c["pass"] is False


def test_changed_plans_pass_on_both_seeds():
    p = _poses()
    q = p.copy()
    q[:20] += 0.5                                   # 10 % of tokens move by 0.5 m
    d = D.summarise(_seam(q), _seam(p), _seam(p))
    assert abs(d["reach_roll"]["frac_tokens_attr_ne_heads_gt_1e-3"] - 0.10) < 1e-9
    assert RA.control_roll(d, d)["pass"] is True


def test_a_missing_seed_fails():
    p = _poses()
    q = p.copy()
    q[:20] += 0.5
    d = D.summarise(_seam(q), _seam(p), _seam(p))
    assert RA.control_roll(d, None)["pass"] is False
    assert RA.control_roll(None, d)["pass"] is False


def test_below_one_percent_fails():
    p = _poses()
    q = p.copy()
    q[:1] += 0.5                                    # 0.5 % of tokens
    d = D.summarise(_seam(q), _seam(p), _seam(p))
    assert RA.control_roll(d, d)["pass"] is False
