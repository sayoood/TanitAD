# REPORT: oracle ceiling of the B-s lever (PREREG_CEIL_BS.md, sha256 6af6a370...b37f, frozen 2026-12-11T12:41:01Z)

Tier: T1-kin aged P30 dumps, post-hoc per-window plan edit, pre-roll held fixed: NOT a rollout; an upper bound for a head that is perfect at the window, with no effect of the head on the pre-roll. Estimator: paired episode-cluster bootstrap, 141 episodes, B 2000, rng 0, seeds pooled (answers the episode question only).

**Name: CEIL-CLEARS.** D_ceil (T9r + oracle g 1.0 minus T9r, aged along excess) = -4.356 m, 95 % CI [-5.253, -3.468]; per seed -4.535 / -4.177. Upper CI is below -1.0 m by 2.5 m.

| g | D (m) | 95 % CI |
|---|---|---|
| 0.25 | -1.506 | [-1.727, -1.295] |
| 0.5 | -2.794 | [-3.244, -2.366] |
| 1.0 | -4.356 | [-5.253, -3.468] |

* The oracle removes 81.3 % of the T9r mean excess (5.359 m to 1.003 m). Regression of the signed along error on dv * t_k: beta 0.931 before, -0.069 after; the intercept (-2.05 m) is untouched, but it is not what is left in the excess: after the oracle the excess is 1.0 m above the fresh level.
* Info only: linear interpolation puts the -1.0 m crossing at g about 0.17, i.e. a head that carries about a sixth of the logged-vs-own speed gap, with the right sign, would clear the bar on this statistic. The BS arm's realised head (median |dv_hat| / median |dv| = 0.143 / 0.036) did not (D_S -0.363 m); the oracle form says nothing about whether the realised head has the right sign or size per window (mean dv_hat +0.07 / +0.12 against mean dv -0.39 / -0.17 m/s per RESULT_BS.json).
* Beside: oracle on BS's own plans with dv_hat NOT removed (per-window dv_hat is not in the dumps, UNVERIFIED): total vs T9r -1.81 / -3.05 / -4.41 m at g 0.25 / 0.5 / 1.0.
* What it means for the W 4.0 option: the ceiling is not the limit. The statistic can clear the bar by a wide margin if the head speaks accurately at the window; the gap is head fidelity (HEAD-PARTIAL), not headroom. A larger W / all-windows arm is therefore not excluded by this ceiling. It does not show a larger W raises fidelity (not tested), and the oracle leaves the pre-roll fixed, so the real arm's pre-roll effect is outside it.
* Axis caveat: the oracle shifts the read's along coordinate (reference tangent); BS's shift lies along the ego-frame x at NOW (v8f_mini.py:988-993, 1018-1020). The ego-frame form was not computed (UNVERIFIED).
* Stated guess before data (HYPOTHESIS): D_ceil in [-3.5, -1.5] m, 35-60 % removed. Measured -4.36 m and 81 %: the name matched, the size did not.

Controls (all pass): P0 prereg sha; C0 g 0 reproduces 5.4774 / 5.2405 m and D_T9r-T6 -0.5472 / -0.5363 m (4 dp), edited-vs-read excess identical to 0.0; C1 g -1.0 gives D +6.995 m [6.159, 7.834]; C2 dropping t_k gives D -1.509 (moves 2.85 m); C3 1254 windows per seed, 141 episodes, keys and valid masks equal T9r's.
