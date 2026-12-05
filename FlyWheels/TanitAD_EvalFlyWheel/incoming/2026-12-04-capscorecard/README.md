# capscorecard: the refcv10 capability scorecard CAP-1..CAP-9 and the CAP-0 baseline

Tier: NAVSIM v1.1 navtest, non-reactive open loop (primary); a navtrain log-held-out sample tier for CAP-7 / fan-based CAP-8 (secondary, A1 chosen on it). Evidence class: MEASURED. A re-analysis of banked per-token outputs: no model, no new NAVSIM scoring. Bars = CAPABILITY_CRITERIA.md @ 22c29248, unchanged.

Read first: `CAP0_REPORT.md` (tables), `CAP0_RESULT.json`, `AMENDMENTS_PROPOSED.md` (A: cannot be implemented as written; B: pinned choices; disclosure of two labeller fixes after a partial dry run; C: post-hoc proposals).

## Frame check (famext gap 1): resolved, famext needs no frame fix
`logs/frame_check.json` (31 navtest tokens, real nuplan/navsim classes): F1 cache `ego_state.rear_axle` frame reproduces the export `human_future_poses` from the OpenScene log poses, max abs error 7.5e-15 m (bar 0.05). F2 the cache `trajectory` is NOT the human future (median 4.86 m, min 0.70 m off; it accelerates away; consistent with the PDM-Closed reference used for EP normalisation, ESTIMATED): that explains the "~1 m at t0". F3 cache agent centres vs the log annotation boxes at 0-2 s: 10,674 pairs, median 1.6 mm, p95 2.3 cm, max 0.13 m (a few outliers; my 0.1 m expectation was exceeded by one pair, disclosed). F4 lead agents on straight human paths: 65 forward, 39 stationary, 1 backward (n 105): the "14 of 19" were real motion. One patch to famext: a cache pickled on Windows loads on a POSIX pod (WindowsPath -> PurePosixPath, marked `capsc patch`).

## Pipeline
pod (CPU, nice 19, 2 processes, /workspace/capsc): `cap_label.py` (labels + per-path metrics, map via nuPlan API; ~50 min per navtest shard) -> `cap_fan.py` (sample fan terms) -> `cap_ade.py`; dev box: `run_cap0.py` + `cap_scorecard.py`. `cap_geom.py` is pure numpy (testable without maps); `geom_spotcheck.py` shows it equals shapely on real map objects (9,036 points, 0 pip disagreements, max distance diff 4.6e-10 m).

## Tests (`tests/test_cap_scorecard.py`, ZZCAP PASS 16/16, `logs/test_cap_scorecard.log`)
Analytic control and deliberate-regression arm per capability on a hand-built map; every `# EMIT` line of cap_geom (23 names) mutated and caught; every `E()` emitter of cap_scorecard (incl. the sample tier) mutated and caught; the estimator equals `navsim_ci` (mean and paired, to 5e-4); self-pair = 0 with CI [0,0]; UNDERPOWERED / CANNOT-RULE statuses. Tie-outs on the real data (run_cap0 refuses otherwise): A1 PDMS, sub-scores and the command cells reproduce `X2_VERDICT.json` (16 cells, |diff| < 5e-4); human = 94.55; sample oracle 99.65 and regret 9.97 reproduce FANHEAD_VERDICT. The X2 family tables are untouched (no X2 file is modified; blob pins in `logs/mirror_blob_pins.txt`).

## Caveats
Interval answers "another draw of LOGS" only (not training / inference variance; the two inference seeds are separate columns). CAP-6 red slice is contaminated by light timing (A6): the human itself crosses on 11 %. A partial dry run (first 27 % of tokens) preceded two labeller fixes (see AMENDMENTS disclosure). CAP-7 navtest and CAP-6 PhysicalAI tier UNAVAILABLE (reasons there).
