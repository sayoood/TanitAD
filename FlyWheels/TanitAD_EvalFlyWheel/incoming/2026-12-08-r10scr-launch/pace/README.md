# R10-SCR pace verdict — PREREG_R10SCR S3 (MM 2026-12-08)

**Rule (PREREG_R10SCR.md:83):** if the median `step_s / log_every` over steps 200–1,200 exceeds 13.0 s/step, the arm is STOPPED there and reported as an ops result.

**Result (MEASURED): median 11.018 s/step over the 21 logged rows 12,700–13,700** (the launch resumed at step 12,478, so launch steps 200–1,200
are 12,678–13,678; the 13,700 row covers 13,651–13,700). PASS, and the run continues. That is below the card's ESTIMATED 11.7 s/step and the PI's 13.0 approval
(`nt/pi_cost_approval_nt-r10scr-s0_20261207.json`).

**How it was measured.** `metrics.jsonl` carries `elapsed_s`, which counts from the start of each launch, not a per-row `step_s`. So the pace of a row
is d(`elapsed_s`)/d(`step`) between consecutive rows of one launch segment (`pace.py`; a drop in `elapsed_s` would start a new segment, and there was
one segment). The pairs were pulled from Thor with `sed` only (no Python on the training Thor) and are in `pace_pairs_step_elapsed.txt` (step, elapsed_s).
The rows at 13,000 and 13,500 read 14.64 s/step because each carries an eval; they sit inside the window and the median absorbs them.

Reproduce: `python pace.py pace_pairs_step_elapsed.txt 12478`.
