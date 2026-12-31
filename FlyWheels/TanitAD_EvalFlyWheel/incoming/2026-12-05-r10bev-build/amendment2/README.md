Amendment 2 evidence (MM 4a3d05, 2026-12-07).
- PREREG_R10BEV_AMENDMENT2.md: sealed card (sha256 in .sha256; supersedes a first seal 704f9ef2 that differed only in a wrong header time).
- dcb_rows_full_nt-r10bev-s0.txt: `grep -n dcb_w_before` of Thor /home/nvidia/r8ns/nt/runs_stopped/nt-r10bev-s0/metrics.jsonl (md5 c0730cc83adc3fd7a90c0bca7c9b5c3b), 15 rows.
- rederive_a2.py: the tool exactly as run. It imports map_dose_ctl from its own folder: place `git show 4e09d62d:stack/tanitad/train/map_dose_ctl.py` (blob f498941597cea575c42eaafc8fcf64822d43e78c) beside it, then `python -I rederive_a2.py dcb_rows_full_nt-r10bev-s0.txt out.json`.
- R10BEV_AMENDMENT2_REDERIVE.json: the result (w_cal 19.8, clamp [16.5, 23.1], gate A3 PASS, control 15/15).
Tier: controller telemetry (training-time trunk gradient shares), not an eval result.
