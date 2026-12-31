# MM review note (2026-12-05, MM 4a3d05)

* **E-P0's data source.** `ep0.json`'s `artifact_fans` / `artifact_scores` strings name the dev-box `l7ns2_work` fan. That label is STALE: it is hard-coded in `ep0.py` line 7.
  - The script actually loads `ep_work/pod_pull/fan_R8_LEGAL.npz` (seed 0) and `pod_pull/roll_fh12478/bridge/fan_R8_LEGAL_s1.npz` (seed 1), plus `pod_pull/scores_s{0,1}/` (`ep0.py` lines 9-11). These are copies of the pod's `/workspace/r8ns/nt/x2x3/fanhead/`.
  - The control confirms the source: S_best - S_own = 9.9736 / 10.1997 reproduces the banked E-NS-HEAD value (two-seed mean 10.0867). The dev-box roll reads 9.88 and was not used.
  - Only the token -> log map comes from the dev-box `navtrain_sample_inputs.json.gz`, which is the same sample.
* **The pulled pod copies were deleted after the run** (`DELETIONS.log`). The originals stay on the pod.
* **Not banked here:**
  - copies of repo code (`grad_conflict.py`, `refc_v3_train.py`, `fan_headroom_ref.py`, `ref/`), whose originals are in git at f08608c3;
  - the Thor `metrics.jsonl` copies (`m_*.jsonl`), whose originals are on Thor.
