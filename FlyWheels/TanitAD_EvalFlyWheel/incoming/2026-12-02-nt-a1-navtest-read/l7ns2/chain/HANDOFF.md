# L7-NS-2 train-bank chain: HANDOFF (written 2026-12-04 ~01:57, dev box)

State: detached driver `chain.py` (pid in markers/chain.pid) is running; S1a (Thor copies, 40/200 logs at 01:56, MEASURED ~2.2 MiB/s => ~50 min) and S1b (pod copies, frame_bank done, nsexp running) are in flight. Everything else is armed behind them.

## Order (all idempotent; marker per stage in `chain/markers/`)
S1a Thor v2ep(5,000)+200 pkl (scp -l 80000, md5+size vs Thor) -> S1b pod frame_bank/nsexp/inputs/30 sample logs (md5 vs pod) -> S2 AgentInputs export -> S3 bank + K1 + K2 + delete v2ep copies (logged in `chain/DELETIONS.log`) -> S6a K6 -> [S4 metric cache (CPU, ~4.3 h ESTIMATED) || S5 GPU stage (waits for shared lock up to 24 h)] -> S6b scoring + K7 -> cleanup of chunk dumps -> `CHAIN.DONE`.

## How to check
`cat chain/STATUS.txt` (composed each minute), `chain/logs/*.log`, `chain/markers/` (X.DONE, X.FAILED, CHAIN.STOPPED, STOPPED_C_LOW, S5.TIMEOUT). Alive check: pid in markers/chain.pid. C: floor 10 GB is enforced before each stage (marker STOPPED_C_LOW).
Restart (safe, resumes): `C:/Users/Admin/venvs/tanitad/Scripts/python.exe chain/launch.py chain.py` (launch.py = Popen, flags 0x08000200, stdin NUL). If CHAIN.STOPPED exists read its text first.

## Controls (one file per K, top-level boolean `pass`): `C:/Users/Admin/l7ns2_work/controls/`
K1.json, K2.json (written already, PASS), K3.json, K4.json, K5.json (carries `evaluation_set`: pod_banked|devbox), K6.json, K7.json. Extras: S2_export.json, GPU_RATE_4060.json; K4 detail at `C:/Users/Admin/l7ns2_work/q_identity_K4_detail.json`.

## Output paths (written when stages finish)
* bank fan npz: `C:/Users/Admin/l7ns2_work/fans/bank/fan_R8_LEGAL.npz`
* bank q npz: `C:/Users/Admin/l7ns2_work/fans/bank/q_R8_LEGAL.npz`
* bank per-candidate scores dir (`<token>.npz`, keys nc dac ep ttc c ddc pdms, as scores_s0): `C:/Users/Admin/l7ns2_work/scores_bank/`
* bank frame bank `C:/Users/Admin/l7ns2_work/bank`; AgentInputs `.../inputs/bank_inputs.json.gz`; bank metric cache `.../exp_bank/r8sel_navtrain/metric_cache_navtrain_sample`
* dev-box sample fan s0: `.../fans/sample/fan_R8_LEGAL.npz` (+ q_R8_LEGAL.npz). Sample copies from pod: `.../sample/{frame_bank,nsexp,inputs,openscene}`.
* If K5 says `devbox`: s1 sample dump and re-scoring are NOT in the chain. Next step then = GPU dump of the 2,089 sample tokens at arm R8_LEGAL_s1 (same `s5_gpu.dump` call, arm/seed flag changed) under the lock, and `s6_score.py`-style scoring against `.../sample/nsexp/r8sel_navtrain/metric_cache_navtrain_sample` for s0 and s1 (s0 from fans/sample).

## Notes
* Lock: `C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock`; S5 never pre-empts (wait_idle rule + gpu_lock.acquire(0)), also holds off if free commit < 5 GB. Release is in `finally`.
* S5's first real GPU dump is untested (the smoke was CPU only); if it fails the marker is `S5.FAILED`, read `fans/<tag>/bridge.log`. `--exact-dedup` (pod K0 decision) is NOT passed, as in the kit's smoke script; K5 measures the consequence.
* S4 uses the tool's sequential worker (4.3 h); a 3-way split of the sample is the lever if it must be faster.
* Thor/pod were only read. Deletions so far: none (S3 deletes v2ep copies after K1 PASS).
