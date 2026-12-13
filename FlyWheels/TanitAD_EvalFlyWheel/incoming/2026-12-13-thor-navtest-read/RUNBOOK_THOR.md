# RUNBOOK_THOR: the R10 arm read on Thor (A1X-C comparator, R10-BEV, R10-WPS diagnostic)

Prep only. Nothing here was launched; the Thor DRY run (below) is the only thing executed there. Kit on Thor: `/home/nvidia/r8ns/nt/r10read_kit/` (this folder's `thor/` + `trees/`). Outputs: `/home/nvidia/r8ns/nt/thor_read/<a1xc|r10bev|r10wps>/` (new; never `x2x3`, never pod-era `x4c` / `r10read`). **Assert on markers and artifacts, never on an rc.**
Binding text: `AMENDMENT_B_THOR.md` (SEALED 2026-12-13, `AMENDMENT_B_THOR.sha256.txt`) over the sealed R10-BEV card; MM rulings D1-D10 (`../2026-12-07-r10-arm-read/MM_RULINGS_R10READ.md`). Same-backend rule: **every delta is Thor arm minus Thor A1X-C.**

## 0. The order this kit assumes (confirmed by the MM, amendment sec. 8)
`R10-BEV trains (holds /home/nvidia/refcv7_post/thor_gpu.lock)` -> chain `r10s3_wp10` (CPU build, waits for no trainer; pid 2897799) -> `r10s3_hier_aux` (CPU; 2897801) -> `r10s3_e5` (GPU, `flock -w 7200` on the SAME lock; 2897803) -> **this queue**: 1. A1X-C re-roll, EQ(r10bev), 2. R10-BEV read, EQ(r10wps), 3. R10-WPS diagnostic read.
The queue REFUSES while a trainer / supervisor process exists and WAITS (poll 60 s, max 36 h) while any of the three chains lives, so it never races them; the launcher then takes Thor's own GPU lock itself (`x2x3_gpu_protocol`: blocking `flock -o` on the lock file named above, then refuses if any compute app is on the GPU). `THOR_READ_WAIT_CHAINS=0` reads before the chains (then e5's 7200 s lock wait may expire: do not, unless the MM decides).
The PI asked for the order A1X-C -> R10-BEV -> R10-WPS; R10-BEV cannot be read before it ends, so job 1 and job 3 are ready to run as soon as the GPU is free, job 2 when `summary.json` says `done`.

## 1. MM actions before the launch (no script does these)
1. Seal AMENDMENT_B_THOR.md; the PI accepts it. Write the go files with the PI's words, the card / amendment blob shas and D1-D10: `/home/nvidia/r8ns/nt/AMENDMENT_ACK_THOR_A1XC.txt`, `..._R10BEV.txt`, `..._R10WPS.txt` (the WPS one is the D10 DIAGNOSTIC go). No script of this kit writes any of them.
2. Confirm R10-BEV's launch commit pin in `thor/thor_env.sh` (`3201be5ce2566fd461209108a3fd2e31f9c90457`, = `export COMMIT=` of `runs.d/nt-r10bev-s0.env`; the runner re-reads it and refuses on a change). R10-WPS's is `36e701ca...` (D9).
3. Approve `thor/r10_reach_thor.py` `check_bev` (R10-BEV had none) and `code/thor_backend_check.py`'s bar (0.446 points).
4. The trees (`trees/*.tar.gz`, 24 MB each, sha256 beside) are built by `dev/thor_tree_pack.sh <arm> <commit40> <outdir>` from the mirror and copied into the kit's `trees/`; they are NOT in git (reproducible from the commit; blob lists `thor/blobs/*.tsv` are).

## 2. Dry run (any time, bash only, writes nothing, loads nothing)
`bash /home/nvidia/r8ns/nt/r10read_kit/thor_run_queue.sh --dry` prints every refusal (`DRY_WOULD_REFUSE`), every wait (`DRY_QUEUE`), every dependency produced by an earlier step (`DRY_DEP_PLANNED`) and every prep step (`DRY_PREP`) and ends `ZZTHORQ_DRY_END would_refuse_total=<n>`. Read-only path probe: `bash .../thor_paths_check.sh`.

## 3. Launch (MM, when the GPU is free; one driver, detached)
**Armed 2026-12-13T08:44:53Z (PI go "Yes, run them", copies in `results/go/`):** `thor/thor_start_reads.sh RUN` waits on Thor for R10-BEV's finished, gated run (done, step 24,956, zero-gradient record, no trainer alive), re-checks the kit's sha256 list and the go files, then fires the queue once. Status `/home/nvidia/r8ns/podxfer/thor_reads.status`; queue output `nt/thor_read/thor_run_queue.out`. A second fire needs `nt/thor_read/READS_FIRED` removed by hand.
`mkdir -p /home/nvidia/r8ns/nt/thor_read && cd /home/nvidia/r8ns/nt/thor_read && nohup setsid bash /home/nvidia/r8ns/nt/r10read_kit/thor_run_queue.sh > thor_run_queue.out 2>&1 < /dev/null &`
Per step (each also runs alone: `thor_a1xc_nt.sh`, `thor_r10_eq.sh <arm>`, `thor_r10_nt.sh <arm>`; each takes `--dry`). Prep inside the runner (idempotent, bash): pin check, tree install from the kit tarball (every file verified by git blob sha1), per-arm battery dir (byte copy of the tree's override), md5 of THIS disk's checkpoint cross-checked against the banked md5 (A1X-C: the sealed read's `ckpt_md5`; WPS: `STOPPED.json`; R10-BEV: none exists, recorded and stamped).
Refusals kept from the pod kit by name: `no_go_ack`, `md5_pair`, `arm_tree_pin`, `arm_tree`, `arm_batt`, `arm_config`, `arm_eval_override_file`, `lever_unreachable`, `eq_a1xc_not_pass`, `run_not_done` / `run_not_final` / `missing_zerograd` / `stopped_*`, `step_not_the_control_step`, `a1xc_read_not_done`, `missing_input`, `syspy_*` (now the apt python, bash dist-info check) and the launcher's `md5`, `python_busy`, `gpu_lock_not_held`, `gpu_busy`, `K0`, `G1`, `post_gate`, `disk_lt15G`. New: `trainer_running`, `queue_timeout`.
Markers: `ZZNT_ALL_DONE chosen=21837 backend=thor` (job 1), `ZZR10EQ_PASS_<ARM>`, `ZZR10NT_ALL_DONE_<ARM> step=21837 backend=thor`, all appended to `<job>/THOR_MARKERS.txt`; counts `navtest/<tag>/scores_navtest/r8nt_<tag>_<arm>/*.counts.json` `"status": "PASS"`, `"rows_jsonl_tokens": 12146`. A run that has to stop mid-read resumes (stage markers under `<job>/nt_stage`).

## 4. Read (dev box, CPU; `export READKIT=<export> INP=<navtest_inputs.json.gz> A1XC_SELECTION=<sealed SELECTION_A1XC.json> CUDA_VISIBLE_DEVICES=-1`; work dir default `C:/Users/Admin/thorport/work`)
1. `bash dev/thor_pull_read.sh a1xc pull` then `... a1xc backend` -> `THOR_BACKEND_CHECK.json` (bar 0.446; AMENDMENT sec. 4 decides the next step) then `... r10bev f_inf` (F_inf from Thor's own two A1X-C seeds).
2. `export GLIVE_GATE_DIR=gate_3201be5ce256_nt-r10bev-s0 GLIVE_SMOKE_TS=<ts under that gate's smoke/>`, `bash dev/thor_pull_read.sh r10bev pull`, `... families`, `... read` (or `all_read`) -> `$W/r10bev/R10_R10BEV_VERDICT.json`.
3. R10-WPS: `R10_ADMIT_STOPPED=1 GLIVE_GATE_DIR=gate_36e701cab852_nt-r10wps-s0 ...`; the verdict carries `run_state: STOPPED_BY_PI`, `diagnostic_only: true`, never presentable (D10).
Every `pi_list_every_separated_worse_row` entry goes to the PI. Register rows (MM, same turn): `GOALS_AND_CLAIMS.md`, `MODEL_REGISTRY.md` (cite the raw JSON, tier THOR).

## 5. What the pod had that Thor lacks (and what replaced it)
* `pod_gpu_stage.sh` PRIORITY file + `/workspace/locks/gpu.lock` -> Thor's `thor_gpu.lock` (`x2x3_env.sh` `GPU_LOCK`), held by the trainer's fd 9; `thor_queue.sh` adds the trainer refusal and the chain wait.
* The python shim `/workspace/r8ns/syspy` -> not needed: `/usr/bin/python3` IS the apt python (numpy 1.26.4, pandas 2.1.4, scipy 1.11.4); `pc_shim` checks that by dist-info.
* K0-POD identity record (`ZZK0POD_DONE`) -> the launcher's per-roll K0/KD (`cuda_controls.json`) + the backend check. `ZZCTRL_ALL_PASS` (pod re-score of A1's controls) -> dropped: Thor is where those controls were measured.
* podxfer copies + Thor/pod md5 pairs -> none: the run dirs are on this disk.
* The arm trees at their launch commits (`code/tree_r10_<arm>_<c12>`): installed by the runner from `trees/`; Thor's `launch_tree_r10wps_36e701cab852` had been deleted (`del_thor_trees_20261211.sh`), and the live `launch_tree` is R10-BEV's training tree (never read from, never written).
* A1X-C's Thor read does not exist yet (the pod's `x4c` is gone): job 1 creates it.
* `thor_pool` memory gate: MemAvailable >= 35 GB to launch a scorer (42 GB available during training, more after).

## 6. Cleanup (standing rule; literal paths, log path + size, only after the numbers are banked and verified)
Thor: `<job>/navtest/<tag>/bridge_navtest/rows_*.jsonl` after the dev-box pull is md5-verified; the `eq_a1xc` roll dirs. Keep the checkpoints and the kit trees until the S3 decision. Dev box: `C:/Users/Admin/thorport/work/<arm>` pulled copies once banked.
