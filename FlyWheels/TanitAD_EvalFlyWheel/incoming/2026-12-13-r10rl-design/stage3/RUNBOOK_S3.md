# RUNBOOK -- R10-RL stage 3 (navtest) on Thor.  PREP, 2026-12-21.  NOT RUN LIVE.

Evidence classes: MEASURED = read or listed on Thor / in the mirror at `ed4b13e1` on 2026-12-21; HYPOTHESIS = inferred, not read.
Stage 3 fires ONLY after stage 2 ends with OFFLINE-PASS (`PREREG_R10RL.md` sec. 6) and ONLY with the PI's go for this Thor step. The script refuses without both.

## 1. What fires, in order (all on Thor; script `thor_r10rl_s3.sh`, copy at `/home/nvidia/r8ns/nt/r10rl_kit/s3prep/thor_r10rl_s3.sh`)

| stage | where | what | est. time |
|---|---|---|---|
| `check` | bash only | every input exists; every refusal evaluated | seconds |
| `eq` | GPU lock | EQ-A1XC: A1X-C EMA 21,837 + A1 bridge config re-rolled on SMOKE20 under the RL tree, `eq_a1xc.py` vs the banked Thor SMOKE20 rows, <= 1e-4 m, both seeds. Proves the RL tree does not move the control (the control's navtest scores were rolled under the first kit's tree `$C/tree`) | ~5-8 min (HYPOTHESIS, from R10-H s0 SMOKE20) |
| `smoke` | GPU lock | RL ckpt on SMOKE20, K0/KD cuda controls, post-gate (20 rows) | ~5-8 min |
| `roll` | GPU lock | RL ckpt, FULL navtest, 12,146 tokens x `R8_LEGAL`, `R8_LEGAL_s1`, post-gate (12,146 rows, KPR PASS, LEGAL feed) | **~80 min** (R10-H s0: `started.txt` 14:07:56 -> `navtest_done.txt` 15:25:49 = 77.9 min, `thor_read/r10s3h_s0/navtest/r3h/`; the split model carries a second last-layer copy, +0-5 % HYPOTHESIS) |
| `score` | CPU (no GPU lock) | `r8nt_score.py jobs` -> `thor_pool.py` -> `finalize`, counts asserts (12,146 per seed) | ~8-10 min (R10-H: pool end 16:33 on a different clock, marker `ZZR10NT_ALL_DONE` 15:33:06 = ~8 min after the roll) |

**GPU time under the lock: about 1.7 h (range 1.5-2.0 h).** The two-seed roll alone is ~1.3 h. The stage-2 rate (0.36 s/token) is a FULL-FAN rate (149 plans scored per token) and does not apply: the bridge rolls ONE plan per token, 78 min / 24,292 token-seeds = 0.19 s.

`all` = check, eq, smoke, roll, score, stopping at the first refusal. `eq` / `smoke` / `roll` / `score` can be fired singly; stage markers `stage_<name>.done` make a re-run skip a finished stage, and a roll dir that exists without `stage_roll.done` is REFUSED, never overwritten.

## 2. Inputs, every one `ls`-checked read-only on Thor 2026-12-21 (the dry run below prints no missing input)

| input | Thor path |
|---|---|
| RL checkpoint (final EMA, update 1,422, split layout; md5 `4182d28ee9ccbded420f32bf9d9eaadf` MEASURED) | `/home/nvidia/r8ns/nt/runs/nt-r10rl-s0/probe_1422/ckpt_ema_1422.pt` |
| bridge config (A1's config + `--r10-rl-split`; sha256 `68bbf9b31604d476...9022326f06679c19` MEASURED) | `/home/nvidia/r8ns/nt/r10rl_kit/bridge_config_r10rl_split.json` |
| tree (commit `d3e50e9a36669aab680565f91c0c5dd69e46eb94`, the stage-2 tree) | `/home/nvidia/r8ns/nt/launch_tree_r10rl_d3e50e9a3666` |
| run record | `.../runs/nt-r10rl-s0/{halt_status,summary,DOSE,zerograd_gate}.json`: halted false, done true, final_step 1422 (MEASURED) |
| A1X-C control, ckpt + A1 config | `.../runs/nt-a1x-cont-s0/ckpt_ema_21837.pt` (md5 `d5401cb3...`, `thor_kit3/thor_env.sh`), `/home/nvidia/r8ns/ckpt/config.json` |
| A1X-C control, scores + seams (same backend) | `/home/nvidia/r8ns/nt/thor_read/a1xc/navtest/xc/{scores_navtest/r8nt_xc_R8_LEGAL[_s1]/*.csv, bridge_navtest/seam_*.npz}`; marker `ZZNT_ALL_DONE chosen=21837` |
| EQ baseline | `.../thor_read/a1xc/navtest/xc_SMOKE20/bridge_navtest/rows_*.jsonl`, `.../thor_kit3/eq_a1xc.py` |
| navtest inputs / bank / prep | `/home/nvidia/r8ns/navtest/{inputs/navtest_inputs.json.gz,frame_bank,nsexp/w3_navtest_v1,nsdata}`, `/home/nvidia/r8ns/navtest_read/{prep,controls/STOP_navtest.csv}` |
| bridge + scorer code | `/home/nvidia/r8ns/code/{thor/r8ns_bridge_wrap.py,thor/r8ns_cuda_controls.py,pkg/code,batt,navtest_read/r8nt_score.py}`, `/home/nvidia/navsim-thor/code/thor/{thor_pool,finalize_navtest_arm}.py` |
| GPU lock | `/home/nvidia/refcv7_post/thor_gpu.lock` (blocking `flock -o`, then no compute app) |
| **the go file** | `--go-file F`: written by the Master Mind with the PI's words for THIS step (suggested `/home/nvidia/r8ns/nt/GO_R10RL_S3_<date>.txt`); the script never writes it |
| **stage 2's record** | `/home/nvidia/r8ns/nt/r10rl_kit/d3e50e9a3666/stage2/read.json` must carry OFFLINE-PASS (does not exist yet: stage 2 is running) |

Outputs (new dir, nothing existing written): `/home/nvidia/r8ns/nt/thor_read/r10rl_s0/` with `navtest/rrl/{bridge_navtest/seam_*.npz+manifests, scores_navtest/r8nt_rrl_<arm>/*.csv}`, `EQ_A1XC.json`, `THOR_MARKERS.txt` (`ZZR10RLS3_ALL_DONE`).

## 3. Dry run (MEASURED, run on Thor 2026-12-21 19:30Z, bash only, no lock, no write outside `s3prep/`)

`bash thor_r10rl_s3.sh --dry-run all` -> `ZZDRY_END would_refuse=3`: `ZZREFUSE_no_go_file`, `ZZREFUSE_stage2_read_missing`, `ZZREFUSE_stage2_alive` (3 stage-2 processes alive). No missing input, no config / run / control refusal. Record: `/home/nvidia/r8ns/nt/r10rl_kit/s3prep/dry_all_20261221.txt` (copy local: `dry_all_20261221.txt`). **Not covered by a dry run (a dry run runs no Python):** the K0/KD controls on the split model, `eq_a1xc.py`, the post-gate, the scorer. They are the SMOKE20 stages' job; if `eq` or `smoke` refuses, nothing expensive has run.

## 4. Firing (MM, after stage 2 ends OFFLINE-PASS and the PI's go exists)

```
ssh tanitad-thor-wifi 'cd /home/nvidia/r8ns/nt/r10rl_kit/s3prep && bash thor_r10rl_s3.sh --dry-run all --go-file <GO>'   # expect would_refuse=0
ssh -n tanitad-thor-wifi 'cd /home/nvidia/r8ns/nt/r10rl_kit/s3prep && nohup setsid bash thor_r10rl_s3.sh all --go-file <GO> > s3_all.out 2>&1 < /dev/null &'
```
Poll by script, not by turns (CLAUDE.md token budget): `grep -c ZZR10RLS3_ALL_DONE .../thor_read/r10rl_s0/THOR_MARKERS.txt`. A refusal ends with a `ZZREFUSE_*` / `ZZFAIL_*` line in `s3_all.out`. Do NOT fire while stage 2 holds or waits for the lock: `flock` is not FIFO and both would race (the script refuses by `ZZREFUSE_stage2_alive`).

## 5. Dev-box read (CPU), `run_read_r10rl.sh` + `r10rl_s3_read.py`

Copy `r10rl_s3_read.py` to `$R` (default `C:/Users/Admin/r10rl_s3_read_1221`, a NEW dir), then `bash run_read_r10rl.sh export | pull | f_inf | families | read`.
Changes against R10-H's `run_read.sh`: new work dir; `export` phase (read-only `git archive` from the mirror); `pull` phase; arm tag `rrl` (`acsv`); families named `R10RL`/`families_R10RL_minus_A1XC_<seed>.json` (the name `families_block` builds, `r10_read.py:~470`: `arm_name.upper()`); `read` calls the wrapper with `--arm-step 21837 --ctrl-step 21837` (base step) and `--rl-update 1422`; `--s2-read` stage 2's `read.json`.
Reader refusals and the fix: see `FIXES_S3.md` (the wrapper is the fix; `--help` accepts `--arm r10rl`, MEASURED on the exported kit).

## 6. Four metric families for the pair (bridge instrument `paired_families_navsim.py`, estimator: paired log-cluster bootstrap B 2000, seed 0, T1)

| family | status on the navtest bridge |
|---|---|
| LONGITUDINAL | speed / along-track / accel MAE COMPUTED. **Distance keeping (headway, time gap, TTC to the lead): UNAVAILABLE** -- no lead-agent track on the NavSim bridge (`paired_families_navsim.py:99-100`, reason text; n = 12,146). The card's target-speed cell is not this script's cell (HYPOTHESIS: speed MAE is the nearest) |
| LATERAL | cross-track, heading, curvature, yaw-rate (pair-masked) MAE COMPUTED |
| TACTICAL | lateral + longitudinal manoeuvre agreement with the human, trajectory-labelled, COMPUTED. The card's decision cells (end y beyond +-1.0 m, end x < 2.0 m, `r10rl_read.py:279-299`) use their own thresholds; HYPOTHESIS that the script's labeller differs: not the same numbers as stage 2 |
| STRATEGIC | **UNAVAILABLE** on the bridge: NavSim scores no strategic decision and the bridge exports no strategic output (`paired_families_navsim.py:96-98`; n = 12,146). Card sec. 10 says STRATEGIC is NOT paused; its S_DEC / S_GOAL come from `r10rl_families.py` on `r10rl_probe.py --family-inputs` dumps, which exist for the stage-2 sets only |

Closing the gap (WORK ITEM, not built, GPU, needs its own go): `r10rl_probe.py --mode sample --full-fan --family-inputs` on the 12,146 navtest tokens, base + rl, both seeds = 4 dumps x 12,146 x 0.36 s = about 4.9 h (ESTIMATED from stage 2's rate; HYPOTHESIS that the probe accepts navtest inputs, bank and a navtest metric cache: the stage-2 sample set needed its own inputs/bank/logs, `run_r10rl_s2.sh`). Until then the read states STRATEGIC and distance keeping UNAVAILABLE per family with reason and n, as the card (sec. 10, "UNAVAILABLE with reason and n") allows.

## 7. Temp data and deletions
Created by this prep: local scratch `C:/Users/Admin/AppData/Local/Temp/r10rl_s3_scratch` and `r10_read_ed4b.py`, `r10_s3_ed4b.py` (re-creatable git exports; deleted at the end, logged in the hand-back). On Thor only `r10rl_kit/s3prep/` (the script + the dry-run record, 2 small files); kept as deliverables. Nothing else written.
