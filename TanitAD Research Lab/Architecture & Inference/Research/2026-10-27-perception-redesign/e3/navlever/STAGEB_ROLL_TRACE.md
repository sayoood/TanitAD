# STAGEB_ROLL_TRACE: the D1 read's ROLL stage, for one arm (build agent, MM 4a3d05, 2026-11-29)

Evidence class: every line below is read from git `57abcfe2bb8d` (the D1 read tree's commit) or from Thor by `ls`/`cat`/`sha256sum` (read-only), 2026-11-29 ~20:45Z. Nothing was run.
Roll script = `stack/ops/r9e2_read/r9e2_roll.sh` (R), battery driver = `stack/ops/r9e2_read/run_battery_r9_e2.py` (B), D1 env = `stack/ops/r9d1_read/r9d1_read_env.thor.sh` (D), E2 env = `stack/ops/r9e2_read/r9e2_read_env.thor.sh` (E), all @57abcfe2bb8d.

## 1. How the D1 read invoked it
`source D K2DC02; nohup setsid bash $R9E2_OPS/r9e2_roll.sh < /dev/null > D1_READ.log 2>&1 &` (D:10), with `R9E2_D1_MODE=1` (D:28; R:43). D sources E (D:21) then overrides K0/K2/OUT/OPS (D:23-27).
Slots: roll slot K2 = D1 (`runs/r9e3-K2DC02-d1`), slot K0 = K2 (`r9e2/runs/r9e2-K2DC02`). ROLL_STATUS (Thor): START 07:05:18Z, K0 roll 82.4 min, K2 roll 82.2 min, both rc 0.

## 2. The ROLL stage = `roll_arm` (R:190-201), one call per slot (R:202-203)
```
cd $R9E2_BASE_CWD   (= /home/nvidia/r8ns/r9e2/inputs/basecwd)      # R:194 XC; B-HAZARD R:19-21
env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_HUB_TOKEN -u REFCV7_KIT -u REFCV7_REMAP_OVERRIDES -u REFCV7_REPO \
    -u REFCV6_KIT -u REFCV6_REMAP_OVERRIDES -u REFCV6_REPO -u R8_NO_POSE_SYNC \
    PYTHONPATH=$T/stack:$T/stack/scripts:$T/taniteval PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=6 \
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_TOKEN_PATH=/nonexistent/hf_token                                      # renv, R:89-93
  /home/nvidia/venvs/tanitad-train/bin/python -X utf8 $R9E2_OPS/run_battery_r9_e2.py \
    --ckpt $RUN/model_ema.pt --config $RUN/config.json --no-g0 --no-baselines \
    --tag E2_K2_pf --infer-seeds 0,1 --lock-held --out-root $OUT                                             # R:194-195
```
`$T` = `R9E2_TREE` = `/home/nvidia/r8ns/r9e3/read_tree_57abcfe2bb8d_d1` (R:58 `export R8_LAUNCH_TREE=$T`, R:63 PYPATH). `$OPS` = `$T/stack/ops/r9e2_read` (D:27). `OSALL` empty (R:189).
Output: `$OUT/E2_K2_pf/` = `r9e2_dev_filter.json`, `dump_s{0,1}/manifest.json`, `windows_s{0,1}.json`, `roll_s{0,1}.json`, panels, cross_paired, tactical, criteria (Thor `ls` of D1_READ/E2_K2_pf).
Success test: R:197-198 (`r9e2_dev_filter.json`, both `dump_s*/manifest.json` and `windows_s*.json`); skip test R:192.

Inside the driver: B:345-370 `main`: `--no-baselines` required (B:347); the 7 env pins required (B:45,53-60); `R8_NO_POSE_SYNC` must be unset (B:58); on Thor `--lock-held` required and the dev-box GPU gate is replaced by "no other compute app" (B:272-323); `r8_repoint` pinned to the env (B:326-334); DEV filter on the S2 window list, asserted equal to `DEV_HOLD_SPLIT.json` per clip and in total (B:71-93, 363); child = `roll_seed_r9_e2.py` (B:46, 362) via `run_battery_r8_pf.main()` (B:361-365); `r9e2_dev_filter.json` written at the end (B:366-369).

## 3. Inputs of the ROLL stage (what it actually reads)
| input | value (Thor) | where pinned |
|---|---|---|
| checkpoint + config | `$RUN/model_ema.pt`, `$RUN/config.json` (siblings: `ckpt_compat.py:72` reads `<ckpt dir>/config.json` too) | R:194 |
| split dir | `R9E2_SPLIT=/home/nvidia/r8ns/r9dump/DEV_HOLD_SPLIT.json` (there is NO `r9dump/DEV` directory; DEV is a key inside this json), sha256 `ca5af020...e8db0a` checked | E:12, R:73, R:155-160, B:63-68 |
| eval cache | `R8_EVAL_KIT=/home/nvidia` -> `data/refcv6-b1-416x1024-eval139` (139 `*.v2ep.pt` symlinks into `data/physicalai-b1-w120-416x1024cyl`, 12 GB) | E:27 (`R8_EVAL_KIT`) |
| labels | `/home/nvidia/data/v8labels/labels/s2_labels_v8_eval.jsonl.gz`, sha256 prefix `2c6abfe3370fcad5` (checked on Thor) | via `R8_EVAL_KIT`, `refcv7_loader.py:276` |
| remap | `R9E2_REMAP=$T/stack/ops/refcv8_eval_remap_a2_thor.json` (4 flags) | E:21-22, B:333 |
| nav-feed hold | `PF_NF_HOLD=$T/FlyWheels/.../incoming/2026-10-20-refcv8-nav-feed-fix` | E:23 |
| code pins | `R9E2_PF_CODE=/home/nvidia/r8ns/fanceil/code/pf/code`, `PF_R8_CODE=/home/nvidia/r8ns/code/batt` | E:18-19 |
| baseline dumps (S2 window list source) | `R9E2_BASE_CWD=/home/nvidia/r8ns/r9e2/inputs/basecwd` (refcv4b / refcv5-v2 / refcv5-v2-seed1 dumps, relative `D:/Projects/TanitAD-artifacts/refcv5cmp/out`) | E:24-25, R:19-21 |
| tree | read tree at 57abcfe2 + FlyWheels packages (`r9e2_make_read_tree.sh`) | `d1read/build_d1_read_tree.sh:11-35` |

NOT read by the ROLL stage (checked by `need` before the lock, R:133-175, but used only by later stages): `R9E2_S2` and `R9E2_LIFT_VALID` (DUMP/EVAL), `R9E2_LEAD_BLOCK` (distance keeping), the camblind package and anticheat prereg (camera-blind roll, skipped in D1 mode R:206-207), `R9E2_MAP_GT_ROOT` and MAPSEL code (MAPSEL roll, R:239-259), `R9E2_GATES` (EVAL). So "S2 / lift / camblind packages" are pins of the whole script, not of the ROLL.

## 4. Thor-specific
- Paths: all `/home/nvidia/...`; `R8_EVAL_KIT=/home/nvidia`; the basecwd trick (a Windows-style relative path `D:/Projects/...` under a Thor directory).
- Venv: `/home/nvidia/venvs/tanitad-train/bin/python` (3.12.3; numpy, NO scipy, no pytest). The CPU steps add `stack/ops/r9e1_read/shim_scipy` (R:71, 167-174); the ROLL does not.
- Lock: `flock -w 43200 /home/nvidia/refcv7_post/thor_gpu.lock` (R:60, 97-107, 178-182), then nvidia-smi compute-apps must be empty (R:184-185); the driver's Thor gate reads `/etc/nv_tegra_release` (B:280, 286-323).
- Unified memory: no memory probe is admissible (B:272-282).
- `OMP_NUM_THREADS=6`, `python -X utf8` (TRAPS).

## 5. Can the roll run ONLY the ROLL stage for an arbitrary checkpoint?
Not through `r9e2_roll.sh` as it is: it has no stage selector and its `roll_arm` runs for BOTH slots (R:202-203), followed by DUMP (R:233-234, ~21 min each), MAPSEL (R:258-259, ~12 min x 4), CPU post, and the S6c gate which exits 5 (R:288-298). Its only env switches are `R9E2_CKPT_NAME` (file name inside the run dir; default `model_ema.pt`, anything else drops `--require-ema` for the DUMP only, R:38-41), `R9E2_OS_ONLY_ALL`, `R9E2_D1_MODE`, `R9E2_DRY`. The ROLL needs no flag for "any checkpoint": it only needs `$RUN/<name>` and `$RUN/config.json`.
The script is sha-pinned shared tooling, so it is not edited. `run_stageb_thor.sh` therefore calls the SAME driver with the SAME argv/env as `roll_arm` (section 2), one call per arm, and cross-checks its pins against `source r9d1_read_env.thor.sh K2DC02` at run time (aborts on drift). A gate copy needs a run-dir-shaped folder (`<arm>/run/{model_ema.pt,config.json}`).
Residual unverified point: nothing on Thor was executed, so that the driver runs from a non-run-dir path (`NAVGATE_B/<arm>/run/`) is read from code (only `config.json` is a sibling dependency), not measured. Arm GL is first so a failure shows before four more arms; GL's dump can be compared with the banked D1 dump as a report-only rig check.

## 6. Tree availability (a finding)
The read tree the D1 read used was DELETED after landing (`d1read/thor_del_d1trees.sh`), and Thor's `/home/nvidia/TanitAD` git (30d6d601) holds neither 57abcfe2 nor af1ce565. Re-creatable on Thor from `launch_tree_af1ce5655397.tar` + the 17-file overlay (`code/ship/overlay_57abcfe2.tar`, sha256 `fa57e63b...5a404e`, from `git archive 57abcfe2bb8d`) + `inputs/kit_pkgs`, with `d1read/tree_check.py` against `d1read/manifest_57abcfe2.txt` (still on Thor) as the gate. The overlay holds only ops scripts, the D1 judge and tests; no model/eval file differs between af1ce565 and 57abcfe2.
