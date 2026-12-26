# HANDOFF: PREREG_NAVGATE stage-B kit (build agent, 2026-11-29)

State: kit STAGED in `C:/Users/Admin/qland/hold_r9_navgate_b/code/` (repo-relative layout under `TanitAD Research Lab/Architecture & Inference/Research/2026-10-27-perception-redesign/e3/navlever/`). Nothing committed, nothing run on Thor, no GPU used. Bars in PREREG_NAVGATE untouched.

Files (all under `.../e3/navlever/`):
- `code/make_gate_ckpt.py` + `code/test_make_gate_ckpt.py`: 10 tests pass on CPU (pass, mutated-other-tensor REFUSED, dtype change REFUSED, extra key REFUSED, missing key REFUSED, non-scalar/non-tensor target REFUSED, GL `--value keep` round-trip bit-identical, exact-in-dtype values 0/1/10/0.183394, wrong source value / existing out / out==src REFUSED, plain-object leaf). sha256 f1509bbd90bf558ae9d5...
- `STAGEB_ROLL_TRACE.md`: the roll command with file:line @57abcfe2bb8d, inputs, Thor-specific list.
- `code/run_stageb_thor.sh`: Thor runner (`--dry`, `--arms`, `--keep-ckpt`, `--no-post`). `--dry` was run read-only on Thor (ssh stdin, no python): all inputs present, 2 items to ship, refuses today (E3 not done, trainer alive), as it must.
- `code/ship/overlay_57abcfe2.tar` (+ .sha256 fa57e63b7f22657b822d0236dca902c9fed2ae7047dde71e466cc1dfac5a404e, + overlay_files.txt).

Findings the MM must know:
1. The D1 read tree was deleted on Thor; the runner rebuilds it (launch_tree_af1ce5655397.tar + overlay + kit_pkgs, tree_check 0/0/0 vs d1read/manifest_57abcfe2.txt).
2. r9e2_roll.sh cannot run ROLL-only; the runner issues the identical `run_battery_r9_e2.py` argv/env (roll_arm, R:190-201) and cross-checks pins against `r9d1_read_env.thor.sh K2DC02`.
3. G-c (S6c) needs a MAPSEL roll (~12 min x seeds, GPU) not included: G-c stays NOT-COMPUTED.
4. Unmeasured: the roll from a non-run-dir path; GL goes first so it fails early. GL vs banked D1 dump is a report-only rig check.
5. ROLL = ~82 min per arm on Thor; 5 arms = ~6.9 h in ONE lock hold. Thor disk 25 GB free; each gate copy 386 MB (deleted after the arm, logged).

Dev-box feasibility: see below.

NEXT STEP (exact), after E3's summary.json shows `"done": true` and the PI/MM go:
1. Land the files (MM). 2. `scp` `make_gate_ckpt.py`, `overlay_57abcfe2.tar` to `/home/nvidia/r8ns/r9e3/navgate_b/` (sha256-check the tar). 3. `ssh thor 'bash -s -- --dry' < run_stageb_thor.sh` must read missing=0 to-ship=0 would-refuse=0. 4. `nohup setsid bash run_stageb_thor.sh < /dev/null > /home/nvidia/r8ns/r9e3/runs/NAVGATE_B.log 2>&1 &` (a ~7 h job: write a fresh handoff and END; a script wakes the next agent). 5. Pull `NAVGATE_B/<arm>/E2_K2_pf/dump_s{0,1}` to the dev box; run `e2_strategic_navcomp.py` with GL as `--ref` (C3 REF-REF = 0.0 first).

## Dev-box feasibility verdict: FEASIBLE WITH WORK (not free)
Exists on the dev box: eval cache `E:/refcv6_eval_kit/data/refcv6-b1-416x1024-eval139` (141 entries, 12 GB, the same cache), `data/sam3_gt_v3_eval` (672 MB), `data/v8labels/labels/s2_labels_v8_eval.jsonl.gz`, baseline dumps `E:/Projects/TanitAD-artifacts/refcv5cmp/out/{refcv4b_devbox_dump,refcv5-v2_dump,refcv5-v2-seed1_dump}`, `C:/Users/Admin/refcv8_pf/perc8/stage/s2_windows.json`, a CUDA torch venv with an RTX 4060 (8 GB); earlier refcv8 batteries ran on it (`C:/Users/Admin/refcv8_pf/battery*_pf`).
Missing on the dev box: `DEV_HOLD_SPLIT.json` (12 KB, Thor only), D1 `model_ema.pt` (386 MB) + `config.json` (Thor only), `LIFT_VALID_M1.npz` and the lead block (not needed by the ROLL), and a 57abcfe2 code tree (no `code_57abcfe2bb8d` under F:/refcv9_e3/d1_read_K2DC02; export from git).
Thor sizes (du): eval cache 12 GB, DEV split 12 KB, labels 88 KB, S2 28 KB, gt maps 608 MB, basecwd 34 MB, kit_pkgs 7 MB, D1 EMA 386 MB, one D1 roll output 52 MB.
Code: python and the driver are OS-neutral (the Thor gate switches on `/etc/nv_tegra_release`, B:280); the bash wrapper is not Windows-runnable as is (flock, `:` path separator vs `;`, `/home/nvidia` pins, WSL-`bash` trap), so a dev-box runner would have to be written. Blockers: (a) 3 small files to copy from Thor; (b) a new Windows runner (no flock, `R8_EVAL_KIT=E:/refcv6_eval_kit`, remap file `refcv8_eval_remap_devbox*.json`, devbox GPU lock `qland/work/refcv7/devbox_gpu.lock`); (c) 4060 speed and 8 GB are unmeasured (Thor: 82 min/arm); (d) commit-limit OOM hazard (memgate); (e) E: is 25 GB free, C: 42 GB. Cross-rig identity is not needed (GL is re-rolled in the same rig, per PREREG).
