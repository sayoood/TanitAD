# HANDOFF — R10-SCR (read first; <= 2k tokens)
State: code, tests, argv, PREREG draft done and green on CPU. Not landed, not minted, not launched. Package: `C:/Users/Admin/r10scr_work/package/`. Base `3f3d161f`.

## Landing (MM; paths <= 200 chars) — copy `code/stack/<path>` to `stack/<path>` in the repo
tanitad/refs/{refcv10_scorer,refcv10_labeller,refcv10_label_worker,refcv10_resume}.py (new) · tanitad/refs/refc.py · tanitad/refs/refc_v3.py · scripts/refc_v3_train.py · scripts/launch_gate.py · tanitad/eval/refcv7_loader.py · tests/{test_r10_scorer,test_r10_gate,test_declared_vs_built}.py · ops/runs.d/nt-r10scr-s0.argv.json
The 6 changed files are full copies of the tip + my edits (diffs in `code/diffs/`, small). Re-check each is still the tip's blob + my diff if the tip moved (`git apply --check` the diffs). Use the lander (`land.sh`/`qland`), never a worktree `git add`. `PREREG_R10SCR.md` -> `TanitAD Research Lab/Architecture & Inference/Research/2026-12-04-refcv10-plan/`.

## Before a token can PASS (open items in profile `r10scr`)
1. R10-PREREG: seal `PREREG_R10SCR.md`, write its blob into `launch_gate._R10_PREREG_BLOB`.
2. R10-LABEL-ENV (BLOCKER, UNVERIFIED): NAVSIM v1.1 + nuplan-devkit + REFe `navsim_pdm_targets.py` (+ `navsim_dac.py`) + `taniteval` importable by the labeller workers on Thor (aarch64?), and a NAVSIM v1.1 metric cache for ALL 99,824 train tokens (~33 GB; Thor `/` ~23 GB free on 12-03). Fill `@@FILL:r10_metric_cache@@` and `@@FILL:r10_pdm_code_dir@@` in the argv (the gate refuses unfilled). If the NAVSIM venv is not the trainer's interpreter add `--r10-label-python <venv python>` (then add it to the profile's required flags / argv deliberately). Decide the cache source: REFe's navtrain cache (UNVERIFIED) or ~87 CPU-h build.
3. New PI cost approval: ~11.7 s/step est. vs the 9.8 s cap of A1's record.

## Mint + launch on Thor (pattern of A1X-C: `FlyWheels/.../2026-12-03-a1x-build/RUNBOOK.md`; NOT built here)
`stack/scripts/a1x_prelaunch.sh` is A1X-C's script with the profile and arm hard-coded; generate `r10scr_prelaunch.sh` by re-running `gen/mk_a1x_prelaunch.py` with `refcv8-nt-x4c` -> `r10scr` and `nt-a1x-cont-s0` -> `nt-r10scr-s0` (UNVERIFIED that its 6 edits transfer). Then, as for A1X-C: dev-box half `launch_gate.py check ... --checks G-SUITE-PINNED` on a clean tree of the landing commit; Thor: `bind` (map/box overfit records re-run at a new commit, ~2 h GPU) -> `gate --profile r10scr` (G-HYG, G-DVB, G-LIVE, G-CLOCK, G-EVAL, G-CKPT, G-SUITE) -> `fire`; stage A1's `ckpt.pt` into `/home/nvidia/r8ns/nt/runs/nt-r10scr-s0/` with `a1x_stage.sh` (md5 before/after) and use A1X-C's ZEROGRAD allow list. Expect: first start prints `[r10] warm restart: 6 new core.decoder.r10_scr.* tensors admitted`; `config.json` has `r10_scorer` and `r10_warm_restart`. G-LIVE must show `r10_n_labelled` == 16 on every row and `r10_pick_pdms` rising vs `r10_mean_pdms`. The R3 check of the A1X-C kit (LR/cosine) applies unchanged; its R2 (staged EMA == A1 EMA) applies at staging.

## NOT done / risks
* `compute_losses_v3` hop and a full trainer step were not run (rig vocabulary); G-LIVE on Thor is the first real run. Real PDM label cost and the NAVSIM stack on Thor were not measured/verified.
* Full `stack/` suite not run; G-EVAL for `r10scr` (loader replays the heads) is covered only by the loader edit + unit tests, not by a real G-EVAL run.
* Latency/cost variant (labels hidden behind backward) not built; spec in PREREG sec. 7.
* The trainer builds the heads before the optimiser but the `preflight` path does not; G-HYG on the new `R10Config` is a frozen dataclass (undeclared attr raises) but is not wired into the gate's G-HYG row.
* ckpt.pt resume for R10's OWN later restarts is strict (tested).

## Temp data deleted at the end (path, size) — see the list appended below.

### Temp data NOT deleted (the delete command was denied by the permission layer; nothing was removed)
All created by this agent, re-creatable, safe for the MM to delete by literal path: `C:/Users/Admin/r10scr_work/tree` (67 MB, git export of stack/ at 3f3d161f + my edits; the edits are in `package/code/stack/`), `C:/Users/Admin/r10scr_work/pt` (130 MB, pytest basetemp), `C:/Users/Admin/r10scr_work/ref` (60 KB, REFe/bridge copies), `C:/Users/Admin/r10scr_work/a1xc.json` (8 KB), `C:/Users/Admin/r10scr_work/patch_trainer.py` (12 KB). Total ~197 MB on C:. Nothing was written outside `r10scr_work/` (E: untouched).
