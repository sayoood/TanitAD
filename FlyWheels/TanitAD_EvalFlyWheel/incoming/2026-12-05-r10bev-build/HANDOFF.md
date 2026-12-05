# HANDOFF — R10-BEV (read first; <= 2k tokens)
State: code, tests, argv, PREREG draft WRITTEN. **No python process was ever started** (free commit memory stayed 3,983–9,526 MB, gate is 10,000; `logs/STATUS.md`). Nothing compiled, nothing tested, nothing landed, minted or launched. Package: `C:/Users/Admin/r10bev_work/package/`. Base `ff285a7d` (stack/ == A1X-C's `e56b7d72`).

## Step 1 (a fresh agent, when free commit >= 10 GB): run and fix
`bash tools/run_r10bev_tests.sh C:/Users/Admin/r10bev_run` (gate-checked per process). Expect first-run defects; fix in `code/stack/...` (CRLF files: keep CRLF; `bash ../finalize.sh`-style `sed 's/\r$//; s/$/\r/'` then regenerate `code/diffs/` against a pristine `git archive ff285a7d`). Order of likely trouble: `test_r10_bevsem.py` rig/`build_optimizer` args, the pin/`REFC_WEIGHT_GATES` coupling tests (`test_v6_effective_weights`), `test_launch_gate*` (new profile), the registry pin.

## Landing (MM; paths <= 200 chars) — copy `code/stack/<path>` to `stack/<path>`
tanitad/refs/{refcv10_bevsem,refcv10_bevsem_labels,refcv10_bev_resume}.py (new) · scripts/build_r10_bev_labels.py (new) · scripts/refc_v3_train.py · scripts/launch_gate.py · tanitad/eval/refcv7_loader.py · tests/{test_r10_bevsem,test_r10_bevsem_labels,test_r10_bev_gate,test_declared_vs_built}.py · ops/runs.d/nt-r10bev-s0.argv.json. `tools/bevsem_devkit_parity.py` is a tool (run, not landed).
The 4 changed files are full copies of the tip + small edits (diffs in `code/diffs/`): re-check with `git apply --check` if the tip moved. **R10-SCR also edits the same 4 files and the pin 342:** merge by hand, registry pin = 342 + 9 (SCR) + 4 (BEV) = 355; the two warm-restart branches in `train()` are sibling `if`s on different switches. `PREREG_R10BEV.md` -> `TanitAD Research Lab/Architecture & Inference/Research/2026-12-04-refcv10-plan/`.

## Before a token can PASS (open items in profile `r10bev`)
1. R10B-PREREG: seal `PREREG_R10BEV.md` (decide the 10 choices in its §7), write its blob into `launch_gate._R10B_PREREG_BLOB`.
2. R10B-LABELS: build the store for ALL 99,824 train tokens on a NAVSIM build: `scripts/build_r10_bev_labels.py --token-table <token_table_nt.json> --logs-dir <OpenScene navtrain logs> --maps-root <nuPlan maps> --out <store.npz>`. WHERE the navtrain logs are on Thor is UNVERIFIED; the dev box has navtest logs + maps + the v2.0 devkit only. First run `tools/bevsem_devkit_parity.py` on the BUILD host (it must read 0 mismatching tokens: the fidelity control), then fill `@@FILL:r10_bev_labels@@` and `@@FILL:r10_bev_labels_md5@@` in the argv (md5 = the build's printed `md5`), stage the npz on Thor.
3. The store's `now_row` is 9 (the v2ep `nt.raw_now_row`, INTERFACE.md); `attach_dataset` refuses any window not at that row, so a wrong assumption fails at launch, not mid-run.

## Mint + launch on Thor
As A1X-C / R10-SCR (`a1x_prelaunch.sh` pattern with profile `r10bev`, arm `nt-r10bev-s0`; UNVERIFIED that its edits transfer). Expect on first start: `[r10-bev] warm restart: 4 new `_perception.r10_bev_sem.*` tensors admitted`; `config.json` has `r10_bev_sem`, `r10_bev_labels` (n_labelled == n_windows) and `r10_bev_warm_restart`. G-LIVE must show `r10_bev_n_labelled` == 16 on every row, `r10_bev_sem` finite, a non-zero gradient on the 4 head tensors, and the same 12 map-only groups admitted dead as A1X-C.

## NOT done / risks
* Nothing executed (above). The `compute_losses_v3` hop is built on the repo's own tiny rig but never run; the full trainer step is exercised first by G-LIVE on Thor.
* Dose: fixed 1.0 PROPOSED; K2DC controller not extended (PREREG §7 item 5).
* The label rasteriser's bit-identity with the devkit is argued by transcription + a real-token control that has NOT run.
* Temp data DELETED at the end (all re-creatable from the mirror; path, size): `C:/Users/Admin/r10bev_work/tree` 462 MB (git export of stack+taniteval at ff285a7d + the overlay), `.../tree0` 1.8 MB (pristine copies of the 4 changed files, used for the diffs), `.../src` 2.8 MB (A1X-C argv at e56b7d72, R10-SCR package + refcv10 plan at 05101748), plus 8 loose helper files < 10 KB (`wait_commit.sh`, `run_tests.sh`, `commit_poll.log` (copy kept in `logs/`), `g/live/prof/rep1.txt`). Nothing else was written outside `r10bev_work/`. `tools/finalize_crlf_and_diffs.sh` needs `tree0` back (`git --git-dir C:/Users/Admin/tanitad-push/.git -c core.autocrlf=false archive ff285a7d <the 4 paths> | tar -x -C tree0`).
