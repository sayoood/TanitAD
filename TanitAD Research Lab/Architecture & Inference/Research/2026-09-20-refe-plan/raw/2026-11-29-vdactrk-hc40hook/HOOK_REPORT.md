# VDAC-TRK HC40 hook: report (2026-11-29, build agent)

Status: BUILT and DRY-VALIDATED on CPU. The GPU dump has NOT run (heads do not exist). Evidence classes: MEASURED = run here, artifact in `hc40hook/dry/`.

## Headline: vdt_dump.py cannot dump HC40 as the chain comment assumed
`vdt_dump.py` main builds a nuPlan scenario per log from `job["logs"][i]["db"]` (`NS.build_scenarios_for_log(db, toks, ...)`, `planner.initialize(PlannerInitialization(... sc.map_api))`, `sc.get_ego_state_at_iteration(0)`; vdt_dump.py main loop). 27 of the 40 HC40 logs have no nuPlan DB (build/b6/B6_REPORT.md: G-IN arm A covers 13 logs / 1,046 of 3,482 tokens). So `vdt_dump.py --job <hc40 job>` (chain/run_vdt_chain.sh:88-89) is unrunnable on HC40.
Fix built: `hc40_heads_dump.py` = b6_forward.py's metadata route (b6_forward.py `forward_log`, `build_planner`) + vdt_dump.py's tap and heads (forward hook on `model.scene_proj`, keep the last output; `run_heads`). It imports both read-only and writes the SAME per-log schema as vdt_dump, so `vdt_dump.py --assemble ... --hc40` is used unchanged. Integration need: land `hc40hook/` next to the chain (the MM lands).

## Steps (what the script runs, in order; source)
| step | command | source / why |
|---|---|---|
| wait | until `markers/CHAIN.DONE`; exit 3 on `CHAIN.FAILED` | chain/run_vdt_chain.sh:97 writes CHAIN.DONE, `die()` :9 writes CHAIN.FAILED |
| job | `hc40_job.py --out-dir $RUN/plan` | tokens = B6 `hc40_dump.npz` (3,482 / 40 logs, asserted); format of chain/nt_job.py plus `route`, `paths` |
| dump | `hc40_heads_dump.py --job ... --head s0=,s1=,shuf= --out-dir $RUN/dump_hc40 --require-bit-identical` | GPU lock per log, same protocol and file as vdt_dump.py `take_lock` (:226-239) and b6_forward.py `take_lock`; honours the `chain_active` mark (ENS priority); commit gate 6 GB before the build, 1.5 GB per log |
| assemble | `vdt_dump.py --assemble ... --trk-glob "F:/vdactrk_trk_hc40/trk/*/trk_*of*_part*.npz" --assemble-out $RUN/hc40.npz --hc40` | vdt_dump.py `assemble` (:290-340); HC40 tracker parts exist for 40 logs (`trk/<log>/trk_0of1_part0000.npz`, keys token/origin/trk_xyh) |
| IoU | `hc40_iou.py` -> `$RUN/hc40_iou.json` | `vdt_read.py calibrate --iou-json` (C-SHUF needs `HT_SHUF`); no repo tool computed HC40 IoU, so this is new |
| calibrate | `vdt_read.py calibrate --pk $PKG --dump hc40.npz --lab-glob "F:/vdactrk_trk_hc40/lab/*.lab.npz" --out hc40_cal.json --hc40-list inputs/HC40.txt --iou-json ... --navtest-logs plan/navtest_logs.txt` | vdt_read.py:8-9, `cmd_calibrate` :215; the MM's recalled `vdt_read.py calibrate --lab-glob` is right but `--dump`, `--out`, `--pk` are required too |

## ref-props / ref-trk decision
The navtest defaults (`--ref-props stage2_p5c_c1.proposals.npz`, `--ref-trk trk_c1.npz`, vdt_dump.py:351-352) hold NO HC40 token; `ctrl_plan` counts a token absent from a reference as `n_missing_in_ref` and fails (`ok &= n_missing == 0`, vdt_dump.py:~162). So the defaults must be OFF for HC40 and were not used. HC40 equivalent: the B6 C1 forward `F:/vdactrk_hc40_c1/hc40_dump.npz` (logits = `s_plan`, pick = `k_ship`, proposals = `props8`), passed as BOTH references inside `hc40_heads_dump.py`; `--require-bit-identical` gives rc 4 on any difference. The HC40 tracker output has no logits (keys idx/token/origin/vp/raw_xyh/trk_xyh/d0/d1/sec/corners_chk_global), so it cannot serve as ref-trk. Basis for expecting bit-identity: B6 G-FWD, same code path, 20/20 navtest tokens, max_abs 0.0 (`F:/vdactrk_hc40_c1/gfwd/g_fwd.json`). The control is proven live by `dry/ctrlplan_selftest.log` (identical PASS; one float ulp FAIL; unknown token FAIL). UNVERIFIED: bit-identity on the real HC40 run (needs the GPU).

## Dry validation (MEASURED)
- Job: 40 logs, 3,482 tokens, 13,928 frame paths exist (4 x 3,482), tracker tokens 3,482 == dump tokens, label tokens 3,482 == dump tokens, HC40.txt sha-checked, job re-read through the same json reads vdt_dump.main does (`dry/job_hc40.json`, `dry/logs/hc40_job.log`).
- Glue (`DRY=2`, synthetic NOISE fields, real tracker parts + labels + real B6 logits): assemble --hc40 gives token 3482, s_plan [3482,64,6], dk_HT_s0/s1/SHUF/_flip [3482,64], props8, log; IoU runs; `calibrate` runs to `ZZVDT_CAL_DONE` with CTRL-SEL-HC40 3482/3482 pass, CTRL-HC40-SET pass, CTRL-HC40-DISJOINT pass (136 navtest logs). Under the PYD interpreter (driverl-eval) the real run uses. The numbers (CAL-NULL, IoU 0.31) are noise and mean nothing (`dry/*.SYNTHETIC_NOISE.json`). Assemble + calibrate took ~15 s + ~2 s CPU.
- NOT exercised: the planner/head forward in `hc40_heads_dump.py` (needs a head checkpoint and the GPU); only py_compile + import + its `ctrl_plan` use were run. UNVERIFIED until the first log runs: the head file format via `load_head` (same function the navtest dump uses).

## Choices the MM should know
1. Planner package: dump uses `b6_lib.PK` (F:/TanitAD_p5cread_tip) so it is bit-comparable with the B6 forward; the head class (`aux_drivable_head.py`) is byte-identical in both packages (sha 8a08681178b7). Assemble and calibrate use `$PKG` (the shipped tip), same as the chain's navtest assemble, because `field_loss.py` DIFFERS (explicit gather vs `grid_sample`, "same values" by its docstring; not measured here) and HC40 m* must use the same d_k arithmetic as the navtest read.
2. IoU is a pooled point value over 3,482 tokens, x in [0,40) m, truth = `block_mask` rule on the label store; the frozen S1 reader's IoU is city-reweighted (FACTS.md HA-s0 0.7802), so the two are not interchangeable (UNVERIFIED difference). C-SHUF only needs `< 0.50`.
3. C-FLIP reads `PENDING` only when HT-s0 is CAL-NULL (vdt_read.py:~243); otherwise it is computed from `dk_HT_s0_flip`.

## D9 disclosure text (MM decision D9; paste into the calibration report)
"HC40 calibration caveats. (1) Thin signal: C1's pick has tracked DAC = 0 on only 15 of the 3,482 HC40 tokens (MEASURED: `tr_dac[pick] == 0` over `F:/vdactrk_trk_hc40/lab/*.lab.npz` and `F:/vdactrk_hc40_c1/hc40_dump.npz` k_ship), so m* is chosen on very few DAC-failing picks and its mean-PDMS-gain curve is noisy. (2) HC40 is navtrain: it is likely in-sample for C1, whose picks therefore may be better than on unseen logs, which would understate the veto's benefit; it is excluded from the heads' training (card sec. 5) but not from C1's. The card's CAL-NULL rule and fixed grid are applied as written; this section does not move them."
(The "likely in-sample" statement is the MM's disclosure wording; I did not verify C1's training split. UNVERIFIED.)

## Deletions
Own temp only: `hc40hook/dry/dump_hc40/` (synthetic per-log dumps, ~180 MB) and `dry/hc40.npz` (31 MB), re-creatable with `DRY=2`; `hc40hook/__pycache__`. Nothing under F:/vdactrk_run, build/, chain/ touched (verified: `F:/vdactrk_run/markers` and `logs` unchanged).

## Manifest
`E:/Projects/TanitAD-artifacts/vdactrk/hc40hook/`: hc40_job.py, hc40_heads_dump.py, hc40_iou.py, run_hc40_hook.sh, run_hc40_hook.cmd, dry_synth_dump.py, ctrlplan_selftest.py, HOOK_REPORT.md, HANDOFF.md, dry/ (job_hc40.json, commands_hc40.json, frames_hc40.json, dry_run.log, glue.log, logs/, ctrlplan_selftest.log, *.SYNTHETIC_NOISE.json). Only copy, not in git.
