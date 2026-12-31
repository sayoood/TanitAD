# R10 gate live-fix (MM, 2026-12-06)

## What refused
`r10bev_prelaunch.sh gate` at commit 20c412c7 (arm nt-r10bev-s0, filled argv sha256 1f3bf32e...) ended `ZZNTPRELAUNCH-REFUSEDZZ`, verdict FAIL.
Record: Thor `/home/nvidia/r8ns/nt/gate_20c412c71f7d_nt-r10bev-s0/FAIL_20c412c71f7d.json` (reasons copied in `gate_fail_20c412c7_reasons.txt`).

| check | status |
|---|---|
| G-DVB, G-CLOCK, G-SUITE, G-SUITE-PINNED, G-MAP-OVERFIT, G-BOX-OVERFIT | PASS |
| G-LIVE | FAIL: `refcv8_train.warm_start_from` refused 4 `_perception.r10_bev_sem.*` keys as "NOT refcv8 seams" |
| G-EVAL, G-CKPT | FAIL as consequences (no smoke record, no ckpt.pt) |
| G-HYG | FAIL: `from scipy.interpolate import CubicSpline` unguarded at `taniteval/taniteval/bench/navsim/bridge.py:312` |

## Why
1. **The smoke and the real run take different load paths.** The gate's smoke starts in a FRESH dir (no ckpt.pt), so the trainer applies `--init-from`
   (theta_DEC). The real run resumes A1's ckpt.pt (RUNBOOK_R10BEV_LAUNCH sec. 8, R1 stage), where `refcv10_bev_resume` admits exactly the
   `_perception.r10_bev_sem.` prefix. `warm_start_from` reads refcv9's ONE exemption list (`refcv9_perc_rig.refcv9_warm_exemptions`), which named no R10 head.
   So the gate could not run the arm it gates. Same class as "built, tested, unreachable from its caller": the warm-restart path was tested, the
   `--init-from` path for the same build never was.
2. **scipy**: `refc_v3_train._r10_setup` imports `refcv10_labeller` lazily; its `_pdm_init` imports the bridge; the bridge imports scipy inside
   `knots_to_navsim`. It only runs for R10-SCR (`--online-pdm-scorer`), in the NAVSIM venv worker. G-HYG treats scipy as STRICT: a lazy unguarded site
   anywhere in the launch closure fails (Thor's training venv has no scipy).

## Fix
* `refcv9_perc_rig.r10_exemptions(model)`: the R10-BEV / R10-WPS / R10-SCR modules, NAMED by the built module, at the prefix their resume modules
  admit (`refcv10_bev_resume` / `refcv10_wps_resume` / `refcv10_resume` NEW_PREFIX, imported so the two load paths cannot disagree); `()` when not
  built; a module registered elsewhere refuses. The question is not whether a head is training-only (that matters for the box replay) but whether the
  real run admits its keys as NEW at the warm restart: it does for all three, so the smoke's --init-from must too. BEV / WPS are training-only (the
  smoke's step 0 is the source's forward); R10-SCR's heads feed the inference selector, so for it no forward identity is claimed (as at its warm restart).
  The SCR branch was added AFTER the Thor probe (whose tree carried the BEV/WPS-only version); it is inactive on a BEV build, and the gate re-runs
  G-LIVE at the new commit.
* `bridge.py`: the scipy import is wrapped; without scipy it raises a clear RuntimeError (never a silent fallback).

## Evidence
* `stack/tests/test_r10_warm_exemptions.py`: 8 pass (`GREEN.txt`). MUTATIONS, each restored byte-identical (sha256 53fd5c45...): deleting the one
  wiring line (`new_pfx += r10_exemptions(model)`) -> the 3 admission tests (BEV, WPS, SCR) RED with the gate's own `SystemExit` at
  refcv8_train.py:973 (`RED_drop_wiring.txt`); dropping the SCR prefix from the loop -> exactly the SCR test RED (`RED_drop_scr.txt`).
* G-HYG: `hyg_probe2.py` runs the gate's `import_closure` + `judge_import_closure` with scipy hidden: patched tree -> `[]`; original bridge -> the
  gate's exact reason (CONTROL).
* Related tests (`tests_related.log`): stack warm-start / R10 / box-replay files 320 passed. 9 failed + 12 errors are all in taniteval
  `test_navsim_adapter.py` / `test_bench_suite_navsim_offline.py` and are IDENTICAL with the original bridge (they need `products/...` files outside
  a stack+taniteval export).
* PROBE on Thor (`livefix_probe.sh`, result `probe_result.txt`): the gate's own `launch_gate.py check --checks G-LIVE,G-CKPT` on a copy of the
  20c412c7 launch tree with the two files patched, with a copy of the refused gate's ctx re-pointed at that tree; under the Thor GPU lock, GPU empty.
  Not a token (the tree is not a commit); it proves the smoke now runs the arm.

## Probe result (Thor, 21:00:59Z -> 21:54:55Z; `probe_result.txt`)
* **G-CKPT PASS** (0 reasons). The smoke trained 100 steps with the R10-BEV head live (`r10_bev_sem` 1.958 at step 50) and the resume run reached step 102.
* **G-LIVE PI-DECISION**, ONE reason, the cost line SPEC 6.2 item 5: **9.9778 s/step** = steady 8.8292 + the R10-BEV dose controller's readings
  (49 x 584.99 s over `--steps` 24956 = 1.1486 s/step), 1.56x refcv6's 6.4 s/step (> 1.25x). The only recorded PI cost approval
  (`/home/nvidia/r8ns/nt/pi_cost_approval_nt-a1-s0_20261025.json`, "Approve up to 9.8 s/step") does not cover it: **the real gate needs a NEW PI
  cost decision**. Every build/correctness reason is gone.
* The R10-WPS kit + these tests on the FUTURE commit's tree (tip 5b15672d + this change) on Thor: `wps_kit_thor_tests.log`; on the dev box
  `devbox_kit_tests.log`. One kit test asserted the labels-md5 preflight always SKIPs in a dry run; on Thor the store exists and the md5 is checked
  for real (PF-OK), so the test now expects SKIP where the store is absent and OK where it is present.

## Next
New launch commit -> re-bind (map record not reusable if the closure moved) -> both suite halves -> gate -> fire.
