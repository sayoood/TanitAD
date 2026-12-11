# HANDOFF_D9 -- R10-WPS read kit: reach check + tests (CPU only; nothing ran on the pod, Thor or box 2)

## What changed
1. `tests/test_d8.py` (5 lines): the unpinned-arm examples `r10wps` -> `r10bev` (parametrize lists reduced to `["r10bev"]` at ~175 and ~643, since r10wps is now pinned and D9's own tests cover it;
   plain arm swaps at ~290 (eq refusal), ~530 (no-defined-check FAIL), ~744 (batt install refusal)). No assertion weakened.
2. `code/r10_reach.py`: `check_wps` + `CHECKS["r10wps"]`. FROM SOURCE at 36e701ca: R10-WPS's heads are TRAINING ONLY (refcv10_wps.py:14-15, stamp :381 "training_only"; the tap fires only under
   `self.training`, refc_bev_coupling.py:256; PREREG_R10WPS.md:16-17), and nothing in refc.py / refc_v3.py reads `r10_wps`. So no inference selector exists to check. Checks: tree_is_arm_tree,
   config_declares (config.json[r10_wps] built + n_heads/n_params), heads_built (`_perception.r10_wps.*` in the built state_dict, head and parameter counts == config), eval_mode,
   tap_gated_on_training (source regex on the sampler module), eval_override_used (reuse check_override, when the loader record is passed). r10bev still FAILs (`no_lever_check_defined`).
3. New `tests/test_d9_wps_reach.py`: GREEN + a RED arm per check (lever off, config without r10_wps, built=False, missing n_params, wrong counts, one head deleted, no heads, train mode, other tree,
   un-gated tap, wrong override x4). Uses the REAL `refcv10_wps.attach/stamp` of the export (blob-identical to 36e701ca for refcv10_wps.py and refc_bev_coupling.py).

## Other hard-coded R10-SCR places (item 3)
None needs a D9 change. `pod/pod_r10_nt.sh:72` passes `--arm $R10_ARM`; `pod_r10_eq.sh:13`, `pod_r10_nt.sh:16`, `r10_batt_install.sh:12`, `r10_tree_install.sh:11` already accept r10wps;
`pod/r10_env.sh:6-8,23-24,37-38` has r10wps; `dev/r10_pull_read.sh:17` has `rw`/R10WPS; `code/build_r10_scripts.py:26` and `code/r10_read.py` ARMS["r10wps"] (:83) encode it from both cards.
Only prose: `pod/r10_batt_install.sh:4` comment and `r10_reach.py` module docstring name R10-SCR as the example. `dev/mk_r10_md5.sh` has no arm-specific text.

## Verified / not verified
Verified on CPU, dev box: the whole kit suite (273 tests: 271 passed, 2 skipped, 0 failed; rc 0). NOT verified: a real R10-WPS checkpoint build through `load_refcv8` (no checkpoint here; the check runs on stand-in models with the real
attach/stamp); the real `_perception` attribute on the loader-built model is taken from refcv10_wps.py:167-169 / :172-190. Nothing ran on the pod.

## MM questions
* If the loader-built model might not expose `model._perception` (the loader replays `attach`, refcv7_loader), `heads_built` would FAIL loudly (no silent pass); first pod run is the real test.

## MM answer and review (2026-12-10)
* MM question (does the loader-built model expose `_perception`): yes. At 36e701ca `refcv7_loader.py:445` calls `tr._r10w.attach(model, args)`, which sets the heads on `model._perception.r10_wps` (`refcv10_wps.py:172-191`), and R10-SCR's read (same bridge) built the `model` object whose `.core` the SCR check reads. MEASURED on Thor: the run's config.json reads `n_heads` 4, `n_params` 101,388. The first pod run (EQ-A1XC, then the reach step) remains the live test.
* Review fix: `test_wps_default_sampler_source_comes_from_the_models_own_sampler_module` asserted nothing (an always-true `or`, a no-op `re.search("x", "x")`); rewritten as a GREEN (sampler class module = the launch-commit `refc_bev_coupling`) plus two REDs (a module without the gate; no sampler on the model).
* The agent's session left a hung `python -I -` (stdin) and three shells; the MM stopped them. Kit suite after the fix: 273 collected, 2 skipped (sealed card not in the export), 0 failed, rc 0.
