# WP-A1 report: gen / rank split of the last decoder layer (R10-RL pilot)

Builder: Sonnet agent, 2026-12-15. Base: mirror commit 9887c2a1, `stack/` exported to `C:/Users/Admin/r10rl_wpa/tree/stack`. Nothing committed, staged or pushed. CPU only; nothing touched outside `C:/Users/Admin/r10rl_wpa/`.

## What was built (all four items)

**Flag.** `--r10-rl-split` (trainer, `store_true`, **default OFF**) pinned by `_pin_trainer_cfg` onto the declared config field `DecoderConfig.r10_rl_split` (**default False**). The model is config-driven: `RefCV3Model.__init__` calls `core.decoder.build_rl_split()` after refcv8/refcv9 attach and before the bypass freeze. No new attach call exists; the loader and the box harness get the split through the same `_pin_trainer_cfg` replay of argv (both census tests stay green unchanged). Stamp: `decoder.rl_split_stamp()` = `{r10_rl_split, last_layer, rank_modules, rank_params}` (None when unsplit), exported in the sampler telemetry only when ON; the `rl_rank.*` keys are in the state_dict; G-DVB entry `r10_rl_split` checks flag vs built config vs built `rl_rank`.

**Split (`refc.py`).** With the flag on, `gen` = the ORIGINAL names (`layers.L`, `adaln.L`, `r8_mod.proj.L`, `cascade.control_heads.L`); `rank` = a deep copy under `core.decoder.rl_rank.{layer,adaln,r8_proj}` (no RNG draw). In `_decode_ctrl` (cascade path) the last layer runs twice on the same input: gen emits the plan (`control_heads[L]`); rank emits the confidence (`conf_heads[L]`) and `_r8_last_q` (the query `blended` / the scorer heads read). The classifier pass `_decode` also uses the rank copy for the last layer, so training gen cannot move that surface. Needs `--f3-per-layer` (else ValueError). `_r8_split` (extended fan) composes unchanged.

**Warm start** `tanitad/refs/refcv10_rl_resume.py`: `rank_pairs(keys)` (last index read from the keys), `warm_start(model, unsplit_sd)` (original names strict, then every rank tensor copied bit-exactly; the model's keys outside the state must be exactly the rank keys), `verify_warm_start`.

**Trainable list** `tanitad/refs/refcv10_rl.py` (list part only): `gen_tensor_names(model)` (27 tensors on the tiny rig, L=1), `rank_tensor_names`, `freeze_all_but_gen`, `trainable_names`, `optimizer_names`, `check_trainable(names, model, literal=None)` -> mismatch lines. `time_mlp` is deliberately NOT in gen (it also feeds layers 0..L-1 and so the rank copy; training it would move the ranking, which the design text's "through adaln.3" would have done).

**Loader.** `refcv7_loader.py` needed NO edit: it replays argv through `_pin_trainer_cfg`, so a config with the flag builds the split and strict-loads it.

## Changed and new files (repo paths)
Changed: `stack/tanitad/refs/refc.py` (CRLF kept), `stack/tanitad/refs/refc_v3.py`, `stack/scripts/refc_v3_train.py` (flag + pin, 2 spots; WP-B owns this file: merge by hand), `stack/tanitad/train/declared_vs_built.py` (one entry), `stack/tests/test_declared_vs_built.py` (registry pin 392 -> 393), `stack/tests/_refcv8_rig.py` (additive `extra_argv=()` kwarg of `build`).
New: `stack/tanitad/refs/refcv10_rl.py`, `stack/tanitad/refs/refcv10_rl_resume.py`, `stack/tests/_r10rl_digest.py`, `stack/tests/test_refcv10_rl_split.py`.

## Tests (CPU, `CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1`, one process at a time, peak ~0.85 GB)
`test_refcv10_rl_split.py`: **21 passed** (whole file, 68 s). It covers:
* default OFF no-op: the forward's tensor digest equals a LITERAL measured on the unmodified 9887c2a1 tree (`e18d0a67...`), 408 state keys, 14,767,695 params; both defaults False;
* parity: warm-started split model reproduces every output tensor (plans, `refined_logits`, `sel_score`, ...) bit for bit; control: the split model before the warm start does not; the DDv2 chain `parity_report` stays exactly 0.0 on the split build;
* reachability: after `freeze_all_but_gen`, one backward reaches all 27 gen tensors (non-zero) and three named frozen tensors (trunk, `layers.0.mlp.2.weight`, `rl_rank.layer.mlp.2.weight`) read exactly 0.0. With every parameter live, layers below L and rank still read exactly 0.0 (structural), the trunk does NOT (kv reaches the last layer), so the trunk must be frozen and the trainable-list check is what guards it;
* isolation (one sampler pass on a fixed input): gen-only perturbation moves the plan, not the confidence nor `_r8_last_q`; rank-only perturbation moves the confidence, not the plan; weight restore restores the pass;
* trainable list: optimiser names equal the literal 27; a list missing one gen tensor fails (`gen tensor NOT trainable: ...`), an extra tensor fails;
* checkpoint: save -> config-built split model -> strict load -> equal digest; an unsplit build refuses it; the REAL eval loader (`build_model`) rebuilds and strict-loads a split checkpoint (G-DVB clean, state_dicts equal), builds no rank copy for an unsplit one, and refuses the split checkpoint with the flag removed from its argv; the box harness replay builds it G-DVB clean with every other init bit-identical.

**Mutations** (a COPY of the source is exec'd in a subprocess; control run unmutated is green): (1) confidence re-attached to gen (`conf_heads[i](q)` instead of the rank query): isolation RED ("the confidence MOVED when only gen weights were perturbed" and the rank-perturbation control); (2) warm start skipping one tensor (`rl_rank.layer.mlp.2.bias`): parity RED; (3) default flipped to on, both the argparse default (digest and key set differ) and the `DecoderConfig` default: no-op check RED.

**Unchanged, re-run:** `test_ddv2_refcv10` 42 passed; `test_eval_replay_attach_census` 4; `test_box_replay_attach_census` 4; `test_declared_vs_built` 40 (after the pin edit; 39 + 1 failed before it, by design); `test_config_hygiene` 35; `test_refc_sampler` 28; `test_refcv6_diffusion` 60 (needs `GIT_DIR=<mirror>/.git`, its baseline is a `git show`; without it 3 fail for lack of a repo, not a regression); `test_refcv6_f3_cascade_reaches_loss` 2; `test_refcv7_model` 11; `test_refcv7_eval_loader` 10; `test_k2dc_replay_builds_controller` 7; `test_g_box_overfit_r10scr_build` 6; `test_g_box_overfit_r10s3_build` 4; `test_refc_v3` 20; `test_refc_v3_refcv5_wiring` 30; `test_refc_select` 22; `test_refcv8_*` (warm_start 13, emit_schedule 9, seam_rng 4, trainer_pin 58, conditioning 14, v9_wiring 32+2 skipped, det_shipped_pin 6, launch_profile 24); `test_grad_unreachable_declared` 12; `test_grad_reach_census` 5; `test_refcv10_dose` 24. `test_refcv6_tactical`: 87 passed, 6 failed on `No module named 'taniteval'` (the export holds only `stack/`; not a regression). NOT run: `test_launch_gate*` and the pinned suite (memory); see below.

## Extra parameters
MEASURED on the tiny rig: **+18,209** (25 rank tensors; gen list = 27 tensors). At A1X-C width (d = 384, with cross-agent attention) one last layer + adaln + r8 slot = 2,662,273 + 295,680 + 13,824 = **2,971,777** (MEASURED by constructing the three modules; the true A1X-C figure is higher by the waypoint-index / BEV-coupling heads the layer also carries; read it off `rl_split_stamp()['rank_params']`). The design's ESTIMATE was about 3.4 M. Inference cost: one extra last-layer pass per sampler pass.

## Findings the MM must see
1. **Isolation holds per pass, not across the two DDIM passes.** The confidence is read from the LAST pass, whose input path is built from the FIRST pass's plan. So perturbing gen alone changes pass 2's confidence through the pass-1 plan. This is inherent in the 2-pass ladder and no copy of the last layer can remove it. The tests assert isolation on a fixed input (any pass); the attribution claim in DESIGN sec. 3 must say "at fixed input" or the chain must rank on a frozen pass. Not asserted away.
2. The trunk is gradient-reachable through `kv`; "frozen" = `requires_grad False`, enforced only by the trainable-list check.
3. The new trainer flag changes the trainer file's hash and the pinned suite's fingerprints (refc.py, refc_v3_train.py, declared_vs_built.py): `test_launch_gate*` pins and the `r10rl` profile (WP-C) must be re-derived after landing; the `r10_rl_split` G-DVB entry is registered, the literal trainable-name entry (DESIGN sec. 3) is WP-C's.

## Not built
The RL loss, KL, advantage glue, halt state (later packages); the G-DVB literal-list entry and G-LIVE regression arms (WP-C; the functions they call exist); EMA extension for the rank copy; `test_refcv10_rl.py` of the readiness doc (this file is `test_refcv10_rl_split.py`); a production-size (4-layer) build test; the launch-gate suite.
