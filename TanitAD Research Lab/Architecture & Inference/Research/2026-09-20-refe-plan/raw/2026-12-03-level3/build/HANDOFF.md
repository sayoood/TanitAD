# HANDOFF Level 3 build (2026-12-03). State: BUILT on CPU, tests green, real-C1 smoke NOT RUN (the "C1 missing" blocker was wrong, item 5); random-init CPU smoke stopped by the MM at step 1 (>= 4.8 GB commit, no step finished in ~19 min), NOT frozen, NOT landed.

## Files (all under E:/Projects/TanitAD-artifacts/level3/build/; land into PK/refe/ flat, tests into PK/refe/ as test_l3*.py)
- `l3_train.py` trainer (imports l2_common / l2_train from the tip, edits nothing). Subcommands: train, `oof` (writes the same `oof_<arm>_step<S>.npy` as l2_train, so `l2_cv.py` reads them unchanged).
- `l3_gate.py` profiles `refe_level3_{s0,s1,red,s0red}` + G-HYG/DVB/LIVE/EVAL/CKPT (derived from l2_gate.py). `launch_gate.py` (copy) + `launch_gate.diff` (36 lines, vs tip ab146a80, 3 hunks). `gate_stage/test_*.py` = 9 pin tests, 69 -> 73 profiles (8 run green; test_safehead_ds's `test_profiles_registered` green, its `test_cv5_unchanged` bit-identity probe fails on this box with or without my patch: env-dependent, not a Level 3 effect).
- `tests/test_l3.py`, `tests/test_l3_gate.py` (+ tiny3.py, synth.py, conftest.py). `FEASIBILITY_L3.md`. `dry/` smoke tooling. `_ref/` = read-only exports of tip files (re-creatable from the mirror). Closure change: land the gate AFTER running arms finish; no token exists (never hand-written).

## Design facts the MM must decide (draft values are in `l3_gate.REGISTERED`)
1. Trainable per model: C1's backbone LoRA (rank 32, Q+V, 24 blocks) + score_q_mlp/score_dec/score_head. scene_proj frozen (`--train-scene-proj 0`; 1 is implemented). SCORER-FT also trained scene_proj + decoders.
2. `--lora-lr 5e-5` (= scorer lr), `--lora-weight-decay 0.0` (decay would pull C1's trained adapters toward base ViT-L). Both PROPOSED, unfrozen.
3. LoRA is private per model (fold models cannot share it): ~15x Level 2's trunk work, ~85 GPU-h on the 4060 / ~23 L40-h (E). Needs `--grad-ckpt 1 --micro-batch 1` on 8 GB.
4. Navtest scoring path (C1 proposals + full-pool LoRA scorers) is NOT built; `Member.load_state` + `trunk_ctx` are the pieces.
5. ~~C1 not on disk~~ CORRECTED by the MM (2026-12-03 ~20:50Z): C1 IS on disk at `F:/safehead_cache/ckpt/C1/model_final.pt` (1,288,515,000 B, the pinned sha f09949e2..., per `level2/chain/l2_env.sh:21`, which already notes the `trkscore/arms/C1` path is empty). Absence was probed at ONE location. Not a blocker; pass `--ckpt F:/safehead_cache/ckpt/C1/model_final.pt`.

## Exact GPU launch (NOT run; needs a gate PASS token in TANITAD_L3_GATE_TOKEN)
PY=C:/Users/Admin/venvs/driverl-eval/Scripts/python.exe; B=<landed refe dir>
`$PY $B/l3_train.py --index $IDX --ckpt $C1 --ckpt-sha256 f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4 --calib-table F:/vdactrk_meta/calib_table_564.json --calib table --out <NEW>/l3_seed0 --seed 0 --arms s0,red --steps 2000 --lr 5e-05 --lora-lr 5e-05 --warmup 50 --weight-decay 0.01 --lora-weight-decay 0.0 --train-scene-proj 0 --batch 8 --micro-batch 1 --grad-ckpt 1 --gamma 2.0 --save-steps 0,250,500,1000,2000 --red-seed 20261127 --trunk-precision bf16 --scorer-precision fp32 --tf32 on --io-threads 6 --device cuda`
(seed 1: `--seed 1 --arms s1`). Then `l3_train.py oof --runs <r0>,<r1> ... --oof-batch 4 --oof-steps 0,250,500,1000,2000`, then `l2_cv.py` unchanged. Gate: `launch_gate.py run --profile refe_level3_s0red ...`.

## Dry smoke
`dry/run_dry_smoke.py` (cgate 4000 MB): random-init real-size REFe, 8 real pool tokens, batch 2, 2 steps, CPU. Result in `dry/dry_peak.json` + `dry/out_dry/metrics.jsonl` (`step_s`). It may still be running when you read this (CPU is slow); do not start a second copy.
