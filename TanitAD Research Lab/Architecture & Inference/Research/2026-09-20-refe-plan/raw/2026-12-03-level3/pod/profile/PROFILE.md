# Level 3 fp32 step profile (A5000 pod), 2026-12-03

Headline: NO CHEAP FIX THAT STAYS CERTIFIED. The 124 s is by construction: `--tf32 on` means cudnn TF32 on and **matmul TF32 OFF**, so every GEMM and all attention are fp32 SIMT. Turning matmul TF32 on gives 92 s/step (1.34x) and passes CTRL-REPRO, but it is a different numeric setting (MM/PI decision).

## Cause (file:line, pod /workspace/refe/code)
- `l2_common.py:283` `expected_tf32("on")` returns `{"cudnn_allow_tf32": True, "matmul_allow_tf32": False}` (docstring l2_common.py:279: torch defaults made explicit). `apply_tf32` (l2_common.py:286) enforces it; `l3_train.py:627` calls it.
- MEASURED flags in the training thread (MainThread), at model build and at every step (`prof_base.json`): cudnn.allow_tf32 True, matmul.allow_tf32 False, get_float32_matmul_precision() = "highest".
- Attention: `model.py:324` `F.scaled_dot_product_attention`. SDP backends all enabled; for fp32 the kernel actually run is the mem-efficient CUTLASS kernel `fmha_cutlassF/B_f32_aligned_64x64..._sm80` (SIMT, no tensor cores). Flash and cuDNN SDPA do not take fp32.

## Baseline kernel split, one steady step (`prof_base.json`, profiled step 133.6 s wall, unprofiled steps 123.7 / 123.1 s)
CUDA kernel time 122.5 s = 92% of wall (GPU idle 8%, partly profiler overhead). nvidia-smi dmon: sm 94-100% during steps.
| class | s | share |
|---|---|---|
| mem-eff fp32 attention bwd (fmha_cutlassB_f32) | 41.5+0.9 | 35% |
| mem-eff fp32 attention fwd (fmha_cutlassF_f32) | 15.8 | 13% |
| fp32 SIMT GEMM (cutlass_80_simt_sgemm 256x128 align1; ampere_sgemm 128x64/128x128) | 20.1+18.2+8.9+0.3 = 47.5 | 39% |
| elementwise / cat / layernorm / gelu | ~17 | 14% |
| TF32 tensor-core kernels | 0 | 0% |
Top-20 list with names and counts: `prof_base.json` -> profile.top20.

## Fix test (copy `/workspace/refe/profile/code`, env-gated; /workspace/refe/code untouched)
| variant | flags | s/step (3 smoke steps) |
|---|---|---|
| baseline (certified) | cudnn TF32, matmul TF32 off | 123.7, 133.6 (profiled), 123.1 |
| V1: matmul TF32 on (`float32_matmul_precision` "high") | GEMMs become `s1688gemm` tensor-op | 91.9, 91.7, 102.1 (profiled) |
| V2: V1 + math SDPA | OOM (22.95 GB of 23.55) | n/a |
| V3: V1 + math SDPA + grad-ckpt 1 | 9.3 GB | ~132-144 s, slower than V1; killed after step 2 |
V1 kernels (`prof_v1.json`): GEMM 47.5 s -> about 21 s, but attention still 55 s (fp32 SIMT, 61% of the step) and is now the limit. No further cheap lever for attention in fp32: flash/cuDNN need fp16/bf16, math path is memory-bound.
Also seen (ESTIMATED from kernel names `align1`, `align4`): sequence length 1925 is odd, so some GEMM kernels are align1; padding was not tried.
Achieved throughput is ~1.4 TFLOPS against ~27 SIMT peak (ESTIMATED); the earlier "ViT-L" arithmetic is off, the trunk is ViT-S/16 (width 384, `model.py:51`, loader comment).

## CTRL-REPRO with V1 (`ctrl_repro_fix.json`; flags read back: cudnn True, matmul True)
First 300 sorted tokens, trunk fp32 / scorer fp32 / batch 4: agreement 0.99667, median max-|dlogit| 0.00656 (p95 0.0131, max 0.0266): PASS both bars (>= 0.99, <= 0.01).
Certified (matmul TF32 off), `/workspace/refe/run/ctrl_repro_pod.json`: agreement 1.0, median 0.00197. So V1 passes but with 3.3x the dlogit and 1 token of 300 disagreeing; the margin to the 0.01 bar is thinner.

## Data loading
Not the bottleneck: GPU kernel time is 92% of wall in the baseline; decode of step u+1 overlaps step u (`l3_train.py:526-545`, one prefetch thread). GPU 0% appears only between steps in dmon (load/save), not inside the step.

## Files
- pod /workspace/refe/profile/: prof_base.json, prof_v1.json, prof_v3.json, ctrl_repro_fix.json, logs, dmon_*.txt, code/ (copy; l2_common.py patched with PROF_MATMUL_TF32 / PROF_SDPA env), prof_driver.py, run_prof.sh, run_repro_fix.sh.
- local E:/Projects/TanitAD-artifacts/level3/pod/profile/: PROFILE.md, prof_base.json, prof_v1.json, ctrl_repro_fix.json, log_repro_fix.txt, scripts.
- Deleted (own temp, literal paths): pod /workspace/refe/profile/out_base, out_v1, out_v2, out_v3 (smoke outputs, ~683+683+342+342 MB, re-creatable). A leaked `nvidia-smi dmon` of mine (pid 1417422) held the gpu lock 4 min after a killed run; killed.
