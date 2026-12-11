# FEASIBILITY_L3 (build agent, 2026-12-03; no GPU, nothing landed)
Evidence: **M** MEASURED (path) / **I** INHERITED / **E** ESTIMATED.

## 1. Inputs and pixels
- SCORER-FT's trunk path (REFe, `model.py`): 4 cameras CAM_F0/L0/R0/B0, 1920x1080 jpg resized to **960x512**, /255, per-log calibration `[4,16]` (`F:/vdactrk_meta/calib_table_564.json`); 7,680 visual tokens/scene. LoRA = rank 32 on Q and V of all 24 ViT-L blocks (**48 adapters, 3,145,728 params**, M: `dry/out_dry/built.json`). C1's adapters are already in C1; Level 3 continues them.
- Level 2 pool: `level2/build/index_l2/index_l2.csv`, 7,760 tokens (M). 20 random tokens x 4 cameras: **80/80 files present**, 15.8 MB; paths `F:/safehead_cache/frames/<log>/<CAM>/<id>.jpg` (parent, 2,272 tokens) and `F:/vdactrk_frames/<log>/<CAM>/<id>.jpg` (x150, 5,488). Pixels are local. Labels/props are the Level 2 cache (unchanged).
- **[CORRECTED by the MM 2026-12-03: NOT a blocker. C1 is at `F:/safehead_cache/ckpt/C1/model_final.pt` with the pinned sha (`level2/chain/l2_env.sh:21`); the line below probed one location only.]** ~~BLOCKER FOR A REAL-C1 RUN HERE: `E:/Projects/TanitAD-artifacts/trkscore/arms/C1/model_final.pt` is NOT on disk** (the folder holds only `model_final_sha256_C1.txt` = f09949e2...). Level 2 needs it too. Re-pull from HF `Sayood/tanitad-refe-p5c` (network, MM/PI). The dry smoke below used a RANDOM-INIT real-size REFe.

## 2. SCORER-FT measured cost (M)
- `raw/2026-11-24-scorerft-pick/evidence/metrics_scorerft_c.jsonl` (mirror): 1,000 optimizer steps of 256 scenes (batch 4 x accum 64), `elapsed_s` 51,147 -> **51.1 s/step = 0.20 s/scene** fwd+bwd (full REFe, no grad-ckpt, bf16), **`cuda_max_mem_gb` 41.1-41.3** (all 1,000 rows). GPU: **NVIDIA L40** (`PREREG_SCORERFT_PICK.md:120`).

## 3. Why Level 3 costs far more than Level 2 (structural)
A fold model must not see its own fold through ANY weight, so the LoRA cannot be shared: **no shared trunk pass**. Per step per arm: 5 fold models x ~6.4 tokens + full model x 8 = **~40 trunk fwd+bwd** per 8-token batch (Level 2: 1 fwd). Memory per member (scorer 4.30 M + LoRA 3.15 M params + Adam) ~120 MB.

## 4. Estimates (E; the gate's first real smoke must replace them)
| item | RTX 4060 8 GB (dev box) | L40 46 GB |
|---|---|---|
| peak VRAM | **~4-5 GB with `--grad-ckpt 1 --micro-batch 1`** (weights 1.2 GB fp32 + 755 MB block inputs + one block recompute + 12 members x 120 MB); ~10 GB/token without ckpt (from SCORER-FT's 41 GB / 4 scenes) = does NOT fit | ~10 GB x micro-batch (no ckpt needed) |
| s/token-pass fwd+bwd | ~1.0 (3x the MEASURED 0.35 s frozen fwd; 0.46 s/token incl. decode, VAGT `train_s0.log`) | ~0.27 (SCORER-FT 0.20 + ~1/3 ckpt) |
| train, 2,000 steps x ~40 passes, per arm | ~22 h | ~6 h |
| 3 arms (s0, s1, red) | ~67 h | ~18 h |
| OOF (4 steps x 3 arms x 7,760 fwd + step 0 once) | ~9 h | ~2 h |
| navtest (C1 seam 1.71 s/token + 2 LoRA scorers) | ~8 h | ~3 h |
| **total** | **~85 GPU-h** | **~23 L40-h** |
Level 2 for comparison: ~10 GPU-h. Cost levers (PI/MM decisions, none applied): fewer arms (red can be skipped after s0 if CV is clean), fewer saved steps, `--steps` below 2,000.
Dev-box GPU: RTX 4060, 8188 MiB (`nvidia-smi`, read-only; other sessions use it).
## 5. CPU dry smoke
See `dry/dry_peak.json` and `HANDOFF.md` (random-init real-size model, 8 real pool tokens, 2 steps, cgate-wrapped).
