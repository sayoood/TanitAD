"""MM 2026-12-04: Level 2 GPU peak-memory + step-time probe (NOT a training run: 3 steps, nothing saved, no token).
Why: the s0red training spilled 1,042 MB into WDDM shared memory (7,251 MB dedicated) and ran ~113 s/step.
Measures, with the exact training settings (C1 fp32 trunk, fp32 scorers, TF32 on, batch 8, arms s0,red = 12 scorer copies):
  static bytes after build; per step: trunk peak / scorer peak / wall time; trunk peak when the 8 tokens go through in chunks of 4 and 2.
usage: python l2_memprobe.py <refe_dir> <out.json>
"""
import json, sys, time
from pathlib import Path

REFE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(REFE))
import numpy as np, torch
import l2_common as C
import l2_train as T

IDX = "E:/Projects/TanitAD-artifacts/level2/build/index_l2/index_l2.csv"
CK = "F:/safehead_cache/ckpt/C1/model_final.pt"
SHA = "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4"
CAL = "F:/vdactrk_meta/calib_table_564.json"
MB = 2 ** 20
r = {"free_total_at_start_MB": [x / MB for x in torch.cuda.mem_get_info()]}
torch.set_num_threads(6)
torch.manual_seed(0)
C.apply_tf32("on")
dev = torch.device("cuda")
pool = C.Pool(IDX, verify_sha=True)
model, meta = C.load_c1(CK, SHA, "cuda")
torch.cuda.synchronize()
r["after_c1_alloc_MB"] = torch.cuda.memory_allocated() / MB
tr = T.L2Trainer(model, ("s0", "red"), lr=5e-5, warmup=50, weight_decay=0.01, gamma=2.0, device="cuda")
torch.cuda.synchronize()
r["after_trainer_alloc_MB"] = torch.cuda.memory_allocated() / MB
r["n_scorers"] = len(tr.keys)
Y = pool.label_array()
Yarm = {"s0": Y, "red": T.red_labels(Y, 20261127)[0]}
NS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
plan = T.batch_plan(pool.n, 8, NS, 0)
r["alloc_conf"] = __import__("os").environ.get("PYTORCH_CUDA_ALLOC_CONF")
gi = T.make_get_inputs(pool, (model.cfg.img_h, model.cfg.img_w), C.CalibTable(CAL), "table", 6)
props_t, Y_t, fold_t = torch.from_numpy(pool.props), {k: torch.from_numpy(v) for k, v in Yarm.items()}, torch.from_numpy(pool.fold)
r["img_hw"] = [model.cfg.img_h, model.cfg.img_w]
steps = []
for u in range(NS):
    idx = plan[u]
    img, cal = gi(idx)
    it = torch.from_numpy(idx)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        ctx = C.trunk_visual_ctx(model, img.to(dev), cal.to(dev)).float().detach()
    torch.cuda.synchronize(); t1 = time.time()
    trunk_peak = torch.cuda.max_memory_allocated() / MB
    torch.cuda.reset_peak_memory_stats()
    tr.step(u, ctx, props_t[it].to(dev), {k: v[it].to(dev) for k, v in Y_t.items()}, fold_t[it].to(dev))
    torch.cuda.synchronize(); t2 = time.time()
    steps.append({"trunk_s": t1 - t0, "scorers_s": t2 - t1, "trunk_peak_alloc_MB": trunk_peak, "scorer_peak_alloc_MB": torch.cuda.max_memory_allocated() / MB,
                  "reserved_MB": torch.cuda.memory_reserved() / MB, "ctx_shape": list(ctx.shape)})
    del ctx
    print(json.dumps(steps[-1]), flush=True)
r["steps"] = steps
img, cal = gi(plan[0])
for ch in (() if len(sys.argv) > 4 else (4, 2)):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    with torch.no_grad():
        parts = [C.trunk_visual_ctx(model, img[i:i + ch].to(dev), cal[i:i + ch].to(dev)).float() for i in range(0, 8, ch)]
    torch.cuda.synchronize()
    r[f"trunk_chunk{ch}"] = {"s": time.time() - t0, "peak_alloc_MB": torch.cuda.max_memory_allocated() / MB}
    del parts
r["free_total_at_end_MB"] = [x / MB for x in torch.cuda.mem_get_info()]
OUT.write_text(json.dumps(r, indent=1), encoding="utf-8")
print("ZZMEMPROBE_OK", json.dumps(r), flush=True)
