"""MM 2026-12-03 ~06:58Z: PRE-REGISTERED MECHANISM TEST for Level 2 CTRL-REPRO's 0.0122 (INVALID under Amendment 2, GOALS_AND_CLAIMS H-REFE-LEVEL2-1).

HYPOTHESIS H-POISON (read from source, not yet measured):
  model.py REFe._frustum caches each rig's frustum in self._pos3d_cache under a key that names str(img.dtype) (the INPUT image, float32
  under autocast too) and the rig, but NOT the autocast state.  Inside torch.autocast('cuda', bfloat16) the frustum's `cam_pts @ R.T`
  runs as a bf16 matmul, so the cached value has bf16 precision while its key says float32.  l2_repro --sweep scores setting (a)
  (bf16 trunk) FIRST on a fresh instance, so every later fp32 setting (b)-(d) reuses bf16-rounded frustums.  That would explain why
  TF32 and batch moved nothing (0.012231 / 0.012246 / 0.012244), and why route_probe (which never ran autocast) read ~0.002 on the
  trainer route.

DESIGN (one process, one C1 instance, l2_repro's OWN score_tokens / repro_metrics / make_get_inputs, the first 300 pool rows of the
FULL pool exactly as l2_repro, cuda, the tip refe tree l2_repro ran from):
  A   fp32/fp32 TF32 on b4 on the fresh instance (no autocast has run)          = Amendment-2 setting (b), clean
  --- clear every module dict cache (_pos3d_cache, _rope_cache, anything named *cache*)
  B   bf16/fp32 TF32 on b4                                                       = setting (a) on an empty cache, as l2_repro ran it
  C   fp32/fp32 TF32 on b4, caches NOT cleared                                   = setting (b) as l2_repro ran it
  --- clear again
  D   fp32/fp32 TF32 on b4                                                       = the repair
  (A must run BEFORE the first clear: if B ran on A's cache it would REUSE A's clean float32 entries and poison nothing.)

COMMITTED BEFORE THE RUN (both outcomes):
  P0 identity (B): B.median == 0.05514121055603027 within 1e-6 (l2_repro setting (a)).
  P1 identity (C): C.median == 0.012231409549713135 within 1e-6 and C.agreement == 0.99333 (l2_repro setting (b)).
  P2 repair:       D's logits equal A's bit-for-bit (np.array_equal).
  P3 bar:          A.median <= 0.01 AND A.agreement >= 0.99 (the registered CTRL-REPRO bar, unchanged).
  H-POISON CONFIRMED  iff P1 and P2 and A.median < C.median - 1e-4.
     -> Amendment 3 (repair, no bar moves): each CTRL-REPRO setting starts from cleared model caches (or its own process); the sweep is
        re-run and Amendment 1's order picks the precision (if P3 holds, setting (b) is expected to be the pick; (a) stays an honest FAIL).
  H-POISON REFUTED    iff A.median >= C.median - 1e-4 (clean fp32 as far from the cache as the poisoned run).
     -> the 0.0122 is not this cache; next: per-stage bisect (trunk ctx vs score_trajectories) on these tokens against route_probe's R1.
  CONFIRMED but P3 fails: the cache is a real defect but not the whole gap; Amendment 3 still repairs it and the bisect continues on A.
  P1 failing (C does not reproduce l2_repro) makes the run non-comparable: reported as such, no conclusion drawn from A vs C.
Also recorded: max |frustum_B - frustum_A| over the rigs both cached (normalised units, and x pos3d_far_m in metres).

usage: pos3d_poison.py --out <json>      (needs the dev-box GPU lock; run behind cgate 9000)"""
import argparse
import json
import os
import socket
import sys
import time

import numpy as np

TIP_REFE = "F:/l2_run/tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/refe"   # the tree l2_repro ran from
sys.path.insert(0, TIP_REFE)
os.environ.setdefault("REFE_BACKBONE_ROOT", "E:/Projects/TanitAD/data/backbones")
IDX = "E:/Projects/TanitAD-artifacts/level2/build/index_l2/index_l2.csv"
C1 = "F:/safehead_cache/ckpt/C1/model_final.pt"
C1_SHA = "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4"
CALIB = "F:/vdactrk_meta/calib_table_564.json"
REF = {"a": {"median": 0.05514121055603027, "agree": 0.97}, "b": {"median": 0.012231409549713135, "agree": 0.9933333333333333}}
LOCK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock"
MARK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.chain_active"
ME = json.dumps({"job": "pos3d-poison", "pid": os.getpid(), "host": socket.gethostname()})


def take_lock():
    while True:
        if not os.path.exists(MARK):
            try:
                fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, ME.encode()); os.close(fd); return
            except FileExistsError:
                pass
        print("waiting for the GPU lock", time.strftime("%T"), flush=True); time.sleep(30)


def release():
    try:
        if open(LOCK, encoding="utf-8").read() == ME:
            os.remove(LOCK); print("GPU lock released", flush=True)
    except OSError:
        pass


def caches(model):
    """every dict attribute whose name contains 'cache' on every module: (module path, attr) -> dict"""
    out = {}
    for name, m in model.named_modules():
        for k, v in vars(m).items():
            if "cache" in k.lower() and isinstance(v, dict):
                out[(name, k)] = v
    return out


def clear(model):
    n = 0
    for d in caches(model).values():
        n += len(d); d.clear()
    return n


def snap_pos3d(model):
    return {(name, key): v.detach().float().cpu().clone() for (name, attr), d in caches(model).items() if attr == "_pos3d_cache" for key, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    take_lock()
    try:
        return run(a)
    finally:
        release()


def run(a):
    import torch
    import l2_common as C
    import l2_repro as LR
    import l2_train as T
    t0 = time.time()
    C.apply_tf32("on")
    pool = C.Pool(IDX, verify_sha=True)
    model, meta = C.load_c1(C1, C1_SHA, "cuda")
    before = C.state_sha256(model)
    get_inputs = T.make_get_inputs(pool, (model.cfg.img_h, model.cfg.img_w), C.CalibTable(CALIB), "table", 2)
    first = np.arange(min(300, pool.n))
    cached, pick = pool.logits[first], pool.pick[first]
    res = {"tool": "pos3d_poison/1", "evidence": "MEASURED (real C1, real frames, cuda)", "cuda": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "tree": TIP_REFE, "n_tokens": int(len(first)), "token_range": [str(pool.token[0]), str(pool.token[first[-1]])],
           "cache_attrs_found": sorted({f"{n or '<root>'}.{k}" for (n, k) in caches(model)}), "arms": {}, "order": []}

    def arm(name, trunk, note):
        tf = C.apply_tf32("on")
        z = LR.score_tokens(model, pool, first, get_inputs, batch=4, device="cuda", trunk_precision=trunk, scorer_precision="fp32")
        m = LR.repro_metrics(z, cached, pick)
        m.update({"trunk_precision": trunk, "scorer_precision": "fp32", "tf32": tf, "batch": 4, "note": note,
                  "cache_entries_after": {f"{n or '<root>'}.{k}": len(d) for (n, k), d in caches(model).items()}, "t_s": round(time.time() - t0, 1)})
        res["arms"][name] = m; res["order"].append(name)
        print(name, json.dumps({k: m[k] for k in ("argmax_agg32_agreement", "median_max_abs_dlogit", "p95_max_abs_dlogit")}), flush=True)
        return z

    zA = arm("A_fp32_fresh", "fp32", "fresh instance, no autocast has run")
    fA = snap_pos3d(model)
    res["cleared_before_B"] = clear(model)
    arm("B_bf16_on_empty_cache", "bf16", "setting (a) on an empty cache, as l2_repro ran it")
    fB = snap_pos3d(model)
    zC = arm("C_fp32_after_bf16_no_clear", "fp32", "setting (b) as l2_repro ran it (cache filled under autocast)")
    res["cleared_before_D"] = clear(model)
    zD = arm("D_fp32_after_clear", "fp32", "the repair: caches cleared")
    common = sorted(set(fA) & set(fB), key=str)
    far = float(model.cfg.pos3d_far_m)
    dif = [float((fA[k] - fB[k]).abs().max()) for k in common]
    res["frustum_B_vs_A"] = {"n_rigs_compared": len(common), "max_abs_normalised": max(dif) if dif else None, "median_abs_normalised": float(np.median(dif)) if dif else None,
                             "max_abs_m": (max(dif) * far) if dif else None, "pos3d_far_m": far}
    A, B, Cc = res["arms"]["A_fp32_fresh"], res["arms"]["B_bf16_on_empty_cache"], res["arms"]["C_fp32_after_bf16_no_clear"]
    P0 = abs(B["median_max_abs_dlogit"] - REF["a"]["median"]) <= 1e-6
    P1 = abs(Cc["median_max_abs_dlogit"] - REF["b"]["median"]) <= 1e-6 and abs(Cc["argmax_agg32_agreement"] - REF["b"]["agree"]) <= 1e-9
    P2 = bool(np.array_equal(zA, zD))
    P3 = bool(A["median_max_abs_dlogit"] <= LR.BAR_MEDIAN_MAXABS and A["argmax_agg32_agreement"] >= LR.BAR_AGREE)
    sep = A["median_max_abs_dlogit"] < Cc["median_max_abs_dlogit"] - 1e-4
    if not P1:
        verdict = "NON-COMPARABLE (C does not reproduce l2_repro setting (b))"
    elif P2 and sep:
        verdict = "H-POISON CONFIRMED" + ("; clean fp32 PASSES the registered bar" if P3 else "; clean fp32 still FAILS the bar (cache is not the whole gap)")
    elif not sep:
        verdict = "H-POISON REFUTED (clean fp32 as far from the cache as the poisoned run)"
    else:
        verdict = "INCONCLUSIVE (separated but the cleared rerun D is not bit-equal to A)"
    res["predictions"] = {"P0_B_reproduces_l2repro_a": P0, "P1_C_reproduces_l2repro_b": P1, "P2_D_bit_equal_A": P2, "P3_A_passes_bar": P3, "A_below_C_by_1e-4": bool(sep)}
    res["verdict"] = verdict
    res["trunk_unchanged"] = before == C.state_sha256(model)
    res["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print("ZZ_POS3D_POISON", verdict, json.dumps(res["predictions"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
