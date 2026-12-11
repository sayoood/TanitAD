"""MM 2026-12-03 ~07:05Z: PRE-REGISTERED DIAGNOSTIC of Level 2 CTRL-PASS FAILED on the real C1 (F:/l2_run/controls/ctrl_pass_real.json: 10 of 12 models
not bit-identical, cuda, the first 16 sorted pool tokens, 2 steps).

MEASURED before writing this (CPU read of the pool): the 16 fixture tokens are ALL fold 0, from ONE log (2021.05.12.19.36.12_veh-35_02079_02176).
So s0/f0 and red/f0 have an EMPTY mask and never update (trivially equal to their reference), and every model that trained (f1-f4, full, both
arms) mismatched.  The CPU unit tests of ctrl_pass pass.  HYPOTHESIS H-NONDET: cuda non-determinism (SDPA flash / memory-efficient backward,
cuBLAS workspace), not a code difference between the shared pass and the separate runs.

Two processes, real C1 on cuda, the CTRL-PASS code path replicated line for line from l2_controls.py `pass` (lr 5e-5, warmup 50, wd 0.01,
gamma 2.0, batch_plan(16, 8, 2, 0), arms s0 + red), the calib table, TF32 as CTRL-PASS ran it (torch defaults: cudnn on, matmul off):
  --mode asrun   (no CUBLAS_WORKSPACE_CONFIG, deterministic algorithms OFF, exactly as ctrl_pass_real ran)
     D1  trunk determinism: visual ctx of plan[0] computed twice, bit-equal?             (PREREG sec 4: "admissible because the frozen trunk is deterministic")
     D2  scorer determinism: reference_single_run(s0, full) twice, bit-equal?
     D3  CTRL-PASS replica on FIX16-first (the built fixture): must reproduce 10/12 mismatched, s0/f0 + red/f0 equal (identity of the failure)
  --mode det     (launcher sets CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA init; torch.use_deterministic_algorithms(True))
     D4  CTRL-PASS replica on FIX16-first
     D5  CTRL-PASS replica on FIX16-spread (16 tokens over all 5 folds: the first 4/3/3/3/3 rows of folds 0/1/2/3/4 in pool order) - every fold model trains
     D6  deliberate regression l2_fold_leak on FIX16-spread: must be RED
     if D4 raises (an op without a deterministic cuda kernel): D4b/D5b/D6b repeat under SDPA MATH backend with deterministic algorithms still on
COMMITTED BEFORE THE RUN (both outcomes):
  H-NONDET CONFIRMED iff D2 is NOT bit-equal (asrun) AND D3 reproduces the failure AND D4 + D5 PASS (12/12) AND D6 is RED.
     -> Amendment 3 repair (bar unchanged: bit-identical parameters): CTRL-PASS runs under deterministic algorithms; the fold-spanning FIX16-spread
        becomes the binding fixture (FIX16-first is fold-degenerate) and FIX16-first is reported beside it.  D1 is reported as the trunk premise.
  H-NONDET REFUTED iff D2 is bit-equal AND D3 still mismatches: the shared pass and the separate runs compute different things -> a CODE defect,
     next: per-parameter diff after step 1 of one mismatched model.
  If D4/D5 fail under deterministic mode while D2 differs: non-determinism is present but is not the whole difference -> the same per-parameter diff.
usage: ctrl_pass_diag.py --mode {asrun,det} --out <json>      (takes the dev-box GPU lock; run behind cgate 9000)"""
import argparse
import json
import os
import socket
import sys
import time
import traceback

import numpy as np

TIP_REFE = "F:/l2_run/tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/refe"   # the tree the L2 chain ran from
sys.path.insert(0, TIP_REFE)
os.environ.setdefault("REFE_BACKBONE_ROOT", "E:/Projects/TanitAD/data/backbones")
IDX = "E:/Projects/TanitAD-artifacts/level2/build/index_l2/index_l2.csv"
C1 = "F:/safehead_cache/ckpt/C1/model_final.pt"
C1_SHA = "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4"
CALIB = "F:/vdactrk_meta/calib_table_564.json"
HP = dict(lr=5e-5, warmup=50, weight_decay=0.01, gamma=2.0)
LOCK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock"
MARK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.chain_active"
ME = json.dumps({"job": "ctrl-pass-diag", "pid": os.getpid(), "host": socket.gethostname()})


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


def sd_equal(a, b):
    import torch
    return all(torch.equal(a[n], b[n]) for n in b)


def sd_maxdiff(a, b):
    return max(float((a[n].float() - b[n].float()).abs().max()) for n in b)


def fixture(C, T, pool, rows, get_inputs):
    """the CTRL-PASS cmd's arrays, restricted to pool rows `rows` (fixture positions 0..15)."""
    import torch
    rows = np.asarray(rows)
    img, cal = get_inputs(rows)
    Y = pool.label_array()[rows]
    Yarm = {x: T.red_labels(Y, C.RED_SEED)[0] if C.ARMS[x]["red"] else Y for x in ("s0", "red")}
    return {"img": img, "cal": cal, "props": np.ascontiguousarray(pool.props[rows]), "fold": np.ascontiguousarray(pool.fold[rows]), "Yarm": Yarm,
            "rows": rows.tolist(), "folds": pool.fold[rows].tolist()}


def ctrl_pass(C, T, model, fx, device, regress=None):
    """l2_controls.py `pass`, line for line, on fixture `fx`; `regress` as L2Trainer's."""
    import torch
    img, cal, Yarm = fx["img"], fx["cal"], fx["Yarm"]
    tr = T.L2Trainer(model, ("s0", "red"), regress=regress, device=device, **HP)
    plan = T.batch_plan(16, 8, 2, 0)
    props_t, fold_t = torch.from_numpy(fx["props"]), torch.from_numpy(fx["fold"])
    for u in range(2):
        idx = torch.from_numpy(plan[u])
        T.shared_step(model, tr, u, img[idx], None if cal is None else cal[idx], props_t[idx], {k: torch.from_numpy(v)[idx] for k, v in Yarm.items()}, fold_t[idx], device=device, regress=None)
    mism, diff = [], {}
    for k in tr.keys:
        arm, m = k.split("/")
        ref = T.reference_single_run(model, arm, "full" if m == "full" else int(m[1:]), steps=2, plan=plan,
                                     get_inputs=lambda idx: (img[torch.from_numpy(idx)], None if cal is None else cal[torch.from_numpy(idx)]),
                                     Y_arm=Yarm[arm], tok_fold_all=fx["fold"], pool_props=fx["props"], device=device, **HP)
        got = tr.scorers[k].state_dict()
        diff[k] = {"equal": sd_equal(got, ref), "max_abs": sd_maxdiff(got, ref), "n_updates": tr.n_updates[k]}
        if not diff[k]["equal"]:
            mism.append(k)
    return {"pass": not mism, "n_models": len(tr.keys), "n_bit_identical": len(tr.keys) - len(mism), "mismatched_models": mism, "per_model": diff, "regress": regress}


def guarded(res, key, fn):
    try:
        res[key] = fn()
    except Exception as e:  # an op without a deterministic kernel raises here; recorded, not hidden
        res[key] = {"error": f"{type(e).__name__}: {e}"[:600], "trace": traceback.format_exc()[-1500:]}
    print(key, json.dumps({k: v for k, v in res[key].items() if k in ("pass", "n_bit_identical", "mismatched_models", "equal", "max_abs", "error")})[:600], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("asrun", "det"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "det" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise SystemExit("REFUSED: det mode needs CUBLAS_WORKSPACE_CONFIG=:4096:8 in the environment before CUDA initialises")
    if a.mode == "asrun" and os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        raise SystemExit("REFUSED: asrun mode must run as ctrl_pass_real ran, without CUBLAS_WORKSPACE_CONFIG")
    take_lock()
    try:
        return run(a)
    finally:
        release()


def run(a):
    import torch
    import l2_common as C
    import l2_train as T
    t0 = time.time()
    dev = "cuda"
    if a.mode == "det":
        torch.use_deterministic_algorithms(True)
    pool = C.Pool(IDX, verify_sha=True)
    model, _ = C.load_c1(C1, C1_SHA, dev)
    gi = T.make_get_inputs(pool, (model.cfg.img_h, model.cfg.img_w), C.CalibTable(CALIB), "table", 4)
    first = np.arange(16)
    spread = []
    for f, n in zip(range(C.N_FOLDS), (4, 3, 3, 3, 3)):
        spread += [i for i in range(pool.n) if int(pool.fold[i]) == f][:n]
    res = {"tool": "ctrl_pass_diag/1", "mode": a.mode, "evidence": "MEASURED (real C1, real frames, cuda)", "cuda": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "tree": TIP_REFE, "tf32": C.read_tf32(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
           "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
    fx_first = fixture(C, T, pool, first, gi)
    res["fix16_first"] = {"rows": fx_first["rows"], "folds": fx_first["folds"]}
    if a.mode == "asrun":
        plan = T.batch_plan(16, 8, 2, 0)
        idx = torch.from_numpy(plan[0])

        def d1():
            with torch.no_grad():
                c1 = C.trunk_visual_ctx(model, fx_first["img"][idx].to(dev), fx_first["cal"][idx].to(dev)).float().cpu()
                c2 = C.trunk_visual_ctx(model, fx_first["img"][idx].to(dev), fx_first["cal"][idx].to(dev)).float().cpu()
            return {"equal": bool(torch.equal(c1, c2)), "max_abs": float((c1 - c2).abs().max())}

        def d2():
            kw = dict(steps=2, plan=plan, get_inputs=lambda ix: (fx_first["img"][torch.from_numpy(ix)], fx_first["cal"][torch.from_numpy(ix)]),
                      Y_arm=fx_first["Yarm"]["s0"], tok_fold_all=fx_first["fold"], pool_props=fx_first["props"], device=dev, **HP)
            r1 = T.reference_single_run(model, "s0", "full", **kw)
            r2 = T.reference_single_run(model, "s0", "full", **kw)
            return {"equal": sd_equal(r1, r2), "max_abs": sd_maxdiff(r1, r2)}

        guarded(res, "D1_trunk_twice", d1)
        guarded(res, "D2_reference_twice", d2)
        guarded(res, "D3_ctrl_pass_fix16_first", lambda: ctrl_pass(C, T, model, fx_first, dev))
        d3 = res["D3_ctrl_pass_fix16_first"]
        res["D3_reproduces_failure"] = bool(sorted(d3.get("mismatched_models", [])) == sorted(["s0/f1", "s0/f2", "s0/f3", "s0/f4", "s0/full", "red/f1", "red/f2", "red/f3", "red/f4", "red/full"]))
    else:
        fx_spread = fixture(C, T, pool, spread, gi)
        res["fix16_spread"] = {"rows": fx_spread["rows"], "folds": fx_spread["folds"]}
        guarded(res, "D4_det_fix16_first", lambda: ctrl_pass(C, T, model, fx_first, dev))
        guarded(res, "D5_det_fix16_spread", lambda: ctrl_pass(C, T, model, fx_spread, dev))
        guarded(res, "D6_det_spread_regress_fold_leak", lambda: ctrl_pass(C, T, model, fx_spread, dev, regress="l2_fold_leak"))
        if "error" in res["D4_det_fix16_first"]:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel(SDPBackend.MATH):
                guarded(res, "D4b_det_math_fix16_first", lambda: ctrl_pass(C, T, model, fx_first, dev))
                guarded(res, "D5b_det_math_fix16_spread", lambda: ctrl_pass(C, T, model, fx_spread, dev))
                guarded(res, "D6b_det_math_spread_regress_fold_leak", lambda: ctrl_pass(C, T, model, fx_spread, dev, regress="l2_fold_leak"))
    res["elapsed_s"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print("ZZ_CTRL_PASS_DIAG", a.mode, "done", res["elapsed_s"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
