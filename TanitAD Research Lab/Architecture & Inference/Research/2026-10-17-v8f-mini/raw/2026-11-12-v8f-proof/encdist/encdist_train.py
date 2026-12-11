"""encdist_train.py -- card ADD175 section 3: DINOv3 ViT-L/16 + LoRA (rank 32, q/v, 24 blocks) trained ONLY with the lead-distance loss, one frame per row.

  python -I encdist_train.py --arm E1 --seed 0 --rows out/TRAIN_ROWS.npz --frames-dir D:/.../train_frames --out D:/.../encdist/E1_s0 [--steps 3000]
  python -I encdist_train.py --arm EP --seed 0 ...        EP = E1's recipe with the training labels deranged across clips (clip level, rng 7)
  python -I encdist_train.py --arm E0 --seed 0 ...        B = 0, no training: writes the identity state (so the re-encode path is the same for all arms)
  python -I encdist_train.py --smoke ...                  50 steps of E1: prints s/step and peak memory, the projection against the 8 GPU-h stop (writes smoke_report.json)
  python -I encdist_train.py --selfcheck ...              r1 + r2 on the real encoder (10 steps; lr-0 control; loss weight 0) -> selfcheck_r1r2.json

Saves ONLY the LoRA tensors and the head (lora_head_<arm>_s<seed>.pt) -- never the DINOv3 weights. train_state.pt (LoRA, head, AdamW, step) is the resume point.
The first 10 steps of every trained arm run r1 inline: B non-zero in all 24 blocks and the frozen-weight sha256 unchanged, else the run STOPS.
Batch = 8 clips x 4 rows (clip-grouped so a step reads 8 frame files); the loss is the whole batch's (exact micro-batch accumulation, encdist_core.train_step).
"""
import argparse, json, os, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import numpy as np
import torch
import encdist_core as C

E = C.E
STEPS, BATCH, CPB, LR, WD, WARMUP = 3000, 32, 8, 1e-4, 0.01, 100
BUDGET_H = 8.0


class Stop(Exception):
    pass


def save_final(path, enc, head, arm, seed, steps, extra=None):
    sd = enc.lora_state_dict()
    blob = {"meta": {**sd["meta"], "arm": arm, "seed": seed, "steps": steps, "grid": C.GRID, "frozen_state_sha256": C.frozen_state_sha256(enc.backbone),
                     **(extra or {})},
            "lora": sd["tensors"], "head": {k: v.detach().cpu() for k, v in head.state_dict().items()}}
    torch.save(blob, path)
    return C.sha256_file(path)


def load_lora(enc, path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    enc.load_lora_state_dict({"meta": {k: blob["meta"][k] for k in ("r", "alpha", "targets", "blocks")}, "tensors": blob["lora"]})
    return blob


def r1_inline(enc, sha0):
    nz = C.lora_B_nonzero_by_block(enc)
    ok_b = bool(len(nz) == enc.n_blocks and all(nz.values()))
    ok_sha = C.frozen_state_sha256(enc.backbone) == sha0
    if not (ok_b and ok_sha):
        raise Stop(f"r1 FAIL after 10 steps: B non-zero in {sum(nz.values())}/{enc.n_blocks} blocks, frozen weights bit-identical {ok_sha}: the arm is not trained as declared")
    return {"blocks_with_nonzero_B": int(sum(nz.values())), "frozen_bit_identical": True}


def run_training(enc, head, table, frames, out_dir, *, arm, seed, steps=STEPS, lr=LR, wd=WD, warmup=WARMUP, cpb=CPB, batch=BATCH, loss_weight=1.0,
                 device="cpu", ckpt_every=250, log_every=10, resume=True, r1_at=10, tag=None):
    """The training loop (a pure function of its arguments, runs on CPU with a tiny encoder in the tests). Returns {steps, seconds, step_s, final_sha256, r1}."""
    os.makedirs(out_dir, exist_ok=True)
    tag = tag or f"{arm}_s{seed}"
    rpc = batch // cpb
    opt = C.make_optimizer(enc, head, lr, wd)
    sha0 = C.frozen_state_sha256(enc.backbone)
    start, st_path = 0, f"{out_dir}/train_state.pt"
    if resume and os.path.exists(st_path):
        st = torch.load(st_path, map_location="cpu", weights_only=False)
        enc.load_lora_state_dict(st["lora"]); head.load_state_dict(st["head"]); opt.load_state_dict(st["opt"]); start = int(st["step"])
        print(f"{C.stamp()} resumed {tag} at step {start}", flush=True)
    enc.train()
    log = open(f"{out_dir}/train_log.jsonl", "a", encoding="utf-8")
    t0 = time.time(); times = []; r1 = None
    for step in range(start, steps):
        ts = time.time()
        for g in opt.param_groups:
            g["lr"] = C.lr_at(step, steps, lr, warmup)
        rows = C.sample_batch(table, seed, step, cpb, rpc)
        fr = C.batch_frames(table, rows, frames)
        pres = torch.from_numpy(table.lab_pres[rows]); gap = torch.from_numpy(np.nan_to_num(table.lab_gap[rows], nan=0.0))
        s = C.train_step(enc, head, opt, fr, pres, gap, loss_weight=loss_weight, device=device)
        if device != "cpu" and str(device).startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.time() - ts; times.append(dt)
        if not np.isfinite(s["loss"]):
            raise Stop(f"non-finite loss at step {step}")
        if step + 1 == r1_at and r1 is None:
            r1 = r1_inline(enc, sha0)
        if (step + 1) % log_every == 0 or step == start:
            rec = {"step": step + 1, "lr": opt.param_groups[0]["lr"], **{k: s[k] for k in ("loss", "bce", "huber", "lora_grad_norm")}, "step_s": round(dt, 3),
                   "peak_mb": C.peak_mem_mb(device)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"{C.stamp()} {tag} step {step + 1}/{steps} loss {s['loss']:.4f} bce {s['bce']:.4f} huber {s['huber']:.4f} {dt:.2f}s", flush=True)
        if ckpt_every and (step + 1) % ckpt_every == 0 and step + 1 < steps:
            torch.save({"lora": enc.lora_state_dict(), "head": head.state_dict(), "opt": opt.state_dict(), "step": step + 1}, st_path + ".tmp")
            os.replace(st_path + ".tmp", st_path)
    log.close()
    final = f"{out_dir}/lora_head_{tag}.pt"
    sha = save_final(final, enc, head, arm, seed, steps, {"lr": lr, "wd": wd, "warmup": warmup, "batch": batch, "clips_per_batch": cpb})
    return {"steps": steps, "seconds": round(time.time() - t0, 1), "step_s_median": float(np.median(times)) if times else None, "final": final,
            "final_sha256": sha, "r1_inline": r1, "n_blocks": enc.n_blocks, "trainable": enc.trainable_count()}


def budget_gate(out_root, steps, arms_left, smoke_path):
    """Realised GPU time is checked before each arm with the same stop (card section 8): the budget file accumulates realised seconds; the projection of the remaining
    arms (smoke s/step x steps, plus the re-encodes) must keep the total <= 8 GPU-h."""
    bp = f"{out_root}/gpu_budget.json"
    used = json.load(open(bp))["seconds"] if os.path.exists(bp) else 0.0
    sm = json.load(open(smoke_path)) if os.path.exists(smoke_path) else None
    if sm is None:
        raise Stop(f"no smoke report at {smoke_path}: run --smoke first (the s/step it measures is the projection's source)")
    proj = arms_left * steps * sm["step_s_median"] + sm["reencode_s_projected"]
    if used + proj > BUDGET_H * 3600:
        raise Stop(f"STOP: realised {used / 3600:.2f} h + projected {proj / 3600:.2f} h > {BUDGET_H} GPU-h; report the projection (the PI decides)")
    return {"realised_h": used / 3600, "projected_h": proj / 3600}


def add_realised(out_root, seconds, tag):
    bp = f"{out_root}/gpu_budget.json"
    d = json.load(open(bp)) if os.path.exists(bp) else {"seconds": 0.0, "arms": {}}
    d["seconds"] += seconds; d["arms"][tag] = seconds
    json.dump(d, open(bp, "w"), indent=1)


def build_real(arm, seed, device, rows_path, grad_ckpt):
    enc = C.build_encoder(seed, device)
    if grad_ckpt:
        enc.set_checkpointing(True)
    head = C.make_head(seed).to(device)
    perm_rng = C.DERANGE_RNG if arm == "EP" else None
    table = C.RowTable.from_npz(rows_path, perm_rng)
    return enc, head, table


def smoke(enc, head, table, frames, out_dir, device, steps=50, n_read_rows=5625 + 736, n_arms=3, n_reencodes=4):
    r = run_training(enc, head, table, frames, out_dir, arm="E1", seed=0, steps=steps, device=device, ckpt_every=0, resume=False, r1_at=10, tag="smoke")   # FIX-SMOKE-DEV: the smoke passed no device
    # forward-only seconds per frame (the re-encode's cost), builder-shaped, 32 frames
    rows = C.sample_batch(table, 0, 0, 8, 4); fr = C.batch_frames(table, rows, frames)
    enc.eval()
    t0 = time.time()
    with torch.no_grad():
        E.pooled_builder_shaped(enc, fr.to(device))
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    fwd = (time.time() - t0) / len(rows)
    step_s = r["step_s_median"]
    rep = {"steps_run": steps, "step_s_median": step_s, "peak_mb": C.peak_mem_mb(device), "fwd_s_per_frame": fwd,
           "reencode_s_projected": n_reencodes * n_read_rows * fwd, "train_s_projected": n_arms * STEPS * step_s}
    rep["total_h_projected"] = (rep["reencode_s_projected"] + rep["train_s_projected"]) / 3600
    rep["within_8_gpu_h"] = bool(rep["total_h_projected"] <= BUDGET_H)
    rep["verdict"] = "OK" if rep["within_8_gpu_h"] else f"STOP: projected {rep['total_h_projected']:.2f} GPU-h > {BUDGET_H}; report the projection, the PI decides"
    json.dump(rep, open(f"{out_dir}/smoke_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)
    return rep


def selfcheck(make_encoder, table, frames, out_dir, device, n_blocks):
    import encdist_controls as K
    rows = [C.sample_batch(table, 0, s, 8, 4) for s in range(2)]
    batches = []
    for r in rows:
        batches.append((C.batch_frames(table, r, frames), torch.from_numpy(table.lab_pres[r]), torch.from_numpy(np.nan_to_num(table.lab_gap[r], nan=0.0))))
    res = {"r1": K.r1_check(make_encoder, batches, n_blocks, device=device), "r2": K.r2_check(make_encoder, batches, device=device)}
    json.dump(res, open(f"{out_dir}/selfcheck_r1r2.json", "w"), indent=1)
    print(json.dumps({k: v["PASS"] for k, v in res.items()}), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("E0", "E1", "EP"), default="E1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--arms-left", type=int, default=3, help="arms still to train INCLUDING this one (budget gate)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=250)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    frames = C.SlimFrames(a.frames_dir)
    root = os.path.dirname(a.out.rstrip("/\\"))
    if a.smoke or a.selfcheck:
        enc, head, table = build_real("E1", 0, a.device, a.rows, not a.no_grad_ckpt)
        if a.smoke:
            smoke(enc, head, table, frames, a.out, a.device)
        else:
            selfcheck(lambda s: _mk(s, a), table, frames, a.out, a.device, enc.n_blocks)
        return 0
    enc, head, table = build_real(a.arm, a.seed, a.device, a.rows, not a.no_grad_ckpt)
    tag = f"{a.arm}_s{a.seed}"
    if a.arm == "E0":
        sha = save_final(f"{a.out}/lora_head_{tag}.pt", enc, head, "E0", a.seed, 0)
        print(json.dumps({"arm": "E0", "B_zero": enc.built_levers()["lora_B_zero_at_build"], "sha256": sha}))
        return 0
    g = budget_gate(root, a.steps, a.arms_left, f"{root}/smoke/smoke_report.json")
    print(f"{C.stamp()} budget gate OK {g}", flush=True)
    t0 = time.time()
    res = run_training(enc, head, table, frames, a.out, arm=a.arm, seed=a.seed, steps=a.steps, device=a.device, ckpt_every=a.ckpt_every, resume=a.resume)
    add_realised(root, time.time() - t0, tag)
    res["trainable"] = enc.trainable_count(); res["levers"] = enc.built_levers()
    json.dump(res, open(f"{a.out}/train_result.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("steps", "seconds", "step_s_median", "final_sha256", "r1_inline")}), flush=True)
    return 0


def _mk(seed, a):
    enc = C.build_encoder(seed, a.device)
    if not a.no_grad_ckpt:
        enc.set_checkpointing(True)
    return enc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Stop as e:
        print(f"ZZENCDIST-STOP {e}", flush=True)
        sys.exit(7)
