"""encdist_controls.py -- card ADD175 section 5, controls as code. Every control has a deliberate-regression form that must read FAIL (tests/test_add175.py).

  i0  the identity: E0's re-encoded fp8 tokens equal the cache's (same device: max abs 0.0; another device: rel-L2 <= tau_device), over >= 200 MID and >= 200 FAR rows
  i1  one changed normalisation constant must break i0 (i1 PASSES when i0 on the mutated route FAILS; a blind i0 makes i1 FAIL)
  r1  reachability: after 10 steps B is non-zero in every block, the frozen weights are bit-identical, a lr-0 control changes nothing (exactly 0.0)
  r2  the loss reaches the encoder: LoRA gradient norm > 0 at step 1, exactly 0.0 at loss weight 0
  d1  disjointness (encdist_clips.d1_check; re-exported here)
"""
import sys, os
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import numpy as np
import torch
import encdist_core as C
from encdist_clips import d1_check  # noqa: F401  (re-export)

E = C.E
TAU_DEVICE = 1e-3
MIN_ROWS_PER_BIN = 200


# ------------------------------------------------------------------------------------------------ i0 / i1
def compare_fp8(mine, ref):
    """mine / ref: float32 or fp8 arrays [n, 160, 1024] (fp8 values already widened). max abs, rel-L2 on float64 norms, fraction of equal values."""
    a = np.asarray(mine, np.float32); b = np.asarray(ref, np.float32)
    if a.shape != b.shape:
        raise ValueError(f"shape {a.shape} vs {b.shape}")
    d = (a.astype(np.float64) - b.astype(np.float64))
    den = float(np.sqrt((b.astype(np.float64) ** 2).sum()))
    return {"n": int(a.shape[0]), "max_abs": float(np.abs(d).max()) if d.size else 0.0, "rel_l2": float(np.sqrt((d ** 2).sum()) / den) if den > 0 else float("inf"),
            "frac_equal": float((a == b).mean()) if a.size else 1.0}


def i0_check(stats_mid, stats_far, same_device, tau=TAU_DEVICE, min_rows=MIN_ROWS_PER_BIN):
    """stats_*: compare_fp8 dicts for the MID / FAR read rows. PASS: >= min_rows in each bin and (same device: max abs exactly 0.0; else rel-L2 <= tau on both)."""
    ok_n = stats_mid["n"] >= min_rows and stats_far["n"] >= min_rows
    if same_device:
        ok = stats_mid["max_abs"] == 0.0 and stats_far["max_abs"] == 0.0
    else:
        ok = stats_mid["rel_l2"] <= tau and stats_far["rel_l2"] <= tau
    return {"MID": stats_mid, "FAR": stats_far, "same_device": bool(same_device), "tau_device": tau, "min_rows_per_bin": min_rows,
            "rows_ok": bool(ok_n), "PASS": bool(ok_n and ok)}


def i1_check(encode_fn, ref_mid, ref_far, same_device, i0_fn=i0_check, mutant_attr="PIXEL_SCALE", mutant_value=256.0):
    """encode_fn() -> (mine_mid, mine_far) fp8 arrays from the CURRENT module constants. Runs i0 clean, then with ONE normalisation constant of the AR-2 module changed
    (default PIXEL_SCALE 255 -> 256), and requires i0 to FAIL on the mutated route. ``i0_fn`` is replaceable so a deliberately BLIND i0 (tau = inf) can be shown to make
    i1 read FAIL. The constant is restored in all cases."""
    def run():
        m, f = encode_fn()
        return i0_fn(compare_fp8(m, ref_mid), compare_fp8(f, ref_far), same_device)
    clean = run()
    old = getattr(E, mutant_attr)
    setattr(E, mutant_attr, mutant_value)
    try:
        mut = run()
    finally:
        setattr(E, mutant_attr, old)
    return {"i0_clean": clean, "i0_mutant": mut, "mutant": f"{mutant_attr}={mutant_value}", "PASS": bool(clean["PASS"] and not mut["PASS"])}


# ------------------------------------------------------------------------------------------------ r1 / r2
def _fresh(make_encoder, seed, device="cpu"):
    enc = make_encoder(seed)
    head = C.make_head(seed, d=enc_d(enc), heads=getattr(enc, "_head_heads", C.HEAD_HEADS)).to(device)
    return enc, head


def enc_d(enc):
    for n, p in enc.named_parameters():
        if "lora_A" in n:
            return int(p.shape[1])
    raise ValueError("no LoRA A matrix")


def _train_n(enc, head, batches, lr, n_steps, loss_weight=1.0, mutate=None, device="cpu", wd=0.01):
    opt = C.make_optimizer(enc, head, lr, wd, mutate=mutate)
    enc.train()
    if mutate == "unfreeze_backbone":
        p0 = next(p for n, p in enc.named_parameters() if "lora_" not in n and p.dim() == 2)
        p0.requires_grad_(True)
        opt.add_param_group({"params": [p0], "lr": lr})
    stats = []
    for s in range(n_steps):
        fr, pres, gap = batches[s % len(batches)]
        stats.append(C.train_step(enc, head, opt, fr, pres, gap, loss_weight=loss_weight, mutate=mutate, device=device))
    return stats


def r1_check(make_encoder, batches, n_blocks, seed=0, n_steps=10, lr=1e-4, lr0_value=0.0, mutate=None, device="cpu"):
    """Card section 5 r1. (a) after ``n_steps`` of E1_s0 the LoRA B matrices of ALL ``n_blocks`` blocks are non-zero; (b) the frozen backbone weights are bit-identical
    (sha256 of the state dict minus the LoRA keys, before and after); (c) a control with lr 0 reads EXACTLY 0.0 maximum change over every LoRA tensor.
    mutate: 'optimizer_without_lora' (B never moves), 'unfreeze_backbone' (a frozen weight trains), 'frozen_B' (B has no grad). lr0_value is the lr of control (c):
    a mutant passes 1e-3 there and must read non-zero."""
    enc, head = _fresh(make_encoder, seed, device)
    if mutate == "frozen_B":
        for n, p in C.lora_named(enc).items():
            if "lora_B" in n:
                p.requires_grad_(False)
    sha0 = C.frozen_state_sha256(enc.backbone)
    _train_n(enc, head, batches, lr, n_steps, mutate=mutate, device=device)
    nz = C.lora_B_nonzero_by_block(enc)
    all_nonzero = bool(len(nz) == n_blocks and all(nz.values()))
    sha1 = C.frozen_state_sha256(enc.backbone)
    enc0, head0 = _fresh(make_encoder, seed, device)
    snap = C.lora_snapshot(enc0)
    _train_n(enc0, head0, batches, lr0_value, 3, device=device)
    change0 = C.lora_max_abs_change(enc0, snap)
    return {"blocks_with_nonzero_B": int(sum(nz.values())), "n_blocks_expected": int(n_blocks), "all_blocks_nonzero_B": all_nonzero,
            "frozen_sha_before": sha0, "frozen_sha_after": sha1, "frozen_bit_identical": bool(sha0 == sha1), "lr0_max_abs_change": change0,
            "lr0_exact_zero": bool(change0 == 0.0), "mutate": mutate, "PASS": bool(all_nonzero and sha0 == sha1 and change0 == 0.0)}


def r2_check(make_encoder, batches, seed=0, mutate=None, device="cpu"):
    """Card section 5 r2: LoRA gradient norm > 0 at step 1; exactly 0.0 when the distance loss weight is 0.
    mutate: 'detach' (the head is fed detached tokens: grad 0 at weight 1), 'weight_ignored' (weight 0 is not applied: grad > 0 at weight 0)."""
    out = {}
    for tag, w in (("weight1", 1.0), ("weight0", 0.0)):
        enc, head = _fresh(make_encoder, seed, device)
        opt = C.make_optimizer(enc, head, 1e-4)
        enc.train()
        fr, pres, gap = batches[0]
        s = C.train_step(enc, head, opt, fr, pres, gap, loss_weight=w, mutate=mutate, device=device)
        out[tag] = s["lora_grad_norm"]
    g1, g0 = out["weight1"], out["weight0"]
    return {"grad_norm_weight1": g1, "grad_norm_weight0": g0, "mutate": mutate,
            "PASS": bool(g1 is not None and g1 > 0.0 and g0 is not None and g0 == 0.0)}
