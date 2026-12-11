"""How many optimiser steps until every wp_index LEAF group has a non-zero gradient (the G-LIVE `grad_table` rule: a leaf group is dead
iff none of its tensors ever carried a non-zero gradient). dev box, CPU, smoke width, REAL trainer loss + `--opt dd` AdamW, lr warm-up
as in A1X-C (`--lr 1e-4 --warmup 1000`: step k trains at lr 1e-4 * k/1000). Two starts: warm (agent_gate trained = 0.5) and fresh (0).
Run from <repo>/stack with the tests dir on sys.path."""
import sys, json
sys.path.insert(0, 'tests')
from _p3_rig import *
T = load_trainer()
out = {}
for tag, gate in (("warm_gate_0.5", 0.5), ("fresh_gate_0", None)):
    args, cfg, model = build(T, CORE + F1_F6 + AGENTS + WPI + ["--opt", "dd", "--lr", "1e-4"])
    if gate: open_gates(model, gate)
    opt = T.build_optimizer(model, args)
    b = batch_for(T, cfg)
    nz = {}
    first = {}
    for step in range(1, 9):
        for g in opt.param_groups: g["lr"] = 1e-4 * step / 1000.0
        opt.zero_grad(); model.train(); torch.manual_seed(step)
        T.compute_losses_v3(model, b, "cpu", mode="diffusion")["loss"].backward()
        for n, p in wp_params(model).items():
            leaf = n.rsplit(".", 1)[0]
            if p.grad is not None and bool((p.grad != 0).any()):
                nz[leaf] = nz.get(leaf, 0) + 1; first.setdefault(leaf, step)
        opt.step()
    out[tag] = {"first_nonzero_step_by_leaf_group": first, "nz_steps_by_leaf_group": nz,
                "leaf_groups_never_live_in_8_steps": sorted({n.rsplit('.', 1)[0] for n in wp_params(model)} - set(first))}
print(json.dumps(out, indent=1))
