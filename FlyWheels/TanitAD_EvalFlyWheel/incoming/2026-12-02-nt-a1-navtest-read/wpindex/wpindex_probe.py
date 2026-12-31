"""CPU probe (tiny random config): is the --wp-index path gradient-reachable, with controls that must read EXACTLY 0.0.
Run: PYTHONPATH=<_src/stack> python -I-less wpindex_probe.py
"""
import sys, json
import torch
from tanitad.refs import refc, refc_wp_index as wpi

torch.manual_seed(0)
B, N, S, M, D, H = 3, 5, 8, 4, 16, 2
out = {}


def build(gate, last_layer_nonzero=False, **cfgkw):
    ly = refc.CrossAttnLayer(D, H, 6, 2, cross_agent=True)
    ly.wp_index = wpi.WaypointIndexBias(wpi.WaypointIndexConfig(enable=True, **cfgkw), H)
    with torch.no_grad():
        ly.agent_gate.fill_(gate)
        if last_layer_nonzero:
            ly.wp_index.mlp[-1].weight.normal_(0, 0.1)
    return ly


def run(ly, detach_check=False):
    q = torch.randn(B, N, D)
    kv = torch.randn(B, 7, D)
    cond = torch.randn(B, 6)
    tok = torch.randn(B, M, D)
    pad = torch.zeros(B, M, dtype=torch.bool)
    wp = (torch.rand(B, N, S, 2) * 20).requires_grad_(True)
    pos = (torch.rand(B, M, 2) * 20).requires_grad_(True)
    cfg = ly.wp_index.cfg
    rel, dmin = wpi.build_relation(wp, pos, cfg)
    y = ly(q, kv, cond, tok, pad, (rel, dmin), None, wp)
    y.pow(2).sum().backward()
    g = lambda p: 0.0 if p.grad is None else float(p.grad.abs().sum())
    return {
        "mlp0_w": g(ly.wp_index.mlp[0].weight), "mlp_last_w": g(ly.wp_index.mlp[-1].weight),
        "mlp_last_b": g(ly.wp_index.mlp[-1].bias), "agent_gate": g(ly.agent_gate),
        "d_loss_d_waypoints_via_index": g(wp), "d_loss_d_agent_pos_via_index": g(pos),
    }


# 1. live gate (|g| ~ A1's 0.03), shipped zero-init bias head: last layer gets gradient, first layer exactly 0 (zero out-weights)
out["live_gate_zero_init_head"] = run(build(0.03))
# 2. live gate, head trained away from zero: everything non-zero
out["live_gate_trained_head"] = run(build(0.03, True))
# 3. CONTROL: agent_gate exactly 0 -> the index path must read EXACTLY 0.0
out["CONTROL_gate_zero"] = run(build(0.0, True))
# 4. CONTROL: detach mode -> no gradient into waypoints / agent boxes through the index (head still trains)
out["CONTROL_detach"] = run(build(0.03, True, detach=True))
# param counts
ly = build(0.0)
out["params_per_layer"] = ly.wp_index.n_params()
print(json.dumps(out, indent=1))
