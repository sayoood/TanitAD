"""Read the planner decoder's zero-init gates out of refc checkpoints (CPU, mmap, read-only).

For every decoder layer it prints:
  * bev_wp.gate      -- refcv6 coupling (1): BEV sampled AT the candidate's own waypoints (DD's GridSampleCrossBEVAttention analogue)
  * agent_gate       -- the agent-token cross-attention
  * box_gate         -- refcv9 C8 box-token mix
and a weight-level proxy of each branch's reach into the residual stream:
  |gate| * ||output_proj.W||_F   vs   ||cross.out_proj.W||_F (the un-gated content attention over the trunk tokens).
The proxy is a WEIGHT statistic, not an activation measurement: it says whether a branch CAN move the query, not how much it does.

usage: python gate_read.py <label>=<ckpt.pt> [...] [--json out.json]
"""
from __future__ import annotations

import json
import re
import sys

import torch


def _state_dict(obj):
    if isinstance(obj, dict):
        for k in ("model_ema", "ema", "ema_state_dict", "model", "state_dict", "model_state_dict"):
            v = obj.get(k)
            if isinstance(v, dict) and any(torch.is_tensor(x) for x in v.values()):
                return v, k
        if any(torch.is_tensor(x) for x in obj.values()):
            return obj, "<top>"
    raise SystemExit(f"no state dict found; top keys: {list(obj)[:20] if isinstance(obj, dict) else type(obj)}")


def _fro(t):
    return float(t.float().norm())


def read(path):
    try:
        obj = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception as ex:  # older pickles
        print(f"  [mmap/weights_only load failed: {type(ex).__name__}: {ex}; retrying plain]", flush=True)
        obj = torch.load(path, map_location="cpu", weights_only=False)
    sd, where = _state_dict(obj)
    layers = {}
    pat = re.compile(r"^(.*?)\.(bev_wp\.gate|agent_gate|box_gate)$")
    for k, v in sd.items():
        m = pat.match(k)
        if m:
            layers.setdefault(m.group(1), {})[m.group(2)] = float(v.float().reshape(-1)[0])
    out = []
    for pre in sorted(layers):
        row = {"layer": pre, **layers[pre]}
        for name, key in (("bev_out_fro", f"{pre}.bev_wp.output_proj.weight"),
                          ("bev_val_fro", f"{pre}.bev_wp.value_proj.weight"),
                          ("cross_out_fro", f"{pre}.cross.out_proj.weight"),
                          ("agent_out_fro", f"{pre}.cross_agent.out_proj.weight")):
            if key in sd:
                row[name] = _fro(sd[key])
        if "bev_wp.gate" in row and "bev_out_fro" in row and "cross_out_fro" in row:
            row["bev_reach_ratio"] = abs(row["bev_wp.gate"]) * row["bev_out_fro"] / max(row["cross_out_fro"], 1e-12)
        if "agent_gate" in row and "agent_out_fro" in row and "cross_out_fro" in row:
            row["agent_reach_ratio"] = abs(row["agent_gate"]) * row["agent_out_fro"] / max(row["cross_out_fro"], 1e-12)
        out.append(row)
    n_bev = sum(1 for k in sd if ".bev_wp." in k)
    return {"path": path, "state_dict_key": where, "n_tensors": len(sd), "n_bev_wp_tensors": n_bev, "layers": out}


def main(argv):
    js = None
    if "--json" in argv:
        i = argv.index("--json")
        js = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    res = {}
    for a in argv:
        label, _, path = a.partition("=")
        r = read(path)
        res[label] = r
        print(f"== {label}  ({r['state_dict_key']}, {r['n_tensors']} tensors, {r['n_bev_wp_tensors']} bev_wp tensors)")
        for row in r["layers"]:
            print("   " + "  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if not r["layers"]:
            print("   (no gate parameters found)")
    if js:
        with open(js, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print("wrote", js)


if __name__ == "__main__":
    main(sys.argv[1:])
