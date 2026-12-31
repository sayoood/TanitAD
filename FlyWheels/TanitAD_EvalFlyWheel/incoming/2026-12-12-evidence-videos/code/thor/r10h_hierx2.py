#!/usr/bin/env python3
"""r10h_hierx2.py -- MM 4a3d05, 2026-12-21. DIAGNOSTIC export of EVERYTHING R10-H emits per scene, for the evidence reel (PI, 2026-12-21: "I dont see
the trajectory fan in the video, the detected objects and the generated bev map, the emitted tactical and strategic goals ..., the different tactical behaviors").

NOT a sealed read and not a new result: R10-H s0 (EMA 21,837), the sealed navtest roll's exact bridge argv, restricted to the 276 clip scenes, inference
seed 0 only. The plans must equal the sealed roll's plans (checked after). Output keys and decodes: OUTPUT_SPEC.md (2026-12-21, read from code at a2ebcc5f).

Wrapping as r10_s3_tgpseam.py (installed first, unchanged): a forward hook on the model reads, from that one forward's output dict,
  * small outputs into row["diag"]["hx_<key>"] (float lists): g_str, r8_logp_lat3, r8_logp_lon6, tacv6_lat_logits, tacv6_lon_logits, tacv6_goal_logits,
    tacv6_goal_conf, g_tac, goal_point_tac, r10_tgp_b;
  * large outputs into <out>/hx_side/hx_<n>.npz (n = row["diag"]["hx_idx"]): the candidate fan (anchor_traj [149, 8, 2] + scores, masks, tags, sel_idx),
    the 3D box slots and the 2D agent slots (presence sigmoid, class arg-max + its probability, box, yaw), and the BEV map as a uint8 class code
    [1000, 600] = argmax(z - log w) (the head's own prior-corrected decode; w = config.json map_hires.class_weights.weights) + its lift-valid mask.
A missing REQUIRED key or a wrong shape REFUSES.
usage: r10h_hierx2.py <kit dir holding r10_s3_tgpseam.py> <r8ns_bridge_wrap.py> <pkg_code_dir> -- <run_bridge8 argv ...>
"""
from __future__ import annotations

import json
import os
import runpy
import sys

SCHEMA = "r10h_hierx-2"
DIAG_KEYS = {"g_str": 3, "r8_logp_lat3": 3, "r8_logp_lon6": 6, "tacv6_lat_logits": 8, "tacv6_lon_logits": 8, "tacv6_goal_logits": 22,
             "tacv6_goal_conf": 22, "g_tac": 12, "goal_point_tac": 2, "r10_tgp_b": 2}
FAN_REQ = ("anchor_traj", "sel_score_v3", "sel_idx", "r8_cand_src", "r8_kind", "r8_lat3", "r8_lon6", "reach_keep")
FAN_OPT = ("sel_score", "ceil_keep", "r8_emit_keep", "sel_idx_base", "traj_base", "anchor_logits")
SIDE_REQ = FAN_REQ + ("box_presence", "box_cls", "box_box", "box_yaw", "map_code")


def install(RB8, side_dir: str, weights) -> None:
    import numpy as np
    import torch
    B = RB8.B
    inner = B.run_model8
    w_log = torch.log(torch.as_tensor(weights, dtype=torch.float32))
    state = {"n": 0}

    def npf(x):
        return x.detach().float().cpu().numpy()

    def run_model8_h(model, *a, **k):
        store: dict = {}

        def hook(_m, _i, out):
            if not isinstance(out, dict):
                return
            d, f = {}, {}
            for key, n in DIAG_KEYS.items():
                v = out.get(key)
                if v is not None:
                    arr = npf(v).reshape(-1)
                    if arr.size != n:
                        raise RuntimeError(f"[hierx2] {key} has {arr.size} values, not {n}")
                    d[key] = arr
            for key in FAN_REQ + FAN_OPT:
                v = out.get(key)
                if torch.is_tensor(v):
                    f[key] = v.detach().cpu().numpy()
            per = out.get("perception") or {}
            for nm, sl in (("box", per.get("box_slots")), ("agent", out.get("agent_slots"))):
                if isinstance(sl, dict) and sl.get("presence_logit") is not None:
                    f[f"{nm}_presence"] = torch.sigmoid(sl["presence_logit"].detach().float())[0].cpu().numpy()
                    p = torch.softmax(sl["cls_logits"].detach().float()[0], -1)
                    f[f"{nm}_cls"] = p.argmax(-1).to(torch.int16).cpu().numpy()
                    f[f"{nm}_cls_p"] = p.max(-1).values.cpu().numpy()
                    f[f"{nm}_box"] = npf(sl["box"])[0]
                    if sl.get("yaw") is not None:
                        f[f"{nm}_yaw"] = npf(sl["yaw"])[0]
            z = per.get("map_hires_logits")
            if torch.is_tensor(z):
                zz = z.detach().float()[0]
                f["map_code"] = (zz - w_log.to(zz.device)[:, None, None]).argmax(0).to(torch.uint8).cpu().numpy()
            lv = per.get("map_hires_lift_valid")
            if torch.is_tensor(lv):
                f["map_lift_valid"] = lv.detach().cpu().numpy()[0].astype(bool)
            store["d"], store["f"] = d, f

        h = model.register_forward_hook(hook)
        try:
            res = inner(model, *a, **k)
        finally:
            h.remove()
        if "d" not in store:
            raise RuntimeError("[hierx2] the forward hook saw no output dict")
        d, f = store["d"], store["f"]
        miss = [key for key in DIAG_KEYS if key not in d] + [key for key in SIDE_REQ if key not in f]
        if miss:
            raise RuntimeError(f"[hierx2] the forward returned no {miss}")
        n = state["n"]
        state["n"] += 1
        np.savez_compressed(os.path.join(side_dir, f"hx_{n:05d}.npz"), **f)
        res = dict(res)
        diag = dict(res.get("diag") or {})
        for key, v in d.items():
            diag["hx_" + key] = [float(x) for x in v]
        diag["hx_idx"] = n
        res["diag"] = diag
        return res

    B.run_model8 = run_model8_h


def main() -> int:
    argv = sys.argv[1:]
    if len(argv) < 5 or argv[3] != "--":
        sys.exit(__doc__.split("usage: ")[1])
    kit, wrap, code, rest = argv[0], argv[1], argv[2], argv[4:]
    cfg = json.load(open(rest[rest.index("--config") + 1], encoding="utf-8"))
    weights = cfg["map_hires"]["class_weights"]["weights"]
    if len(weights) != 8:
        sys.exit("[hierx2] map class weights are not 8 values")
    sys.path.insert(0, code)
    sys.path.insert(0, kit)
    import run_bridge8 as RB8
    import r10_s3_tgpseam as TS
    TS.install(RB8)
    out = rest[rest.index("--out") + 1]
    side = os.path.join(out, "hx_side")
    os.makedirs(side, exist_ok=True)
    install(RB8, side, weights)
    with open(os.path.join(out, "hierx_record.json"), "w", encoding="utf-8") as fh:
        json.dump({"schema": SCHEMA, "wrapped": wrap, "pkg_code": code, "tgpseam": TS.SCHEMA, "diag_keys": DIAG_KEYS, "side_required": SIDE_REQ,
                   "side_optional": FAN_OPT, "map_weights": weights, "map_decode": "argmax(z - log w)"}, fh, indent=1)
    sys.argv = [wrap, code, "--"] + rest
    runpy.run_path(wrap, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
