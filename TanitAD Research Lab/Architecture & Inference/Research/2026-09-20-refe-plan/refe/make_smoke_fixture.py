"""Build the CPU smoke fixture for vagt_train.py in a SCRATCH dir: a tiny random REFe checkpoint (2 cameras, width 32), a synthetic vdt_frame_index/1 covering the
label-store keys of the chosen logs, and nothing else.  The frames themselves are synthetic (vagt_train --vagt-smoke-synth-frames); no real frame tree is read.

usage: python make_smoke_fixture.py <scratch_dir> [<log-list.txt>]   (log list default: every store log)
prints a JSON {ckpt, ckpt_sha256, frame_index, frame_index_sha256, ctx_dim, test_model_cfg}.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vagt_paths

vagt_paths.ensure_paths()
import torch

import vagt_labels as VL

TINY = {"width": 32, "depth": 2, "heads": 2, "img_h": 32, "img_w": 64, "n_cameras": 2, "cameras": ["CAM_F0", "CAM_L0"], "lora_rank": 4, "reg_heads": 2}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(argv):
    root = Path(argv[0])
    root.mkdir(parents=True, exist_ok=True)
    logs = VL.read_name_list(argv[1]) if len(argv) > 1 else VL.list_logs()
    from model import REFe, REFeConfig
    torch.manual_seed(7)
    cfg = REFeConfig(**{**TINY, "cameras": tuple(TINY["cameras"])})
    m = REFe(cfg)
    ck = root / "tiny.pt"
    torch.save({"model": m.state_dict(), "meta": {}}, ck)
    idx = {"format": "vdt_frame_index/1", "cams": list(TINY["cameras"]),
           "logs": {lg: {t: [f"{lg}/{c}/{t}.jpg" for c in TINY["cameras"]] for t in VL.log_tokens(lg)} for lg in logs if (VL.store_dir() / f"{lg}.npz").exists()}}
    ip = root / "frame_index.json"
    ip.write_text(json.dumps(idx), encoding="utf-8")
    print(json.dumps({"ckpt": str(ck), "ckpt_sha256": sha(ck), "frame_index": str(ip), "frame_index_sha256": sha(ip), "ctx_dim": int(m.scene_proj.out_features), "test_model_cfg": TINY, "index_logs": len(idx["logs"])}))


if __name__ == "__main__":
    main(sys.argv[1:])
