"""s3_c2.py -- C2 build check: each of the 8 checkpoints loads into the reader build exactly as the executor's cmd_run does (v8f_t1_eval.py:505-511:
torch.load(map_location=cpu, weights_only=False); M.V8FMiniConfig(**ck['cfg']); M.V8FMini(cfg, M.P10Prior(zeros(8), ones(8), zeros(2*K30))); load_state_dict(ck['model'])),
with strict=False so the missing / unexpected key lists are RECORDED (the executor's strict load would raise on either).  usage: python -I s3_c2.py"""
import hashlib, json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
TREE = "F:/TanitAD-scratch/rollhist/read/tree"
sys.path.insert(0, TREE + "/stack"); sys.path.insert(0, TREE + "/taniteval")
import torch
from tanitad.models import v8f_mini as M
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
rows = {}
for arm in ("RH", "RL", "RK", "RA"):
    for k in (0, 1):
        p = f"F:/TanitAD-scratch/rollhist/read/ckpts/{arm}_s{k}/ckpt_last.pt"
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = M.V8FMiniConfig(**ck["cfg"])
        model = M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
        r = model.load_state_dict(ck["model"], strict=False)
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        rows[f"{arm}_s{k}"] = {"path": p, "bytes": os.path.getsize(p), "sha256": h, "kin_mode": cfg.kin_mode, "n_state_keys": len(ck["model"]), "n_model_keys": len(model.state_dict()),
                               "missing": list(r.missing_keys), "unexpected": list(r.unexpected_keys), "pass": bool(not r.missing_keys and not r.unexpected_keys and cfg.kin_mode == "yaw")}
        print(arm, k, rows[f"{arm}_s{k}"]["pass"], len(r.missing_keys), len(r.unexpected_keys), flush=True)
json.dump({"mirrors": "v8f_t1_eval.py cmd_run lines 505-511, strict=False to record the lists", "all_pass": all(v["pass"] for v in rows.values()), "arms": rows}, open(HERE + "/C2_BUILD.json", "w"), indent=1)
print("all_pass", all(v["pass"] for v in rows.values()))
