import os, sys, json
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; sys.dont_write_bytecode = True
import torch
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/a185/b2port/tree_a184/stack")
from tanitad.models import v8f_mini as M
assert "tree_a184" in M.__file__
for arm in ("INT_s0", "INT_s1", "CTLr_s0", "CTLr_s1"):
    p = f"C:/Users/Admin/v8proof_reads_a176/exports/{arm}/ckpt_cfgstripped.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False); cfg = M.V8FMiniConfig(**ck["cfg"])
    m = M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
    r = m.load_state_dict(ck["model"], strict=True)
    print(arm, "strict ok", r, ck["step"], ck["arm"], ck["seed"], cfg.wm_dim)
