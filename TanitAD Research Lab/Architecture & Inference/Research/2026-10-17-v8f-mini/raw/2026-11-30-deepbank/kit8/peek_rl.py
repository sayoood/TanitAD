import torch, json, sys
c = torch.load("F:/TanitAD-scratch/rollhist/read/ckpts/RL_s0/ckpt_last.pt", map_location="cpu", weights_only=False)
print(type(c), list(c.keys())[:40] if isinstance(c, dict) else "")
def find(o, path="", depth=0):
    if depth>4: return
    if isinstance(o, dict):
        for k,v in o.items():
            p=f"{path}/{k}"
            if "dagger" in str(k).lower() or "commit" in str(k).lower() or "sha" in str(k).lower() or "argv" in str(k).lower():
                s=str(v)
                print(p, "=", s[:1500])
            else: find(v,p,depth+1)
find(c)
