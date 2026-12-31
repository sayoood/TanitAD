import sys, torch
sys.path.insert(0,'/workspace/refe/code')
from model import REFeConfig, VitS16
cfg=REFeConfig.for_backbone("vitl16")
print(cfg.img_h,cfg.img_w,cfg.width,cfg.depth,cfg.heads,cfg.lora_rank, cfg.patch)
bb=VitS16(cfg)
sd=torch.load("/workspace/refe/ckpt/p5c/c1/model_final.pt",map_location="cpu",weights_only=False)["model"]
sub={k[len("backbone."):]:v for k,v in sd.items() if k.startswith("backbone.")}
r=bb.load_state_dict(sub,strict=False)
print("missing",len(r.missing_keys),r.missing_keys[:6],"unexpected",len(r.unexpected_keys),r.unexpected_keys[:4])
ln=[n for n,_ in bb.named_parameters() if 'lora' in n.lower() or n.endswith('.A') or n.endswith('.B')][:6]; print(ln)
bb.eval()
x=torch.rand(1,3,416,1024)
with torch.no_grad(): y=bb(x)
print(y.shape, float(y.std()))
mx=max(float(p.abs().max()) for n,p in bb.named_parameters() if n.endswith('.B')); print("max|B|",mx)
