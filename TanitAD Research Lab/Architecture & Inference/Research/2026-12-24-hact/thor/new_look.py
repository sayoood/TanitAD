import numpy as np, json
W="/home/nvidia/hact/work2/"
o,t,x=[np.load(W+f"pack2_{s}.npz") for s in ("o","train","x")]
def row(n,f):
    a=f(o); b=np.concatenate([np.atleast_1d(f(t)),np.atleast_1d(f(x))]); return a,b
A={k:o[k] for k in ("log_ok","log_xy","terms","v0","cmd","box_ok","frames","key","ref","fan")}
B={k:np.concatenate([t[k],x[k]]) for k in A}
def d(P):
    ok=P["log_ok"].astype(bool); T=P["terms"]; m=T[...,0]*T[...,1]*(5*T[...,4]+5*T[...,2]+2*T[...,3])/12
    pk=np.where(np.isfinite(P["key"]),P["key"],-1e9).argmax(1); i=np.arange(len(m))
    u=(P["box_ok"][:,:,1] if P["box_ok"].shape[2]==11 else P["box_ok"][:,:,0]).sum(1)
    return {"scenes":len(ok),"path known 4 s":ok[:,7].mean(),"6 s":ok[:,11].mean(),"8 s":ok[:,15].mean(),"best plan":m.max(1).mean(),"planner pick":m[i,pk].mean(),"mean of all plans":m.mean(),"share of scenes where every plan is >= 0.9":(m.min(1)>=.9).mean(),
      "speed 10/50/90 %":np.round(np.quantile(P["v0"],[.1,.5,.9]),2).tolist(),"standing":(P["v0"]<.5).mean(),"command":np.round(np.bincount(P["cmd"].astype(int),minlength=4)/len(ok),3).tolist(),"road users":u.mean(),"frames now":(P["frames"][:,1]>=0).mean(),"later frames":(P["frames"][:,2:]>=0).mean(),"ref m":np.median(P["ref"])}
a,b=d(A),d(B)
for k in a: print(k.ljust(46), a[k] if not isinstance(a[k],float) else round(float(a[k]),4), "|", b[k] if not isinstance(b[k],float) else round(float(b[k]),4))
lt=set(np.concatenate([t["log"],x["log"]]).astype(str)); lo=set(o["log"].astype(str)); print("recordings", len(lo), "of them in the training packs", len(lo&lt))
ds=[set(np.load(W+f"pack2_{s}.npz")["log"].astype(str)) for s in ("d","r1s0")]; print("shared with D / R1:", len(lo&ds[0]), len(lo&ds[1]))
