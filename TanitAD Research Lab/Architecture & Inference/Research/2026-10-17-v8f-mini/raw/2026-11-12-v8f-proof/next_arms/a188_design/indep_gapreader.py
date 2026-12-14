import numpy as np, sys, re
src=open("F:/TanitAD-scratch/v8proof/wua/wua_a1.py").read(); m=re.search(r'^LAB\s*=\s*(.+)$',src,re.M); print(m.group(0)[:200])
sys.path.insert(0,"F:/TanitAD-scratch/v8proof/wua"); import wua_a1 as A1
Lb=np.load(A1.LAB); gap=Lb["Y"][:,list(Lb["names"]).index("lead_gap")].astype(float)
z=np.load("C:/Users/Admin/v8proof_reads_a157/anticopy/A157_C0R0_s0/ext/WUA_RH_s9019.npz",allow_pickle=True)
Z=z["L2"].astype(np.float64); ci=z["clip_idx"]; t=z["t"]; v=z["v"].astype(float); N=len(v); assert len(gap)==N
rng=np.random.default_rng(1); fold=rng.permutation(141)%5; H=10
def oof(y,lam=100.):
    ok=np.isfinite(y); out=np.full(N,np.nan)
    for f in range(5):
        tr=ok&(fold[ci]!=f); te=fold[ci]==f; mu,sd=Z[tr].mean(0),Z[tr].std(0)+1e-6; X=(Z[tr]-mu)/sd; ym=y[tr].mean()
        w=np.linalg.solve(X.T@X+lam*np.eye(X.shape[1]),X.T@(y[tr]-ym)); out[te]=(Z[te]-mu)/sd@w+ym
    return out
rg=oof(gap); rv=oof(v); ok=np.isfinite(gap); print("OOF r2 gap",1-((rg-gap)[ok]**2).sum()/((gap[ok]-gap[ok].mean())**2).sum(),"speed",1-((rv-v)**2).sum()/((v-v.mean())**2).sum())
i=np.where((ci[:-H]==ci[H:])&(t[H:]-t[:-H]==H))[0]; dg,dv=gap[i+H]-gap[i],v[i+H]-v[i]; L=np.isfinite(dg); i,dg,dv=i[L],dg[L],dv[L]; c=ci[i]; y=rg[i+H]-rg[i]; yv=rv[i+H]-rv[i]
def fit(y,X): return np.linalg.lstsq(X,y,rcond=None)[0]
X=np.stack([dg,dv],1); b=fit(y,X); u=np.unique(c); bs=[]
idx={k:np.where(c==k)[0] for k in u}
for _ in range(1000):
    s=np.concatenate([idx[k] for k in rng.choice(u,len(u))]); bs.append(fit(y[s],X[s]))
bs=np.array(bs); p=lambda a:np.round(np.percentile(a,[2.5,97.5]),3)
print("n",len(i),"clips",len(u)); print("gap reader change per m gap",b[0].round(3),p(bs[:,0]),"per m/s speed",b[1].round(3),p(bs[:,1]))
print("A4 gap slope read for a PHYSICAL offset",(b[0]-b[1]).round(3),p(bs[:,0]-bs[:,1]))
print("null (dv permuted)",fit(y,np.stack([dg,rng.permutation(dv)],1)).round(3)); print("speed reader per m gap, per m/s",fit(yv,X).round(3))
for lo,hi in ((1,9),(-9,-1)):
    q=(dv>lo)&(dv<hi)&(abs(dg)<2); print("pairs with dv in",(lo,hi),"|dg|<2: n",q.sum(),"mean dg",dg[q].mean().round(2),"mean gap-reader change",y[q].mean().round(2))
q=(dv>1)&(dg<-1); print("ego speeds up >1 AND gap shrinks >1: n",q.sum(),"true dg",dg[q].mean().round(2),"reader says",y[q].mean().round(2)); q=(dv<-1)&(dg>1); print("ego slows AND gap grows: n",q.sum(),"true",dg[q].mean().round(2),"reader",y[q].mean().round(2))
