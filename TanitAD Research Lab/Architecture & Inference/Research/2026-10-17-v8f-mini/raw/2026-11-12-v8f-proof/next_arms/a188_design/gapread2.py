"""gapread2.py -- a change reader for (lead gap, ego speed) that is calibrated JOINTLY, tested on real pairs with a known answer, then applied to the imagined response to an acceleration offset. T0, eval-141, CPU.
Reader: ridge from the 2 s state change dz to (dg, dv), out of fold by clip. Gain: the 2x2 matrix of its reading on the true (dg, dv). Calibrated reading = reading x inverse gain, with the gain from OTHER clips (cross-half)."""
import numpy as np, sys
sys.path.insert(0,"F:/TanitAD-scratch/v8proof/wua"); import wua_a1 as A1
Lb=np.load(A1.LAB); names=list(Lb["names"]); gap=Lb["Y"][:,names.index("lead_gap")].astype(float)
z=np.load(sys.argv[1] if len(sys.argv)>1 else "C:/Users/Admin/v8proof_reads_a157/anticopy/A157_C0R0_s0/ext/WUA_RH_s9019.npz",allow_pickle=True)
ci=z["clip_idx"]; t=z["t"]; v=z["v"].astype(float); N=len(v); RK=[str(k) for k in z["roll_keys"]]; R=z["roll"]; ac,at=z["anc_clip"],z["anc_t"]
rng=np.random.default_rng(2); fold=rng.permutation(141)%6
row={(int(a),int(b)):i for i,(a,b) in enumerate(zip(ci,t))}
def ridge(X,Y,lam):
    mu=X.mean(0); sd=X.std(0)+1e-6; A=(X-mu)/sd; ym=Y.mean(0); w=np.linalg.solve(A.T@A+lam*len(A)*np.eye(A.shape[1]),A.T@(Y-ym)); return w/sd[:,None]      # change reader: the offset is dropped on purpose
def lead_ok(i,H):
    g=np.stack([gap[i+k] for k in range(H+1)],1); return np.isfinite(g).all(1)&(np.abs(np.diff(g,axis=1))<3).all(1)
for lev,key,H in (("L1","1|10",10),("L2","2|5",10),("L3","3|3",12)):
    Z=z[lev].astype(np.float64); i=np.where((ci[:-H]==ci[H:])&(t[H:]-t[:-H]==H))[0]; i=i[lead_ok(i,H)]
    Y=np.stack([gap[i+H]-gap[i],v[i+H]-v[i]],1); X=Z[i+H]-Z[i]; c=ci[i]; f=fold[c]
    for lam in (0.01,0.1,1.0):
        W={k:ridge(X[f!=k],Y[f!=k],lam) for k in range(6)}; P=np.zeros_like(Y)
        for k in range(6): P[f==k]=X[f==k]@W[k]
        cl=np.unique(c); XX=np.array([Y[c==q].T@Y[c==q] for q in cl]); XP=np.array([Y[c==q].T@P[c==q] for q in cl])
        half=fold[cl]%2
        def gain(wt,h=None):
            m=wt if h is None else wt*(half==h); return np.linalg.solve(np.tensordot(m,XX,1),np.tensordot(m,XP,1))      # rows: true dg, dv; columns: read dg, dv
        # known-answer test: gain of half A inverts half B
        def known(wt): return [(gain(wt,1-h)@np.linalg.inv(gain(wt,h))) for h in (0,1)]
        one=np.ones(len(cl)); K=known(one)
        # imagined response: (lonp - lonm)/2 per +1 m/s2 over T = H/5 s, per clip, reader of the clip's fold
        D=(R[RK.index("lonp|"+key)].astype(np.float64)-R[RK.index("lonm|"+key)])/2; rd=np.zeros((len(D),2)); fa=fold[ac]
        for k in range(6): rd[fa==k]=D[fa==k]@W[k]
        rc=np.array([[rd[ac==q].sum(0) if (ac==q).any() else np.zeros(2)][0] for q in cl]); nc=np.array([(ac==q).sum() for q in cl])
        est=lambda wt:(wt@rc/(wt@nc))@np.linalg.inv(gain(wt)); e=est(one); bs=[];ks=[]
        for _ in range(1000):
            wt=np.bincount(rng.integers(0,len(cl),len(cl)),minlength=len(cl)).astype(float)
            try: bs.append(est(wt)); ks.append(np.mean(known(wt),0))
            except np.linalg.LinAlgError: pass
        q=lambda a:np.round(np.percentile(a,[2.5,97.5],axis=0),2).T.tolist(); T=H/5; G=gain(one); r2=1-((P-Y)**2).sum(0)/(Y**2).sum(0)
        print(f"{lev} lam {lam} pairs {len(i)} clips {len(cl)} r2(dg,dv) {r2.round(3)} gain gap->gap {G[0,0]:.3f} speed->gap {G[1,0]:.3f} gap->speed {G[0,1]:.3f} speed->speed {G[1,1]:.3f}")
        Km=np.mean(K,0); kq=np.percentile(ks,[2.5,97.5],axis=0); print(f"   KNOWN ANSWER (want 1,0,0,1): gap {Km[0,0]:.2f} [{kq[0,0,0]:.2f},{kq[1,0,0]:.2f}]  speed leaking into gap {Km[1,0]:.2f} [{kq[0,1,0]:.2f},{kq[1,1,0]:.2f}] m per m/s  speed {Km[1,1]:.2f} [{kq[0,1,1]:.2f},{kq[1,1,1]:.2f}]")
        print(f"   IMAGINED response to +1 m/s2 over {T} s: gap {e[0]:.2f} {q(np.array(bs)[:,0])} m (physics {-.5*T*T:.2f}); speed {e[1]:.2f} {q(np.array(bs)[:,1])} m/s (physics {T:.1f})")
