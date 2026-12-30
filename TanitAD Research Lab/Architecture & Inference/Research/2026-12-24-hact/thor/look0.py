import numpy as np, sys, json
W="/home/nvidia/hact/work2/"
def pd(t): return 100*t[...,0]*t[...,1]*(5*t[...,4]+5*t[...,2]+2*t[...,3])/12
sets={"x (earlier)":(np.load(W+"pack2_x.npz"),np.load(W+"free/free_1.npz")),"new, part 0":(np.load("/home/nvidia/hact/open/new/g0/pack.npz"),np.load("/home/nvidia/hact/open/new/g0/free.npz"))}
for n,(P,F) in sets.items():
    T=F["terms"]; s=pd(T.astype(np.float32)); K=pd(P["terms"].astype(np.float32)); r=np.arange(len(s)); top=F["key"].argmax(1); own=s.max(1); pl=K.max(1)
    print(f"\n{n}: scenes {len(s)}; own plans: liked best {s[r,top].mean():.1f}, best {own.mean():.1f}; planner's plans: best {pl.mean():.1f}, mean {K.mean():.1f}; scenes with no plan above 0: own {100*(own<=0).mean():.1f} %, planner {100*(pl<=0).mean():.1f} %, both {100*((own<=0)&(pl<=0)).mean():.1f} %")
    dead=pl<=0; print("   among scenes where the planner has a plan above 90: own liked best %.1f, own best %.1f, planner mean %.1f (n %d)"%(s[r,top][pl>90].mean(),own[pl>90].mean(),K[pl>90].mean(),(pl>90).sum()))
    print("   terms of the plan liked best, %:",{k:round(100*float(T[r,top,i].mean()),1) for i,k in enumerate(("NC","DAC","TTC","C","EP"))}, "| any plan of its own passes NC %.1f, DAC %.1f, TTC %.1f"%tuple(100*(T[...,i].max(1)>=1).mean() for i in (0,1,2)))
    print("   correlation of own best with planner best %.2f"%np.corrcoef(own,pl)[0,1], "command shares", np.round(np.bincount(P["cmd"].astype(int),minlength=4)/len(s),3).tolist())
    for c in range(4):
        m=P["cmd"]==c
        if m.sum(): print("     command",c,"liked best %.1f best %.1f planner best %.1f"%(s[r,top][m].mean(),own[m].mean(),pl[m].mean()),end=";")
    print()
