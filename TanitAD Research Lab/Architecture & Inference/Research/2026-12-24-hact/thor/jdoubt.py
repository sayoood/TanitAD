"""Beside card H-HACT2-15 (reported, no mark): how well Jf0 knows how far off its strategic places are. usage: jdoubt.py"""
import numpy as np
I="/home/nvidia/hact/work2/infer/Jf0_d.npz"; S=np.load(I); L=np.load("/home/nvidia/hact/work2/lev/lev_d.npz"); assert (S["token"]==L["token"]).all()
e=np.linalg.norm(S["one_say_far_xy"].astype(float)-L["far_xy"],axis=-1); s=S["one_say_far_s"].astype(float); s=np.exp(s) if s.min()<0 else s
print("stated doubt range", float(s.min()), float(s.max()))
for t,h in enumerate((10,15,20,30)):
    ok=L["far_ok"][:,t]; r=lambda x: x.argsort().argsort(); a,b=s[ok,t],e[ok,t]; q=np.quantile(a,[.25,.75])
    print(h,"s: rank agreement of doubt and error %.2f"%np.corrcoef(r(a),r(b))[0,1],"| error where it is surest quarter %.1f m, least sure quarter %.1f m"%(b[a<=q[0]].mean(),b[a>=q[1]].mean()), "| stated mean %.1f, real mean %.1f"%(a.mean(),b.mean()))
