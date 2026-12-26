"""How many scenes have pictures 1.0 and 1.5 s back, per set. Reading only."""
import json, os, numpy as np
W="/home/nvidia/hact/work2/"; have=set()
for p in ("p1","px"):
    for k,_ in json.load(open(W+p+"/frames.json"))["items"]: have.add((k[0],k[1]))
r1=set()
print("frames p1+px",len(have),"r1",len(r1))
ks={"train":("p1","pack2_train"),"d":("p1","pack2_d"),"x":("px","pack2_x")}
for s,(p,n) in ks.items():
    it=json.load(open(W+p+"/frames.json"))["items"]; z=np.load(W+n+".npz"); fr=z["frames"]; print(s,fr.shape,"frame idx example",fr[0].tolist())
    now=fr[:,1]; ok=now>=0; c=[0,0,0]; h=have|r1
    for i in np.flatnonzero(ok):
        k=it[int(now[i])][0]
        for j,b in enumerate((1,2,3)): c[j]+=(k[0],k[1]-b) in h
    print("   scenes",len(fr),"with present",ok.sum(),"has -0.5/-1.0/-1.5 s: %.3f %.3f %.3f"%tuple(x/ok.sum() for x in c))
