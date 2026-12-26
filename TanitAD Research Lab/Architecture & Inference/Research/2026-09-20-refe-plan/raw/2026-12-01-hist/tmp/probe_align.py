import sys, pickle, lzma, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "E:/Projects/TanitAD-artifacts/ttcveto/hist")
import ttc_dump_hist as H
prp = np.load(H.PROPOSALS, allow_pickle=True); tok=[str(t) for t in prp["token"]]
logs={}
for f in H.TABLES:
    for ln in open(f,encoding="utf-8"):
        if ln.strip():
            r=json.loads(ln); logs[r["token"]]=r["log"]
order=sorted(range(len(tok)), key=lambda i: tok[i])[:60]
mine=[i for k,i in enumerate(order) if k%3==0]
rows=[]
for i in mine:
    t=tok[i]; mc=pickle.loads(lzma.decompress(open(Path(H.MC_ROOT)/logs[t]/"unknown"/t/"metric_cache.pkl","rb").read()))
    ob=mc.observation; uq=ob.unique_objects; RL=ob.red_light_token
    d=H.pk_log(logs[t]); ti=d["idx"][t]; T=d["T"][ti]
    trk=d["trk"][ti]; bx=d["box"][ti]
    ego=mc.ego_state
    for k in ob[0].tokens:
        if RL in k or k not in trk: continue
        j=trk.index(k); xyz=bx[j]; c=uq[k].center
        g3=(T[:3,:3]@xyz+T[:3,3])[:2]
        yaw=np.arctan2(T[1,0],T[0,0]); R2=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        g2=R2@xyz[:2]+T[:2,3]
        # offset test: vs ego center
        rows.append((np.hypot(*(g3-[c.x,c.y])), np.hypot(*(g2-[c.x,c.y])), np.hypot(*xyz[:2]), xyz[2], T[2,2], g3-[c.x,c.y], uq[k].tracked_object_type.name))
a=np.array([(r[0],r[1],r[2],r[3],r[4]) for r in rows])
print("n",len(a)); 
for nm,c in (("3D",0),("planar",1)):
    print(nm,"<=.05:",(a[:,c]<=0.05).mean(),"max",a[:,c].max(),"p50",np.median(a[:,c]),"p99",np.percentile(a[:,c],99))
bad=[r for r in rows if r[0]>0.05]
for r in bad[:15]: print("bad3d %.3f planar %.3f range %.1f z %.2f Tzz %.4f diff %s %s"%(r[0],r[1],r[2],r[3],r[4],np.round(r[5],3),r[6]))
print("corr err vs range", np.corrcoef(a[:,0],a[:,2])[0,1], "vs |z|", np.corrcoef(a[:,0],np.abs(a[:,3]))[0,1])
