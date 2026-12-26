import sys, numpy as np
sys.path.insert(0,"C:/Users/Admin/e3video_work/package/code")
import r9v_data as D9, r8v_data as D
B=D9.R9Bank(load_agents=True)
ci=136
H=np.load(f"C:/Users/Admin/e3video_work/work/heads_r9/ep{ci:03d}/heads_ep{ci:03d}.npz" if False else f"C:/Users/Admin/e3video_work/work/heads_r9/ep{ci}/heads_ep{ci:03d}.npz")
ws=H["ws"].astype(int); p=1/(1+np.exp(-H["perc_box_slots_presence_logit"].astype(np.float64))); b3=H["perc_box_slots_box3d"].astype(np.float64)
for j in (10,20):
    ag=B.agents_at(ci,int(ws[j])+D.K); arr,c=ag
    print("ws",ws[j],"n gt",len(arr),"p>=.266:",(p[j]>=.266).sum(),"p max",p[j].max())
    print("GT first 8 (cx,cy,yaw,l,w,occ,cz,h):"); print(np.round(arr[:8],1), c[:8])
    s=np.argsort(-p[j])[:8]; print("pred top8 p,box3d:"); print(np.round(np.c_[p[j][s],b3[j][s]],2))
    d=np.hypot(b3[j][s][:,None,0]-arr[None,:,0],b3[j][s][:,None,1]-arr[None,:,1]); print("nearest GT dist for top8 preds",np.round(d.min(1),1))
