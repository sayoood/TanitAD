"""Remark 2: how much does the predicted drivable map CHANGE between consecutive 2 Hz snapshots after ego-motion warping? (the visible 'jump')"""
import sys, json, numpy as np
sys.path.insert(0,"C:/Users/Admin/e3video_work/package/code")
import r9v_data as D9, r8v_data as D
B=D9.R9Bank(load_agents=False); out={}
xs=np.arange(100)+0.5; ys=np.arange(60)-29.5
XX,YY=np.meshgrid(xs,ys,indexing="ij"); pts=np.stack([XX.ravel(),YY.ravel()],1)
for ci in (91,102,0,122,136,100,60,103):
    H=np.load(f"C:/Users/Admin/e3video_work/work/heads_r9/ep{ci}/heads_ep{ci:03d}.npz"); T=B.thor_episode(ci); poses=T["poses"]; ws=H["ws"].astype(int)
    ch=H["perc_map_chan_1m"].astype(np.float64)    # [n,5,100,60]
    d_warp=[];d_id=[];ch_frac=[]
    for j in range(len(ws)-1):
        pa,pb=poses[ws[j]],poses[ws[j+1]]
        ps=D.reframe(pts,pb,pa)                   # cells of snapshot j+1 expressed in frame j
        fx,fy=ps[:,0]-0.5,ps[:,1]+30-0.5
        ok=(fx>=0)&(fx<=98.999)&(fy>=0)&(fy<=58.999)
        x0,y0=np.floor(fx[ok]).astype(int),np.floor(fy[ok]).astype(int); ax,ay=fx[ok]-x0,fy[ok]-y0
        g=ch[j,0]; v=g[x0,y0]*(1-ax)*(1-ay)+g[x0+1,y0]*ax*(1-ay)+g[x0,y0+1]*(1-ax)*ay+g[x0+1,y0+1]*ax*ay
        tgt=ch[j+1,0].ravel()[ok]; d_warp.append(np.abs(v-tgt).mean()); ch_frac.append(float((np.abs(v-tgt)>0.5).mean()))
        d_id.append(np.abs(ch[j,0].ravel()[ok]-tgt).mean())   # no warp at all (a frozen map)
    out[ci]={"mean_abs_dDrv_after_warp":float(np.mean(d_warp)),"frac_cells_flip_gt0.5_after_warp":float(np.mean(ch_frac)),"mean_abs_dDrv_if_NOT_warped":float(np.mean(d_id)),"windows":len(d_warp)}
json.dump(out,open("C:/Users/Admin/e3video_work/v2/analysis/map_pop.json","w"),indent=1); print(json.dumps(out,indent=1))
