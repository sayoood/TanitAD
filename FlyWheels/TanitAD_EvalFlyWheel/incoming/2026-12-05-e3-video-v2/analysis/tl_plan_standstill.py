import numpy as np, json
X=np.load("C:/Users/Admin/e3video_work/pull/E3_R9_pf/dump_s0/refcv6_extras.npz")
v0=X["v0"]; tr=X["nav_true.traj"].astype(np.float64); end=np.linalg.norm(tr[:,-1],axis=1)
st=v0<0.3
o={"n_standstill":int(st.sum()),"plan6s_dist_m_median":float(np.median(end[st])),"p25":float(np.percentile(end[st],25)),"p75":float(np.percentile(end[st],75)),
   "frac_plan6s_gt_10m":float((end[st]>10).mean()),"frac_plan6s_gt_20m":float((end[st]>20).mean())}
# oracle: did the logged ego actually move >10 m in next 6 s? needs gt_future via decisions; use g (ex has none) -> read decisions per clip
import glob
mv=[];vv=[]
for f in sorted(glob.glob("C:/Users/Admin/e3video_work/pull/E3_R9_pf/dump_s0/decisions/ep*.npz")):
    d=np.load(f); g=d["gt_future_ext"]; val=d["gt_future_valid_ext"].min(1)>=1; p=d["pose_last"]
    dist=np.linalg.norm(g[:,-1,:2]-p[:,None,:2].reshape(-1,2),axis=1) if False else np.linalg.norm(g[:,59,:2]-p[:,:2],axis=1)
    mv.append(np.where(val,dist,np.nan)); vv.append(p[:,3])
mv=np.concatenate(mv); vv=np.concatenate(vv)
s2=(vv<0.3)&~np.isnan(mv)
o["standstill_with_valid_6s_gt_n"]=int(s2.sum()); o["gt_moved_gt_10m_frac"]=float((mv[s2]>10).mean()); o["gt_median_dist_6s_m"]=float(np.median(mv[s2]))
print(json.dumps(o,indent=1)); json.dump(o,open("C:/Users/Admin/e3video_work/v2/analysis/tl_plan_standstill.json","w"),indent=1)
