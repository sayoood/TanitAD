"""Remark 1: SAM3 v3 GT map coverage per range band (cart_frac ch8 = 'not seen'), per clip, train sample vs eval139. Label-source property, tier-agnostic."""
import numpy as np, glob, json, sys, os
BANDS=[(0,10),(10,20),(20,40),(40,60),(60,100)]
def frames_cov(path):
    z=np.load(path,allow_pickle=True)
    cf=z["cart_frac"]                     # [T,9,200,120]
    seen=(cf[:,8]<128)                    # [T,200,120] bool, x=row*0.5, y=-30+col*0.5
    T_=z["T_world_rig"]
    out={}
    corr=slice(44,76)                      # |y|<=8 m
    for nm,cs in (("all30",slice(0,120)),("corr8",corr)):
        out[nm]=np.stack([seen[:,int(a*2):int(b*2),cs].mean((1,2)) for a,b in BANDS],1)   # [T,5]
    # per-frame road-class presence: 'drivable' frac in corridor per band (what is labelled drivable)
    drv=(cf[:,1]>=128)
    out["drv_corr8"]=np.stack([drv[:,int(a*2):int(b*2),corr].mean((1,2)) for a,b in BANDS],1)
    # end of contiguous coverage (corridor, row seen-frac>=0.5, from x=0)
    rowfrac=seen[:,:,corr].mean(2)         # [T,200]
    ok=rowfrac>=0.5
    end=np.zeros(len(ok))
    for t in range(len(ok)):
        nz=np.where(~ok[t])[0]; end[t]=(nz[0] if len(nz) else 200)*0.5
    out["end_m"]=end
    # ego path ahead (m): cumulative distance from t to clip end
    pos=T_[:,:2,3]; step=np.r_[np.linalg.norm(np.diff(pos,axis=0),axis=1),0]
    ahead=np.cumsum(step[::-1])[::-1]-step
    out["path_ahead_m"]=ahead
    out["speed"]=np.r_[step[:-1]/0.1,step[-2]/0.1] if len(step)>1 else step
    return out
def run(files,label):
    rows=[];per_clip=[]
    for f in files:
        r=frames_cov(f); r["clip"]=os.path.basename(f).split(".")[0]; rows.append(r)
    return rows
res={}
sets={"eval139":sorted(glob.glob("E:/refcv6_eval_kit/data/sam3_gt_v3_eval/*.npz")),"train_sample":sorted(glob.glob("C:/Users/Admin/e3video_work/v2/raw/sam3_train/*.npz"))}
store={}
for nm,fs in sets.items():
    R=run(fs,nm); store[nm]=R
    cat=lambda k:np.concatenate([r[k] for r in R])
    all30,corr8,end,ahead,spd=cat("all30"),cat("corr8"),cat("end_m"),cat("path_ahead_m"),cat("speed")
    d={"clips":len(R),"frames":int(len(end)),
       "seen_frac_all30_by_band":{f"{a}-{b}":float(all30[:,i].mean()) for i,(a,b) in enumerate(BANDS)},
       "seen_frac_corr8_by_band":{f"{a}-{b}":float(corr8[:,i].mean()) for i,(a,b) in enumerate(BANDS)},
       "frames_corr8_band_seen_lt_0.5":{f"{a}-{b}":float((corr8[:,i]<0.5).mean()) for i,(a,b) in enumerate(BANDS)},
       "frac_frames_coverage_ends_before_20m":float((end<20).mean()),"frac_frames_coverage_ends_before_40m":float((end<40).mean()),
       "frac_frames_coverage_ends_before_60m":float((end<60).mean()),"end_m_percentiles_5_25_50_75_95":[float(x) for x in np.percentile(end,[5,25,50,75,95])],
       "clips_with_any_frame_end_lt20":int(sum(1 for r in R if (r["end_m"]<20).any())),
       "clips_median_end_lt40":int(sum(1 for r in R if np.median(r["end_m"])<40)),
       "corr_end_vs_path_ahead":float(np.corrcoef(end,np.minimum(ahead,100))[0,1]),
       "mean_end_m_when_path_ahead<40":float(end[ahead<40].mean()) if (ahead<40).any() else None,
       "mean_end_m_when_path_ahead>=100":float(end[ahead>=100].mean()) if (ahead>=100).any() else None,
       "frac_end_lt20_when_path_ahead<20":float((end[ahead<20]<20).mean()) if (ahead<20).any() else None,
       "frac_end_lt20_when_path_ahead>=60":float((end[ahead>=60]<20).mean()) if (ahead>=60).any() else None,
       "frac_end_lt40_when_path_ahead>=100":float((end[ahead>=100]<40).mean()) if (ahead>=100).any() else None,
       "frac_end_lt20_standstill(speed<0.5)":float((end[spd<0.5]<20).mean()) if (spd<0.5).any() else None,"n_standstill_frames":int((spd<0.5).sum())}
    res[nm]=d
    # per-clip table
    pc=[{"clip":r["clip"],"frames":len(r["end_m"]),"median_end_m":float(np.median(r["end_m"])),"frac_end_lt20":float((r["end_m"]<20).mean()),"frac_end_lt40":float((r["end_m"]<40).mean()),
         "seen_corr8":[round(float(x),3) for x in r["corr8"].mean(0)]} for r in R]
    json.dump(pc,open(f"C:/Users/Admin/e3video_work/v2/analysis/map_coverage_perclip_{nm}.json","w"))
    np.savez_compressed(f"C:/Users/Admin/e3video_work/v2/analysis/map_cov_frames_{nm}.npz",end=end,ahead=ahead,speed=spd,corr8=corr8,all30=all30)
json.dump(res,open("C:/Users/Admin/e3video_work/v2/analysis/map_coverage.json","w"),indent=1); print(json.dumps(res,indent=1))
