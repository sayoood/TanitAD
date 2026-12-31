"""Remark 1 (second pass): contiguous-from-5m 'far end' definition (near-field hood gap does not count), reasons table."""
import numpy as np, glob, json, os
corr=slice(44,76)
res={}
sets={"eval139":sorted(glob.glob("E:/refcv6_eval_kit/data/sam3_gt_v3_eval/*.npz")),"train_sample":sorted(glob.glob("C:/Users/Admin/e3video_work/v2/raw/sam3_train/*.npz"))}
for nm,fs in sets.items():
    E=[];A=[];S=[];TT=[];N=[];P=[];FR=[];CL=[];STEP=[]
    for f in fs:
        z=np.load(f,allow_pickle=True); cf=z["cart_frac"]; seen=cf[:,8]<128; T_=z["T_world_rig"]
        rows=seen[:,:,corr].mean(2)                      # [T,200]
        step10=rows.reshape(len(rows),20,10).mean(2)       # 10 m steps [T,20] -> x 0..100 step 5 m? rows are 0.5 m -> 10 rows=5 m
        step10=np.stack([rows[:,i*20:(i+1)*20].mean(1) for i in range(10)],1)   # 10 m steps [T,10]
        okk=step10>=0.5
        # contiguous from the 2nd step of the first 10 m? use steps: end = highest k such that all steps 1..k (10-20 m onward) ok ; step 0 (0-10) ignored for the hood gap
        end=np.zeros(len(okk))
        for t in range(len(okk)):
            e=0
            for k in range(10):
                if okk[t,k] or (k==0): e=(k+1)*10
                else: break
            end[t]=e if okk[t,0] or e>10 else (e if okk[t,0] else 0)
        # simpler: far_end = last step ok
        far=np.array([ (np.where(o)[0].max()+1)*10 if o.any() else 0 for o in okk])
        pos=T_[:,:2,3]; st=np.r_[np.linalg.norm(np.diff(pos,axis=0),axis=1),0]; ahead=np.cumsum(st[::-1])[::-1]-st
        spd=np.r_[st[:-1]/0.1,st[-2]/0.1]
        # path curvature over next 20 m: heading change between now and the point ~20 m ahead
        yaw=np.arctan2(T_[:,1,0],T_[:,0,0]); cum=np.cumsum(st)-st
        dyaw=np.zeros(len(st))
        for t in range(len(st)):
            j=np.searchsorted(cum,cum[t]+20); j=min(j,len(st)-1); dyaw[t]=abs(np.degrees(np.angle(np.exp(1j*(yaw[j]-yaw[t])))))
        E.append(end);A.append(ahead);S.append(spd);P.append(far);STEP.append(step10);TT.append(np.arange(len(end))/len(end));N.append(np.full(len(end),len(end)));CL+= [os.path.basename(f)[:12]]*len(end);FR.append(dyaw)
    end=np.concatenate(E);ahead=np.concatenate(A);spd=np.concatenate(S);far=np.concatenate(P);step=np.concatenate(STEP);dyaw=np.concatenate(FR)
    d={"frames":int(len(far)),"clips":len(fs),
       "frac_frames_far_end_lt20":float((far<20).mean()),"frac_frames_far_end_lt40":float((far<40).mean()),"frac_frames_far_end_lt60":float((far<60).mean()),
       "frac_frames_far_end_eq100":float((far>=100).mean()),
       "far_end_hist":{str(k):float((far==k).mean()) for k in (0,10,20,30,40,50,60,70,80,90,100)} if False else {str(k):float((far==k).mean()) for k in (0,10,20,30,40,50,60,70,80,90,100)},
       "seen_corr8_by_10m_step_mean":[round(float(x),3) for x in step.mean(0)],
       "frac_frames_step_seen_ge_0.5":[round(float((step[:,k]>=0.5).mean()),3) for k in range(10)],
       "reasons_among_far_end_lt40":{
           "n":int((far<40).sum()),
           "path_ahead_lt40m_frac":float((ahead[far<40]<40).mean()),
           "standstill_frac":float((spd[far<40]<0.5).mean()),
           "turn_dyaw_gt30deg_next20m_frac":float((dyaw[far<40]>30).mean()),
           "none_of_the_above_frac":float(((ahead[far<40]>=40)&(spd[far<40]>=0.5)&(dyaw[far<40]<=30)).mean())},
       "base_rates":{"path_ahead_lt40m":float((ahead<40).mean()),"standstill":float((spd<0.5).mean()),"turn_gt30":float((dyaw>30).mean())},
       "far_end_lt40_rate_by_group":{"path_ahead_lt40":float((far[ahead<40]<40).mean()),"path_ahead_ge40":float((far[ahead>=40]<40).mean()),
            "standstill":float((far[spd<0.5]<40).mean()),"moving":float((far[spd>=0.5]<40).mean()),
            "turn_gt30":float((far[dyaw>30]<40).mean()),"straight":float((far[dyaw<=30]<40).mean())},
       "far_end_lt20_rate_by_group":{"path_ahead_lt40":float((far[ahead<40]<20).mean()),"path_ahead_ge40":float((far[ahead>=40]<20).mean()),
            "standstill":float((far[spd<0.5]<20).mean()),"moving":float((far[spd>=0.5]<20).mean()),
            "turn_gt30":float((far[dyaw>30]<20).mean()),"straight":float((far[dyaw<=30]<20).mean())}}
    res[nm]=d
    np.savez_compressed(f"C:/Users/Admin/e3video_work/v2/analysis/map_cov2_{nm}.npz",far=far,ahead=ahead,speed=spd,dyaw=dyaw,step=step,clip=np.array(CL))
json.dump(res,open("C:/Users/Admin/e3video_work/v2/analysis/map_coverage2.json","w"),indent=1); print(json.dumps(res,indent=1))
