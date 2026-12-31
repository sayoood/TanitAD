"""Remark 5: object boxes raw (p>=0.266) vs shipped post-hoc NMS (box3d r=2.5 m, post-NMS gate 0.2165, p_floor 0.05) vs eval139 GT agents (obstacle.offline B1 join).
Windows: the 8 reel episodes' per-snapshot heads dump (CPU E3 forward). GT range: x in [-5,70], |y|<=25 (declared). T0 open loop. Matching: centre distance <= 2 m, score-ordered greedy one-to-one for recall/FP."""
import sys, json, math, numpy as np
sys.path.insert(0,"C:/Users/Admin/e3video_work/package/code"); sys.path.insert(0,"C:/Users/Admin/e3video_work/work/tree/stack")
import r9v_data as D9, r8v_data as D
from tanitad.eval.detection_nms import centre_nms_keep
from tanitad.models.agent_slots import AGENT_CLASSES
G_RAW=0.266; NMS_R=2.5; NMS_G=0.21648472547531128; PF=0.05
B=D9.R9Bank(load_agents=True)
SCOPES={"range_all":lambda a:(-5<=a[0]<=70 and abs(a[1])<=25),"visible_front":lambda a:(0<=a[0]<=60 and abs(a[1])<=12 and a[5]<0.5)}
SC=sys.argv[1] if len(sys.argv)>1 else "range_all"
EPS={91:"LOW",102:"LOW",0:"MEDIAN",122:"MEDIAN",136:"HIGH",100:"HIGH",60:"TURN",103:"STOP"}
def angdiff(a,b): d=(a-b+math.pi/2)%math.pi-math.pi/2; return abs(d)
res={};cls_conf={}
for ci,role in EPS.items():
    H=np.load(f"C:/Users/Admin/e3video_work/work/heads_r9/ep{ci}/heads_ep{ci:03d}.npz")
    ws=H["ws"].astype(int); p=1/(1+np.exp(-H["perc_box_slots_presence_logit"].astype(np.float64))); b3=H["perc_box_slots_box3d"].astype(np.float64); cl=H["perc_box_slots_cls_logits"]
    acc={k:{"gt":0,"det":0,"nbox_on_det":[],"fp":0,"frames":0,"cerr":[],"serr_l":[],"serr_w":[],"yerr":[],"npred":0,"fp_rate_list":[]} for k in ("raw","nms")}
    for j,w in enumerate(ws):
        ag=B.agents_at(ci,int(w)+D.K)
        if ag is None: continue
        arr,gcls=ag
        gm=[i for i in range(len(arr)) if SCOPES[SC](arr[i])]
        G=arr[gm]; 
        keep_nms=centre_nms_keep(p[j],b3[j][:,:2],NMS_R,PF)
        for nm,sel in (("raw",np.where(p[j]>=G_RAW)[0]),("nms",np.where(keep_nms&(p[j]>=NMS_G))[0])):
            a=acc[nm]; a["frames"]+=1
            # restrict predictions to the GT range too (so FP are comparable)
            sel=[s for s in sel if SCOPES[SC](np.r_[b3[j][s,0],b3[j][s,1],0,0,0,0])]
            a["npred"]+=len(sel); P=b3[j][sel] if len(sel) else np.zeros((0,7)); ps=p[j][sel] if len(sel) else np.zeros(0)
            matched=set(); 
            # count of preds within 2 m of each GT
            for gi_ in range(len(G)):
                a["gt"]+=1
                if len(P)==0: continue
                d=np.hypot(P[:,0]-G[gi_,0],P[:,1]-G[gi_,1]); near=np.where(d<=2.0)[0]
                if len(near):
                    a["det"]+=1; a["nbox_on_det"].append(len(near)); k=near[np.argmin(d[near])]
                    a["cerr"].append(float(d[k])); a["serr_l"].append(abs(P[k,3]-G[gi_,3])/max(G[gi_,3],1e-3)); a["serr_w"].append(abs(P[k,4]-G[gi_,4])/max(G[gi_,4],1e-3))
                    a["yerr"].append(math.degrees(angdiff(P[k,6],G[gi_,2])))
            fp=0
            for s in range(len(P)):
                if len(G)==0 or np.hypot(G[:,0]-P[s,0],G[:,1]-P[s,1]).min()>2.0: fp+=1
            a["fp"]+=fp
            if nm=="raw" and len(G):
                pass
        # class of best raw-matched slot vs GT class (nms only)
        sel=np.where(keep_nms&(p[j]>=NMS_G))[0]
        for s in sel:
            if len(G)==0: continue
            d=np.hypot(G[:,0]-b3[j][s,0],G[:,1]-b3[j][s,1]); k=int(np.argmin(d))
            if d[k]<=2.0:
                key=(gcls[gm[k]],AGENT_CLASSES[int(np.argmax(cl[j][s]))]); cls_conf[key]=cls_conf.get(key,0)+1
    out={}
    for nm,a in acc.items():
        out[nm]={"windows":a["frames"],"gt_objects":a["gt"],"recall_2m":a["det"]/max(1,a["gt"]),"boxes_per_detected_object":float(np.mean(a["nbox_on_det"])) if a["nbox_on_det"] else None,
                 "frac_detected_with_ge2_boxes":float(np.mean(np.array(a["nbox_on_det"])>=2)) if a["nbox_on_det"] else None,
                 "pred_total":a["npred"],"fp_per_frame_(no_GT_within_2m)":a["fp"]/max(1,a["frames"]),"pred_per_frame":a["npred"]/max(1,a["frames"]),
                 "centre_err_m_median":float(np.median(a["cerr"])) if a["cerr"] else None,"length_rel_err_median":float(np.median(a["serr_l"])) if a["serr_l"] else None,"width_rel_err_median":float(np.median(a["serr_w"])) if a["serr_w"] else None,
                 "yaw_err_deg_median":float(np.median(a["yerr"])) if a["yerr"] else None,"yaw_err_deg_p90":float(np.percentile(a["yerr"],90)) if a["yerr"] else None}
    res[f"ep{ci}_{role}"]=out
# pooled
def pool(nm):
    return None
json.dump({"per_episode":res,"class_confusion_gt_vs_pred_nms":{f"{k[0]}->{k[1]}":v for k,v in sorted(cls_conf.items(),key=lambda x:-x[1])}},open("C:/Users/Admin/e3video_work/v2/analysis/box_nms_eval_"+SC+".json","w"),indent=1)
for k,v in res.items():
    print(k); 
    for nm in ("raw","nms"): print("  ",nm,{x:(round(y,3) if isinstance(y,float) else y) for x,y in v[nm].items()})
print(sorted(cls_conf.items(),key=lambda x:-x[1])[:25])
