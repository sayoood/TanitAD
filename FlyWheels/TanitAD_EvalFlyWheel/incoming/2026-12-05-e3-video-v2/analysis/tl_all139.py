"""Remark 6: lon-decision confusion at light/stop windows over all eval139 windows (E3 K2DC02 EMA 73280, Thor GPU seed0 dump, nav_true, T0 open loop)."""
import re, json, numpy as np
X = np.load("C:/Users/Admin/e3video_work/pull/E3_R9_pf/dump_s0/refcv6_extras.npz")
src = open("C:/Users/Admin/e3video_work/work/vocab_v7_f086.py", encoding="utf-8").read()
blk = src.split("TACTICAL_GOAL_TOKENS_V7: tuple[str, ...] = (", 1)[1].split("\n)", 1)[0]
G = tuple(re.findall(r'"([A-Z_]+)"', blk)); gi = {g: i for i, g in enumerate(G)}
LON = ("FOLLOW","CRUISE","YIELD_MERGE","BRAKE_TO","CREEP","HOLD","ADAPT_SPEED_FOR_CURVE","ACCELERATE")
sig = lambda z: 1/(1+np.exp(-z))
N = len(X["ws"]); out = {}
lon = X["lon_v7"].astype(int); v0 = X["v0"]
P = X["nav_true.tacv6_lon_logits"].astype(np.float64); P = np.exp(P-P.max(1,keepdims=True)); P/=P.sum(1,keepdims=True)
pred = P.argmax(1)
gs = sig(X["nav_true.tacv6_goal_logits"].astype(np.float64))
y, w = X["tac_goal_y"], X["tac_goal_w"]
def lab(g): return (y[:,gi[g]]>0.5)&(w[:,gi[g]]>0)
red,grn,yel,tl,stop = (lab("TRAFFIC_LIGHT_REACT_RED"),lab("TRAFFIC_LIGHT_REACT_GREEN"),lab("TRAFFIC_LIGHT_REACT_YELLOW"),lab("TRAFFIC_LIGHT_REACT"),lab("STOP_POINT"))
anyl = red|grn|yel|tl
labelled = w.sum(1)>0
def conf(mask,name):
    m = mask&(lon>=0)
    r = {"n": int(m.sum()), "gt_lon": {}, "pred_lon": {}}
    for k in range(8):
        a=int(((lon==k)&m).sum()); b=int(((pred==k)&m).sum())
        if a: r["gt_lon"][LON[k]]=a
        if b: r["pred_lon"][LON[k]]=b
    r["gt_brake_hold_creep_n"]=int((m&np.isin(lon,[3,4,5])).sum())
    r["recall_brake_or_hold_or_creep_as_same"]=None
    mm = m&np.isin(lon,[3,4,5])
    r["pred_on_those"]={LON[k]:int(((pred==k)&mm).sum()) for k in range(8) if ((pred==k)&mm).sum()}
    out[name]=r
print("windows",N,"clips",len(set(X["clip_index"].tolist())),"with-any-lon-label",int((lon>=0).sum()),"with-goal-label",int(labelled.sum()))
for nm,m in [("GT_TL_RED",red),("GT_TL_GREEN",grn),("GT_TL_YELLOW",yel),("GT_TL_generic",tl),("GT_any_TL",anyl),("GT_STOP_POINT",stop),("GT_lon_BRAKE_HOLD_CREEP",np.isin(lon,[3,4,5])),("GT_lon_HOLD",lon==5)]:
    conf(m,nm)
# standstill
st = v0<0.3
out["standstill_windows"]={"n":int(st.sum()),"with_lon_label":int((st&(lon>=0)).sum()),
 "pred_ACCEL_frac":float((pred[st]==7).mean()),"pred_HOLD_frac":float((pred[st]==5).mean()),
 "pred_dist":{LON[k]:int((pred[st]==k).sum()) for k in range(8)},
 "gt_dist":{LON[k]:int(((lon==k)&st).sum()) for k in range(8)}}
for thr in (0.5,):
    m = st&(gs[:,gi["TRAFFIC_LIGHT_REACT_RED"]]>thr)
    out[f"standstill_and_modelTLRED>{thr}"]={"n":int(m.sum()),"ACCELERATE_frac":float((pred[m]==7).mean()) if m.sum() else None,
      "ACCEL_n":int((pred[m]==7).sum()),"HOLD_n":int((pred[m]==5).sum()),"clips":len(set(X['clip_index'][m].tolist()))}
    m2 = m&(lon>=0)
    out[f"standstill_modelTLRED>{thr}_with_GT_lon"]={"n":int(m2.sum()),"gt":{LON[k]:int((lon[m2]==k).sum()) for k in range(8) if (lon[m2]==k).sum()},"pred_ACCEL":int((pred[m2]==7).sum())}
# ACCEL at standstill with ANY GT label, and vs GT lon
m = st&(lon>=0); out["standstill_labelled_lon"]={"n":int(m.sum()),"gt":{LON[k]:int((lon[m]==k).sum()) for k in range(8) if (lon[m]==k).sum()},"pred_ACCEL":int((pred[m]==7).sum())}
# does model TL_RED sigmoid relate to GT red? AUROC-like
from itertools import product
def auc(s,p):
    o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(len(s)); n1=p.sum(); n0=len(p)-n1
    return float((r[p].sum()-n1*(n1-1)/2)/(n1*n0)) if n1 and n0 else None
for g in ("TRAFFIC_LIGHT_REACT_RED","TRAFFIC_LIGHT_REACT_GREEN","STOP_POINT"):
    vm = w[:,gi[g]]>0
    out["goal_auc_"+g]={"n_labelled":int(vm.sum()),"n_pos":int(((y[:,gi[g]]>0.5)&vm).sum()),"auc":auc(gs[vm,gi[g]],(y[vm,gi[g]]>0.5))}
# ADE-free ego-speed shortcut: P(ACCEL) vs v0 and TL_RED sigmoid (Spearman-ish via corr of ranks)
def sp(a,b):
    ra=np.argsort(np.argsort(a)); rb=np.argsort(np.argsort(b)); return float(np.corrcoef(ra,rb)[0,1])
out["spearman_pACCEL_vs_v0"]=sp(P[:,7],v0); out["spearman_pACCEL_vs_modelTLRED"]=sp(P[:,7],gs[:,gi["TRAFFIC_LIGHT_REACT_RED"]])
out["spearman_pHOLD_vs_v0"]=sp(P[:,5],v0)
# ACCEL pred at all v0 bins
bins=[0,0.3,2,5,10,20,100]
out["pred_ACCEL_by_v0_bin"]={f"{bins[i]}-{bins[i+1]}":{"n":int(((v0>=bins[i])&(v0<bins[i+1])).sum()),"accel":float((pred[(v0>=bins[i])&(v0<bins[i+1])]==7).mean())} for i in range(len(bins)-1) if ((v0>=bins[i])&(v0<bins[i+1])).sum()}
# GT lon classes at standstill vs gt overall
out["gt_lon_class_counts_all"]={LON[k]:int((lon==k).sum()) for k in range(8)}
json.dump(out,open("C:/Users/Admin/e3video_work/v2/analysis/tl_all139.json","w"),indent=1)
print(json.dumps(out,indent=1))
