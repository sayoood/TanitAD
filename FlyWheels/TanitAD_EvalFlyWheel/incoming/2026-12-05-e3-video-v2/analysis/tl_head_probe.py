import numpy as np, json, re, gzip
sig=lambda z:1/(1+np.exp(-z))
X=np.load("C:/Users/Admin/e3video_work/pull/E3_R9_pf/dump_s0/refcv6_extras.npz")
src=open("C:/Users/Admin/e3video_work/work/vocab_v7_f086.py",encoding="utf-8").read()
blk=src.split("TACTICAL_GOAL_TOKENS_V7: tuple[str, ...] = (",1)[1].split("\n)",1)[0]
G=tuple(re.findall(r'"([A-Z_]+)"',blk)); gi={g:i for i,g in enumerate(G)}
P=X["nav_true.tacv6_lon_logits"].astype(np.float64); P=np.exp(P-P.max(1,keepdims=True)); P/=P.sum(1,keepdims=True)
lon=X["lon_v7"].astype(int); v0=X["v0"]; red=sig(X["nav_true.tacv6_goal_logits"][:,gi["TRAFFIC_LIGHT_REACT_RED"]].astype(np.float64))
def auc(s,p):
    o=np.argsort(s); r=np.empty(len(s)); r[o]=np.arange(len(s)); n1=p.sum(); n0=len(p)-n1
    return float((r[p].sum()-n1*(n1-1)/2)/(n1*n0)) if n1 and n0 else None
def sp(a,b):
    return float(np.corrcoef(np.argsort(np.argsort(a)),np.argsort(np.argsort(b)))[0,1])
st=v0<0.3; out={}
m=st&np.isin(lon,[5,7])
out["standstill_HOLD_vs_ACCEL_labelled_n"]={"HOLD":int((m&(lon==5)).sum()),"ACCEL":int((m&(lon==7)).sum())}
out["auc_(1-pACCEL)_for_GT_HOLD_vs_ACCEL_at_standstill"]=auc(1-P[m,7],lon[m]==5)
out["auc_modelTLRED_for_GT_HOLD_vs_ACCEL_at_standstill"]=auc(red[m],lon[m]==5)
out["spearman_pACCEL_vs_modelTLRED_at_standstill"]=sp(P[st,7],red[st]); out["n_standstill"]=int(st.sum())
out["spearman_pACCEL_vs_modelTLRED_standstill_labelled"]=sp(P[m,7],red[m])
# moving, GT BRAKE_TO vs CRUISE: does TL_RED help? 
mv=(v0>5)&np.isin(lon,[1,3])
out["moving_v0>5_GT_BRAKE_vs_CRUISE_n"]={"BRAKE_TO":int((mv&(lon==3)).sum()),"CRUISE":int((mv&(lon==1)).sum())}
out["auc_pBRAKE_for_GT_BRAKE_vs_CRUISE_moving"]=auc(P[mv,3],lon[mv]==3)
out["auc_modelTLRED_for_GT_BRAKE_vs_CRUISE_moving"]=auc(red[mv],lon[mv]==3)
# red-propagated eval rows
z=np.load("E:/refcv8_eval_kit/data/refcv8_v9labels/release/v9_labels_eval139.npz",allow_pickle=True)
import sys; sys.path.insert(0,"C:/Users/Admin/e3video_work/package/code"); import r8v_data as D
i=list(z['clip__sha12']).index(D.sha12_of(__import__('os').environ['EP103_CLIP_ID'])  # eval139 episode 103; the literal id is redacted for the clip scan (MM 2026-12-05)); r0=int(z['clip__row0'][i])
rr=slice(r0,r0+199)
out["ep103_row_red_propagated"]=int(z['row__red_propagated'][rr].sum()); out["ep103_vlm_tl_probe_negative_rows"]=int(z['row__vlm_tl_probe_negative'][rr].sum()); out["ep103_vlm_has_cot_rows"]=int(z['row__vlm_has_cot'][rr].sum())
# eval139 clip-level CoT traffic-light state
rs=[json.loads(l) for l in gzip.open("C:/Users/Admin/e3video_work/v2/raw/s2_labels_v8_eval.jsonl.gz","rt",encoding="utf-8")]
from collections import Counter
out["eval_records"]=len(rs); out["cot_traffic_light_state_counts"]=dict(Counter(str(r['cot_tokens'].get('traffic_light')) for r in rs))
r=[r for r in rs if r['clip_id']==__import__('os').environ['EP103_CLIP_ID']][0]
out["ep103_record"]={"t0_s":r["t0_s"],"cot_traffic_light":r["cot_tokens"]["traffic_light"],"chain_of_causation":r["cot_source"]["chain_of_causation"],"anchor_offset_s":r["alpamayo"]["anchor_offset_s"],"segments":r["alpamayo"]["segments"]["spans"],"horizon":r["horizon"],"alpamayo_longitudinal":r["alpamayo"]["longitudinal"],"g_tac_TL_GREEN":{k:r["g_tac"]["goals"]["TRAFFIC_LIGHT_REACT_GREEN"][k] for k in ("state","provenance","disputed","grounded","t_nominal_s","time_basis")},"g_str":r["g_str"]["token"]}
json.dump(out,open("C:/Users/Admin/e3video_work/v2/analysis/tl_head_probe.json","w"),indent=1,default=str); print(json.dumps(out,indent=1,default=str))
