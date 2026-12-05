"""P7 counts on the v9 TRAIN label release (PhysicalAI refcv9 line). numpy only, CPU, ~50 MB working set.
Source: E:/refcv8_eval_kit/data/refcv8_v9labels/release_train4572/v9_labels_train.npz (sha not pinned here)."""
import numpy as np, json
P="E:/refcv8_eval_kit/data/refcv8_v9labels/release_train4572/v9_labels_train.npz"
z=np.load(P,allow_pickle=True)
g=lambda k: z["row__"+k]
v=g("v_now_ms"); c=g("lon_v7id"); red=g("red_propagated")>0; h=g("h_obs_s"); vhi=g("v_hi_ms"); rev=g("reversing")>0
cot=g("vlm_has_cot")>0; gy=g("goal_y"); gw=g("goal_w")
L=('FOLLOW','CRUISE','YIELD_MERGE','BRAKE_TO','CREEP','HOLD','ADAPT','ACCELERATE')
st=v<0.3; lab=c>=0
def cc(m): return {L[k]:int((c[m]==k).sum()) for k in range(8) if (c[m]==k).sum()}
o={"rows":int(len(v)),"clips":int(len(z["clip__sha12"]))}
o["standstill"]=int(st.sum()); o["standstill_labelled"]=int((st&lab).sum()); o["standstill_unlabelled"]=int((st&~lab).sum())
o["standstill_class"]=cc(st)
o["red_rows"]=int(red.sum()); o["red_standstill"]=int((red&st).sum())
o["red_standstill_labelled"]=int((red&st&lab).sum()); o["red_standstill_unlabelled"]=int((red&st&~lab).sum())
o["red_standstill_class"]=cc(red&st)
o["red_standstill_class_share"]={k:round(n/max(1,(red&st&lab).sum()),4) for k,n in cc(red&st).items()}
o["nonred_standstill_class"]=cc(st&~red)
o["red_with_cot"]=int((red&cot).sum()); o["red_without_cot"]=int((red&~cot).sum())
# clips carrying any red row
cl=np.repeat(np.arange(len(z["clip__row0"])), z["clip__n_rows"]) if int(z["clip__n_rows"].sum())==len(v) else None
if cl is not None:
    o["clips_with_red_rows"]=int(len(np.unique(cl[red]))); o["clips_with_red_standstill"]=int(len(np.unique(cl[red&st])))
# the unlabelled standstill tail
un=st&~lab
o["unl_standstill_h_lt3"]=int((un&(h<3)).sum()); o["unl_standstill_h_3to8"]=int((un&(h>=3)&(h<8)).sum()); o["unl_standstill_h_ge8"]=int((un&(h>=8)).sum())
o["unl_standstill_reversing"]=int((un&rev).sum())
# candidate rule (c): >=3 s observed future, whole observed band stopped (v_hi<=0.5) -> censored HOLD
cand=un&(h>=3)&~rev&np.isfinite(vhi)&(vhi<=0.5)
o["ruleC_candidates_all_standstill_unlabelled"]=int(cand.sum())
o["ruleC_candidates_with_red_propagated"]=int((cand&red).sum())
o["ruleC_candidates_unlabelled_vhi_nan"]=int((un&(h>=3)&~np.isfinite(vhi)).sum())
# red tail: rows at standstill whose clip has a red episode but row not red_propagated (tail 3 s): proxy = standstill, goal TL_RED weight 0, in a clip with red rows
if cl is not None:
    red_clip=np.zeros(len(z["clip__row0"]),bool); red_clip[np.unique(cl[red])]=True
    o["standstill_in_red_clips_not_red_row"]=int((st&red_clip[cl]&~red).sum())
    o["standstill_in_red_clips_not_red_row_unlabelled"]=int((st&red_clip[cl]&~red&~lab).sum())
    o["standstill_in_red_clips_not_red_row_class"]=cc(st&red_clip[cl]&~red)
# ACCEL share
for nm,m in (("all_standstill",st),("red_standstill",red&st)):
    n=(m&lab).sum(); o[nm+"_ACCEL_share_labelled"]=round(float((c[m]==7).sum()/max(1,n)),4); o[nm+"_HOLD_share_labelled"]=round(float((c[m]==5).sum()/max(1,n)),4)
# Is red-propagated GT ever 'ACCELERATE' because the departure is the green phase: share of red-standstill rows labelled ACCEL
json.dump(o,open("C:/Users/Admin/p7_work/package/p7_counts.json","w"),indent=1); print(json.dumps(o,indent=1))
