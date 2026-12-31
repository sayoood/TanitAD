"""Remark 6: what the lon head was TAUGHT at standstill. Train labels v9_labels_train.npz (4572 clips) + eval139; per-row v_now vs lon_v7id."""
import numpy as np, json
L=('FOLLOW','CRUISE','YIELD_MERGE','BRAKE_TO','CREEP','HOLD','ADAPT','ACCELERATE')
out={}
for nm,p in (("train4572","C:/Users/Admin/e3video_work/v2/raw/v9_labels_train.npz"),("eval139","E:/refcv8_eval_kit/data/refcv8_v9labels/release/v9_labels_eval139.npz")):
    z=np.load(p,allow_pickle=True); v=z['row__v_now_ms']; c=z['row__lon_v7id']; red=z['row__red_propagated'] if 'row__red_propagated' in z.files else None
    st=v<0.3; lab=c>=0
    r={"rows":int(len(v)),"rows_standstill":int(st.sum()),"standstill_labelled":int((st&lab).sum()),
       "standstill_labelled_frac":float((st&lab).sum()/max(1,st.sum())),
       "nonstandstill_labelled_frac":float((~st&lab).sum()/max(1,(~st).sum())),
       "standstill_class_counts":{L[k]:int((c[st]==k).sum()) for k in range(8) if (c[st]==k).sum()},
       "all_class_counts":{L[k]:int((c==k).sum()) for k in range(8) if (c==k).sum()}}
    r["standstill_ACCEL_share_of_labelled"]=float((c[st]==7).sum()/max(1,(st&lab).sum()))
    r["standstill_HOLD_share_of_labelled"]=float((c[st]==5).sum()/max(1,(st&lab).sum()))
    if red is not None:
        rp=red>0
        r["red_propagated_rows"]=int(rp.sum()); r["red_propagated_standstill"]=int((rp&st).sum())
        r["red_propagated_class_counts"]={L[k]:int((c[rp]==k).sum()) for k in range(8) if (c[rp]==k).sum()}
    # tl goal tokens in rows: goal_y/goal_w bit masks
    out[nm]=r
json.dump(out,open("C:/Users/Admin/e3video_work/v2/analysis/tl_train_labels.json","w"),indent=1); print(json.dumps(out,indent=1))
