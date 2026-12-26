import numpy as np, json
z=np.load("E:/refcv8_eval_kit/data/refcv8_v9labels/release_train4572/v9_labels_train.npz",allow_pickle=True)
g=lambda k: z["row__"+k]
v=g("v_now_ms"); c=g("lon_v7id"); red=g("red_propagated")>0; ts=g("lon_t_start_s"); tr=g("lon_t_reach_s"); cot=g("vlm_has_cot")>0
st=v<0.3
m=red&st&(c==7)
o={"red_standstill_ACCEL_rows":int(m.sum())}
fin=np.isfinite(ts[m]); o["finite_t_start"]=int(fin.sum())
q=np.nanpercentile(ts[m][fin],[5,25,50,75,95]).tolist() if fin.any() else None
o["t_start_s_pctl_5_25_50_75_95"]=q
o["share_t_start_le_3s"]=float((ts[m][fin]<=3).mean()) if fin.any() else None
o["share_t_start_gt_5s"]=float((ts[m][fin]>5).mean()) if fin.any() else None
mh=red&st&(c==5)
o["red_standstill_HOLD_rows"]=int(mh.sum())
# clip level: non-red standstill rows in clips with CoT (cot flag) vs without
o["nonred_standstill_ACCEL_with_cot"]=int((st&~red&(c==7)&cot).sum()); o["nonred_standstill_ACCEL_no_cot"]=int((st&~red&(c==7)&~cot).sum())
o["standstill_rows_with_cot"]=int((st&cot).sum())
json.dump(o,open("C:/Users/Admin/p7_work/package/p7_counts2.json","w"),indent=1); print(json.dumps(o,indent=1))
