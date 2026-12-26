import numpy as np, json
z=np.load("E:/refcv8_eval_kit/data/refcv8_v9labels/release/v9_labels_eval139.npz",allow_pickle=True)
g=lambda k: z["row__"+k]
v=g("v_now_ms"); c=g("lon_v7id"); red=g("red_propagated")>0
n=z["clip__n_rows"]; cl=np.repeat(np.arange(len(n)),n)
st=v<0.3; o={"rows":int(len(v)),"clips":int(len(n))}
for nm,m in (("standstill_HOLD",st&(c==5)),("standstill_ACCEL",st&(c==7)),("red_standstill_HOLD",red&st&(c==5)),("red_standstill_ACCEL",red&st&(c==7))):
    o[nm]={"rows":int(m.sum()),"clips":int(len(np.unique(cl[m])))}
json.dump(o,open("p7_counts_eval139.json","w"),indent=1); print(json.dumps(o))
