import sys; sys.path.insert(0,'C:/Users/Admin/pres_work/v0')
import v0_lib as L, numpy as np, json
out={}
for surf,dumps in (("S2",L.S2_DUMP),("S6",L.S6_DUMP)):
    S=L.load_surface(dumps[0],surf); kn=list(S["knots"]); P=L.prior8_provider(S)[:,kn]
    d=np.linalg.norm(P-S["ha0_ext"],axis=-1)
    out[surf]={"mean_m":float(d.mean()),"median_m":float(np.median(d)),"p99_m":float(np.percentile(d,99)),"max_m":float(d.max()),"mean_over_knots_le_2s": float(d[:, :4].mean() if surf=="S2" else d[:, :2].mean())}
    print(surf,out[surf])
json.dump(out,open("raw/ic6b.json","w"),indent=1)
