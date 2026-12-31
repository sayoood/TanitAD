import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b6_lib as B
B.denv(); B.pk_paths()
hc=B.read_hc40(); idx=B.load_index(); cal=B.load_calib()
tot=0; miss_meta=0; miss_idx=0; miss_file=0; path_diff=0; nocal=[]; nocmd=0
for lg in hc:
    toks=B.shard_tokens(lg); tot+=len(toks)
    L=B.load_slim(lg,B.META_HC40); by={f['token']:f for f in L}
    if lg not in cal or any(c not in cal[lg] for c in ("CAM_F0","CAM_L0","CAM_R0","CAM_B0")): nocal.append(lg)
    for t in toks:
        f=by.get(t)
        if f is None: miss_meta+=1; continue
        if t not in idx[lg]: miss_idx+=1; continue
        ps=B.hc40_paths(idx,lg,t)
        miss_file+=sum(not os.path.isfile(p) for p in ps)
        md=[f['cams'][c]['data_path'] for c in B.CAMS]
        path_diff+= (md!=idx[lg][t])
        nocmd += (len(f['driving_command'])!=4)
print(dict(logs=len(hc),tokens=tot,miss_meta=miss_meta,miss_idx=miss_idx,miss_file=miss_file,path_diff_vs_meta_datapath=path_diff,nocal=nocal,bad_cmd=nocmd))
