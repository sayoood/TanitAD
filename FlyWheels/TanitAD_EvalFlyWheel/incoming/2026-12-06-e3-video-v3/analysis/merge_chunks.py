"""merge_chunks.py <ep> : concat work/chunks/ep<ep>_c*/heads_ep###.npz along the window axis -> work/heads_v3/ep<ep>/heads_ep###.npz (sorted by ws, duplicates dropped)."""
import glob, json, sys, numpy as np
from pathlib import Path
ep=int(sys.argv[1]); W=Path("C:/Users/Admin/e3video_work/v3/work")
fs=sorted(glob.glob(str(W/f"chunks/ep{ep}_c*/heads_ep{ep:03d}.npz")))
assert fs, "no chunks"
Z=[dict(np.load(f)) for f in fs]
ws=np.concatenate([z["ws"] for z in Z]); order=np.argsort(ws,kind="stable"); ws=ws[order]
keep=np.concatenate([[True],np.diff(ws)>0])
out={}
for k in Z[0]:
    if Z[0][k].ndim==0: out[k]=Z[0][k]; continue
    out[k]=np.concatenate([z[k] for z in Z])[order][keep]
d=W/f"heads_v3/ep{ep}"; d.mkdir(parents=True,exist_ok=True)
np.savez_compressed(d/f"heads_ep{ep:03d}.npz",**out)
meta={"chunks":fs,"n_windows":int(keep.sum()),"ws_min":int(ws[keep][0]),"ws_max":int(ws[keep][-1]),"contiguous":bool((np.diff(ws[keep])==1).all()),"keys_json":[str(Path(f).parent/"keys.json") for f in fs]}
json.dump(meta,open(d/"merge.json","w"),indent=1); print(meta["n_windows"],meta["ws_min"],meta["ws_max"],"contiguous",meta["contiguous"])
# ---- the roll's own decisions / extras (GT future, pose_last, labels, fed nav, v_max) of every chunk, merged on the same window order
R=d/"roll"; R.mkdir(exist_ok=True)
def _merge(files, per_window_len, scalar_first=()):
    Zs=[dict(np.load(f)) for f in files]; o={}
    for k in Zs[0]:
        a0=Zs[0][k]
        if k in scalar_first or a0.ndim==0 or k=="ep_poses": o[k]=a0; continue
        o[k]=np.concatenate([z[k] for z in Zs])
    return o
dec=_merge([f.replace("heads_ep%03d.npz"%ep,"roll_dump/decisions/ep000.npz") for f in fs],None)
dws=dec["ws"]; do=np.argsort(dws,kind="stable"); dk=np.concatenate([[True],np.diff(dws[do])>0])
dec={k:(v if k=="ep_poses" else v[do][dk]) for k,v in dec.items()}
assert (dec["ws"]==ws[keep]).all()
np.savez_compressed(R/"decisions.npz",**dec)
ex=_merge([str(Path(f).parent/"roll_dump/refcv6_extras.npz") for f in fs],None)
eo=np.argsort(ex["ws"],kind="stable"); ek=np.concatenate([[True],np.diff(ex["ws"][eo])>0])
ex={k:v[eo][ek] for k,v in ex.items()}
assert (ex["ws"]==ws[keep]).all()
np.savez_compressed(R/"extras.npz",**ex); print("roll merged",len(dec["ws"]))
