import numpy as np, glob, os, pickle, lzma, sys
G="/home/nvidia/hact/open/new/g0/"; P=np.load(G+"pack.npz"); g=[np.load(f) for f in sorted(glob.glob(G+"s/part_*[0-9].npz"))]
rows=np.concatenate([q["row"] for q in g]); o=np.argsort(rows); print({k:g[0][k].shape for k in g[0].files})
ref=np.concatenate([q["ref"] for q in g])[o]; ref=ref[:,0] if ref.ndim>1 else ref; d=np.abs(ref-P["ref"]); b=np.where(d>=1e-3)[0]
print("n",len(b),"of",len(ref),"next largest below",np.sort(d)[::-1][len(b):len(b)+3]); lg=P["log"].astype(str); tk=P["token"].astype(str); print("logs",len(np.unique(lg[b])))
for i in b: print(i,lg[i],tk[i],"pack %.3f now %.3f"%(P["ref"][i],ref[i]),"v0 %.1f"%P["v0"][i] if "v0" in P.files else "", "cmd",P["cmd"][i] if "cmd" in P.files else "")
import json; json.dump({"tokens":[tk[i] for i in b],"token_log":{tk[i]:lg[i] for i in b},"count":len(b),"status":"FIXED"},open("/home/nvidia/hact/x/ref18.json","w"))
