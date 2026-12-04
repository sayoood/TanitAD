import json,sys
for f in sys.argv[1:]:
    d=json.load(open(f)); fam=d["paired"]["families"]; bad=[];n=0
    for fn,cells in fam.items():
        for c,v in cells.items():
            if isinstance(v,dict) and "delta" in v:
                n+=1
                if v["delta"]!=0 or v["lo"]!=0 or v["hi"]!=0: bad.append((fn,c,v["delta"]))
    print(f,"families",list(fam),"cells",n,"nonzero",bad,"status",d["status"],"n_ep",d["n_log_clusters"])
    if "smoke" in f:
        for fn,cells in fam.items():
            for c,v in cells.items():
                if isinstance(v,dict) and "delta" in v: print(" ",fn,c,v["delta"],v["lo"],v["hi"],v["separated"],v["n_windows"])
