"""Counts of the NAVSIM-line light slice from the banked capscorecard label fixtures (A1 line; cap_label.py / cap_geom._light_slice)."""
import gzip, json, glob, collections
out={}
for tag in ("sample","navtest"):
    n=0; c=collections.Counter(); nl=0; err=0; hum_stop=collections.Counter()
    for f in sorted(glob.glob(f"C:/Users/Admin/p7_work/src/fx/cap_labels_{tag}.shard*.jsonl.gz")):
        for ln in gzip.open(f,"rt",encoding="utf-8"):
            r=json.loads(ln); n+=1
            if "error" in r: err+=1; continue
            lab=r["lab"]; c[lab.get("cap6_state","") or "no_light_on_path"]+=1
            if r.get("n_lights_in_frame",0)>0: nl+=1
    out[tag]={"tokens":n,"errors":err,"tokens_with_any_light_in_frame":nl,"on_path_state":dict(c)}
json.dump(out,open("C:/Users/Admin/p7_work/package/p7_navsim_lights.json","w"),indent=1); print(json.dumps(out,indent=1))
