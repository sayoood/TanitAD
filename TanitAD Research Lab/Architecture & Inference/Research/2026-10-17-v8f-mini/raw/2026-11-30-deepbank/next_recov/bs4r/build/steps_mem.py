import glob, json
def walk(o, name=""):
    if isinstance(o, dict):
        if "min_free_gib" in o and "start_free_gib" in o:
            print("%-28s start %.1f min %.1f used<= %.1f wall %s" % (str(o.get("step", name))[:28], o["start_free_gib"], o["min_free_gib"], o["start_free_gib"] - o["min_free_gib"], o.get("wall_s")))
        for k, v in o.items(): walk(v, o.get("step", k) if isinstance(o.get("step", k), str) else k)
    elif isinstance(o, list):
        for v in o: walk(v, name)
for p in glob.glob("F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsr/*.json"):
    try: d = json.load(open(p, encoding="utf-8"))
    except Exception: continue
    if isinstance(d, dict) and "steps" in d: print(p); walk(d["steps"])
