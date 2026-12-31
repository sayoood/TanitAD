import json
r = json.load(open("C:/Users/Admin/deepbank/sup/early/RESULT_BS4.json", encoding="utf-8"))["beside_names_nothing"]
def walk(o, path=""):
    if isinstance(o, dict):
        if "verdict" in o and ("D" in o or "interval" in o or "ci95" in o):
            d, iv = o.get("D"), o.get("interval") or o.get("ci95")
            f = lambda x: "nan" if x is None else f"{x:+.4f}"
            print(f"{path:95s} D {f(d)} [{f(iv[0]) if iv else ''}, {f(iv[1]) if iv else ''}] F {f(o.get('F'))} seeds {[round(x, 4) if x is not None else None for x in (o.get('per_seed') or [])]} {o['verdict']}")
            return
        for k, v in o.items():
            walk(v, path + "/" + str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, path + f"[{i}]")
    elif isinstance(o, str) and ("SEPARATED" in o or o in ("MIXED", "BETTER", "WORSE")):
        print(f"{path:95s} = {o}")
for k in ("four_families_BS4_minus_T9r", "four_families_BS4_minus_BS"):
    print("=====", k); walk(r[k])
