import json, sys
E = "C:/Users/Admin/deepbank/sup/early"
r = json.load(open(E + "/RESULT_BS4.json", encoding="utf-8"))


def show(o, ind=0, key="", depth=7, w=230):
    p = "  " * ind
    if isinstance(o, dict):
        s = json.dumps(o)
        if len(s) <= w or ind >= depth:
            print(p + key + ": " + s[:w * 2]); return
        print(p + key + ":")
        for k, v in o.items():
            show(v, ind + 1, str(k), depth, w)
    elif isinstance(o, list):
        s = json.dumps(o); print(p + key + ": " + s[:w * 2] + (f" ...[{len(o)}]" if len(s) > w * 2 else ""))
    else:
        print(p + key + ": " + str(o)[:420])


if len(sys.argv) == 1:
    for k, v in r.items():
        print(k, type(v).__name__, len(json.dumps(v)))
else:
    for k in sys.argv[1:]:
        o = r
        for part in k.split("/"):
            o = o[part]
        show(o, 0, k)
