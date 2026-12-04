#!/usr/bin/env python3
"""t7_buildcheck.py -- the card's build check: tree_recov under T6's argv (label `human`, no cache) must match T6's selfcheck FIELD BY FIELD.
  run   SEED   : the GPU smoke of T6_sK's argv on tree_recov (t7_gpu_smoke.py via fastlock_run.py; the chain runs this), selfcheck to runs/T7_sK/buildcheck/selfcheck.json
  compare SEED : flattens C:/Users/Admin/lever3/runs/T6_sK/selfcheck/selfcheck.json (the tree_db run of record) and the new one and lists every field that differs.
Rule: integer / string / bool / list fields equal exactly; floats equal exactly (reported as bit-equal) or within rel 1e-6 (reported, GPU summation order); the only fields allowed to differ are the ones that name the
run's own output folder (`out`-like paths) and wall times. Writes kit7/BUILDCHECK_sK.json. `selftest` plants a changed field / a missing field / a changed float and requires each to be REFUSED.
usage: t7_buildcheck.py compare SEED | selftest"""
import json, math, os, sys

KIT7 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
L3 = "C:/Users/Admin/lever3"
IGNORE_SUBSTR = ("wall_s", "seconds", "/out", "path_out", "elapsed", "time_s")
REL = 1e-6


def flat(o, pre=""):
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(flat(v, f"{pre}.{k}" if pre else str(k)))
    elif isinstance(o, list) and o and all(isinstance(x, (dict, list)) for x in o):
        for i, v in enumerate(o):
            out.update(flat(v, f"{pre}[{i}]"))
    else:
        out[pre] = o
    return out


def ignorable(path, a, b):
    if any(s in path for s in IGNORE_SUBSTR):
        return True
    if isinstance(a, str) and isinstance(b, str):
        na, nb = a.replace("\\", "/"), b.replace("\\", "/")
        return ("/runs/T6_s" in na and "/runs/T7_s" in nb and na.replace("/runs/T6_s", "/runs/T7_s") == nb) or ("/selfcheck" in na and "/buildcheck" in nb and na.split("/selfcheck")[0].replace("T6_s", "T7_s") == nb.split("/buildcheck")[0])
    return False


def diff(ref, new):
    fr, fn = flat(ref), flat(new)
    bad, close, exact_float = [], [], 0
    for k in sorted(set(fr) | set(fn)):
        if k not in fr or k not in fn:
            bad.append((k, "absent on one side", fr.get(k), fn.get(k)))
            continue
        a, b = fr[k], fn[k]
        if a == b:
            exact_float += isinstance(a, float)
            continue
        if isinstance(a, float) and isinstance(b, float) and math.isfinite(a) and math.isfinite(b) and abs(a - b) <= REL * max(abs(a), abs(b), 1e-30):
            close.append((k, a, b))
            continue
        if ignorable(k, a, b):
            continue
        bad.append((k, "differs", a, b))
    return {"n_fields": len(set(fr) | set(fn)), "n_bad": len(bad), "bad": [list(x) for x in bad[:40]], "n_float_close_not_bit_equal": len(close), "close": [list(x) for x in close[:20]], "n_float_bit_equal": exact_float}


def cmd_compare(seed):
    ref = json.load(open(f"{L3}/runs/T6_s{seed}/selfcheck/selfcheck.json", encoding="utf-8"))
    p = f"{L3}/runs/T7_s{seed}/buildcheck/selfcheck.json"
    if not os.path.isfile(p):
        print(f"no {p}")
        return 1
    new = json.load(open(p, encoding="utf-8"))
    d = diff(ref, new)
    d.update({"seed": seed, "reference": f"{L3}/runs/T6_s{seed}/selfcheck/selfcheck.json", "new": p, "pass": d["n_bad"] == 0})
    json.dump(d, open(f"{KIT7}/BUILDCHECK_s{seed}.json", "w"), indent=1)
    print("ZZ T7 BUILDCHECK", seed, "PASS" if d["pass"] else f"FAIL {d['n_bad']} fields", d["n_fields"], "fields;", d["n_float_close_not_bit_equal"], "floats close but not bit-equal")
    return 0 if d["pass"] else 1


def cmd_selftest():
    ref = json.load(open(f"{L3}/runs/T6_s0/selfcheck/selfcheck.json", encoding="utf-8"))
    import copy
    res = {"identical_passes": diff(ref, ref)["n_bad"] == 0}
    m = copy.deepcopy(ref); m["levers"]["dagger"]["dagger_p"] = 0.3
    res["changed_lever_refused"] = diff(ref, m)["n_bad"] > 0
    m = copy.deepcopy(ref); del m["acc_probe"]
    res["missing_field_refused"] = diff(ref, m)["n_bad"] > 0
    m = copy.deepcopy(ref); m["steps_total"] = ref["steps_total"] + 1
    res["changed_int_refused"] = diff(ref, m)["n_bad"] > 0
    fk = next(k for k, v in flat(ref).items() if isinstance(v, float) and v not in (0.0,) and k.startswith("dagger_probe"))
    m = copy.deepcopy(ref); node = m
    parts = fk.replace("]", "").replace("[", ".").split(".")
    for pth in parts[:-1]:
        node = node[int(pth)] if isinstance(node, list) else node[pth]
    node[parts[-1]] = node[parts[-1]] * 1.001
    res["float_off_by_1e3_refused"] = diff(ref, m)["n_bad"] > 0
    ok = all(res.values())
    print(json.dumps(res, indent=1))
    print("ZZ T7 BUILDCHECK SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        sys.exit(cmd_selftest())
    sys.exit(cmd_compare(int(sys.argv[2])))
