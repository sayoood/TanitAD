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


# PREREG_RECOV_V1_AM2 (MM 2026-12-04, before any T7 training): the route commits 97fe0a56..4097a89e added these lever records to the
# trainer's selfcheck; T6's record (tree_db) has none of them. Each is admitted ONLY when absent from the reference and present in the new
# record at EXACTLY the value its flag's help documents as "bit for bit" the old behaviour (type-strict). Any other value, or any other
# added field, is refused.
ADDED_AT_DEFAULT = {"levers.dagger.dagger_label": "human", "levers.dagger.dagger_label_cache": None, "levers.dagger.dagger_label_cache_sha256": None,
                    "levers.dagger.dagger_kin_tb": 1.0, "levers.dagger.dagger_mode": "swap", "levers.dagger.dagger_base": "own"}


def _same_typed(a, b):
    return type(a) is type(b) and a == b


def setf(t, f, vals):
    """rh_selfcheck.py's setf, verbatim: the driver puts its output folder into the trainer's argv with this."""
    t = list(t)
    if f not in t:
        return t + [f] + list(vals)
    i = t.index(f)
    j = i + 1
    while j < len(t) and not (t[j].startswith("--") and len(t[j]) > 2):
        j += 1
    return t[:i + 1] + list(vals) + t[j:]


def driver_argv_sha(argv_json, out_dir):
    """the trainer's argv_sha (sha256 of ' '.join(argv), 16 hex) of the argv rh_selfcheck.py hands it: argv.json minus --fit-join, --out set, + --selfcheck-only"""
    import hashlib
    argv = [str(t) for t in json.load(open(argv_json, encoding="utf-8"))["argv"] if t != "--fit-join"]
    return hashlib.sha256(" ".join(setf(argv, "--out", [out_dir]) + ["--selfcheck-only"]).encode()).hexdigest()[:16]


def diff(ref, new, argv_expect=None):
    """argv_expect = (ref_sha, new_sha) recomputed from the arm's argv.json with only the output folder differing (AM2): argv_sha is admitted
    iff BOTH recorded values equal their recomputed ones; without it a differing argv_sha is refused."""
    fr, fn = flat(ref), flat(new)
    bad, close, exact_float, admitted = [], [], 0, []
    for k in sorted(set(fr) | set(fn)):
        if k not in fr and k in fn and k in ADDED_AT_DEFAULT and _same_typed(fn[k], ADDED_AT_DEFAULT[k]):
            admitted.append((k, "added by the route commits, at the reproduce-T6 value", fn[k]))
            continue
        if k not in fr or k not in fn:
            bad.append((k, "absent on one side", fr.get(k), fn.get(k)))
            continue
        a, b = fr[k], fn[k]
        if k == "argv_sha" and a != b:
            if argv_expect is not None and a == argv_expect[0] and b == argv_expect[1]:
                admitted.append((k, "both recompute from the arm's argv.json with only --out differing", [a, b]))
            else:
                bad.append((k, "differs (not explained by the output folder alone)", a, b))
            continue
        if a == b:
            exact_float += isinstance(a, float)
            continue
        if isinstance(a, float) and isinstance(b, float) and math.isfinite(a) and math.isfinite(b) and abs(a - b) <= REL * max(abs(a), abs(b), 1e-30):
            close.append((k, a, b))
            continue
        if ignorable(k, a, b):
            continue
        bad.append((k, "differs", a, b))
    return {"n_fields": len(set(fr) | set(fn)), "n_bad": len(bad), "bad": [list(x) for x in bad[:40]], "n_float_close_not_bit_equal": len(close), "close": [list(x) for x in close[:20]], "n_float_bit_equal": exact_float,
            "n_admitted_am2": len(admitted), "admitted_am2": [list(x) for x in admitted]}


def cmd_compare(seed):
    ref = json.load(open(f"{L3}/runs/T6_s{seed}/selfcheck/selfcheck.json", encoding="utf-8"))
    p = f"{L3}/runs/T7_s{seed}/buildcheck/selfcheck.json"
    if not os.path.isfile(p):
        print(f"no {p}")
        return 1
    new = json.load(open(p, encoding="utf-8"))
    aj = f"{L3}/runs/T6_s{seed}/argv.json"
    expect = (driver_argv_sha(aj, f"{L3}/runs/T6_s{seed}/selfcheck"), driver_argv_sha(aj, f"{L3}/runs/T7_s{seed}/buildcheck"))
    d = diff(ref, new, argv_expect=expect)
    d["argv_sha_expected"] = list(expect)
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
    # AM2: the six added lever records, the argv_sha admission, and what each must still refuse
    base = copy.deepcopy(ref)
    for k in ADDED_AT_DEFAULT:
        assert k not in flat(base), k
    added = copy.deepcopy(ref)
    added["levers"]["dagger"].update({k.split(".")[-1]: v for k, v in ADDED_AT_DEFAULT.items()})
    d_ok = diff(base, added)
    res["am2_added_at_default_admitted"] = d_ok["n_bad"] == 0 and d_ok["n_admitted_am2"] == 6
    for name, val in (("dagger_mode", "add"), ("dagger_base", "logged"), ("dagger_label", "recov_v1"), ("dagger_kin_tb", 1.5), ("dagger_label_cache", "x.npz")):
        m = copy.deepcopy(added); m["levers"]["dagger"][name] = val
        res[f"am2_{name}_nondefault_refused"] = diff(base, m)["n_bad"] > 0
    m = copy.deepcopy(added); m["levers"]["dagger"]["dagger_kin_tb"] = 1
    res["am2_kin_tb_int_refused"] = diff(base, m)["n_bad"] > 0
    m = copy.deepcopy(added); m["levers"]["dagger"]["dagger_unlisted_lever"] = 0
    res["am2_unlisted_added_field_refused"] = diff(base, m)["n_bad"] > 0
    m = copy.deepcopy(base); del m["levers"]["dagger"]["dagger_p"]
    res["am2_removed_field_still_refused"] = diff(base, m)["n_bad"] > 0
    m = copy.deepcopy(base); m["argv_sha"] = "0" * 16
    res["am2_argv_sha_unexplained_refused"] = diff(base, m, argv_expect=(base["argv_sha"], "1" * 16))["n_bad"] > 0
    res["am2_argv_sha_without_expect_refused"] = diff(base, m)["n_bad"] > 0
    res["am2_argv_sha_explained_admitted"] = diff(base, m, argv_expect=(base["argv_sha"], "0" * 16))["n_bad"] == 0
    res["am2_argv_sha_ref_mismatch_refused"] = diff(base, m, argv_expect=("f" * 16, "0" * 16))["n_bad"] > 0
    ok = all(res.values())
    print(json.dumps(res, indent=1))
    print("ZZ T7 BUILDCHECK SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        sys.exit(cmd_selftest())
    sys.exit(cmd_compare(int(sys.argv[2])))
