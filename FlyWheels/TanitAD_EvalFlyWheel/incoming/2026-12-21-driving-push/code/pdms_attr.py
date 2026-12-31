"""PDMS failure-class attribution on a NAVSIM v1.1 per-token score CSV (zero GPU).

score = NC * DAC * (5*TTC + 2*C + 5*EP) / 12   (checked against the file's own score column)

For each failure class, set that term to its ideal on the tokens where it fails, keep every
other term as measured, and report the PDMS gain: a CEILING per class, never a capability.
Where NC or DAC fails, NAVSIM records EP as 0 on many rows, so the NC / DAC ceilings are given
two ways: EP as recorded (lower) and EP imputed as the clean-token median (upper).
"""
import csv, json, statistics, sys


def load(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["token"] in ("average", "") or r["valid"] != "True":
                continue
            rows.append({k: float(r[v]) for k, v in (
                ("nc", "no_at_fault_collisions"), ("dac", "drivable_area_compliance"),
                ("ep", "ego_progress"), ("ttc", "time_to_collision_within_bound"),
                ("c", "comfort"), ("score", "score"))})
    return rows


def pdms(r):
    return r["nc"] * r["dac"] * (5 * r["ttc"] + 2 * r["c"] + 5 * r["ep"]) / 12


def mean(xs):
    return 100.0 * sum(xs) / len(xs)


def main(path):
    rows = load(path)
    n = len(rows)
    maxdiff = max(abs(pdms(r) - r["score"]) for r in rows)
    clean = [r for r in rows if r["nc"] == 1 and r["dac"] == 1]
    ep_med = statistics.median(r["ep"] for r in clean)
    base = mean([pdms(r) for r in rows])
    out = {"file": path.replace("\\", "/").split("/")[-1], "n": n,
           "formula_max_abs_diff": maxdiff, "pdms": base,
           "subscores_x100": {k: mean([r[k] for r in rows]) for k in ("nc", "dac", "ttc", "ep", "c")},
           "fail_counts": {
               "nc_lt1": sum(r["nc"] < 1 for r in rows), "nc_eq0": sum(r["nc"] == 0 for r in rows),
               "dac_eq0": sum(r["dac"] == 0 for r in rows), "ttc_eq0": sum(r["ttc"] == 0 for r in rows),
               "c_eq0": sum(r["c"] == 0 for r in rows),
               "ep_lt_0p8_clean": sum(r["ep"] < 0.8 for r in clean)},
           "ep_median_clean": ep_med, "ceiling_gain_pdms_points": {}}

    def gain(fn):
        return mean([pdms(fn(dict(r))) for r in rows]) - base

    def fix_nc(r, impute):
        if r["nc"] < 1:
            r["nc"] = 1.0
            if impute and r["dac"] == 1 and r["ep"] == 0:
                r["ep"] = ep_med
        return r

    def fix_dac(r, impute):
        if r["dac"] < 1:
            r["dac"] = 1.0
            if impute and r["nc"] == 1 and r["ep"] == 0:
                r["ep"] = ep_med
        return r

    def fix_ttc(r):
        r["ttc"] = 1.0
        return r

    def fix_c(r):
        r["c"] = 1.0
        return r

    def fix_ep(r):
        r["ep"] = 1.0
        return r

    g = out["ceiling_gain_pdms_points"]
    g["NC_fixed_ep_as_recorded"] = gain(lambda r: fix_nc(r, False))
    g["NC_fixed_ep_imputed"] = gain(lambda r: fix_nc(r, True))
    g["DAC_fixed_ep_as_recorded"] = gain(lambda r: fix_dac(r, False))
    g["DAC_fixed_ep_imputed"] = gain(lambda r: fix_dac(r, True))
    g["TTC_fixed"] = gain(fix_ttc)
    g["C_fixed"] = gain(fix_c)
    g["EP_to_1"] = gain(fix_ep)
    # EP raised to the clean median only where it is below it (a realistic progress gain)
    g["EP_raised_to_clean_median"] = gain(lambda r: (r.__setitem__("ep", max(r["ep"], ep_med)) or r))
    # PDMS lost per class: share of (100 - PDMS)
    out["gap_to_100"] = 100.0 - base
    return out


if __name__ == "__main__":
    res = [main(p) for p in sys.argv[1:]]
    print(json.dumps(res, indent=1))
