#!/usr/bin/env python3
"""P5 READ (secondary): paired arm-vs-control deltas on the static-corridor subset and its complement.

Reads the arms' banked navtest score CSVs (published PDMS-v1 CSV: token + sub-score columns), joins token->log_name from
navtest_inputs.json.gz, and calls the SEALED estimator `taniteval.adapters.navsim_ci.paired_log_cluster_bootstrap`
(single-stage, B 2000, cluster = log_name, drive-level conjunction inside). Nothing here changes any arm's LEVER-PASS.

usage: p5_read.py --ci-root <dir containing the taniteval pkg> --inputs navtest_inputs.json.gz --subset p5_corridor_subset_navtest.json \
         --control-s0 A1XC_s0.csv --control-s1 A1XC_s1.csv --arm NAME=s0.csv,s1.csv [--arm ...] --out p5_read.json
"""
import argparse, csv, gzip, hashlib, json, sys

COLS = {"NC": "no_at_fault_collisions", "DAC": "drivable_area_compliance", "EP": "ego_progress",
        "TTC": "time_to_collision_within_bound", "C": "comfort", "PDMS": "score"}


def read_csv(path):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = str(r["token"])
            if t.startswith(("average", "extended_pdm_score")):
                continue
            out[t] = {k: (float("nan") if (r[c] or "").strip() == "" else float(r[c])) for k, c in COLS.items()}
    return out


def load_subset(path):
    j = json.load(open(path, encoding="utf-8"))
    c = j["corridor_2m"]
    toks = sorted(c["tokens"])
    got = hashlib.sha256(chr(10).join(toks).encode()).hexdigest()
    if got != c["sha256"] or len(toks) != c["count"]:
        raise SystemExit("subset artifact fails its own sha256/count: refusing")
    return set(toks)


def stratum_delta(ci, a, b, toks, log_of, metric):
    toks = sorted(toks)
    va = [a[t][metric] for t in toks]
    vb = [b[t][metric] for t in toks]
    cl = [log_of[t] for t in toks]
    iv = ci.paired_log_cluster_bootstrap(va, vb, cl, aggregation=ci.AGG_SINGLE_STAGE, n_boot=2000, seed=0)
    d = [x - y for x, y in zip(va, vb)]
    iv["n_discordant"] = sum(1 for x in d if abs(x) > 1e-10)
    return iv


def floor_on(c0, c1, toks, metric):
    toks = sorted(toks)
    return abs(sum(c0[t][metric] for t in toks) - sum(c1[t][metric] for t in toks)) / len(toks)


def read(ci, inputs, subset, control, arms, metrics=("NC", "DAC", "TTC", "EP", "C", "PDMS")):
    log_of = {t: d["log_name"] for t, d in json.load(gzip.open(inputs))["tokens"].items()}
    corr = load_subset(subset)
    c0, c1 = control
    allt = set(c0) & set(c1)
    for name, (s0, s1) in arms.items():
        if set(s0) != set(c0) or set(s1) != set(c0):
            raise SystemExit(f"{name}: token set differs from the control: not paired, refusing")
    comp = allt - corr
    out = {"n_corridor": len(corr & allt), "n_complement": len(comp),
           "F_inf_subset": {m: {"corridor": floor_on(c0, c1, corr, m), "complement": floor_on(c0, c1, comp, m)} for m in metrics}, "arms": {}}
    out["headroom_gate_A1XC_corridor_NC_lt_1"] = {"s0": sum(1 for t in corr if c0[t]["NC"] < 1.0), "s1": sum(1 for t in corr if c1[t]["NC"] < 1.0),
                                                  "rule": "PREREG sec. 4: < 20 at either seed => UNREADABLE"}
    for name, (s0, s1) in arms.items():
        out["arms"][name] = {}
        for sd, (a, b) in (("s0", (s0, c0)), ("s1", (s1, c1))):
            out["arms"][name][sd] = {st: {m: stratum_delta(ci, a, b, toks, log_of, m) for m in metrics}
                                     for st, toks in (("corridor", corr), ("complement", comp))}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ci-root", required=True); p.add_argument("--inputs", required=True); p.add_argument("--subset", required=True)
    p.add_argument("--control-s0", required=True); p.add_argument("--control-s1", required=True)
    p.add_argument("--arm", action="append", required=True); p.add_argument("--out", required=True)
    a = p.parse_args()
    sys.path.insert(0, a.ci_root)
    from taniteval.adapters import navsim_ci as ci
    arms = {}
    for s in a.arm:
        n, v = s.split("=")
        s0, s1 = v.split(",")
        arms[n] = (read_csv(s0), read_csv(s1))
    res = read(ci, a.inputs, a.subset, (read_csv(a.control_s0), read_csv(a.control_s1)), arms)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
