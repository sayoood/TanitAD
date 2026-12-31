"""Compact four-family table of the R10-RL stage-2 read: per set and seed, each metric's RL - base delta, CI, separated flags, base and RL means."""
import json
import sys

r = json.load(open(sys.argv[1], encoding="utf-8"))


def cell(x):
    return (f"d={x['delta']:+.4f} [{x['lo']:+.4f},{x['hi']:+.4f}] {'W' if x.get('separated_worse') else ('B' if x.get('separated_better') else '-')}"
            + (f" base={x['base_mean_error']:.4f} rl={x['rl_mean_error']:.4f}" if "base_mean_error" in x else "")
            + (f" base={x['base_accuracy']:.2f} rl={x['rl_accuracy']:.2f}" if "base_accuracy" in x else ""))


for st, sv in r["sets"].items():
    for s, c in sv["seeds"].items():
        f = c["families"]
        print(f"== {st} seed {s}  n_tokens={c.get('n_tokens')} n_logs={c.get('n_logs')}")
        for fam in ("LONGITUDINAL", "LATERAL", "TACTICAL"):
            x = f[fam]
            print(f"  {fam} status={x['status']} n={x.get('n')} human_plan={str(x.get('human_plan'))[:40]}")
            for m, v in (x.get("metrics") or {}).items():
                print(f"    {m:24s} {cell(v)}")
        dk = f["LONGITUDINAL"]["distance_keeping"]["slices"]["all_lead_tokens"]
        for m, v in dk["metrics"].items():
            print(f"    DK all-lead {m:16s} d={v['delta']:+.4f} [{v['lo']:+.4f},{v['hi']:+.4f}] n={v.get('n_units')}")
        sm = f["STRATEGIC"]["metrics"]
        for m, v in sm.items():
            print(f"    STRAT {m:28s} {cell(v)}")
        if sys.argv[2:] == ["conf"]:
            for m, v in f["TACTICAL"]["metrics"].items():
                print("    conf", m, json.dumps(v["confusion_rows_executed_cols_selected"]))
