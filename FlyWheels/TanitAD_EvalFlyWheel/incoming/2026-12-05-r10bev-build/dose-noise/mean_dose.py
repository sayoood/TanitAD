"""mean_dose.py <metrics.jsonl> [start] [read_step]: step-weighted mean of the dose weight in effect (`dcb_w_eff`), the S3 card's fixed dose of an admitted dosed lever (sec. 9 item 3).

A firing at step s sets the weight for s .. the next firing.  Before the first firing the weight is that firing's `dcb_w_before`."""
import json
import sys


def mean_dose(rows, start, stop):
    f = sorted((int(r["step"]), float(r["dcb_w_before"]), float(r["dcb_w_eff"])) for r in rows if "dcb_w_eff" in r and "dcb_w_before" in r and start <= int(r["step"]) < stop)
    if not f:
        raise SystemExit("ZZREFUSE no dose firings between the start and the read step")
    seg = [(start, f[0][1])] + [(s, w) for s, _, w in f]
    ends = [s for s, _ in seg[1:]] + [stop]
    if max(e - s for (s, _), e in zip(seg, ends)) > 600:
        raise SystemExit("ZZREFUSE a gap above 600 steps between firings: the log is incomplete")
    return sum(w * (e - s) for (s, w), e in zip(seg, ends)) / (stop - start), len(f)


if __name__ == "__main__":
    rows = []
    for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    a, b = int(sys.argv[2]) if len(sys.argv) > 2 else 12478, int(sys.argv[3]) if len(sys.argv) > 3 else 21837
    m, n = mean_dose(rows, a, b)
    print(json.dumps({"mean_dose": m, "fixed_dose_3sf": f"{m:.3g}", "n_firings": n, "from": a, "to": b}))
