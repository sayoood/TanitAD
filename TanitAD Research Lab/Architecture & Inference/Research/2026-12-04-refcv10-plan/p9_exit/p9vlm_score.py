"""P9 L-VLM scorer: reads the sealed bars V0..V5 from results_main.jsonl / results_shuffle.jsonl (+ results_noq.jsonl diagnostics).
usage: python p9vlm_score.py <events_npz> <results_dir> <out_json>
Pure numpy; clip-cluster bootstrap (p9vlm_lib.cluster_bootstrap_rate, 2000 reps, seed 20261207). It reads, it does not tune: every constant is the sealed prereg's."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p9vlm_lib as L


def load(d, arm):
    p = os.path.join(d, f"results_{arm}.jsonl")
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def calls_of(recs):
    ev = {}
    for r in recs:
        ev.setdefault(r["ev"], {})[r["perm"]] = L.probs_to_canonical(np.exp(r["letter_logp"]), r["perm"])
    return {e: L.event_call([v[0], v[1]]) + (v,) for e, v in ev.items() if len(v) == 2}


def main(events, rdir, outp):
    z = np.load(events, allow_pickle=False); n = len(z["t0"]); ref = z["ref_label"]; pop = z["pop"]; clip = z["clip_id"]
    main_r = load(rdir, "main"); shuf_r = load(rdir, "shuffle"); noq_r = load(rdir, "noq")
    cm = calls_of(main_r); cs = calls_of(shuf_r)
    res = {"n_events": int(n)}
    mass = np.array([r["mass4"] for r in main_r]) if main_r else np.array([0.0])
    v0 = {"records": len(main_r), "records_expected": 2 * n, "frac": len(main_r) / (2 * n), "mass_median": float(np.median(mass)),
          "pass": bool(len(main_r) >= 0.95 * 2 * n and np.median(mass) >= 0.5)}
    st = os.path.join(rdir, "STATUS_main.json")
    v0["throughput_stop_note"] = "check run_main.log for 'THROUGHPUT STOP' (grep -c) : must be 0"; res["V0"] = v0

    def rate(ids, calls):
        ids = [i for i in ids if i in calls]
        f = np.array([calls[i][0] for i in ids], float)
        if len(f) == 0: return None
        p, ci = L.cluster_bootstrap_rate(f, [clip[i] for i in ids]); return {"n": len(ids), "rate": p, "ci95": ci}
    pos = [int(i) for i in np.flatnonzero(ref == 1)]; neg = [int(i) for i in np.flatnonzero(ref == 0)]
    r1 = rate(pos, cm); r2 = rate(neg, cm)
    res["V1"] = {**(r1 or {}), "pass": bool(r1 and r1["rate"] >= 0.60 and r1["ci95"][0] >= 0.40)}
    res["V2"] = {**(r2 or {}), "pass": bool(r2 and r2["rate"] <= 0.10 and r2["ci95"][1] <= 0.15)}
    tr = {clip[i] for i in range(n) if pop[i] == "T" and i in cm and cm[i][0] == 1}
    out = {clip[i] for i in range(n) if pop[i] == "O" and i in cm and cm[i][0] == 1}
    res["V3"] = {"train_clips_with_exit": len(tr), "pass": len(tr) >= 70}
    res["V4"] = {"outside_clips_with_exit": len(out), "outside_clips": int(len({clip[i] for i in range(n) if pop[i] == "O"})), "pass": 40 <= len(out) <= 94}
    s5 = rate(pos, cs)
    res["V5"] = {**(s5 or {}), "pass": bool(s5 and r1 and s5["rate"] <= 0.25 and s5["rate"] <= r1["rate"] - 0.25),
                 "RED_if_fail": "the call is not read from the pixels; every other bar is void"}
    res["ARM_PASS"] = bool(all(res[k]["pass"] for k in ("V0", "V1", "V2", "V3", "V4", "V5")))
    # diagnostics (no bar)
    d = {}
    if cm:
        ids = sorted(cm); pe = np.array([cm[i][2] for i in ids])
        lab = [i for i in ids if ref[i] in (0, 1)]
        y = np.array([ref[i] for i in lab]); s = np.array([cm[i][2] for i in lab])
        if y.sum() and (1 - y).sum():
            order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
            d["auc_pexit_pos_vs_neg"] = float((ranks[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (1 - y).sum()))
        ex = [i for i in ids if cm[i][0] == 1]
        d["side_agreement_on_exit_calls"] = float(np.mean([cm[i][1] == int(z["side"][i]) for i in ex])) if ex else None
        d["calls_on_unlabeled"] = rate([int(i) for i in np.flatnonzero(ref == -1)], cm)
        flip = [int((np.argmax(cm[i][3][0][[0, 1, 2, 3]]) in (0, 1)) != (np.argmax(cm[i][3][1]) in (0, 1))) for i in ids]
        d["letter_order_flip_share"] = float(np.mean(flip))
    cn = calls_of(noq_r)
    if cn: d["noq_call_rate"] = rate(sorted(cn), cn)
    res["diagnostics"] = d
    json.dump(res, open(outp, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
