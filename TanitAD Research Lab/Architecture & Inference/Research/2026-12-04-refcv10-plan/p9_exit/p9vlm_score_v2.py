"""P9 L-VLM v2 scorer (PREREG_P9_EXIT_VLM_V2.md): bars V0..V5 are EXACTLY the sealed v1 numbers; only the call rule differs (4 cyclic shifts, per-shift contextual calibration, average, argmax).
usage: python p9vlm_score_v2.py <events_npz> <results_dir> <cf_vectors_v2.json> <out_json>
Pure numpy; clip-cluster bootstrap (p9vlm_lib.cluster_bootstrap_rate, 2000 reps, seed 20261207). It reads, it does not tune."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p9vlm_lib as L


def load(d, arm):
    p = os.path.join(d, f"results_{arm}.jsonl")
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def calls_of(recs, cf, calibrated=True):
    ev = {}
    for r in recs:
        ev.setdefault(r["ev"], {})[r["perm"]] = L.probs_to_canonical(np.exp(r["letter_logp"]), r["perm"], "v2")
    out = {}
    for e, v in ev.items():
        if len(v) == 4:
            c = [v[s] for s in range(4)]
            out[e] = L.event_call_v2(c, cf, calibrated)[:3] + (c,)
    return out


def main(events, rdir, cfp, outp):
    z = np.load(events, allow_pickle=False); n = len(z["t0"]); ref = z["ref_label"]; pop = z["pop"]; clip = z["clip_id"]
    cf = [np.asarray(v, float) for v in json.load(open(cfp))["cf_by_shift"]]
    main_r = load(rdir, "main"); shuf_r = load(rdir, "shuffle")
    cm = calls_of(main_r, cf); cs = calls_of(shuf_r, cf)
    cm_raw = calls_of(main_r, cf, calibrated=False)
    res = {"design": "v2", "n_events": int(n)}
    mass = np.array([r["mass4"] for r in main_r]) if main_r else np.array([0.0])
    res["V0"] = {"records": len(main_r), "records_expected": 4 * n, "frac": len(main_r) / (4 * n), "mass_median": float(np.median(mass)),
                 "pass": bool(len(main_r) >= 0.95 * 4 * n and np.median(mass) >= 0.5),
                 "throughput_stop_note": "check run_main.log for 'THROUGHPUT STOP' (grep -c): must be 0"}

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
    d = {}
    if cm:
        ids = sorted(cm)
        lab = [i for i in ids if ref[i] in (0, 1)]
        y = np.array([ref[i] for i in lab]); s = np.array([cm[i][2] for i in lab])
        if y.sum() and (1 - y).sum():
            order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
            d["auc_pexit_pos_vs_neg"] = float((ranks[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (1 - y).sum()))
        ex = [i for i in ids if cm[i][0] == 1]
        d["side_agreement_on_exit_calls"] = float(np.mean([cm[i][1] == int(z["side"][i]) for i in ex])) if ex else None
        d["calls_on_unlabeled"] = rate([int(i) for i in np.flatnonzero(ref == -1)], cm)
        # letter-order agreement: per-shift (calibrated) call, share of events whose 4 shift-wise calls are not all equal; and the per-shift raw-letter distribution
        sh_calls = {i: [int(np.argmax(L.calibrate(cm[i][3][s], cf[s])) in (0, 1)) for s in range(4)] for i in ids}
        d["shift_flip_share_calibrated"] = float(np.mean([len(set(v)) > 1 for v in sh_calls.values()]))
        d["shift_flip_share_uncalibrated"] = float(np.mean([len({int(np.argmax(cm[i][3][s]) in (0, 1)) for s in range(4)}) > 1 for i in ids]))
        d["per_shift_exit_call_rate_uncalibrated"] = [float(np.mean([int(np.argmax(cm[i][3][s]) in (0, 1)) for i in ids])) for s in range(4)]
        d["per_shift_exit_call_rate_calibrated"] = [float(np.mean([sh_calls[i][s] for i in ids])) for s in range(4)]
        d["event_call_option_distribution_calibrated"] = {o: int(sum(int(np.argmax(L.event_call_v2(cm[i][3], cf)[3])) == k for i in ids)) for k, o in enumerate(L.OPTS)}
        # raw letter distribution: argmax LETTER share per shift (letter prior, before un-mapping)
        lc = np.zeros((4, 4))
        for r in main_r:
            lc[r["perm"], int(np.argmax(r["letter_logp"]))] += 1
        d["argmax_letter_counts_by_shift_AtoD"] = lc.astype(int).tolist()
        d["shift_average_only_no_calibration"] = {"V1": rate(pos, cm_raw), "V2": rate(neg, cm_raw)}
    res["diagnostics"] = d
    json.dump(res, open(outp, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
