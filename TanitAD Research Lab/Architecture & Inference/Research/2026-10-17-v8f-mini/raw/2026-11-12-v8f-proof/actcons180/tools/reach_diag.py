"""reach_diag.py -- ADD180 build, item 1: the act-cons term's REACH in the trained ADD157 / ADD179 arms (CPU, reads pulled run records only; no model is loaded).

ADD157 section 6 asked for this before any dose move: is the term non-zero, does it reach its parameters, and is its valid share neither empty nor saturated.
Per run (C:/Users/Admin/v8proof_runs/A1{57,79}_<RUN>/): from selfcheck.json the G-LIVE record act_cons_probe (step 0, the real probe batch): term, n_valid / (n_batch x n_starts),
the abs-sum gradients of the UNWEIGHTED term on the level-2 predictor / level-2 macro encoder / action embedding, the abs-sum on every other parameter (must be exactly 0.0),
and the W-weighted share against the whole world-model group's abs-sum gradient of the total loss (live.groups_grad.wm); from train_log.jsonl (one row per 50 steps, the logged step's value)
the term and n_valid trajectory (first / last 10 rows, slope over the run); from summary.json the run's total n_valid and mean term.
  python -I reach_diag.py --out F:/TanitAD-scratch/v8proof/actcons180/diag/REACH_DIAG.json
"""
import argparse, glob, hashlib, json, os, sys

RUNS = "C:/Users/Admin/v8proof_runs"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rec = {"tool_sha256": sha(os.path.abspath(__file__)), "runs": {}}
    for d in sorted(glob.glob(f"{RUNS}/A157_*") + glob.glob(f"{RUNS}/A179_*")):
        name = os.path.basename(d)
        sc = json.load(open(f"{d}/selfcheck.json"))
        sm = json.load(open(f"{d}/summary.json"))
        rows = [json.loads(x) for x in open(f"{d}/train_log.jsonl") if x.strip().startswith("{")]
        p = sc.get("act_cons_probe")
        r = {"files": {k: sha(f"{d}/{k}") for k in ("selfcheck.json", "summary.json", "train_log.jsonl")}, "act_cons_on": bool(p)}
        if p:
            n_st = len(p["starts"])
            gsum = p["grad_norm_predictor_L2"] + p["grad_norm_macro_L2"] + p["grad_norm_act_embed"]
            wm_grp = (sc.get("live") or {}).get("groups_grad", {}).get("wm")
            ts = [x["act_cons"] for x in rows if "act_cons" in x]
            ns = [x["act_cons_n"] for x in rows if "act_cons_n" in x]
            k = max(1, len(ts) // 6)
            r.update({"w_act_cons": p["w_act_cons"], "probe_sha256": p["probe_sha256"],
                      "g0_term": p["term"], "g0_n_valid": p["n_valid"], "g0_valid_share": p["n_valid"] / (p["n_batch"] * n_st),
                      "g0_absgrad_predictor_L2": p["grad_norm_predictor_L2"], "g0_absgrad_macro_L2": p["grad_norm_macro_L2"], "g0_absgrad_act_embed": p["grad_norm_act_embed"],
                      "g0_absgrad_elsewhere": p["grad_abs_sum_elsewhere"], "g0_all_invalid_term": p["control_all_invalid_term"],
                      "g0_W_x_absgrad": p["w_act_cons"] * gsum, "g0_wm_group_absgrad_total_loss": wm_grp,
                      "g0_weighted_share_of_wm_group": (p["w_act_cons"] * gsum / wm_grp) if wm_grp else None,
                      "train_term_first_mean": mean(ts[:k]), "train_term_last_mean": mean(ts[-k:]), "train_term_min": min(ts), "train_term_max": max(ts),
                      "train_n_valid_first_mean": mean(ns[:k]), "train_n_valid_last_mean": mean(ns[-k:]), "train_rows": len(ts), "train_window_rows_each_end": k,
                      "train_steps_logged": [rows[0]["step"], rows[-1]["step"]],
                      "train_any_zero_term": any(t == 0.0 for t in ts), "train_any_zero_n": any(n == 0.0 for n in ns),
                      "summary_n_valid": sm.get("act_cons_n_valid"), "summary_term_mean": sm.get("act_cons_term_mean"), "summary_steps": sm.get("steps"),
                      "summary_valid_share": (sm.get("act_cons_n_valid") or 0) / (sm.get("steps", 1) * 64 * n_st),
                      "summary_seconds": sm.get("seconds")})
        else:
            r.update({"summary_seconds": sm.get("seconds"), "summary_steps": sm.get("steps"), "wm_group_absgrad_total_loss": (sc.get("live") or {}).get("groups_grad", {}).get("wm")})
        rec["runs"][name] = r
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=1)
    hdr = ["run", "W", "g0_term", "g0_share", "abs_pred", "abs_macro", "abs_emb", "else", "Wg/wm", "term_first", "term_last", "n_first", "n_last", "run_share", "sec"]
    print(" | ".join(hdr))
    for n, r in rec["runs"].items():
        if r["act_cons_on"]:
            print(" | ".join([n, f"{r['w_act_cons']:.3g}", f"{r['g0_term']:.3f}", f"{r['g0_valid_share']:.3f}", f"{r['g0_absgrad_predictor_L2']:.4g}", f"{r['g0_absgrad_macro_L2']:.4g}",
                              f"{r['g0_absgrad_act_embed']:.4g}", repr(r['g0_absgrad_elsewhere']), f"{r['g0_weighted_share_of_wm_group']:.3g}", f"{r['train_term_first_mean']:.3f}",
                              f"{r['train_term_last_mean']:.3f}", f"{r['train_n_valid_first_mean']:.1f}", f"{r['train_n_valid_last_mean']:.1f}", f"{r['summary_valid_share']:.3f}",
                              f"{r['summary_seconds']:.0f}"]))
        else:
            print(f"{n} | off | sec {r['summary_seconds']:.0f}")


if __name__ == "__main__":
    sys.exit(main())
