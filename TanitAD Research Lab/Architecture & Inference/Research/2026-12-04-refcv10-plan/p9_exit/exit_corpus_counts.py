"""PI 12-06: "Regarding exit: yes, the question how should we create this in our training corpus from the AV data set".
Counts, on the v9 label release (train4572 and eval139): rows / clips carrying a TAKE_EXIT_L / TAKE_EXIT_R tactical goal (CoT provenance),
the nav token they are fed today, the ego speed, and whether the geometric turn rule (is_turn) fires on them; plus any strategic exit tokens.
No clip ids are printed.  Usage: python exit_corpus_counts.py <out.json>"""
import json, sys
import numpy as np

sys.path.insert(0, "C:/Users/Admin/tanitad-push-export-none")  # unused; the vocab is read from the label manifest below
REL = {"train4572": "E:/refcv8_eval_kit/data/refcv8_v9labels/release_train4572/v9_labels_train.npz",
       "eval139": "E:/refcv8_eval_kit/data/refcv8_v9labels/release/v9_labels_eval139.npz"}
GOAL22 = None
out = {}
for name, p in REL.items():
    z = np.load(p, allow_pickle=False)
    if GOAL22 is None:
        man = p.replace(".npz", ".manifest.json")
        try:
            m = json.load(open(man, encoding="utf-8"))
            GOAL22 = next(v for k, v in m["vocab"].items() if isinstance(v, list) and "TAKE_EXIT_R" in v)
        except Exception:
            GOAL22 = None
    out[name] = {"goal_vocab_found": GOAL22 is not None}
    if GOAL22 is None:
        continue
    gy, gw = z["row__goal_y"].astype(np.int64), z["row__goal_w"].astype(np.int64)
    nav = z["row__nav_token"]
    v = z["row__v_now_ms"]
    isturn = z["row__turn_is_turn"]
    dyaw = z["row__turn_dyaw_deg"]
    row_clip = np.repeat(np.arange(len(z["clip__n_rows"])), z["clip__n_rows"].astype(int))
    assert len(row_clip) == len(gy), (len(row_clip), len(gy))
    for g in ("TAKE_EXIT_L", "TAKE_EXIT_R", "TURN_L", "TURN_R"):
        b = 1 << GOAL22.index(g)
        pos = ((gy & b) > 0) & ((gw & b) > 0)
        n = int(pos.sum())
        r = {"rows": n, "clips": int(len(np.unique(row_clip[pos])))}
        if n:
            r["fed_nav"] = {k: int((nav[pos] == i).sum()) for i, k in enumerate(("FOLLOW_ROAD", "TURN_L", "TURN_R"))}
            r["fed_nav_other_or_nan"] = int(n - sum(r["fed_nav"].values()))
            r["v_now_ms_median"] = round(float(np.nanmedian(v[pos])), 2)
            r["is_turn_true"] = int(np.nansum(isturn[pos] > 0.5))
            r["abs_dyaw_deg_median_where_turn_segment"] = round(float(np.nanmedian(np.abs(dyaw[pos]))), 1) if np.isfinite(dyaw[pos]).any() else None
        out[name][g] = r
    out[name]["n_rows"], out[name]["n_clips"] = int(len(gy)), int(len(z["clip__n_rows"]))
    out[name]["strategic_keys"] = [k for k in z.files if "strat" in k.lower()][:12]
out["goal_vocab"] = GOAL22
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "goal_vocab"}, indent=1))
