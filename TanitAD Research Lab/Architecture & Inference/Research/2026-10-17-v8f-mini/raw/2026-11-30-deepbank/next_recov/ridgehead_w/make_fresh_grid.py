"""make_fresh_grid.py -- the FRESH-form window grid of the 141 TRAINING clips (PREREG_RIDGEHEAD_W, Fit).
Rule (MEASURED below on the 141 eval clips, then applied to the training clips): fresh windows of a clip = t = 3, 7, 11, ... , 31 followed by the clip's aged windows
(35, 39, ... while t + 30 <= n_frames - 2).  Checked here: for every eval clip, strat1/read/inputs/eval_grid_windows.json == [3..31] + lever3/read_inputs/grid_p30.json (all 141 clips, 2,399 windows).
The training grid = trainclip/grid_trainclip.json (aged windows, 1,271) with [3..31] prepended per clip.  Writes RW/FIT_GRID_FRESH.json (+ the check).  usage: python -I -X utf8 make_fresh_grid.py"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
EVAL_FRESH = "F:/TanitAD-scratch/strat1/read/inputs/eval_grid_windows.json"
EVAL_AGED = "F:/TanitAD-scratch/rollhist/lever3/read_inputs/grid_p30.json"
TRAIN_AGED = NR + "/trainclip/grid_trainclip.json"
EARLY = list(range(3, 32, 4))


def build(ev_fresh, ev_aged, tr_aged):
    """-> (grid dict, check dict); the check must pass or the grid is not written"""
    bad = [c for c in ev_fresh["order"] if ev_fresh["windows"][c] != EARLY + ev_aged["windows"][c]]
    chk = {"eval_clips": len(ev_fresh["order"]), "eval_clips_where_rule_fails": len(bad), "eval_fresh_windows": sum(len(v) for v in ev_fresh["windows"].values()),
           "rule_ok": bool(not bad and ev_fresh["order"] == ev_aged["order"] and sum(len(v) for v in ev_fresh["windows"].values()) == ev_fresh["n_windows"])}
    g = dict(tr_aged)
    g["windows"] = {c: EARLY + list(tr_aged["windows"][c]) for c in tr_aged["order"]}
    g["n_windows"] = sum(len(v) for v in g["windows"].values())
    g["source"] = "make_fresh_grid.py (RW): t = 3, 7, ..., 31 + the aged windows of trainclip/grid_trainclip.json; the rule reproduces the 141 eval clips' fresh grid exactly"
    return g, chk


def main():
    ld = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731
    g, chk = build(ld(EVAL_FRESH), ld(EVAL_AGED), ld(TRAIN_AGED))
    assert chk["rule_ok"], chk
    out = HERE + "/FIT_GRID_FRESH.json"
    json.dump(g, open(out, "w", encoding="utf-8"))
    chk.update({"train_clips": len(g["order"]), "train_fresh_windows": g["n_windows"], "out": out, "sha256": hashlib.sha256(open(out, "rb").read()).hexdigest()})
    json.dump(chk, open(HERE + "/FIT_GRID_FRESH.check.json", "w", encoding="utf-8"), indent=1)
    print(chk)


if __name__ == "__main__":
    main()
