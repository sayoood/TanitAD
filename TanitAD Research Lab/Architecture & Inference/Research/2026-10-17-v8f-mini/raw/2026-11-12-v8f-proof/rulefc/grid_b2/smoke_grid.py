"""smoke_grid.py -- card PREREG_V8F_PROOF_ADD158 section 2: the smoke job (names nothing). Each arm: 200 steps on 100 fit, 20 held-out and 10 eval clips, the reference
read beside. Writes SMOKE.json with the seconds per step and per read clip, and the projection of the card's three runs; "stop" is true above 8 h.

  python -I smoke_grid.py --out <dir> --ref-ckpt <K25D head> --ref-sha <sha256>
"""
import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_grid_dev as TG  # noqa: E402

RUNS = (("G25DC", 2), ("G25D", 1))           # (arm, runs of it in the card)
N_FIT, N_HO, N_EV, STEPS, LIMIT_H = 3984, 443, 141, 30000, 8.0


def projection(per):
    hrs = {}
    for arm, m in per.items():
        hrs[arm] = (m["load_s_per_clip"] * N_FIT + m["s_per_step"] * STEPS + m["read_ho_s_per_clip"] * N_HO + m["read_ev_s_per_clip"] * N_EV + 60.0) / 3600.0
    total = sum(hrs[a] * n for a, n in RUNS if a in hrs)
    return {"hours_per_run": {k: round(v, 2) for k, v in hrs.items()}, "total_hours": round(total, 2), "limit_hours": LIMIT_H, "stop": bool(total > LIMIT_H)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-ckpt", required=True)
    ap.add_argument("--ref-sha", required=True)
    ap.add_argument("--extra", default="", help="tests only")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    res = {"card": "PREREG_V8F_PROOF_ADD158 + AM1 + AM2", "job": "smoke (names nothing)", "arms": {}}
    try:
        per = {}
        for arm, _ in RUNS:
            r = TG.main(["--arm", arm, "--out", os.path.join(a.out, arm), "--steps", "200", "--ckpt-every", "200", "--n-fit", "100", "--n-ho", "20", "--n-eval", "10",
                         "--ref-ckpt", a.ref_ckpt, "--ref-sha", a.ref_sha, "--no-marker"] + a.extra.split())
            res["arms"][arm] = {"error": r.get("error"), "controls": {k: v.get("PASS") for k, v in r.get("controls", {}).items()}, "timing": r.get("timing"),
                                "s_per_step": r.get("train", {}).get("s_per_step"), "guard": r.get("guard")}
            if r.get("error"):
                raise RuntimeError("%s: %s" % (arm, r["error"]))
            tm = r["timing"]
            per[arm] = {"s_per_step": r["train"]["s_per_step"], "load_s_per_clip": tm["load_fit_s"] / max(1, r["split"]["fit_used"]),
                        "read_ho_s_per_clip": tm["read_held_out_s"] / max(1, r["split"]["held_out"]), "read_ev_s_per_clip": tm["read_eval_s"] / max(1, r["split"]["eval"])}
        res["per_arm"] = per
        res["projection"] = projection(per)
    except Exception as ex:                                                                     # noqa: BLE001
        res["error"] = "%s: %s" % (type(ex).__name__, str(ex)[:500])
        res["traceback"] = traceback.format_exc()[-2000:]
        res["projection"] = {"stop": True}
    json.dump(res, open(os.path.join(a.out, "SMOKE.json"), "w", encoding="utf-8"), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=1, default=float), flush=True)
    return res


if __name__ == "__main__":
    main()
    sys.exit(0)
