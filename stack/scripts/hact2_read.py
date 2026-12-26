#!/usr/bin/env python3
"""Reads HAct 2.

    hact2_read.py infer  --run DIR --pack F --cells F --out F [--off L] [--future copy|swap] [--views o,m,...]      scores of all 149 plans -> res [n, 149, 3] in the form of ``hact_read.py`` (its picks, families and official check then apply)
    hact2_read.py wm     --run DIR --pack F --cells F --out F.json                                 where road users will be: imagined maps against the model's own present map left as it is
    hact2_read.py table  --pack F --arms NAME=F[+F2] ... [--against NAME ...] --out F.json         points, sub-scores, command, direction and distance to the human per arm; paired differences over logs

``res`` holds score minus the standardised key in its first column, so that key plus residual is this model's score and ``hact_read.pick`` gives its pick."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import hact_read as R1  # noqa: E402

COLS = ("NC", "DAC", "TTC", "C", "EP")


def cmd_infer(a) -> int:
    import hact2_train as TR
    import torch
    m, k = TR.load_model(os.path.join(a.run, "final.pt"), "cuda")
    d = TR.Scenes(a.pack, a.cells, "cuda", older=m.cfg.older)
    if d.rec["tap"] != k["cells"]["tap"]:
        raise SystemExit("ZZREFUSE_infer: cells of another encoder block")
    TR.same_eyes(m, d.rec, os.path.join(a.run, "final.pt"))
    if a.future == "copy":
        m.cfg.future = "copy"
    o = TR.infer(m, d, off=tuple(a.off), swap=a.future == "swap", views=tuple(a.views.split(",")))
    z = R1.std64(np.load(a.pack)["key"])
    res = np.zeros((*z.shape, 3), np.float64)
    ok = np.isfinite(o["score"])
    res[..., 0][ok] = (o["score"] - np.where(np.isfinite(z), z, 0))[ok]
    np.savez(a.out, token=d.token, res=res, sub=np.concatenate([o["ok"], o["ep"][..., None]], -1), prog=o["prog"], p_ref=o["p_ref"], views=np.array(a.views), **({"gap": o["gap"].astype(np.float16)} if "gap" in o else {}))
    print("ZZH2_INFER", a.out, len(res), "scenes, largest change of a score", float(np.abs(res).max()))
    return 0


WM_T = {0: (0.5, 1.0, 1.5, 2.0), 1: (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)}


def users_later(m, b: dict) -> dict:
    """Per scene, level and time: how badly the map of road users is off (the training's own measure, inside the camera's 120 degrees), imagined and with the present map left as it is -> {level: [B, 2, times]}."""
    import torch
    import torch.nn.functional as F
    from tanitad.models import hact2 as H
    import hact2_train as TR
    o = m.score(**TR.score_inputs(b))
    occ = H.occupancy(b["box"].float(), b["box_ok"], b["kind"], m.cell_xy).float()
    fan = (m.cell_xy[..., 1].abs() < 1.8 * m.cell_xy[..., 0]).float()
    tb, out = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0), {}
    for lv, ts in WM_T.items():
        t, v = occ[:, [tb.index(q) for q in ts]], b["box_t"][:, [tb.index(q) for q in ts]]
        r = []
        for z in (o["fut"][lv], o["z"][lv][:, None].expand(-1, len(ts), -1, -1, -1)):
            x = m.occ(z.flatten(0, 1)).float().reshape(t.shape)
            l = F.binary_cross_entropy_with_logits(x, t, pos_weight=x.new_full((3, 1, 1), 3.0), reduction="none") * fan
            r.append((l.sum((-1, -2)).mean(2) / fan.sum()).masked_fill(~v, float("nan")))           # nothing is known after the end of a recording
        out[H.LEVELS[lv]] = torch.stack(r, 1)
    return out


def cmd_wm(a) -> int:
    import hact2_train as TR
    import torch
    m, _ = TR.load_model(os.path.join(a.run, "final.pt"), "cuda")
    d = TR.Scenes(a.pack, a.cells, "cuda", older=m.cfg.older)
    TR.same_eyes(m, d.rec, os.path.join(a.run, "final.pt"))
    E = {}
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, d.n, 32):
            r = torch.arange(i, min(i + 32, d.n), device="cuda")
            for k, v in users_later(m, d.batch(r, d.key[r].topk(2, -1).indices, 2)).items():
                E.setdefault(k, []).append(v.float().cpu())
    out = {}
    for k, v in E.items():
        v = torch.cat(v).double().numpy()
        lv = {"O": 0, "T": 1}[k]
        out[k] = {"times_s": WM_T[lv], "imagined": np.nanmean(v[:, 0], 0).round(5).tolist(), "left_as_it_is": np.nanmean(v[:, 1], 0).round(5).tolist(), "gain_over_still_pct": (100 * (1 - np.nanmean(v[:, 0], 0) / np.nanmean(v[:, 1], 0))).round(2).tolist(),
                  "still_minus_imagined": boot(np.nanmean(v[:, 1] - v[:, 0], 1), d.log.astype(str))}
        print("ZZH2_WM", k, json.dumps(out[k]))
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    return 0


def picks(P: dict, f: str) -> np.ndarray:
    q = np.load(f)
    if not np.array_equal(q["token"], P["token"]):
        raise SystemExit(f"ZZREFUSE_table {f}: other scenes")
    return R1.pick(P["key"], q["res"])


def values(P: dict, p: np.ndarray) -> dict:
    """Per scene, in points: what NAVSIM scores, and beside it the two rules it does not score and the distance to the human's place after 4 s."""
    i, t = np.arange(len(p)), P["terms"].astype(np.float64)
    v = {n: 100 * t[i, p, k] for k, n in enumerate(COLS)}
    v["PDMS"] = 100 * R1.TR_pdms(t)[i, p]
    v["zero"] = 100.0 * (v["PDMS"] <= 0)
    v["direction"] = 100 * P["ddc"][i, p].astype(np.float64)
    turn = P["cmd"] != 1
    v["command"] = np.where(turn, 100.0 * (P["off_cmd"][i, p] == 0), np.nan)
    v["human_m"] = np.where(P["log_ok"][:, 7], np.linalg.norm(P["fan"][i, p, 5] - P["log_xy"][:, 7], axis=-1), np.nan)
    return v


def boot(d: np.ndarray, log: np.ndarray, b: int = 2000, seed: int = 0) -> list:
    """Mean of the paired differences and its 95 % interval over a draw of logs."""
    w = np.isfinite(d)
    u, g = np.unique(log, return_inverse=True)
    s, c = np.bincount(g[w], d[w], len(u)), np.bincount(g[w], None, len(u)).astype(float)
    r = np.random.default_rng(seed).integers(0, len(u), (b, len(u)))
    x = s[r].sum(1) / np.maximum(c[r].sum(1), 1)
    return [float(s.sum() / c.sum()), *(float(q) for q in np.percentile(x, [2.5, 97.5]))]


def table(P: dict, arms: dict, against: list) -> dict:
    """``arms`` {name: [pick files, one per training seed]}. Every difference is the mean over seeds on one draw of logs."""
    log = P["log"].astype(str)
    val = {"planner": [values(P, R1.pick(P["key"], None))], **{n: [values(P, picks(P, f)) for f in fs] for n, fs in arms.items()}}
    out = {"scenes": len(log), "logs": len(set(log.tolist())), "level": {}, "difference": {}}
    for n, vs in val.items():
        out["level"][n] = {k: [round(float(np.nanmean(v[k])), 3) for v in vs] for k in vs[0]}
        for q in against:
            if n != q and q in val:
                out["difference"][f"{n} - {q}"] = {k: [round(x, 3) for x in boot(np.mean([v[k] for v in vs], 0) - np.mean([v[k] for v in val[q]], 0), log)] for k in vs[0]}
    best = 100 * np.where(np.isfinite(P["key"]), R1.TR_pdms(P["terms"].astype(np.float64)), 0).max(1)
    out["level"]["best plan"] = {"PDMS": [round(float(best.mean()), 3)]}
    return out


def cmd_table(a) -> int:
    z = np.load(a.pack)
    P = {k: z[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "fan", "log_xy", "log_ok", "city")}
    arms = {q.split("=")[0]: q.split("=")[1].split("+") for q in a.arms}
    out = table(P, arms, a.against)
    if a.by_city:
        out["city"] = {}
        for c in np.unique(P["city"]):
            w = P["city"] == c
            Q = {k: v[w] for k, v in P.items()}
            val = {n: np.mean([values(P, picks(P, f))["PDMS"][w] for f in fs], 0) for n, fs in arms.items()}
            b = values(Q, R1.pick(Q["key"], None))["PDMS"]
            out["city"][str(c)] = {"scenes": int(w.sum()), "planner": round(float(b.mean()), 2), **{n: [round(x, 2) for x in boot(v - b, Q["log"].astype(str))] for n, v in val.items()}}
            print("city", c, out["city"][str(c)])
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    for n, v in out["level"].items():
        print(f"{n:16s}", " ".join(f"{k} {'/'.join('%.2f' % x for x in q)}" for k, q in v.items()))
    for n, v in out["difference"].items():
        print(f"{n:24s}", " | ".join("%s %+.2f [%+.2f, %+.2f]%s" % (k, *q, "" if q[1] <= 0 <= q[2] else " *") for k, q in v.items()))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("infer")
    for f in ("run", "pack", "cells", "out"):
        p.add_argument("--" + f, required=True)
    p.add_argument("--off", nargs="*", default=[], choices=("O", "T", "S"))
    p.add_argument("--future", default="own", choices=("own", "copy", "swap"))
    p.add_argument("--views", default="o", help="layouts of the scene whose judgements are averaged, comma separated (hact2_train.VIEWS)")
    p = sp.add_parser("wm")
    for f in ("run", "pack", "cells", "out"):
        p.add_argument("--" + f, required=True)
    p = sp.add_parser("table")
    p.add_argument("--pack", required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--against", nargs="+", default=["planner"])
    p.add_argument("--by-city", action="store_true")
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"infer": cmd_infer, "wm": cmd_wm, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
