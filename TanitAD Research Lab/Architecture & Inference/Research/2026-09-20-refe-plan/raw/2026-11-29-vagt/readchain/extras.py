#!/usr/bin/env python3
"""extras.py: the pieces of the VAGT read chain that vagt_check_run.py has functions for but no CLI (it is imported, never edited).
Sub-commands: preflight | tokens-first-sorted | det-spec | external | p2controls | quality.   Run under the NAVSIM venv (as the driver).  CPU only."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

READ = "E:/Projects/TanitAD-artifacts/vagt/read"
sys.path.insert(0, READ)
import vagt_check_run as V  # noqa: E402

HEADS = ("s0", "s1", "shuf")


def preflight(a):
    """every input path the driver hard-codes, plus coverage: HC40 metric cache for all 3,482 pairs under the roots in force, HC40 labels for all 40 logs, navtest metric cache for all tokens."""
    bad, ok = [], []

    def chk(p, what):
        (ok if os.path.exists(p) else bad).append(f"{what}: {p}")

    for n in ("CARD", "HC40_TOKENS", "HC40_TOKENS_JSON", "HC40_DUMP", "HC40_LAB", "NT_MC", "NT_PKL", "HC40_PKL", "NT_PROPOSALS", "NT_TRK", "F2_JSON", "F2_MERGED"):
        chk(getattr(V, n), n)
    for i, t in enumerate(V.NT_TABLES):
        chk(t, f"NT_TABLES[{i}]")
    V.need_card_frozen()
    pairs = [ln.split() for ln in open(V.HC40_TOKENS, encoding="utf-8") if ln.strip()]
    logs = sorted({p[0] for p in pairs})
    roots = [r for r in os.environ.get("VAGT_HC40_MC", "").split(";") if r] + V.HC40_MC_ROOTS
    print(f"HC40 mc roots in force (VAGT_HC40_MC first): {roots}")
    have = sum(1 for lg, t in pairs if any(os.path.exists(f"{r}/{lg}/unknown/{t}/metric_cache.pkl") for r in roots))
    print(f"HC40 metric cache coverage: {have}/{len(pairs)} pairs over {len(logs)} logs")
    if have != len(pairs):
        bad.append(f"HC40 metric cache covers only {have}/{len(pairs)}: set VAGT_HC40_MC / rebuild with mc_build_hc40.py")
    miss_lab = [lg for lg in logs if not os.path.exists(f"{V.HC40_LAB}{lg}.lab.npz")]
    print(f"HC40 label files (tr_* tables): {len(logs) - len(miss_lab)}/{len(logs)}")
    if miss_lab:
        bad.append(f"HC40 lab.npz missing for {len(miss_lab)} logs, first {miss_lab[0]}")
    miss_pkl = [lg for lg in logs if not os.path.exists(f"{V.HC40_PKL}{lg}.pkl")]
    print(f"HC40 navsim pickles (GT0 route): {len(logs) - len(miss_pkl)}/{len(logs)}")
    if miss_pkl:
        bad.append(f"HC40 pickles missing for {len(miss_pkl)} logs")
    sd = V.SetData("navtest")
    ntm = [t for t in sd.tokens if not os.path.exists(V.mc_path("navtest", sd.log[t], t))]
    ntp = sorted({sd.log[t] for t in sd.tokens if not os.path.exists(f"{V.NT_PKL}{sd.log[t]}.pkl")})
    print(f"navtest metric cache: {len(sd.tokens) - len(ntm)}/{len(sd.tokens)}; navtest pickles missing for {len(ntp)} logs")
    if ntm:
        bad.append(f"navtest metric cache missing for {len(ntm)} tokens")
    if ntp:
        bad.append(f"navtest pickles missing for {len(ntp)} logs")
    f2 = json.load(open(V.F2_JSON)).get("outcome")
    print(f"gate F2 outcome: {f2!r}")
    if f2 != V.F2_STANDS:
        bad.append(f"gate F2 reads {f2!r}: calibrate refuses")
    print(f"paths ok {len(ok)}, bad {len(bad)}")
    for b in bad:
        print("BLOCKER:", b)
    sys.exit(5 if bad else 0)


def tokens_first_sorted(a):
    z = np.load(a.dump, allow_pickle=True)
    t = sorted(str(x) for x in z["token"])[:a.n]
    Path(a.out).write_text("\n".join(t) + "\n")
    print(f"{len(t)} tokens -> {a.out}")


def det_spec(a):
    s = json.load(open(a.spec))
    for arm in s["arms"]:
        if arm.get("head"):
            arm["head"] = arm["head"].replace("navtest__", "navtest_det__")
            assert "navtest_det__" in arm["head"], arm["head"]
    Path(a.out).write_text(json.dumps(s, indent=1))
    print(f"{len(s['arms'])} arms (heads -> navtest_det) -> {a.out}")


def _p(x):
    return "PASS" if x else "FAIL"


def external(a):
    """CTRL-ID, CTRL-PLAN (navtest + HC40, three heads), CTRL-DET (3 heads), CTRL-MONO (ii), optional C-SHUF/C-SHIFT -> EXTERNAL.json (PASS/FAIL strings = the driver's --external) + EXTERNAL_DETAIL.json."""
    dd = a.dd
    det, ext = {}, {}
    nt = V.load_bits(a.nt_bits)
    full_nt = V.load_navtest()
    c1n = full_nt.subset(nt["tokens"])
    det["CTRL-ID"] = V.ctrl_id(c1n)
    ext["CTRL-ID"] = _p(det["CTRL-ID"]["PASS"])
    z = np.load(V.NT_PROPOSALS, allow_pickle=True)
    pos = {str(t): i for i, t in enumerate(z["token"])}
    for h in HEADS:
        d = V.HeadDump(f"{dd}/navtest__{h}.npz")
        c1 = full_nt.subset(sorted(d.tokens))
        r = V.ctrl_plan(d, c1, z["proposals"][[pos[t] for t in c1.tokens]])
        det[f"CTRL-PLAN-navtest-{h}"] = r
        ext[f"CTRL-PLAN-navtest-{h}"] = _p(r["logits_bit_equal"] and r["pick_equal"] and r["proposals_bit_equal"])
    hd = np.load(V.HC40_DUMP, allow_pickle=True)
    hpos = {str(t): i for i, t in enumerate(hd["token"])}
    full_hc = V.load_hc40()
    for h in HEADS:
        d = V.HeadDump(f"{dd}/hc40__{h}.npz")
        c1 = full_hc.subset(sorted(d.tokens))
        r = V.ctrl_plan(d, c1, hd["props8"][[hpos[t] for t in c1.tokens]])
        det[f"CTRL-PLAN-hc40-{h}"] = r
        ext[f"CTRL-PLAN-hc40-{h}"] = _p(r["logits_bit_equal"] and r["pick_equal"] and r["proposals_bit_equal"])
    db = V.load_bits(a.det_bits)
    ix = [nt["tokens"].index(t) for t in db["tokens"]]
    for h, arm in (("s0", "VA"), ("s1", "VA-r"), ("shuf", "VA-SHUF")):
        A, Bd = V.HeadDump(f"{dd}/navtest__{h}.npz"), V.HeadDump(f"{dd}/navtest_det__{h}.npz")
        ba = {k + arm: nt[k][arm][ix] for k in ("nc", "ttc")}
        bb = {k + arm: db[k][arm] for k in ("nc", "ttc")}
        r = V.ctrl_det(A, Bd, ba, bb, db["tokens"])
        det[f"CTRL-DET-{h}"] = {**r, "n_tokens": len(db["tokens"])}
        ext[f"CTRL-DET-{h}"] = _p(r["PASS"])
    hb = V.load_bits(a.hc40_bits)
    for hn in ("HA-s0", "HA-s1"):
        arms = {float(x["name"].split("@")[1]): x["name"] for x in hb["spec"]["arms"] if x["name"].startswith(hn + "@")}
        if arms:
            r = V.ctrl_mono_tau({t: hb["nc"][n] for t, n in arms.items()}, {t: hb["ttc"][n] for t, n in arms.items()})
            det[f"CTRL-MONO-ii-{hn}"] = r
            ext[f"CTRL-MONO-ii-{hn}"] = _p(r["PASS"])
    if a.p2 and os.path.exists(a.p2):
        p2 = json.load(open(a.p2))
        for k in ("C-SHUF", "C-SHIFT"):
            det[k] = p2[k]
            ext[k] = _p(p2[k]["PASS"])
    Path(a.out).write_text(json.dumps(ext, indent=1))
    Path(a.out).with_name("EXTERNAL_DETAIL.json").write_text(json.dumps(det, indent=1, default=str))
    print(json.dumps(ext))
    sys.exit(0)   # a FAIL is a result for the ladder, not a chain failure


def p2controls(a):
    """C-SHUF / C-SHIFT from the HC40 phase-2 bits (VA, VA-SHIFT3, VA-CV, VA-SHUF at tau*_0, R*)."""
    calib = json.load(open(a.calib))
    R, tau0 = calib["R_star"], calib["tau_star_0"]
    b = V.load_bits(a.bits)
    c1 = V.load_hc40().subset(b["tokens"])
    B = V.Boot(c1.logs)
    gain = {n: V.arm_eval(c1, V.survive(b["nc"][n], b["ttc"][n]), R, B)["pdms"]["point"] for n in ("VA", "VA-SHIFT3")}
    labels = V.LabelSource("hc40")
    tl = list(zip(c1.tokens, c1.logs))
    r0 = V.vehicle_recall_2m(V.HeadDump(f"{a.dd}/hc40__s0.npz"), tau0, labels, tl)
    rs = V.vehicle_recall_2m(V.HeadDump(f"{a.dd}/hc40__shuf.npz"), tau0, labels, tl)
    out = {"C-SHIFT": V.c_shift(gain["VA-SHIFT3"], gain["VA"]), "C-SHUF": {**V.c_shuf(rs["recall"], r0["recall"]), "s0": r0, "shuf": rs}, "tau_star_0": tau0, "R_star": R, "tokens": c1.N}
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k]["PASS"] for k in ("C-SHIFT", "C-SHUF")}))


def quality(a):
    """card section 6, reported not deciding: veto quality on C1's picks (navtest VA / VA-r under R*, HC40 HA-s0@tau*_0 / HA-s1@tau*_1), perception recall/precision + forecast ADE/FDE on HC40 at tau*."""
    calib = json.load(open(a.calib))
    out = {"tool": "readchain/extras.quality/1", "R_star": calib["R_star"], "note": "reported, not deciding (card section 6)"}
    nt = V.load_bits(a.nt_bits)
    c1n = V.load_navtest().subset(nt["tokens"])
    for arm in ("VA", "VA-r"):
        out[f"veto_quality_navtest_{arm}"] = V.veto_quality(c1n, V.survive(nt["nc"][arm], nt["ttc"][arm]))
    hb = V.load_bits(a.hc40_bits)
    c1h = V.load_hc40().subset(hb["tokens"])
    labels = V.LabelSource("hc40")
    tl = list(zip(c1h.tokens, c1h.logs))
    for h, hn, key in (("s0", "HA-s0", "tau_star_0"), ("s1", "HA-s1", "tau_star_1")):
        tau = calib.get(key)
        if tau is None:
            out[f"hc40_{h}"] = f"NOT CALIBRATED ({key} is None)"
            continue
        arm = f"{hn}@{tau:.2f}"
        out[f"veto_quality_hc40_{h}"] = V.veto_quality(c1h, V.survive(hb["nc"][arm], hb["ttc"][arm]))
        out[f"perception_forecast_hc40_{h}"] = V.perception_forecast(V.HeadDump(f"{a.dd}/hc40__{h}.npz"), tau, labels, tl)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print("quality ->", a.out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="c", required=True)
    sp.add_parser("preflight")
    t = sp.add_parser("tokens-first-sorted")
    t.add_argument("--dump", required=True); t.add_argument("--n", type=int, required=True); t.add_argument("--out", required=True)
    d = sp.add_parser("det-spec")
    d.add_argument("--spec", required=True); d.add_argument("--out", required=True)
    e = sp.add_parser("external")
    for k in ("dd", "nt-bits", "det-bits", "hc40-bits", "out"):
        e.add_argument("--" + k, required=True)
    e.add_argument("--p2")
    p = sp.add_parser("p2controls")
    for k in ("bits", "calib", "dd", "out"):
        p.add_argument("--" + k, required=True)
    q = sp.add_parser("quality")
    for k in ("nt-bits", "hc40-bits", "calib", "dd", "out"):
        q.add_argument("--" + k, required=True)
    a = ap.parse_args()
    {"preflight": preflight, "tokens-first-sorted": tokens_first_sorted, "det-spec": det_spec, "external": external, "p2controls": p2controls, "quality": quality}[a.c](a)


if __name__ == "__main__":
    main()
