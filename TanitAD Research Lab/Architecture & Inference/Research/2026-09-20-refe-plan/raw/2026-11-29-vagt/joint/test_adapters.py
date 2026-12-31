#!/usr/bin/env python3
"""test_adapters.py -- synthetic-fixture tests for B-J1: the VT / VA dump adapters (schemas cited in joint_read.py), refusals, bars, the sec. 6 outcome ladder,
CTRL-J-T (CSV compare + seam picks export), read_joint end to end, the `read` CLI path, and calib_d7 (R*_J guards g1-g3, BLOCKED, refusals).
No real head output exists: every fixture is built from the writers' schemas.  Plain asserts; exit non-zero on any FAIL.  usage: test_adapters.py [--scratch DIR]"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calib_d7 as CD  # noqa: E402
import joint_read as J  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (("  " + str(detail)) if detail != "" else ""), flush=True)
    return bool(cond)


def refuses(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except SystemExit as e:
        return str(e)
    except Exception as e:                                   # a crash is not a refusal
        return None if not isinstance(e, (AssertionError,)) else "ASSERT:" + str(e)
    return None


def make_c1(N=240, nlogs=12, seed=0, full=False):
    rng = np.random.default_rng(seed)
    toks = sorted({"%016x" % int(rng.integers(1 << 40, 1 << 60)) for _ in range(N)})
    N = len(toks)
    logs = [f"2021.log{i % nlogs:02d}" for i in range(N)]
    S = rng.normal(0, 1, (N, J.NPROP, 6)).astype(np.float32)
    kship = J.agg32(S).argmax(1)
    T = {m: (rng.random((N, J.NPROP)) > 0.15).astype(np.float64) for m in ("nc", "dac", "ttc", "ddc")}
    T["ep"] = rng.random((N, J.NPROP))
    T["c"] = np.ones((N, J.NPROP))
    T["pdms"] = T["nc"] * T["dac"] * T["ttc"] * (0.5 + 0.5 * T["ep"])
    return J.C1Set(toks, logs, S, kship, T, full=full)


def write_vt(path, c1, rng, extra_tokens=0, drop=None, dup=False, nan=False, bad_kship=False, drop_key=None):
    order = rng.permutation(c1.N)
    toks = np.array([c1.tokens[i] for i in order])
    d = {"token": toks, "s_plan": (c1.S[order] + 1e-3).astype(np.float32), "k_ship": c1.kship[order].copy()}
    truth = {}
    for h in ("s0", "s1", "SHUF"):
        dk = rng.normal(0, 1, (c1.N, J.NPROP))
        truth[h] = dk                                        # canonical order
        d["dk_HT_" + h] = dk[order]
    if nan:
        d["dk_HT_s0"][0, 0] = np.nan
    if bad_kship:
        d["k_ship"][3] = (d["k_ship"][3] + 1) % 64
    if drop is not None:
        keep = np.arange(c1.N) != drop
        d = {k: v[keep] for k, v in d.items()}
    if dup:
        d = {k: np.concatenate([v, v[:1]]) for k, v in d.items()}
    if extra_tokens:
        k = extra_tokens
        d["token"] = np.concatenate([d["token"], np.array(["%016x" % (i + 7) for i in range(k)])])
        d["s_plan"] = np.concatenate([d["s_plan"], rng.normal(0, 1, (k, J.NPROP, 6)).astype(np.float32)])
        d["k_ship"] = np.concatenate([d["k_ship"], np.zeros(k, d["k_ship"].dtype)])
        for h in ("s0", "s1", "SHUF"):
            d["dk_HT_" + h] = np.concatenate([d["dk_HT_" + h], rng.normal(0, 1, (k, J.NPROP))])
    if drop_key:
        d.pop(drop_key)
    np.savez(path, **d)
    return truth


def write_va_bits(dirp, c1, rng, arms, shards=2, calib_sha="abc123", skip_done=False, dup_token=False):
    dirp = Path(dirp)
    shutil.rmtree(dirp, ignore_errors=True)
    dirp.mkdir(parents=True)
    spec = {"set": "navtest", "arms": arms, "calib_sha256": calib_sha}
    (dirp / "SPEC.json").write_text(json.dumps(spec, sort_keys=True, indent=1))
    truth = {a["name"]: {"nc": (rng.random((c1.N, J.NPROP)) > 0.3).astype(np.float64) * rng.random((c1.N, J.NPROP)),
                         "ttc": (rng.random((c1.N, J.NPROP)) > 0.3).astype(np.float64) * rng.random((c1.N, J.NPROP))} for a in arms}
    order = rng.permutation(c1.N)
    for s in range(shards):
        ix = order[s::shards]
        R = {"token": np.array([c1.tokens[i] for i in ix])}
        for a in arms:
            R["nc__" + a["name"]] = truth[a["name"]]["nc"][ix]
            R["ttc__" + a["name"]] = truth[a["name"]]["ttc"][ix]
            R["na__" + a["name"]] = np.zeros(len(ix), int)
        if dup_token and s == 1:
            R = {k: np.concatenate([v, v[:1]]) for k, v in R.items()}
            R["token"][-1] = np.array([c1.tokens[i] for i in order[0::shards]])[0]
        np.savez(dirp / f"bits_{s}of{shards}_part0000.npz", **R)
        if not skip_done:
            (dirp / f"DONE_{s}of{shards}").write_text("n\n")
    return truth


ARMS = [{"name": "VA", "src": "head", "tau": 0.3, "mapfree": True, "mode": "fut"}, {"name": "VA-r", "src": "head", "tau": 0.2, "mapfree": True, "mode": "fut"},
        {"name": "VA-SHUF", "src": "head", "tau": 0.3, "mapfree": True, "mode": "fut"}, {"name": "VA-GT0", "src": "gt0", "mapfree": True, "mode": "gt_sc"}]


def ci(point, lo=None, hi=None):
    return {"point": point, "lo": point - 1 if lo is None else lo, "hi": point + 1 if hi is None else hi}


def mk_ev(pdms=(0.5, 0.2, 0.8), **over):
    ev = {m: ci(0.0, -0.5, 0.5) for m in J.SUBS + ("ddc",)}
    ev["pdms"] = ci(*pdms)
    ev.update({k: ci(*v) for k, v in over.items()})
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default="F:/vagt_run/tmp/joint_bj1/fix")
    a = ap.parse_args()
    sc = Path(a.scratch)
    shutil.rmtree(sc, ignore_errors=True)
    sc.mkdir(parents=True)
    rng = np.random.default_rng(7)
    c1 = make_c1()
    check("synthetic C1: k_ship == argmax agg32, tokens unique", (J.agg32(c1.S).argmax(1) == c1.kship).all() and len(set(c1.tokens)) == c1.N, f"N={c1.N}")

    # ------------------------------------------------------------------ VT adapter
    p = sc / "nt.npz"
    truth = write_vt(p, c1, rng)
    vt = J.load_vt_dump(p, c1)
    dk = np.empty((c1.N, J.NPROP))
    dk[vt["index"]] = vt["dk"]["s0"]
    check("VT adapter: dk rows land on the right TOKEN despite a shuffled file order", np.array_equal(dk, truth["s0"]), f"s_plan max diff {vt['s_plan_max_abs_diff_vs_trk_c1']:.1e}")
    ok = J.vt_ok_from_dk(dk, 0.5)
    check("VT rule: survives iff d_k >= m* (equality survives; vdt_read.veto_pick)", np.array_equal(ok, truth["s0"] >= 0.5) and bool(J.vt_ok_from_dk(np.array([0.5]), 0.5)[0]) and not bool(J.vt_ok_from_dk(np.array([0.4999]), 0.5)[0]))
    check("VT rule: m* = None (CAL-NULL) is refused, never defaulted", refuses(J.vt_ok_from_dk, dk, None) is not None)
    for nm, kw in (("duplicate token", {"dup": True}), ("missing token", {"drop": 5}), ("NaN in dk", {"nan": True}), ("k_ship != C1's pick", {"bad_kship": True}), ("missing key dk_HT_s1", {"drop_key": "dk_HT_s1"}),
                   ("a token outside the C1 table", {"extra_tokens": 3})):
        pp = sc / "nt_bad.npz"
        write_vt(pp, c1, rng, **kw)
        msg = refuses(J.load_vt_dump, pp, c1)
        check(f"VT adapter REFUSES: {nm}", msg is not None and msg.startswith("REFUSED"), msg)
    pp = sc / "nt_extra.npz"
    tr2 = write_vt(pp, c1, rng, extra_tokens=3)
    vt2 = J.load_vt_dump(pp, c1, allow_subset=True, allow_extra=True)
    d2 = np.empty((c1.N, J.NPROP))
    d2[vt2["index"]] = vt2["dk"]["s0"]
    check("VT HC40 route (allow_extra): a superset dump keeps only the card-list tokens, correctly aligned", np.array_equal(d2, tr2["s0"]) and len(vt2["index"]) == c1.N)

    # ------------------------------------------------------------------ VA adapter
    bt = write_va_bits(sc / "va", c1, rng, ARMS)
    bd = J.load_va_bits_dir(sc / "va")
    ok, ix = J.va_ok_from_bits(bd, "VA", c1, expect_tau=0.3, expect_calib_sha="abc123")
    full = np.empty((c1.N, J.NPROP), bool)
    full[ix] = ok
    exp = (bt["VA"]["nc"] > 0) & (bt["VA"]["ttc"] > 0)
    check("VA adapter: survive = NC > 0 and TTC > 0, aligned by token across shuffled shards", np.array_equal(full, exp) and len(bd["tokens"]) == c1.N)
    for nm, fn in (("a tau different from CALIB's", lambda: J.va_ok_from_bits(bd, "VA", c1, expect_tau=0.4)),
                   ("a different CALIB sha256", lambda: J.va_ok_from_bits(bd, "VA", c1, expect_calib_sha="zzz")),
                   ("an arm that is not in the spec", lambda: J.va_ok_from_bits(bd, "VA-X", c1)),
                   ("a non-MF-T arm", lambda: J.va_ok_from_bits({**bd, "spec": {"arms": [{"name": "VA", "mapfree": False}]}}, "VA", c1)),
                   ("a missing DONE marker", lambda: (write_va_bits(sc / "va2", c1, rng, ARMS, skip_done=True), J.load_va_bits_dir(sc / "va2"))),
                   ("a token duplicated across parts", lambda: (write_va_bits(sc / "va3", c1, rng, ARMS, dup_token=True), J.load_va_bits_dir(sc / "va3")))):
        msg = refuses(fn)
        check(f"VA adapter REFUSES: {nm}", msg is not None and (msg.startswith("REFUSED") or msg.startswith("INCOMPLETE")), msg)
    sub = c1.subset(c1.tokens[:100])
    msg = refuses(J.va_ok_from_bits, bd, "VA", sub)
    check("VA adapter REFUSES a token set that is not equal to the C1 set (navtest: set equality)", msg is not None and msg.startswith("REFUSED"), msg)

    # ------------------------------------------------------------------ bars and the sec. 6 ladder
    good = {"J": mk_ev((0.5, 0.2, 0.8)), "J-r": mk_ev((0.4, 0.1, 0.7)), "J-SHUF": mk_ev((0.0, -0.3, 0.3))}
    b = J.bars(good)
    check("bars: P1 P2 G R X all hold on a good arm set", b["P1"] and b["P2"] and b["G"] and b["R"] and b["X"] is True, {k: b[k] for k in ("P1", "P2", "G", "R", "X")})
    check("bars: P2 is >= 0.2316 (boundary: 0.2316 meets, 0.2315 does not)", J.bars({**good, "J": mk_ev((0.2316, 0.1, 0.5))})["P2"] and not J.bars({**good, "J": mk_ev((0.2315, 0.1, 0.5))})["P2"])
    check("bars: G strict on DAC (no DAC exception): DAC CI-hi < 0 fails", J.bars({**good, "J": mk_ev((0.5, 0.2, 0.8), dac=(-0.3, -0.6, -0.1))})["G_separated_worse"] == ["dac"])
    check("bars: G does NOT judge DDC", J.bars({**good, "J": {**mk_ev(), "ddc": ci(-1, -2, -0.5)}})["G"] is True)
    check("bars: R needs J-r P1 and G; J-r with a separated-worse TTC fails R", J.bars({**good, "J-r": mk_ev((0.4, 0.1, 0.7), ttc=(-0.3, -0.6, -0.1))})["R"] is False)
    check("bars: no J-r -> R fails with a reason", J.bars({**good, "J-r": None})["R"] is False)
    check("bars: X holds only if J-SHUF does NOT meet P1", J.bars({**good, "J-SHUF": mk_ev((0.5, 0.1, 0.9))})["X"] is False)
    O = J.outcome
    gb = J.bars(good)
    check("ladder: X meets P1 -> INVALID (even if everything else is fine)", O(J.bars({**good, "J-SHUF": mk_ev((0.5, 0.1, 0.9))}), controls_ok=True)["outcome"] == "INVALID")
    check("ladder: a failed control -> INVALID", O(gb, controls_ok=False)["outcome"] == "INVALID")
    check("ladder: INVALID outranks BLOCKED", O(gb, controls_ok=False, parents_blocked=["VAGT"])["outcome"] == "INVALID")
    check("ladder: parent CAL-NULL -> BLOCKED", O(gb, controls_ok=True, parents_blocked=["VDAC-TRK"])["outcome"] == "BLOCKED")
    adv = O(J.bars({**good, "J": mk_ev((-0.5, -0.9, -0.1))}), controls_ok=True)
    check("ladder: J CI-hi < 0 -> ADVERSE", adv["outcome"] == "ADVERSE")
    check("ladder: G fails only on DAC -> ADVERSE, next arm = VDAC-TRK HB", "VDAC" in O(J.bars({**good, "J": mk_ev((0.5, 0.2, 0.8), dac=(-0.3, -0.6, -0.1))}), controls_ok=True)["next_arm"])
    check("ladder: G fails on TTC -> ADVERSE, next arm = VAGT's rule", "VAGT" in O(J.bars({**good, "J": mk_ev((0.5, 0.2, 0.8), ttc=(-0.3, -0.6, -0.1))}), controls_ok=True)["next_arm"])
    check("ladder: P1 and G hold, P2 fails -> SHORT (forecast arm)", O(J.bars({**good, "J": mk_ev((0.1, 0.05, 0.3))}), controls_ok=True)["outcome"] == "SHORT")
    check("ladder: P1, P2, G hold, R fails -> SINGLE-SEED", O(J.bars({**good, "J-r": None}), controls_ok=True)["outcome"] == "SINGLE-SEED")
    check("ladder: P1 fails without harm -> UNNAMED (not forced into a name)", O(J.bars({**good, "J": mk_ev((0.1, -0.2, 0.4))}), controls_ok=True)["outcome"] == "UNNAMED")
    cand = O(gb, controls_ok=True)
    check("ladder: all bars, CTRL-J-T and families PENDING -> ADOPT-CANDIDATE", cand["outcome"] == "ADOPT-CANDIDATE" and set(cand["pending"]) == {"CTRL-J-T", "FAMILIES"})
    check("ladder: CTRL-J-T PASS + families + controls -> ADOPT", O(gb, controls_ok=True, ctrl_t=True, families=True)["outcome"] == "ADOPT")
    check("ladder: ADOPT is never reached while a control is PENDING (None)", O(gb, controls_ok=None, ctrl_t=True, families=True)["outcome"] == "ADOPT-CANDIDATE")
    check("ladder: CTRL-J-T absent is PENDING, never PASS", O(gb, controls_ok=True, ctrl_t=None, families=True)["outcome"] == "ADOPT-CANDIDATE")

    # ------------------------------------------------------------------ CTRL-J-T + seam picks
    c1f = make_c1(full=True)
    kk = rng.integers(0, 64, c1f.N)
    names = {v: k for k, v in J._CSV_COLS.items()}

    def write_csv(path, k, perturb=0.0, drop_row=None):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["token"] + list(J._CSV_COLS))
            for i, t in enumerate(c1f.tokens):
                if i == drop_row:
                    continue
                w.writerow([t] + [float(c1f.T[m][i, k[i]]) + (perturb if cn == "score" else 0.0) for cn, m in J._CSV_COLS.items()])
            w.writerow(["average"] + [0.0] * len(J._CSV_COLS))
    write_csv(sc / "h.csv", kk)
    r = J.ctrl_j_t(sc / "h.csv", c1f, kk)
    check("CTRL-J-T: a CSV equal to the table at J's picks -> PASS", r["pass"] is True, f"max_abs {r['max_abs']:.1e}, columns {len(r['columns_compared'])}")
    write_csv(sc / "h_bad.csv", (kk + 1) % 64)
    check("CTRL-J-T RED: a CSV scored at DIFFERENT picks -> FAIL", J.ctrl_j_t(sc / "h_bad.csv", c1f, kk)["pass"] is False)
    write_csv(sc / "h_miss.csv", kk, drop_row=4)
    check("CTRL-J-T RED: a CSV missing one token -> FAIL", J.ctrl_j_t(sc / "h_miss.csv", c1f, kk)["pass"] is False)
    write_csv(sc / "h_p5.csv", kk, perturb=1e-5)
    write_csv(sc / "h_p7.csv", kk, perturb=1e-7)
    check("CTRL-J-T tolerance is 1e-6 (1e-5 off fails, 1e-7 off passes)", J.ctrl_j_t(sc / "h_p5.csv", c1f, kk)["pass"] is False and J.ctrl_j_t(sc / "h_p7.csv", c1f, kk)["pass"] is True)
    c1f.full = False
    check("CTRL-J-T on a subset / fixture is never PASS", J.ctrl_j_t(sc / "h.csv", c1f, kk)["pass"] is False)
    check("CTRL-J-T with no CSV is PENDING (None)", J.ctrl_j_t(None, c1f, kk)["pass"] is None)
    keys = J.export_seam_picks(sc / "jp.npz", c1, {"J": c1.kship, "J-r": (c1.kship + 1) % 64})
    z = np.load(sc / "jp.npz")
    check("seam picks export: vdt_confirm.build_seams layout (token, k_ship, VT, VT_r) + J / J_r", {"token", "k_ship", "VT", "VT_r", "J", "J_r"} <= set(keys) and np.array_equal(z["VT"], z["J"]) and z["token"].astype(str).tolist() == c1.tokens)

    # ------------------------------------------------------------------ read_joint end to end (synthetic)
    vt_ok = {h: J.vt_ok_from_dk(truth[h], 0.0) for h in truth}
    va_ok = {n: (bt[n]["nc"] > 0) & (bt[n]["ttc"] > 0) for n in bt}
    parts = {"J": (vt_ok["s0"], va_ok["VA"]), "J-r": (vt_ok["s1"], va_ok["VA-r"]), "J-SHUF": (vt_ok["SHUF"], va_ok["VA-SHUF"]), "J-ORACLE": (J.tracked_dac_ok(c1), va_ok["VA-GT0"])}
    B = J.Boot(c1.logs)
    res = J.read_joint(c1, parts, R_star="agg32", B=B, oracle_bits={"d0m": va_ok["VA-GT0"]})
    picks = res.pop("_picks")
    k_exp = J.pick_from(parts["J"][0] & parts["J"][1], J.agg32(c1.S), c1.kship)
    check("read_joint: J's pick == argmax agg32 over (VT & VA) survivors, C1's pick when none", np.array_equal(picks["J"], k_exp))
    check("read_joint: goal status = 92.5548 + J gain vs 94.55", abs(res["goal_status"]["c1_plus_J"] - (J.C1_PDMS + res["arms"]["J"]["pdms"]["point"])) < 1e-12 and res["goal_status"]["goal"] == 94.55)
    check("read_joint: share vs d0m present; controls absent -> outcome carries CONTROLS pending, never ADOPT", "d0m" in res["share"] and res["outcome"]["outcome"] != "ADOPT")
    check("read_joint refuses a ranking outside {agg32, prog} (p_ep excluded by sec. 2)", refuses(J.read_joint, c1, parts, R_star="p_ep") is not None)

    # ------------------------------------------------------------------ calib_d7 guards (engineered: agg32 picks proposal 0, prog picks proposal 1)
    def eng(pd_prog=0.9, dac_prog=1.0, N=60):
        c = make_c1(N=N, nlogs=12, seed=3)
        n = c.N
        S = np.full((n, J.NPROP, 6), -8.0, np.float32)
        S[:, 0] = np.array([4, 4, 0, 0, 0, 0], np.float32)                                                                                            # p_dac ~ 1, moderate ep/ttc/c
        S[:, 1] = np.array([4, -1, 3, 3, 3, 0], np.float32)                                                                                           # p_dac 0.27, high ep/ttc/c
        kship = J.agg32(S).argmax(1)
        assert (kship == 0).all() and (J.rank_scores(S, "prog").argmax(1) == 1).all()
        T = {m: np.ones((n, J.NPROP)) * 0.5 for m in J.METRICS}
        T["pdms"][:, 0], T["pdms"][:, 1] = 0.5, pd_prog
        T["dac"][:, 0], T["dac"][:, 1] = 1.0, dac_prog
        return J.C1Set(c.tokens, c.logs, S, kship, T, full=False)
    allt = lambda c: np.ones((c.N, J.NPROP), bool)  # noqa: E731
    c = eng()
    r = CD.calibrate_d7(c, allt(c), allt(c), g1=True, full_hc40_list=False)
    check("calib_d7: g1 g2 g3 all hold -> R*_J = prog", r["R_star_J"] == "prog" and r["guards"] == {"g1": True, "g2": True, "g3": True, "g3_new_separated_worse": []}, r["gain_x100"])
    check("calib_d7: g1 False (VA tau from TARGET_MISSED) -> agg32 although prog gains more", CD.calibrate_d7(c, allt(c), allt(c), g1=False, full_hc40_list=False)["R_star_J"] == "agg32")
    c = eng(pd_prog=0.4)
    r = CD.calibrate_d7(c, allt(c), allt(c), g1=True, full_hc40_list=False)
    check("calib_d7: g2 False (R_G gain below R_A) -> agg32", r["R_star_J"] == "agg32" and r["guards"]["g2"] is False, r["gain_x100"])
    c = eng(pd_prog=0.9, dac_prog=0.0)
    r = CD.calibrate_d7(c, allt(c), allt(c), g1=True, full_hc40_list=False)
    check("calib_d7: g3 False (R_G adds a separated-worse DAC row) -> agg32 although R_G gains more", r["R_star_J"] == "agg32" and r["guards"]["g3"] is False and r["guards"]["g3_new_separated_worse"] == ["dac"] and r["gain_x100"]["prog"] > r["gain_x100"]["agg32"])
    check("calib_d7: the paired R_G - R_A difference is reported with a CI", {"point", "lo", "hi"} <= set(r["paired_prog_minus_agg32"]))

    # ------------------------------------------------------------------ calib_d7.run end to end on files + the read CLI path
    hc = make_c1(N=240, nlogs=12, seed=11)
    vtc = {"heads": {"HT_s0": {"m_star": 0.5, "cal_null": False}, "HT_s1": {"m_star": 0.0, "cal_null": False}}}
    vac = {"tau_star_0": 0.3, "tau_star_1": 0.2, "hc40_status": "TARGET", "navtest_allowed": True}
    (sc / "vt_cal.json").write_text(json.dumps(vtc))
    (sc / "va_calib.json").write_text(json.dumps(vac))
    write_vt(sc / "hc40_vt.npz", hc, rng, extra_tokens=4)
    arms_hc = [{"name": "HA-s0@0.30", "src": "head", "tau": 0.3, "mapfree": True, "mode": "fut"}, {"name": "HA-s0@0.10", "src": "head", "tau": 0.1, "mapfree": True, "mode": "fut"}]
    write_va_bits(sc / "va_hc", hc, rng, arms_hc)
    rec = CD.run(sc / "vt_cal.json", sc / "hc40_vt.npz", sc / "va_calib.json", sc / "va_hc", sc / "d7" / "CALIB_D7.json", c1=hc, subset_ok=True)
    check("calib_d7.run: record + sidecar written, R*_J named, inputs hashed, full_hc40_list False on a fixture", rec["R_star_J"] in J.RANKINGS and (sc / "d7" / "CALIB_D7.sha256").exists() and rec["full_hc40_list"] is False
          and {"vt_cal_sha256", "va_calib_sha256", "vt_hc40_dump_sha256", "va_bits_spec_sha256"} <= set(rec["inputs"]), f"R*={rec['R_star_J']} guards={rec['guards']}")
    msg = refuses(J.require_calib_d7, sc / "d7" / "CALIB_D7.json", rec["_sha256"])
    check("the read REFUSES a CALIB_D7 not computed on the full HC40 list", msg is not None and msg.startswith("REFUSED"), msg)
    msg = refuses(CD.run, sc / "vt_cal.json", sc / "hc40_vt.npz", sc / "va_calib.json", sc / "va_hc", sc / "d7b" / "CALIB_D7.json", c1=hc, subset_ok=False)
    check("calib_d7.run REFUSES a non-full HC40 set unless --subset-ok", msg is not None and msg.startswith("REFUSED"), msg)
    write_vt(sc / "hc40_vt_miss.npz", hc, rng, drop=2)
    msg = refuses(CD.run, sc / "vt_cal.json", sc / "hc40_vt_miss.npz", sc / "va_calib.json", sc / "va_hc", sc / "d7c" / "CALIB_D7.json", c1=hc, subset_ok=True)
    check("calib_d7.run REFUSES VT HC40 bits that miss a card-list token", msg is not None and msg.startswith("REFUSED"), msg)
    (sc / "vt_null.json").write_text(json.dumps({"heads": {"HT_s0": {"m_star": None, "cal_null": True}}}))
    rb = CD.run(sc / "vt_null.json", sc / "hc40_vt.npz", sc / "va_calib.json", sc / "va_hc", sc / "d7n" / "CALIB_D7.json", c1=hc, subset_ok=True)
    check("calib_d7.run: VT CAL-NULL -> BLOCKED record, no R*_J, navtest not allowed; the read refuses it", rb["R_star_J"] is None and rb["status"].startswith("BLOCKED") and refuses(J.require_calib_d7, sc / "d7n" / "CALIB_D7.json", rb["_sha256"]) is not None)

    # the read CLI on a registered (full-flagged) CALIB_D7, synthetic navtest
    nt = make_c1(N=240, nlogs=12, seed=21)
    write_vt(sc / "nt2.npz", nt, rng)
    write_va_bits(sc / "va_nt", nt, rng, ARMS, calib_sha=J.sha256_file(sc / "va_calib.json"))
    core = CD.calibrate_d7(hc, J.vt_ok_from_dk(np.zeros((hc.N, J.NPROP)), 0.0), np.ones((hc.N, J.NPROP), bool), g1=True, full_hc40_list=True,
                           extra_inputs={"vt_cal_sha256": J.sha256_file(sc / "vt_cal.json"), "va_calib_sha256": J.sha256_file(sc / "va_calib.json")})
    (sc / "reg").mkdir()
    sha = CD.write_calib_d7(core, sc / "reg" / "CALIB_D7.json")
    ns = SimpleNamespace(calib_d7=str(sc / "reg" / "CALIB_D7.json"), calib_d7_sha256=sha, vt_cal=str(sc / "vt_cal.json"), va_calib=str(sc / "va_calib.json"), vt_nt=str(sc / "nt2.npz"),
                         va_bits=str(sc / "va_nt"), out=str(sc / "out"), oracle_merged=None, controls=None)
    check("read CLI: refuses a wrong CALIB_D7 sha256", refuses(J.cmd_read, SimpleNamespace(**{**ns.__dict__, "calib_d7_sha256": "0" * 64}), nt) is not None)
    rc = J.cmd_read(ns, nt)
    rj = json.loads((sc / "out" / "READ_JOINT.json").read_text())
    pz = np.load(sc / "out" / "joint_picks.npz")
    check("read CLI end to end (synthetic): READ_JOINT.json + joint_picks.npz, R*_J from CALIB_D7, four arms read, outcome named",
          rc == 0 and rj["R_star_J"] == core["R_star_J"] and set(rj["arms"]) == {"J", "J-r", "J-SHUF", "J-ORACLE"} and {"VT", "VT_r", "J", "J_r", "J_SHUF", "J_ORACLE", "token", "k_ship"} <= set(pz.files), rj["outcome"]["outcome"])
    (sc / "reg" / "CALIB_D7.json").write_text((sc / "reg" / "CALIB_D7.json").read_text() + " ")
    check("read CLI: a CALIB_D7 edited after registration is REFUSED", refuses(J.cmd_read, ns, nt) is not None)
    nf = sum(1 for _, ok in RESULTS if not ok)
    print(f"\n{len(RESULTS) - nf} / {len(RESULTS)} PASS, {nf} FAIL")
    shutil.rmtree(sc, ignore_errors=True)
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
