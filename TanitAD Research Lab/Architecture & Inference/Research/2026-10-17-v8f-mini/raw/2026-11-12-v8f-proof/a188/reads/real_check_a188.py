#!/usr/bin/env python3
"""real_check_a188.py -- the paired per-anchor reader (perclip_a188.py) on REAL local checkpoints. Writes REAL_CHECK_A188.json beside this file (or under --out).
Arms: A185B2 C0R0B_s0, C0R0Bb_s0, V2DB_s0, V2DBb_s0 ; A186 V2F_s0, V2Fb_s0, V2Eb_s0 ; A157 C0R0_s0. Every arm: per-anchor values recomputed from the checkpoint and compared with its banked RESULT_IMAG (A3 skills speed and lead_gap at L2 k5 / k15, their intervals, A4 L2 k5 slopes), tolerance 1e-6.
Then: bar 5 (V2Eb_s0 - C0R0Bb_s0, 6 s cell: separated below 0), the self pair C0R0Bb_s0 - itself (exactly 0), four seen pairs, and the card bars on a two-pair set of seen pairs. CPU only, one arm in memory at a time."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import perclip_a188 as P
RUNS = "C:/Users/Admin/v8proof_runs"
ARMS = {"C0R0B_s0": ("A185B2", "a185b2", 9047), "C0R0Bb_s0": ("A185B2", "a185b2", 9048), "V2DB_s0": ("A185B2", "a185b2", 9042), "V2DBb_s0": ("A185B2", "a185b2", 9043),
        "V2F_s0": ("A186", "a186", 9052), "V2Fb_s0": ("A186", "a186", 9053), "V2Eb_s0": ("A186", "a186", 9051), "C0R0_s0": ("A157", "a157", 9019)}
PAIRS = [("V2F_s0", "C0R0B_s0"), ("V2Fb_s0", "C0R0Bb_s0"), ("V2DB_s0", "C0R0B_s0"), ("V2DBb_s0", "C0R0Bb_s0")]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else HERE
    work = os.environ.get("A188_REAL_WORK", "F:/TanitAD-scratch/v8proof/a188/tmp_reads/real")
    os.makedirs(work, exist_ok=True)
    W = P.weights(141)
    res = {"tier": "T0 eval-141, logged frames, imagined level-2 rollouts", "estimator": "paired clip-cluster bootstrap, 141 clips, B 2000, one weight matrix for every arm and pair; interval = percentiles 2.5 / 97.5",
           "tolerance": P.TOL, "reproduction": {}, "pairs": {}}
    C = {}
    for a, (pre, d, ps) in ARMS.items():
        npz = f"{work}/PERCLIP_{a}.npz"
        banked = f"C:/Users/Admin/v8proof_reads_{d}/anticopy/{pre}_{a}/imag/RESULT_IMAG_s{ps}.json"
        if not os.path.exists(npz):
            m, rk = P.load_model(f"{RUNS}/{pre}_{a}/train/ckpt_last.pt")
            E = P.extract(m); c = P.cells_of(E); P.save(c, npz); del m, E
        C[a] = P.load(npz)
        rows, ok = P.reproduce(C[a], json.load(open(banked)), W)
        res["reproduction"][a] = {"banked": banked, "reproduces_1e-6": ok, "max_absdiff_skill": max(r["absdiff_skill"] for k, r in rows.items() if k.startswith("A3")), "max_absdiff_slope": max(r["absdiff_slope"] for k, r in rows.items() if k.startswith("A4")),
                                  "max_absdiff_ci_skill_units": max(r.get("absdiff_ci_in_skill_units", r["absdiff_ci"]) for r in rows.values()), "n_equal": all(r["n"] == r["banked_n"] for r in rows.values()), "rows": rows}
        print(a, "reproduces" if ok else "FAIL", flush=True)
    res["all_reproduce"] = all(v["reproduces_1e-6"] for v in res["reproduction"].values())
    # bar 5
    r5 = P.read_pair(C["V2Eb_s0"], C["C0R0Bb_s0"], W)
    res["bar5_V2Eb_minus_C0R0Bb"] = dict(P.bar5(r5), rows=P.strip_boot(r5))
    banked_d = json.load(open("C:/Users/Admin/v8proof_reads_a186/anticopy/A186_V2Eb_s0/imag/RESULT_IMAG_s9051.json"))["A3"]["L2|k15|speed"]["skill"] - json.load(open("C:/Users/Admin/v8proof_reads_a185b2/anticopy/A185B2_C0R0Bb_s0/imag/RESULT_IMAG_s9048.json"))["A3"]["L2|k15|speed"]["skill"]
    res["bar5_V2Eb_minus_C0R0Bb"]["D_from_banked_skills"] = banked_d
    res["bar5_V2Eb_minus_C0R0Bb"]["D_absdiff_vs_banked"] = abs(r5["A3|speed|k15"]["D"] - banked_d)
    # self pair
    rs = P.read_pair(C["C0R0Bb_s0"], C["C0R0Bb_s0"], W)
    res["self_pair_C0R0Bb_minus_itself"] = {"all_D_exactly_zero": all(r["D"] == 0.0 and r["interval"] == [0.0, 0.0] and not np.any(r["boot"]) for r in rs.values()), "rows": P.strip_boot(rs)}
    # four seen pairs
    allrows = {}
    for a, c in PAIRS:
        rr = P.read_pair(C[a], C[c], W); allrows[f"{a}-{c}"] = rr
        bd = {k: json.load(open(f"C:/Users/Admin/v8proof_reads_{ARMS[a][1]}/anticopy/{ARMS[a][0]}_{a}/imag/RESULT_IMAG_s{ARMS[a][2]}.json"))["A3"][k]["skill"] - json.load(open(f"C:/Users/Admin/v8proof_reads_{ARMS[c][1]}/anticopy/{ARMS[c][0]}_{c}/imag/RESULT_IMAG_s{ARMS[c][2]}.json"))["A3"][k]["skill"] for k in ("L2|k5|speed", "L2|k15|speed")}
        res["pairs"][f"{a}-{c}"] = {"rows": P.strip_boot(rr), "D_from_banked_skills": bd, "D_absdiff_vs_banked": {"k5": abs(rr["A3|speed|k5"]["D"] - bd["L2|k5|speed"]), "k15": abs(rr["A3|speed|k15"]["D"] - bd["L2|k15|speed"])}}
    ok_d = all(max(v["D_absdiff_vs_banked"].values()) <= P.TOL for v in res["pairs"].values()) and res["bar5_V2Eb_minus_C0R0Bb"]["D_absdiff_vs_banked"] <= P.TOL
    res["paired_D_equals_banked_skill_difference_1e-6"] = bool(ok_d)
    # the card bars on a two-pair set (seen pairs of the two seeds, a dry run of the bar logic, not a result of the card)
    two = {"V2F-C0R0B": allrows["V2F_s0-C0R0B_s0"], "V2Fb-C0R0Bb": allrows["V2Fb_s0-C0R0Bb_s0"]}
    res["bars_dry_run_on_two_seen_pairs_V2F_V2Fb"] = P.bars(two, W)
    res["interval_of_pair_is_not_unpaired"] = {"note": "the boot of the difference uses ONE weight matrix for arm and control: the self pair is exactly 0, which an unpaired draw could not give", "self_pair_exact_zero": res["self_pair_C0R0Bb_minus_itself"]["all_D_exactly_zero"]}
    # the argv difference audit of the assembler on the REAL ADD157 pair (C0R1_s0 against C0R0_s0: the same single lever, the same placement) and on planted faults
    import importlib.util
    sp = importlib.util.spec_from_file_location("assemble_a188_for_check", HERE + "/assemble_a188.py"); AS = importlib.util.module_from_spec(sp); sys.modules["assemble_a188_for_check"] = AS; sp.loader.exec_module(AS)
    new = json.load(open(f"{RUNS}/A157_C0R1_s0/argv.json"))["argv"]; old = json.load(open(f"{RUNS}/A157_C0R0_s0/argv.json"))["argv"]
    good = AS.argv_audit(new, old, "0")
    bad_k = AS.argv_audit(new[:-3] + ["7", "7", "3"], old, "0"); no_k = AS.argv_audit(old, old, "0"); extra = AS.argv_audit(new[:5] + ["x"] + new[6:], old, "0"); wseed = AS.argv_audit(new, old, "100")
    res["argv_audit_on_real_ADD157_pair"] = {"good": good, "wrong_k_refused": bad_k["pass"] is False, "missing_k_refused": no_k["pass"] is False, "extra_difference_refused": extra["pass"] is False, "wrong_seed_refused": wseed["pass"] is False}
    argv_ok = bool(good["pass"] is True and all(res["argv_audit_on_real_ADD157_pair"][k] for k in ("wrong_k_refused", "missing_k_refused", "extra_difference_refused", "wrong_seed_refused")))
    res["PASS"] = bool(res["all_reproduce"] and res["bar5_V2Eb_minus_C0R0Bb"]["pass"] and res["self_pair_C0R0Bb_minus_itself"]["all_D_exactly_zero"] and ok_d and argv_ok)
    json.dump(res, open(f"{out}/REAL_CHECK_A188.json", "w"), indent=1, default=float)
    print("PASS" if res["PASS"] else "FAIL", "bar5", res["bar5_V2Eb_minus_C0R0Bb"]["D"], res["bar5_V2Eb_minus_C0R0Bb"]["interval"])
    return 0 if res["PASS"] else 4


if __name__ == "__main__":
    sys.exit(main())
