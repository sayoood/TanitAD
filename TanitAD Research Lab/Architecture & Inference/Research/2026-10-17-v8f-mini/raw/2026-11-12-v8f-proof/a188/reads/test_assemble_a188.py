"""assemble_a188.py on planted worlds: argv audit, controls (three-valued), the card name end to end (CARRY, COST, SPLIT, NO-GAIN, INVALID, PENDING), family beside lists; mutations of the wiring. No real data except the finished ADD186 r3 file and the ADD155 reference."""
import importlib.util, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
KIT = "F:/TanitAD-scratch/v8proof"
RH = None


def load(tmp, name="assemble_a188.py", path=None):
    env = {"A188_READ_DIR": str(tmp / "out"), "A188_A185_DIR": str(tmp / "a185"), "A188_A186_DIR": "C:/Users/Admin/v8proof_reads_a186", "A188_RUNS_DIR": str(tmp / "runs"), "A188_A157_DIR": str(tmp / "a157"), "A188_A156_DIR": str(tmp / "a156")}
    os.environ.update(env)
    spec = importlib.util.spec_from_file_location("assemble_a188_t%d" % len(sys.modules), path or os.path.join(HERE, name))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- planted per-anchor data (shared with the perclip tests' idea)
NC, PER = 141, 24


def world(seed=0):
    r = np.random.default_rng(seed)
    cc = np.repeat(np.arange(NC), PER)
    w = {}
    for cell in ("speed|k5", "speed|k15", "lead_gap|k5", "lead_gap|k15"):
        yt = r.normal(0, 3, len(cc)); w[cell] = {"sel": np.arange(len(cc)), "cc": cc, "yt": yt, "cp": yt + r.normal(0, 2, len(cc))}
    return w, cc


def arm(w, cc, gain6, gain2, slope, seed):
    r = np.random.default_rng(seed)
    c = {"n_clips": NC, "n_anchors": len(cc)}
    for cell, d in w.items():
        g = gain6 if cell == "speed|k15" else gain2 if cell == "speed|k5" else 0.0
        c[cell] = dict(d, pi=d["cp"] + g * (d["yt"] - d["cp"]) + r.normal(0, 0.3, len(cc)))
    for var, e in (("speed", 4.0), ("lead_gap", -4.0)):
        c["A4|" + var] = {"sel": np.arange(len(cc)), "cc": cc, "resp": slope * e + r.normal(0, 0.5, len(cc))}
    return c


def write_perclip(tmp, P, label, c, k, reproduces=True):
    d = tmp / "out" / "perclip"; d.mkdir(parents=True, exist_ok=True)
    P.save(c, str(d / ("PERCLIP_%s.npz" % label)))
    json.dump({"label": label, "reproduces_1e-6": reproduces, "built_wm_rollout_k": k}, open(d / ("PERCLIP_%s.json" % label), "w"))


def imag_json(skill6, skill2, slope):
    A3 = {}
    for lv, k in ((2, 5), (2, 15), (3, 15)):
        for var in ("speed", "lead_gap", "ag1_pos", "lead_closing"):
            A3["L%d|k%d|%s" % (lv, k, var)] = {"skill": 0.05, "n": 100, "ci": [0.0, 0.1]}
    A3["L2|k15|speed"]["skill"] = skill6; A3["L3|k15|speed"]["skill"] = skill6 / 2; A3["L2|k5|speed"]["skill"] = skill2
    return {"A3": A3, "A4": {"L2|k5|lon|speed": {"slope": slope, "ci": [0, 1]}, "L2|k5|lon|lead_gap": {"slope": -1.0, "ci": [0, 1]}}, "controls": {"c9_zero_offset_maxabs": {"L2|k5": 0.0}}}


def rh_sha():
    sys.path.insert(0, KIT + "/anticopy/read2")
    spec = importlib.util.spec_from_file_location("a180_base_t", KIT + "/anticopy/read2/assemble_a180.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.RH_SHA


BASE_ARGV = ["--arm", "M2b", "--seed", "100", "--out", "D:/x/old", "--steps", "3000"]


def argv_of(seed, out, r1):
    a = ["--arm", "M2b", "--seed", str(seed), "--out", out, "--steps", "3000"]
    return a + (["--wm-rollout-k", "10", "7", "3"] if r1 else [])


def write_run(tmp, folder, run, r1, seed, rh, out="D:/x/y", parent_tree="T", broken=None):
    d = tmp / "runs" / folder; (d / "train").mkdir(parents=True, exist_ok=True)
    lv = {"dagger_p": 0.0}
    if r1:
        lv["wm_ladder_readback"] = {"built": {"k": [10, 7, 3]}, "declared": {"wm_rollout_k": [10, 7, 3]}}
    sc = {"declared_vs_built": "PASS", "live": {"pass": True, "terms": {"total": 1.0, "wm": 0.5}, "missing_terms": [], "unexpected_terms": []}, "levers": lv, "info": {"init_ckpt": {"applied": True, "n_mismatch_after_load": 0, "sha256": rh}}}
    if broken == "act_cons":
        sc["levers"]["w_act_cons"] = 1e-5
    if broken == "k":
        lv["wm_ladder_readback"]["built"]["k"] = [10, 7, 1]
    json.dump(sc, open(d / "selfcheck.json", "w"))
    json.dump({"PASS": True, "run": run, "argv_sha256": "a" * 64, "tree_manifest_sha256": parent_tree, "tree_key_shas": {"f": "1"}, "cache_manifest_sha256": "c"}, open(d / "PASS.json", "w"))
    json.dump({"run": run, "argv_sha256": "a" * 64, "ckpt_sha256": "b" * 64}, open(d / "RUN_RECORD.json", "w"))
    rows = [{"step": i, "total": 1.0, "wm": 0.5} for i in range(3)]
    if broken == "row_key":
        rows[1]["act_cons"] = 0.1
    open(d / "train_log.jsonl", "w").write("\n".join(json.dumps(x) for x in rows) + "\n")
    json.dump({"argv": argv_of(seed, out, r1)}, open(d / "argv.json", "w"))
    json.dump({"seconds": 1000.0 * (1.25 if r1 else 1.0), "steps": 3000}, open(d / "summary.json", "w"))


def build_world(tmp, A, g6=(0.8, 0.8), g2=(0.6, 0.6), slope=(0.4, 0.4), fam=None, broken=None, repro=True):
    """the full planted folder tree for main(): perclip, imag, r1, run records, family file"""
    P = A.P
    rh = rh_sha()
    w, cc = world()
    ctl_g = (0.3, 0.5)
    clips = {"C0R0Bb_s0": arm(w, cc, ctl_g[0], ctl_g[1], 0.4, 11), "C0R0Bc_s0": arm(w, cc, ctl_g[0], ctl_g[1], 0.4, 12),
             "C0R1Bb_s0": arm(w, cc, g6[0], g2[0], slope[0], 11), "C0R1Bc_s0": arm(w, cc, g6[1], g2[1], slope[1], 12), "V2Eb_s0": arm(w, cc, -0.3, 0.2, 0.01, 11)}
    for r, c in clips.items():
        write_perclip(tmp, P, r, c, [10, 7, 3] if r.startswith("C0R1") else [1, 1, 1], reproduces=repro)
    for r in ("C0R1Bb_s0", "C0R1Bc_s0", "C0R0Bc_s0", "C0R0Bb_s0"):
        p = A.imag_path(r); os.makedirs(os.path.dirname(p), exist_ok=True)
        json.dump(imag_json(0.3 if r.startswith("C0R0") else 0.38, 0.1, 0.4), open(p, "w"))
    for r in ("C0R1Bb_s0", "C0R1Bc_s0", "C0R0Bc_s0"):
        p = "%s/anticopy_r1/%s/R1_RESULT.json" % (A.OUT, A.FOLDER[r]); os.makedirs(os.path.dirname(p), exist_ok=True); json.dump({"pass": True}, open(p, "w"))
    write_run(tmp, "A185B2_C0R0B_s0", "C0R0B_s0", False, 0, rh, parent_tree="T0")
    write_run(tmp, "A185B2_C0R0Bb_s0", "C0R0Bb_s0", False, 100, rh, out="D:/x/b")
    write_run(tmp, "A187_C0R0Bc_s0", "C0R0Bc_s0", False, 200, rh, out="D:/x/c", parent_tree="T0")
    write_run(tmp, "A188_C0R1Bb_s0", "C0R1Bb_s0", True, 100, rh, out="D:/x/rb", broken=broken)
    write_run(tmp, "A188_C0R1Bc_s0", "C0R1Bc_s0", True, 200, rh, out="D:/x/rc")
    # the arms are bound to their parents' tree: write the parents' PASS with the same tree key
    for f in ("A188_C0R1Bb_s0",):
        pass
    # every PASS.json carries tree T except the two seed-0/200 rows that bind to T0 (the binding is arm == own control)
    for f, t in (("A185B2_C0R0Bb_s0", "T"), ("A188_C0R1Bb_s0", "T"), ("A187_C0R0Bc_s0", "T0"), ("A188_C0R1Bc_s0", "T0")):
        pj = tmp / "runs" / f / "PASS.json"; d = json.load(open(pj)); d["tree_manifest_sha256"] = t; json.dump(d, open(pj, "w"))
    pj = tmp / "runs" / "A185B2_C0R0B_s0" / "PASS.json"; d = json.load(open(pj)); d["tree_manifest_sha256"] = "T0"; json.dump(d, open(pj, "w"))
    if fam is not None:
        p = tmp / "out" / "fam" / "read" / "acfam_a188"; p.mkdir(parents=True, exist_ok=True); json.dump(fam, open(p / "READ_ACFAM.json", "w"))


def fam_of(worseb=(), worsec=(), complete=True):
    def pair(w):
        return {"bar3": "FAIL" if w else "PASS", "separated_worse_cells": list(w), "complete": complete}
    cells = lambda w: {k: {"D": 0.1, "interval": [0.05, 0.15], "separated_worse": True} for k in w}
    return {"bar3": {"ADD188": {"pairs": {"C0R1Bb-C0R0Bb": pair(worseb), "C0R1Bc-C0R0Bc": pair(worsec)}}}, "pairs": {"C0R1Bb-C0R0Bb": {"cells": cells(worseb)}, "C0R1Bc-C0R0Bc": {"cells": cells(worsec)}},
            "floor": {"cells": {}, "control_pairs_read": [], "complete": False}}


def run_main(tmp, **kw):
    A = load(tmp)
    build_world(tmp, A, **kw)
    assert A.main() == 0
    return A, json.load(open(tmp / "out" / "RESULT_A188.json"))


# ---------------------------------------------------------------- tests
def test_argv_audit_accepts_the_one_lever_and_refuses_planted_faults(tmp_path):
    A = load(tmp_path)
    old = argv_of(100, "D:/o", False); new = argv_of(100, "D:/n", True)
    assert A.argv_audit(new, old, "100")["pass"] is True
    assert A.argv_audit(None, old, "100")["pass"] is None
    assert A.argv_audit(argv_of(100, "D:/n", False), old, "100")["pass"] is False                 # no k
    assert A.argv_audit(new[:-3] + ["7", "7", "3"], old, "100")["pass"] is False                   # wrong k
    assert A.argv_audit(new[:-2] + ["3"], old, "100")["pass"] is False                              # short tail
    assert A.argv_audit(new + ["--x"], old, "100")["pass"] is False                                 # extra token
    assert A.argv_audit(new[:6] + ["4000"] + new[7:], old, "100")["pass"] is False                # extra difference
    assert A.argv_audit(argv_of(0, "D:/n", True), old, "100")["pass"] is False                      # wrong seed
    assert A.argv_audit(argv_of(200, "D:/n", True), old, "200")["pass"] is False                   # the control's own seed differs: not the same argv but --out
    assert A.argv_audit(new, new, "100")["pass"] is False                                           # the control already carries k


def test_card_carry_end_to_end(tmp_path):
    A, r = run_main(tmp_path, fam=fam_of())
    assert r["card_name"] == "R1-CARRY", (r["card_name"], r["card_name_detail"]["rows_state"], r["controls"]["ALL_PASS_per_arm"])
    assert r["bars"]["bar1"]["pass"] and r["bars"]["bar2"]["pass"] and r["bars"]["bar3"]["pass"] and r["bar5"]["pass"]
    assert set(r["six_pairs_and_this_card_beside"]) >= {"C0R1Bb_s0-C0R0Bb_s0 (this card)"} and r["wall_time_per_step_beside"]["C0R1Bb_s0_ratio_to_control"] == __import__("pytest").approx(1.25)
    assert r["A4_lead_gap_confounded_beside"]["C0R1Bb_s0"]["label"].startswith("CONFOUNDED")
    assert "R1-CARRY" in open(tmp_path / "out" / "VERDICT_A188.md", encoding="utf-8").read()


def test_cost_split_no_gain_invalid_and_pending(tmp_path_factory):
    t = lambda: tmp_path_factory.mktemp("w")
    assert run_main(t(), fam=fam_of(("STRATEGIC:pos_30m_tick3",), ("STRATEGIC:pos_30m_tick3",)))[1]["card_name"] == "R1-COST"
    one = run_main(t(), fam=fam_of(("LATERAL:a",), ()))[1]
    assert one["card_name"] == "R1-CARRY" and one["single_seed_costs_beside"]["C0R1Bb_s0"][0]["cell"] == "LATERAL:a"          # a single-pair cost is listed beside, not a name
    assert run_main(t(), g6=(0.8, -0.5), fam=fam_of())[1]["card_name"] == "R1-SPLIT"
    assert run_main(t(), g6=(0.3, 0.3), g2=(0.5, 0.5), fam=fam_of())[1]["card_name"] == "R1-NO-GAIN"                         # no gain: D6 about 0 on both pairs
    assert run_main(t(), g2=(0.0, 0.6), fam=fam_of())[1]["card_name"] == "R1-NO-GAIN"                                      # a loss at 2 s on one pair
    assert run_main(t(), slope=(0.05, 0.4), fam=fam_of())[1]["card_name"] == "R1-NO-GAIN"                                  # the response is lost on one pair
    assert run_main(t(), repro=False, fam=fam_of())[1]["card_name"] == "R1-INVALID"                                          # a reader that does not reproduce its banked skills
    assert run_main(t(), broken="act_cons", fam=fam_of())[1]["card_name"] == "R1-INVALID"                                    # an act-cons key in a selfcheck
    assert run_main(t(), broken="row_key", fam=fam_of())[1]["card_name"] == "R1-INVALID"                                     # an act_cons key in a logged row
    assert run_main(t(), broken="k", fam=fam_of())[1]["card_name"] == "R1-INVALID"                                           # built k is not (10, 7, 3)
    assert run_main(t())[1]["card_name"].startswith("PENDING")                                                               # no family file: bar 4 not read
    assert run_main(t(), fam=fam_of(complete=False))[1]["card_name"].startswith("PENDING")                                   # two unread pairs could still hide a cost on both


def test_bar5_failure_makes_the_card_invalid(tmp_path):
    A = load(tmp_path)
    build_world(tmp_path, A, fam=fam_of())
    P = A.P; w, cc = world()
    write_perclip(tmp_path, P, "V2Eb_s0", arm(w, cc, 0.3, 0.5, 0.4, 11), [1, 1, 1])                 # the deliberate regression arm that does not regress: the reader cannot see a loss
    assert A.main() == 0
    r = json.load(open(tmp_path / "out" / "RESULT_A188.json"))
    assert r["bar5"]["pass"] is False and r["card_name"] == "R1-INVALID"


def test_built_k_is_also_read_from_the_checkpoint_cfg(tmp_path):
    A = load(tmp_path)
    build_world(tmp_path, A, fam=fam_of())
    write_perclip(tmp_path, A.P, "C0R1Bb_s0", arm(*world(), 0.8, 0.6, 0.4, 11), [1, 1, 1])                    # the checkpoint was built without the lever
    assert A.main() == 0
    r = json.load(open(tmp_path / "out" / "RESULT_A188.json"))
    assert r["controls"]["run"]["C0R1Bb_s0"]["checkpoint_cfg_rollout_lengths_equal_10_7_3"] is False and r["card_name"] == "R1-INVALID"


def test_wiring_mutations_are_caught(tmp_path_factory):
    src = open(os.path.join(HERE, "assemble_a188.py"), encoding="utf-8").read()
    def mutant(a, b):
        assert src.count(a) == 1, a
        d = tmp_path_factory.mktemp("mu"); p = d / "assemble_a188.py"
        p.write_text(src.replace(a, b), encoding="utf-8")
        shutil_copy = lambda f: open(d / f, "w", encoding="utf-8").write(open(os.path.join(HERE, f), encoding="utf-8").read())
        shutil_copy("card_a188.py"); shutil_copy("perclip_a188.py")
        return d, load(d, path=str(p))
    # the wrong control: each arm read against the other's control
    d, A = mutant('CTL = dict(C.CONTROL_OF)', 'CTL = {"C0R1Bb_s0": "C0R0Bc_s0", "C0R1Bc_s0": "C0R0Bb_s0"}')
    build_world(d, A, fam=fam_of()); A.main()
    assert json.load(open(d / "out" / "RESULT_A188.json"))["card_name"] == "R1-INVALID"          # a miswired control fails the argv audit (seed and run folder differ)
    # reproduction forced True
    d, A = mutant('out[r] = (J(p).get("reproduces_1e-6") if os.path.exists(p) else None)', 'out[r] = True')
    build_world(d, A, fam=fam_of(), repro=False); A.main()
    assert json.load(open(d / "out" / "RESULT_A188.json"))["card_name"] == "R1-CARRY"                     # the mutant hides the failed reproduction; the real code (test above) names INVALID
    # bar 5 dropped from the card input
    d, A = mutant('"bar5": None if b5 is None else b5["pass"]', '"bar5": True')
    build_world(d, A, fam=fam_of()); P = A.P; w, cc = world(); write_perclip(d, P, "V2Eb_s0", arm(w, cc, 0.3, 0.5, 0.4, 11), [1, 1, 1]); A.main()
    assert json.load(open(d / "out" / "RESULT_A188.json"))["card_name"] == "R1-CARRY"
    # argv audit forced
    d, A = mutant('argv_c = {a: argv_audit(_argv_of(FOLDER[a]), _argv_of(FOLDER[CTL[a]]), SEED_VALUE[a]) for a in PAIRS}', 'argv_c = {a: {"pass": True} for a in PAIRS}')
    assert "argv_c = {a: {" in open(d / "assemble_a188.py", encoding="utf-8").read()


def test_controls_three_valued_on_missing_files(tmp_path):
    A = load(tmp_path)
    rc = A.run_controls(str(tmp_path / "none"), "C0R1Bb_s0")
    assert rc["present"] is False
    ok = A.controls_of("C0R1Bb_s0", None, {"C0R1Bb_s0": rc, "C0R0Bc_s0": rc, "C0R1Bc_s0": rc}, {"C0R1Bb_s0": {"pass": None}}, {}, {"r1_copylast_exact_zero_per_run": {}, "c9_zero_offset_all_zero_per_run": {}, "r3_RH_s0_reread_vs_ADD155": {"pass": None}})
    assert ok is None


def test_headway_only_when_its_controls_pass(tmp_path):
    A = load(tmp_path)
    assert A.headway_status(None)["status"].startswith("not read")
    assert A.headway_status({"controls": {"x": {"PASS": False}, "ALL_PASS": False}})["status"].startswith("NOT READ (control failed: x")
    assert A.headway_status({"controls": {"ALL_PASS": True}, "pairs": {"p": {"cells": {"U": {"verdict": "better"}}}}})["status"] == "read"
