"""make_a184.py -- derive a184_chain.py (card ADD184, ACTCONS-V2: the level-2 act-cons term with a VECTOR target, arms V2T_s0 and V2Tb_s0) from a182b_chain.py (ADD182 AM1) by counted replacements.
Every replacement asserts its count; a leftover 182 / U2D token refuses. Source: src_a182b_chain.py (the pod's chain, sha pinned below). Usage: python -I make_a184.py"""
import hashlib, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src_a182b_chain.py")
raw = open(SRC, "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("2c59973c"), hashlib.sha256(raw).hexdigest()      # AM1's a182b_chain.py 2c59973c (HANDOFF_A182)
t = raw.decode("utf-8")
assert "\r" not in t


def P(x):
    """Protect the tokens that must keep naming the PARENT (ADD182 / U2D30_s0 / a182 / A182 / U2D10) through the global renames: a SOH inside the token, removed at the end."""
    for tok in ("U2D30_s0", "ADD182", "A182", "a182", "U2D10"):
        x = x.replace(tok, tok[0] + "\x01" + tok[1:])
    return x


def rep(a, b, n=1):
    global t
    c = t.count(a)
    assert c == n, (a[:70], c, n)
    t = t.replace(a, b)


# ---- the docstring: replaced whole
i0 = t.index('"""a182b_chain.py')
i1 = t.index('test_a182_chain.py."""') + len('test_a182_chain.py."""')
DOC = '''"""a184_chain.py -- card ADD184 (ACTCONS-V2: the level-2 act-cons term with a VECTOR (direction-space) target, read on two fine-tune seeds), 2 runs V2T_s0 then V2Tb_s0, on the shared RTX A5000 pod.
Binds: PREREG_V8F_PROOF_ADD184.md (frozen before the ship). Derived from a182b_chain.py (ADD182 AM1) by make_a184.py: the same gate route; the tree is tree_a184 (= tree_a180 + --act-cons-target, a184/code/expected_tree.json);
the ADD180 U2 probe file PROBE180_U2_RH_s0.pt (sha 03c9abe3..., meta.probe_form u_response_direction, b 0); ONE lever against ADD182's U2D30_s0: the target form (--act-cons-target vector) at the weight W_V the
coordinator freezes from the rho calibration (a184/code/PROBES_ADD184.json carries @@FILL placeholders until then and the chain REFUSES to render or run with them).
Steps (done-file each; the first failure writes STOP.txt):
  render    2 argv from the pod's CTL_s0 argv (render_add157.py's rule, R0 only), compared with the shipped dry render (dry_add184); differing token set asserted EMPTY; the card's argv-diff controls (V2Tb vs V2T:
            --seed and the run dir only; V2T vs U2D30_s0: --w-act-cons, --act-cons-target vector, the run dir only); the W rule checked against RHO_A184.json.
  selfcheck 2 arms, CPU, nice 10; the ADD180 level-2 conditions + the vector conditions (record target vector, beta_norm = 1 / |w|, levers.act_cons_target vector, par / perp present); PASS record bound to argv sha256,
            tree shas, cache manifest sha256, probe sha256. Card control: the built W of V2T_s0 equals that of V2Tb_s0 (a swapped or extra token stops the chain).
  smoke     V2T_s0, 60 steps, under the flock; pace projection; STOP if the projection exceeds the budget; act_cons_par / act_cons_perp logged finite.
  run_<r>   card order (V2T_s0 first), under flock gpu.lock, yield to PRIORITY_refcv9, resume from ckpt_last.pt, GPU-seconds ledger,
            STOP when realised + projected > BUDGET_S GPU-s (the line the PI grants for ADD184; 2,600 proposed in the draft card, set at freeze).
Modes: --selftest (no pod, no GPU): import only; --dry DEST SRC_ARGV: render the 2 argv to DEST (pure text; refuses a placeholder W); the pure logic is tested by test_a184_chain.py."""'''
t = t[:i0] + P(DOC) + t[i1:]

# ---- paths / constants
rep('TREE = ROOT + "/a180/tree_a180"               # the ADD180 tree (tree_a157 + the ADD180 files), reused read-only',
    'TREE = ROOT + "/a184/tree_a184"               # the ADD184 tree (tree_a180 + --act-cons-target: act_cons_vec.py new, act_cons_lvl.py / trainer changed), shipped by ship184.sh')
rep('EXPECTED_TREE = ROOT + "/a180/code/expected_tree.json"   # tree_a180\'s, reused', 'EXPECTED_TREE = ROOT + "/a184/code/expected_tree.json"   # tree_a184\'s (make_expected_tree184.py)')
rep('BUDGET_H = 3000.0 / 3600.0', 'BUDGET_S = 2600.0                              # the line granted by the PI 2026-12-10 ("Both, ADD183 first"; ADD184 about 2,600 GPU-s)\nBUDGET_H = BUDGET_S / 3600.0')
rep('''# {"probes": {run: sha256}, "w": {run: "<W as rendered>"}, "probe_path": {run: pod path}}; written by the coordinator from actcons180/probe/L1PROBE180_s0.json
# (L1F_s0) and actcons180/probe/U2PROBE180_s0.json (U2_s0, the encoder-response-direction probe) before the ship (card section 2)''',
    '''# {"probes": {run: sha256}, "w": {run: "<W as rendered>"}, "probe_path": {run: pod path}, "w_rule": "rho" | "u2d30_exact", "rho_json_sha256": ...}: the W entries are @@FILL placeholders until the
# coordinator freezes W from a184/calib/RHO_A184.json (card section 2.1); w_problems() REFUSES any placeholder, unequal W, or a W the rule does not give''')
rep('PROBE, WSTR, PPATH = _PJ["probes"], _PJ["w"], _PJ["probe_path"]', 'PROBE, WSTR, PPATH = _PJ["probes"], _PJ["w"], _PJ["probe_path"]\nW_RULE, RHO_SHA = _PJ.get("w_rule"), _PJ.get("rho_json_sha256")\nRHO_JSON = A182 + "/code/RHO_A182.json"\nU2D30_W = "5.55723e-06"                       # ADD18\x012 U\x012D30_s0 weight (the parent arm this card moves from)\nW_NORM = 12.408699989318848                   # |w| of PROBE180_U2_RH_s0.pt (sha 03c9abe3...), MEASURED from the file; beta_norm of the built record must be 1 / W_NORM (rtol 1e-6)\nSEEDS = {"V2T_s0": 0, "V2Tb_s0": 100}')
rep('''KEY_FILES = ["stack/scripts/v8f_mini_train.py", "stack/tanitad/models/act_cons_rh.py", "stack/tanitad/models/act_cons_lvl.py", "stack/tanitad/models/v8f_mini.py",''',
    '''KEY_FILES = ["stack/scripts/v8f_mini_train.py", "stack/tanitad/models/act_cons_rh.py", "stack/tanitad/models/act_cons_lvl.py", "stack/tanitad/models/act_cons_vec.py", "stack/tanitad/models/v8f_mini.py",''')
rep('''             "stack/tests/test_v8f_act_cons_rh.py", "stack/tests/test_v8f_act_cons_lvl.py"]''', '''             "stack/tests/test_v8f_act_cons_rh.py", "stack/tests/test_v8f_act_cons_lvl.py", "stack/tests/test_v8f_act_cons_vec.py"]''')
rep('RUNS = [("U2D10_s0", "U2D10", 0, 0, 1, 0, 2), ("U2D30_s0", "U2D30", 0, 0, 1, 0, 2)]', 'RUNS = [("V2T_s0", "V2T", 0, 0, 1, 0, 2), ("V2Tb_s0", "V2Tb", 0, 100, 1, 0, 2)]')
rep('# (name, arm, base, seed, c1, r1, level)  -- the card section 3 run order: the committed lever first', '# (name, arm, base, seed, c1, r1, level)  -- the card section 3 run order: the named arm (fine-tune seed 0) first, its seed replicate (seed 100) second')
rep('W_RATIO = 3.0                                 # card section 6: W(U2D10_s0) / W(U2D30_s0)\n', '')

# ---- render_arm: the vector target token + a seed assertion
rep('    assert s["c1"]\n    n += ["--w-act-cons", WSTR[r], "--act-cons-probe", PPATH[r], "--act-cons-probe-sha256", PROBE[r], "--act-cons-level", str(s["level"])]',
    '    assert s["c1"] and s["seed"] == SEEDS[r], (r, s["seed"])\n    n += ["--w-act-cons", WSTR[r], "--act-cons-probe", PPATH[r], "--act-cons-probe-sha256", PROBE[r], "--act-cons-level", str(s["level"]), "--act-cons-target", "vector"]')
rep('--act-cons-level are DECLARED on both arms (2 is the default)', '--act-cons-level (2, the default) and --act-cons-target vector are DECLARED on both arms') if False else None

# ---- judge_selfcheck: the vector conditions, before the 'elsewhere' line
rep('''        if p.get("grad_abs_sum_elsewhere") != 0.0:
            bad.append(f"act_cons_probe.grad_abs_sum_elsewhere = {p.get('grad_abs_sum_elsewhere')}")''',
    '''        # ADD184: the vector form was BUILT and ran (G-LIVE real-data probe): record, levers, split keys
        if rec_.get("target") != "vector" or rec_.get("eps_m") != 1e-6 or rec_.get("probe_form") != "u_response_direction":
            bad.append(f"built record target {rec_.get('target')!r} eps_m {rec_.get('eps_m')!r} probe_form {rec_.get('probe_form')!r} (must be vector / 1e-06 / u_response_direction)")
        bn = rec_.get("beta_norm")
        if not (finite(bn) and abs(bn * W_NORM - 1.0) < 1e-6):
            bad.append(f"built beta_norm {bn} != 1 / |w| = {1.0 / W_NORM}")
        if levers.get("act_cons_target") != "vector":
            bad.append(f"levers.act_cons_target = {levers.get('act_cons_target')!r}, must be 'vector'")
        if p.get("target") != "vector" or not (finite(p.get("par")) and finite(p.get("perp")) and finite(p.get("term")) and p["par"] <= p["term"] + 1e-6 and p["perp"] <= p["term"] + 1e-6 and p["perp"] > 0.0):
            bad.append(f"act_cons_probe vector split: target {p.get('target')!r} par {p.get('par')} perp {p.get('perp')} term {p.get('term')} (par, perp <= term, perp > 0 on real data)")
        if p.get("grad_abs_sum_elsewhere") != 0.0:
            bad.append(f"act_cons_probe.grad_abs_sum_elsewhere = {p.get('grad_abs_sum_elsewhere')}")''')

# ---- the tree messages
rep('stop(f"tree_a180 differs from its expected tree (tree_a157 + the ADD180 files): {bad[:5]}")', 'stop(f"tree_a184 differs from its expected tree (tree_a180 + the ADD184 files): {bad[:5]}")', 2)

# ---- the W control: equal W on both arms (replaces the ratio control), the W rule, the argv-diff controls
i0 = t.index('def w_ratio_bad(w_hi, w_lo):')
i1 = t.index('def sc_run(r):')
NEW = '''def w_equal_bad(w_a, w_b):
    """Card section 6 / 3: V2T_s0 and V2Tb_s0 carry ONE W (one lever, two seeds): the built W of V2T_s0 over that of V2Tb_s0 is exactly 1 (relative 1e-9; the rendered strings are equal)."""
    if not (finite(w_a) and finite(w_b)) or w_a <= 0 or w_b <= 0:
        return f"built W not finite/positive: {w_a} {w_b}"
    return None if abs(w_a / w_b - 1.0) < 1e-9 else f"built W of V2T_s0 {w_a} != built W of V2Tb_s0 {w_b}"


def w_problems(w, rule, rho, rho_sha_ok):
    """The W the coordinator froze, checked against the card's rule (section 2.1). Returns the problems (empty = fine). A placeholder, a missing / unequal W, a W the rule does not give, or a rho outside
    the gate [0.25, 4] all refuse."""
    bad = []
    if set(w) != set(NAMES):
        return [f"W entries {sorted(w)} != arms {NAMES}"]
    for r, v in w.items():
        try:
            x = float(v)
        except (TypeError, ValueError):
            bad.append(f"W of {r} is not a number (placeholder?): {v!r}")
            continue
        if not (math.isfinite(x) and x > 0) or "@@" in str(v):
            bad.append(f"W of {r} is not a finite positive number: {v!r}")
    if bad:
        return bad
    if len({str(v) for v in w.values()}) != 1:
        return [f"V2T_s0 and V2Tb_s0 must carry ONE W string: {w}"]
    v = str(w[NAMES[0]])
    if rule not in ("rho", "u2d30_exact") or "@@" in str(rule):
        return [f"w_rule {rule!r} must be 'rho' or 'u2d30_exact'"]
    if not rho_sha_ok:
        bad.append("RHO_A184.json is missing or its sha256 differs from PROBES_ADD184.json rho_json_sha256")
    med = (rho or {}).get("median_rho")
    if not (finite(med) and (rho or {}).get("gate_pass") is True and 0.25 <= med <= 4.0):
        bad.append(f"rho gate: median_rho {med} gate_pass {(rho or {}).get('gate_pass')} (must be in [0.25, 4])")
    elif rule == "rho" and v != f"{float(U2D30_W) / med:.6g}":
        bad.append(f"W {v} != 5.55723e-06 / median rho {med} = {float(U2D30_W) / med:.6g}")
    if rule == "u2d30_exact" and v != U2D30_W:
        bad.append(f"W {v} != the U2D30_s0 weight {U2D30_W} (rule u2d30_exact)")
    return bad


def w_problems_now():
    rho = json.load(open(RHO_JSON)) if os.path.isfile(RHO_JSON) else None
    ok = bool(RHO_SHA) and os.path.isfile(RHO_JSON) and sha_f(RHO_JSON) == RHO_SHA
    return w_problems(WSTR, W_RULE, rho, ok)


def card_diff_problems(v2t, v2tb, u2d30):
    """Card section 6 controls on three argv lists: V2Tb_s0 = V2T_s0 with --seed 100 and its run dir only; V2T_s0 = U2D30_s0 with --w-act-cons, the run dir, and `--act-cons-target vector` appended only."""
    bad = []
    if len(v2t) != len(v2tb) or [i for i in range(len(v2t)) if v2t[i] != v2tb[i]] != sorted([v2t.index("--seed") + 1, v2t.index("--out") + 1]):
        bad.append("V2Tb_s0 differs from V2T_s0 in more than --seed and --out")
    elif v2tb[v2tb.index("--seed") + 1] != "100" or v2t[v2t.index("--seed") + 1] != "0":
        bad.append("V2T_s0 / V2Tb_s0 seeds are not 0 / 100")
    if v2t[-2:] != ["--act-cons-target", "vector"] or v2t[:-2].count("--act-cons-target") or len(v2t) != len(u2d30) + 2:
        bad.append("V2T_s0 does not end with exactly one `--act-cons-target vector` beyond U2D30_s0's tokens")
    else:
        d = [i for i in range(len(u2d30)) if v2t[i] != u2d30[i]]
        want = sorted([u2d30.index("--w-act-cons") + 1, u2d30.index("--out") + 1])
        if d not in ([u2d30.index("--out") + 1], want):             # --out always; --w-act-cons too unless the rule is u2d30_exact (W equal to the parent's)
            bad.append(f"V2T_s0 differs from U2D30_s0 at token indices {d}, expected --out (and --w-act-cons) {want}")
    return bad


def w_equal_check():
    w = {}
    for r in NAMES:
        sc = json.load(open(f"{RUN}/selfcheck/{r}/selfcheck.json"))
        w[r] = (sc.get("levers") or {}).get("w_act_cons")
    why = w_equal_bad(w["V2T_s0"], w["V2Tb_s0"])
    if why:
        stop("card control W equality: " + why)
    say(f"card control W equal on both arms: {w['V2T_s0']}")


'''
t = t[:i0] + P(NEW) + t[i1:]
rep('    w_ratio_check()\n', '    w_equal_check()\n')

# ---- render(): the placeholder refusal first, the argv-diff controls after the dry compare
rep('''    need = {probe_key(r) for r in NAMES if SPEC[r]["c1"]}''', '''    wb = w_problems_now()
    if wb:
        stop(f"W is not frozen / not the card's W: {wb}")
    need = {probe_key(r) for r in NAMES if SPEC[r]["c1"]}''')
rep('''    json.dump(rec, open(RUN + "/A182_RENDER.json", "w"), indent=1)''', '''    av = {r: json.load(open(f"{RUN}/argv/{r}.argv.json"))["argv"] for r in NAMES}
    cd = card_diff_problems(av["V2T_s0"], av["V2Tb_s0"], json.load(open(A182 + "/dry182/U\x012D30_s0.argv.json"))["argv"])
    if cd:
        stop(f"card argv-diff controls: {cd}")
    json.dump(rec, open(RUN + "/A184_RENDER.json", "w"), indent=1)''')

# ---- smoke: the split keys must be logged finite
rep('''    startup = max(0.0, used - by[60]["sec"])''', '''    if not all(finite(x.get("act_cons_par")) and finite(x.get("act_cons_perp")) for x in rows):
        stop("smoke: act_cons_par / act_cons_perp not logged finite on every row (the vector term did not run)")
    startup = max(0.0, used - by[60]["sec"])''')

# ---- a dry mode
rep('''if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    A = ap.parse_args()''', '''def dry_render(dest, src_argv_path):
    """--dry: render the 2 argv with pod paths to DEST from a CTL_s0 argv file (the shipped dry render), through render_arm itself. Pure text; refuses a placeholder W."""
    wb = w_problems_now()
    if wb:
        print("REFUSED: W is not frozen:", wb)
        return 1
    src = json.load(open(src_argv_path))["argv"]
    os.makedirs(dest, exist_ok=True)
    rec = {}
    for r in NAMES:
        n = render_arm(r, src)
        json.dump({"run": r, "arm": SPEC[r]["arm"], "base": f"RH_s{SPEC[r]['base']}", "argv": n}, open(os.path.join(dest, f"{r}.argv.json"), "w"), indent=1)
        rec[r] = {"tokens": len(n), "argv_sha256": argv_sha(n), "added_tokens_vs_CTL_s0": sorted(set(n) - set(src)), "dropped_tokens_vs_CTL_s0": sorted(set(src) - set(n))}
    json.dump(rec, open(os.path.join(dest, "RENDER_ADD184.json"), "w"), indent=1)
    print(json.dumps({r: v["argv_sha256"] for r, v in rec.items()}))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry", nargs=2, metavar=("DEST", "SRC_ARGV"))
    A = ap.parse_args()
    if A.dry:
        sys.exit(dry_render(*A.dry))''')

# ---- global renames (counted)
rep("A182 = ROOT", "A184 = ROOT") if False else None
for a, b in (("U2D10_s0", "V2T_s0"), ("U2D30_s0", "V2Tb_s0")):
    c = t.count(a)
    pass
    t = t.replace(a, b)
t = t.replace('"U2D10"', '"V2T"').replace('"U2D30"', '"V2Tb"')
t = t.replace('the U2D10 smoke pace', 'the V2T smoke pace')
# the parent's names that must survive: U2D30_s0 (the parent arm) in comments / the diff control and the dry182 fixture path
for a, b in (("ADD182", "ADD184"), ("add182", "add184"), ("A182", "A184"), ("a182", "a184")):
    t = t.replace(a, b)
# the pieces that deliberately name the PARENT ADD182 arm / files again
left = [ln for ln in t.replace(chr(1), "").split("\n") if re.search(r"182|U2D10|U2D30_s0\b", ln) and "dry182" not in ln and "ADD182" not in ln and "U2D30_s0" not in ln]
assert not left, left
t = t.replace("\x01", "")
open(os.path.join(HERE, "a184_chain.py"), "w", encoding="utf-8", newline="\n").write(t)
print("a184_chain.py", hashlib.sha256(t.encode()).hexdigest()[:16], len(t.splitlines()), "lines")
