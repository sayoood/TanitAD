"""make_a185.py -- derive a185_chain.py (card ADD185, ACTCONS-V2D: the ADD184 vector-target term at W_V x 3, arms V2D_s0 and V2Db_s0) from a184_chain.py (ADD184) by counted replacements.
Every replacement asserts its count; a leftover 184-parent token that is not protected refuses. Source: src_a184_chain.py (sha pinned below). Usage: python -I make_a185.py"""
import hashlib, os
HERE = os.path.dirname(os.path.abspath(__file__))
raw = open(os.path.join(HERE, "src_a184_chain.py"), "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("5315f134"), hashlib.sha256(raw).hexdigest()
t = raw.decode("utf-8")
assert "\r" not in t
BUDGET_S = 2600     # the PI's line of 2026-12-12, confirmed at freeze


def P(x):
    """Protect the tokens that must keep naming the PARENT (ADD184 / a184 / V2T) through the global renames: a SOH inside the token, removed at the end."""
    for tok in ("ADD184", "A184", "a184", "add184", "V2T"):
        x = x.replace(tok, tok[0] + "\x01" + tok[1:])
    return x


def rep(a, b, n=1):
    global t
    c = t.count(a)
    assert c == n, (a[:80], c, n)
    t = t.replace(a, b)


def cut(a, b, new):
    """Replace the text from the first occurrence of a up to (not including) the first occurrence of b after it."""
    global t
    i0 = t.index(a)
    i1 = t.index(b, i0)
    t = t[:i0] + new + t[i1:]


# ---- docstring: whole
i0 = t.index('"""a184_chain.py')
i1 = t.index('test_a184_chain.py."""') + len('test_a184_chain.py."""')
DOC = '''"""a185_chain.py -- card ADD185 (ACTCONS-V2D: the ADD184 vector-target term at W_V x 3 = 1.44987e-05, read on two fine-tune seeds), 2 runs V2D_s0 then V2Db_s0, on the shared RTX A5000 pod.
Binds: PREREG_V8F_PROOF_ADD185.md (frozen before the ship). Derived from a184_chain.py (ADD184) by make_a185.py: the same gate route; the tree is ADD184's tree_a184 REUSED read-only (expected_tree.json, 873 files);
the ADD180 U2 probe file PROBE180_U2_RH_s0.pt (sha 03c9abe3...); ONE lever against ADD184's V2T_s0 / V2Tb_s0: --w-act-cons 4.8329e-06 -> 1.44987e-05 (= 3 x 4.8329e-06, "x3_of_add184"). The W is written in the card
and the chain REFUSES any W that is not exactly 3 x 4.8329e-06 rounded to 6 significant figures (w_problems), any placeholder, and unequal W on the two arms.
Steps (done-file each; the first failure writes STOP.txt):
  render    2 argv from the pod's CTL_s0 argv (render_add157.py's rule, R0 only), compared with the shipped dry render (dry_add185); differing token set asserted EMPTY; the card's argv-diff controls (V2Db vs V2D:
            --seed and the run dir only; V2D vs ADD184's V2T_s0: --w-act-cons and the run dir only).
  selfcheck 2 arms, CPU, nice 10; the ADD180 level-2 conditions + the vector conditions (record target vector, beta_norm = 1 / |w|, levers.act_cons_target vector, par / perp present); PASS record bound to argv sha256,
            tree shas, cache manifest sha256, probe sha256. Card control: the built W of V2D_s0 equals that of V2Db_s0.
  smoke     V2D_s0, 60 steps, under the flock; pace projection; STOP if the projection exceeds the budget; act_cons_par / act_cons_perp logged finite.
  run_<r>   card order (V2D_s0 first), under flock gpu.lock, yield to PRIORITY_refcv9, resume from ckpt_last.pt, GPU-seconds ledger,
            STOP when realised + projected > BUDGET_S GPU-s (the line for ADD185: 2,600, granted by the PI 2026-12-12).
Modes: --selftest (no pod, no GPU): import only; --dry DEST SRC_ARGV [V2T_ARGV]: render the 2 argv to DEST (pure text; refuses a wrong W; with V2T_ARGV (ADD184's V2T_s0 argv) also runs the card's argv-diff controls);
the pure logic is tested by test_a185_chain.py."""'''
t = t[:i0] + P(DOC) + t[i1:]

# ---- paths / constants
rep('A184 = ROOT + "/a184"\n', 'A185 = ROOT + "/a185"\n')
rep('TREE = ROOT + "/a184/tree_a184"               # the ADD184 tree (tree_a180 + --act-cons-target: act_cons_vec.py new, act_cons_lvl.py / trainer changed), shipped by ship184.sh',
    P('TREE = ROOT + "/a184/tree_a184"               # ADD184\'s tree (tree_a180 + --act-cons-target), REUSED read-only: no new tree, no code change in ADD185'))
rep('DRY = A184 + "/dry"                            # the shipped dry render (dry_add184) + RENDER_ADD184.json', 'DRY = A185 + "/dry"                            # the shipped dry render (dry_add185) + RENDER_ADD185.json')
rep('EXPECTED_TREE = ROOT + "/a184/code/expected_tree.json"   # tree_a184\'s (make_expected_tree184.py)',
    'EXPECTED_TREE = ROOT + "/a185/code/expected_tree.json"   # a byte copy of ADD184\'s expected_tree.json (873 files); the pod\'s tree_a184 is checked against it, read-only')
rep('BUDGET_S = 2600.0                              # the line granted by the PI 2026-12-10 ("Both, ADD183 first"; ADD184 about 2,600 GPU-s)',
    f'BUDGET_S = {BUDGET_S}.0                              # the line granted by the PI 2026-12-12')

rep('''# {"probes": {run: sha256}, "w": {run: "<W as rendered>"}, "probe_path": {run: pod path}, "w_rule": "rho" | "u2d30_exact", "rho_json_sha256": ...}: the W entries are @@FILL placeholders until the
# coordinator freezes W from a184/calib/RHO_A184.json (card section 2.1); w_problems() REFUSES any placeholder, unequal W, or a W the rule does not give
_PJ = json.load(open(A184 + "/code/PROBES_ADD184.json")) if os.path.isfile(A184 + "/code/PROBES_ADD184.json") else {"probes": {}, "w": {}, "probe_path": {}}
PROBE, WSTR, PPATH = _PJ["probes"], _PJ["w"], _PJ["probe_path"]
W_RULE, RHO_SHA = _PJ.get("w_rule"), _PJ.get("rho_json_sha256")
RHO_JSON = A184 + "/code/RHO_A184.json"
U2D30_W = "5.55723e-06"                       # ADD182 U2D30_s0 weight (the parent arm this card moves from)
''', P('''# {"probes": {run: sha256}, "w": {run: "<W as rendered>"}, "probe_path": {run: pod path}, "w_rule": "x3_of_add184", "w_parent_add184": "4.8329e-06", "w_factor": 3}: w_problems() REFUSES a W that is not exactly
# w_factor x w_parent rounded to 6 significant figures (= 1.44987e-05), a parent / factor that differs from this file's constants, a placeholder, or unequal W on the two arms
_PJP = A185 + "/code/PROBES_ADD185.json"
if not os.path.isfile(_PJP):
    _PJP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PROBES_ADD185.json")      # dev box: next to this file
_PJ = json.load(open(_PJP)) if os.path.isfile(_PJP) else {"probes": {}, "w": {}, "probe_path": {}}
PROBE, WSTR, PPATH = _PJ["probes"], _PJ["w"], _PJ["probe_path"]
W_RULE, W_PARENT, W_FACTOR = _PJ.get("w_rule"), _PJ.get("w_parent_add184"), _PJ.get("w_factor")
PARENT_W = "4.8329e-06"                       # ADD184's V2T_s0 / V2Tb_s0 weight (its RMS-matched rule), the ONE value this card moves
FACTOR = 3                                    # the card's dose step (ADD184's FAIL-RESPONSE-LOW row)
W_V3 = "1.44987e-05"                          # the card's W: f"{FACTOR * float(PARENT_W):.6g}", asserted below
assert f"{FACTOR * float(PARENT_W):.6g}" == W_V3
'''))
rep('SEEDS = {"V2T_s0": 0, "V2Tb_s0": 100}', 'SEEDS = {"V2T_s0": 0, "V2Tb_s0": 100}')   # renamed globally below
rep('# (name, arm, base, seed, c1, r1, level)  -- the card section 3 run order: the named arm (fine-tune seed 0) first, its seed replicate (seed 100) second',
    '# (name, arm, base, seed, c1, r1, level)  -- the card section 3 run order: the named arm V2D_s0 (fine-tune seed 0) first, its seed replicate V2Db_s0 (seed 100) second')

# ---- selfcheck messages that name the file
rep('"probe sha256 in the selfcheck differs from the card\'s PROBES_ADD184.json"', '"probe sha256 in the selfcheck differs from the card\'s PROBES_ADD185.json"')
rep("tree_a184 differs from its expected tree (tree_a180 + the ADD184 files)", P("tree_a184 differs from its expected tree (ADD184's tree, reused)"), 2)

# ---- the W machinery: w_problems / w_problems_now / card_diff_problems replaced whole
cut('def w_problems(w, rule, rho, rho_sha_ok):', 'def w_equal_check():', P('''def w_problems(w, rule, parent, factor):
    """The W of the card: EXACTLY factor x parent rounded to 6 significant figures, with the card's own constants (PARENT_W 4.8329e-06, FACTOR 3 -> 1.44987e-05) and the rule name x3_of_add184. Returns the problems (empty = fine).
    A placeholder, a missing / unequal W, a W that is not the card's, a parent or factor recorded differently from the constants, or the parent's own W (no step taken) all refuse."""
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
        return [f"V2D_s0 and V2Db_s0 must carry ONE W string: {w}"]
    v = str(w[NAMES[0]])
    if rule != "x3_of_add184":
        bad.append(f"w_rule {rule!r} must be 'x3_of_add184'")
    if parent != PARENT_W:
        bad.append(f"w_parent_add184 {parent!r} != the ADD184 W {PARENT_W}")
    if isinstance(factor, bool) or factor != FACTOR:
        bad.append(f"w_factor {factor!r} != {FACTOR}")
    if v == PARENT_W:
        bad.append(f"W {v} is ADD184's own W: no step taken")
    if v != W_V3 or v != f"{FACTOR * float(PARENT_W):.6g}":
        bad.append(f"W {v} != {FACTOR} x {PARENT_W} rounded = {FACTOR * float(PARENT_W):.6g} (the card's {W_V3})")
    return bad


def w_problems_now():
    return w_problems(WSTR, W_RULE, W_PARENT, W_FACTOR)


def card_diff_problems(v2d, v2db, v2t):
    """Card section 6 controls on three argv lists: V2Db_s0 = V2D_s0 with --seed (0 -> 100) and its run dir only; V2D_s0 = ADD184's V2T_s0 with --w-act-cons (4.8329e-06 -> 1.44987e-05) and its run dir only
    (same length, same order). Anything swapped, extra or missing refuses."""
    bad = []
    try:
        if len(v2d) != len(v2db) or [i for i in range(len(v2d)) if v2d[i] != v2db[i]] != sorted([v2d.index("--seed") + 1, v2d.index("--out") + 1]):
            bad.append("V2Db_s0 differs from V2D_s0 in more than --seed and --out")
        elif v2db[v2db.index("--seed") + 1] != "100" or v2d[v2d.index("--seed") + 1] != "0":
            bad.append("V2D_s0 / V2Db_s0 seeds are not 0 / 100")
        if len(v2d) != len(v2t):
            bad.append(f"V2D_s0 has {len(v2d)} tokens, ADD184's V2T_s0 {len(v2t)}")
        else:
            d = [i for i in range(len(v2t)) if v2d[i] != v2t[i]]
            want = sorted([v2t.index("--w-act-cons") + 1, v2t.index("--out") + 1])
            if d != want:
                bad.append(f"V2D_s0 differs from ADD184's V2T_s0 at token indices {d}, expected exactly --w-act-cons and --out {want}")
            elif v2t[v2t.index("--w-act-cons") + 1] != PARENT_W or v2d[v2d.index("--w-act-cons") + 1] != W_V3:
                bad.append(f"W tokens: V2T_s0 {v2t[v2t.index('--w-act-cons') + 1]!r} (want {PARENT_W}), V2D_s0 {v2d[v2d.index('--w-act-cons') + 1]!r} (want {W_V3})")
    except ValueError as e:
        bad.append(f"argv lacks a flag: {e}")
    return bad


'''))

# ---- render(): the placeholder / W refusal is already there; the ADD184 argv fixture on the pod; the record name
rep('json.load(open(A184 + "/dry182/U2D30_s0.argv.json"))["argv"]', P('json.load(open(A185 + "/dry184/V2T_s0.argv.json"))["argv"]'))
rep('    cd = card_diff_problems(av["V2T_s0"], av["V2Tb_s0"],', '    cd = card_diff_problems(av["V2T_s0"], av["V2Tb_s0"],')
rep('"differing_tokens_vs_dry": diff}', '"differing_tokens_vs_dry": diff}')

# ---- dry mode: the optional ADD184 argv runs the card's controls
rep('def dry_render(dest, src_argv_path):', 'def dry_render(dest, src_argv_path, v2t_argv_path=None):')
rep('''    src = json.load(open(src_argv_path))["argv"]
    os.makedirs(dest, exist_ok=True)
    rec = {}
    for r in NAMES:
        n = render_arm(r, src)
''', '''    src = json.load(open(src_argv_path))["argv"]
    av = {r: render_arm(r, src) for r in NAMES}
    if v2t_argv_path:
        cd = card_diff_problems(av["V2T_s0"], av["V2Tb_s0"], json.load(open(v2t_argv_path))["argv"])
        if cd:
            print("REFUSED: card argv-diff controls:", cd)
            return 1
    os.makedirs(dest, exist_ok=True)
    rec = {}
    for r in NAMES:
        n = av[r]
''')
rep('ap.add_argument("--dry", nargs=2, metavar=("DEST", "SRC_ARGV"))', 'ap.add_argument("--dry", nargs="+", metavar=("DEST", "SRC_ARGV"))')
rep('''    if A.dry:
        sys.exit(dry_render(*A.dry))''', '''    if A.dry:
        assert 2 <= len(A.dry) <= 3, "--dry DEST SRC_ARGV [V2T_ARGV]"
        sys.exit(dry_render(*A.dry))''')

# ---- global renames (protected parent tokens survive), then leftovers refused
t = t.replace("V2Tb", "V2Db").replace("V2T", "V2D")
for a, b in (("ADD184", "ADD185"), ("add184", "add185"), ("A184", "A185"), ("a184", "a185")):
    t = t.replace(a, b)
t = t.replace("\x01", "")
t = t.replace("V2D_s0 / V2Db_s0 seeds", "V2D_s0 / V2Db_s0 seeds")
# the parent names that must survive in the final file
assert t.count("ADD184's V2T_s0") >= 3 and 'ROOT + "/a184/tree_a184"' in t and 'A185 + "/dry184/V2T_s0.argv.json"' in t
import re
left = [ln for ln in t.split("\n") if re.search(r"182|U2D10|U2D30|RHO_|rho", ln)]
assert not left, left[:8]
open(os.path.join(HERE, "a185_chain.py"), "w", encoding="utf-8", newline="\n").write(t)
print("a185_chain.py", hashlib.sha256(t.encode()).hexdigest()[:16], len(t.splitlines()), "lines")
