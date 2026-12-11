"""make_a181.py -- derive a181_chain.py (card ADD181, ACTCONS-U2-DOSE) from a180_chain.py by counted replacements; writes a181code/PROBES_ADD181.json.
Every replacement asserts its count, so a drifted source refuses instead of producing a half-edited chain. Usage: python -I make_a181.py"""
import hashlib, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "a180_chain.py"), encoding="utf-8").read()
assert hashlib.sha256(src.encode()).hexdigest()[:8], "read"
i0, i1 = src.index('"""a180_chain.py'), src.index('import argparse')
DOC = '''"""a181_chain.py -- card ADD181 (ACTCONS-U2-DOSE: the level-2 U2 term at two coefficients), 2 runs, on the shared RTX A5000 pod.
Binds: PREREG_V8F_PROOF_ADD181.md (frozen before the ship). Derived from a180_chain.py (ADD180) by make_a181.py: the same gate route and the SAME tree
(a180/tree_a180, reused read-only, checked against a180/code/expected_tree.json); the ADD180 U2 probe file PROBE180_U2_RH_s0.pt (sha 03c9abe3...); ONE lever moved, W.
Steps (done-file each; the first failure writes STOP.txt):
  render    2 argv from the pod's CTL_s0 argv (render_add157.py's rule, R0 only), compared with the shipped dry render (dry_add181); differing token set asserted EMPTY.
  selfcheck 2 arms, CPU, nice 10; the ADD180 level-2 conditions; PASS record bound to argv sha256, tree shas, cache manifest sha256, probe sha256.
            Card control: the built W of U2M77_s0 over the built W of U2D3_s0 equals 0.77 x 3 = 2.31 (a swapped argv stops the chain).
  smoke     U2M77_s0, 60 steps, under the flock; pace projection; STOP if the projection exceeds the budget.
  run_<r>   card order (U2M77_s0 first), under flock gpu.lock, yield to PRIORITY_refcv9, resume from ckpt_last.pt, GPU-seconds ledger,
            STOP when realised + projected > 2,400 GPU-s (the PI's line for ADD181).
Modes: --selftest (no pod, no GPU): import only; the pure logic is tested by test_a181_chain.py."""
'''
t = src[:i0] + DOC + src[i1:]
R = [
    ('A180 = ROOT + "/a180"\n', 'A181 = ROOT + "/a181"\n', 1),
    ('TREE = A180 + "/tree_a180"                     # NEW tree (tree_a157 + the ADD180 files), shipped by the coordinator, read-only here',
     'TREE = ROOT + "/a180/tree_a180"               # the ADD180 tree (tree_a157 + the ADD180 files), reused read-only', 1),
    ('RUN = ROOT + "/run_a180"', 'RUN = ROOT + "/run_a181"', 1),
    ('DRY = A180 + "/dry"                            # the shipped dry render (dry_add180) + RENDER_ADD180.json',
     'DRY = A181 + "/dry"                            # the shipped dry render (dry_add181) + RENDER_ADD181.json', 1),
    ('EXPECTED_TREE = A180 + "/code/expected_tree.json"', 'EXPECTED_TREE = ROOT + "/a180/code/expected_tree.json"   # tree_a180\'s, reused', 1),
    ('BUDGET_H = 2580.0 / 3600.0', 'BUDGET_H = 2400.0 / 3600.0', 1),
    ('A180 + "/code/PROBES_ADD180.json"', 'A181 + "/code/PROBES_ADD181.json"', 2),
    ('RUNS = [("L1F_s0", "L1F-NOREG", 0, 0, 1, 0, 1), ("U2_s0", "U2", 0, 0, 1, 0, 2)]',
     'RUNS = [("U2M77_s0", "U2M77", 0, 0, 1, 0, 2), ("U2D3_s0", "U2D3", 0, 0, 1, 0, 2)]', 1),
    ('SMOKE_RUN = "L1F_s0"', 'SMOKE_RUN = "U2M77_s0"\nW_RATIO = 0.77 * 3.0                          # card section 6: W(U2M77_s0) / W(U2D3_s0)', 1),
    ('run_a180/runs', 'run_a181/runs', 1),
    ('"ADD180 runs base RH_s0 only"', '"ADD181 runs base RH_s0 only"', 1),
    ('"ADD180 runs R0 only"', '"ADD181 runs R0 only"', 1),
    ("PROBES_ADD180.json lacks", "PROBES_ADD181.json lacks", 1),
    ("differs from PROBES_ADD180.json", "differs from PROBES_ADD181.json", 1),
    ("the card's PROBES_ADD180.json", "the card's PROBES_ADD181.json", 1),
    ('DRY + "/RENDER_ADD180.json"', 'DRY + "/RENDER_ADD181.json"', 1),
    ("differs from dry_add180 at", "differs from dry_add181 at", 1),
    ("differs from RENDER_ADD180.json", "differs from RENDER_ADD181.json", 1),
    ('RUN + "/A180_RENDER.json"', 'RUN + "/A181_RENDER.json"', 1),
    ("equal to dry_add180", "equal to dry_add181", 1),
    ('"ZZ A180 CHAIN STOP ZZ "', '"ZZ A181 CHAIN STOP ZZ "', 1),
    ("v8proof ADD180: {msg}", "v8proof ADD181: {msg}", 1),
    ("at the L1F smoke pace", "at the U2M77 smoke pace", 1),
    ('say(f"A180 pod chain start', 'say(f"A181 pod chain start', 1),
    ("/workspace/v8proof/run_a180/STOP.txt", "/workspace/v8proof/run_a181/STOP.txt", 1),
    ('RUN + "/A180_CHAIN.DONE"', 'RUN + "/A181_CHAIN.DONE"', 1),
    ('say("ZZ A180 CHAIN DONE ZZ")', 'say("ZZ A181 CHAIN DONE ZZ")', 1),
    # the card control on the built W ratio, after every selfcheck PASS and before the smoke
    ('    selfcheck_all()\n    step("smoke", smoke)', '    selfcheck_all()\n    w_ratio_check()\n    step("smoke", smoke)', 1),
    ('def sc_run(r):', '''def w_ratio_bad(w_hi, w_lo):
    """Card section 6: the built W of U2M77_s0 over that of U2D3_s0 must equal 0.77 x 3 (relative 1e-4; the rendered strings carry 6 digits)."""
    if not (finite(w_hi) and finite(w_lo)) or w_lo <= 0:
        return f"built W not finite/positive: {w_hi} {w_lo}"
    q = w_hi / w_lo
    return None if abs(q / W_RATIO - 1.0) < 1e-4 else f"built W ratio {q:.6f} != {W_RATIO:.4f}"


def w_ratio_check():
    w = {}
    for r in NAMES:
        sc = json.load(open(f"{RUN}/selfcheck/{r}/selfcheck.json"))
        w[r] = (sc.get("levers") or {}).get("w_act_cons")
    why = w_ratio_bad(w["U2M77_s0"], w["U2D3_s0"])
    if why:
        stop("card control W ratio: " + why)
    say(f"card control W ratio {w['U2M77_s0'] / w['U2D3_s0']:.6f} = 0.77 x 3")


def sc_run(r):''', 1),
]
for a, b, n in R:
    c = t.count(a)
    assert c == n, (a[:60], c, n)
    t = t.replace(a, b)
left = [ln for ln in t.split("\n") if ("180" in ln or "L1F" in ln) and "tree_a180" not in ln and "a180/code/expected_tree" not in ln and "PROBE180" not in ln and "ADD180" not in ln]
assert not left, left
open(os.path.join(HERE, "a181_chain.py"), "w", encoding="utf-8", newline="\n").write(t)
# the probes file: the ADD180 U2 probe, two coefficients (card section 2)
P = json.load(open(os.path.join(HERE, "a180code", "PROBES_ADD180.json")))
u2 = P["probes"]["U2_s0"]; assert u2.startswith("03c9abe3")
W = float(P["w"]["U2_s0"]); assert W == 1.66717e-04
w_hi, w_lo = f"{W * 0.77:.6g}", f"{W / 3.0:.6g}"
assert (w_hi, w_lo) == ("0.000128372", "5.55723e-05"), (w_hi, w_lo)
os.makedirs(os.path.join(HERE, "a181code"), exist_ok=True)
pp = "/workspace/v8proof/a180/probe/PROBE180_U2_RH_s0.pt"
J = {"probes": {"U2M77_s0": u2, "U2D3_s0": u2}, "w": {"U2M77_s0": w_hi, "U2D3_s0": w_lo}, "probe_path": {"U2M77_s0": pp, "U2D3_s0": pp},
     "level": {"U2M77_s0": 2, "U2D3_s0": 2}, "w_parent": {"U2_s0": P["w"]["U2_s0"]}, "factor": {"U2M77_s0": 0.77, "U2D3_s0": 1.0 / 3.0},
     "sources": {"PROBES_ADD180.json": hashlib.sha256(open(os.path.join(HERE, "a180code", "PROBES_ADD180.json"), "rb").read()).hexdigest()}}
json.dump(J, open(os.path.join(HERE, "a181code", "PROBES_ADD181.json"), "w", newline="\n"), indent=1)
print("a181_chain.py", hashlib.sha256(t.encode()).hexdigest(), "W", w_hi, w_lo)
