"""make_a182.py -- derive a182_chain.py (card ADD182, ACTCONS-U2-LOWDOSE) from a181_chain.py by counted replacements; writes a182code/PROBES_ADD182.json.
ADD182 = ADD181's build with ONE lever moved, W, below the AdamW balance point (row 269): U2D10_s0 at W_U2 / 10 and U2D30_s0 at W_U2 / 30.
Every replacement asserts its count; a leftover 181-token refuses. Usage: python -I make_a182.py"""
import hashlib, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "a181_chain.py"), encoding="utf-8").read()
R = [
    ("Derived from a180_chain.py (ADD180) by make_a181.py", "Derived from @@PREV@@ by make_a182.py", 1),
    ("ACTCONS-U2-DOSE: the level-2 U2 term at two coefficients", "ACTCONS-U2-LOWDOSE: the level-2 U2 term at two coefficients below the AdamW balance point", 1),
    ("equals 0.77 x 3 = 2.31 (a swapped argv stops the chain)", "equals 30 / 10 = 3 (a swapped argv stops the chain)", 1),
    ("W_RATIO = 0.77 * 3.0 ", "W_RATIO = 3.0        ", 1),
    ("must equal 0.77 x 3 (relative 1e-4", "must equal 30 / 10 = 3 (relative 1e-4", 1),
    (":.6f} = 0.77 x 3\")", ":.6f} = 30 / 10\")", 1),
    ("U2D3", "U2D30", 7),
    ("U2M77", "U2D10", 11),
    ("ADD181", "ADD182", 14),
    ("add181", "add182", 4),
    ("A181", "A182", 9),
    ("a181", "a182", 6),
]
t = src
for a, b, n in R:
    c = t.count(a)
    assert c == n, (a[:60], c, n)
    t = t.replace(a, b)
t = t.replace("@@PREV@@", "a181_chain.py (ADD181, itself from a180_chain.py)")
left = [ln for ln in t.split("\n") if "Derived from a181_chain.py" not in ln and ("181" in ln or "U2M77" in ln or "0.77" in ln)]
assert not left, left
open(os.path.join(HERE, "a182_chain.py"), "w", encoding="utf-8", newline="\n").write(t)
P = json.load(open(os.path.join(HERE, "a181code", "PROBES_ADD181.json")))
u2 = P["probes"]["U2D3_s0"]; assert u2.startswith("03c9abe3")
W = float(P["w_parent"]["U2_s0"]); assert W == 1.66717e-04
w_hi, w_lo = f"{W / 10.0:.6g}", f"{W / 30.0:.6g}"
assert (w_hi, w_lo) == ("1.66717e-05", "5.55723e-06"), (w_hi, w_lo)
os.makedirs(os.path.join(HERE, "a182code"), exist_ok=True)
pp = P["probe_path"]["U2D3_s0"]
J = {"probes": {"U2D10_s0": u2, "U2D30_s0": u2}, "w": {"U2D10_s0": w_hi, "U2D30_s0": w_lo}, "probe_path": {"U2D10_s0": pp, "U2D30_s0": pp},
     "level": {"U2D10_s0": 2, "U2D30_s0": 2}, "w_parent": {"U2_s0": P["w_parent"]["U2_s0"]}, "factor": {"U2D10_s0": 0.1, "U2D30_s0": 1.0 / 30.0},
     "sources": {"PROBES_ADD181.json": hashlib.sha256(open(os.path.join(HERE, "a181code", "PROBES_ADD181.json"), "rb").read()).hexdigest()}}
json.dump(J, open(os.path.join(HERE, "a182code", "PROBES_ADD182.json"), "w", newline="\n"), indent=1)
print("a182_chain.py", hashlib.sha256(t.encode()).hexdigest(), "W", w_hi, w_lo)
