"""mk_cap.py ORIG OUT -- card ADD195: build v8f_t1_eval_cap.py from the pinned v8f_t1_eval.py (sha 61e140ed) with counted replacements.
Only change: a --limit mode causal_cap2 (the causal class, with class 3 mapped to class 2), counted in the header; REPO comes from $TREE."""
import hashlib, sys
orig, out = sys.argv[1:3]
src = open(orig, "rb").read()
assert hashlib.sha256(src).hexdigest() == "61e140edb9da01acbbba4eef81e74bbb68b57e2ff31842e05958759446d97397"
t = src.decode("utf-8")
R = [
    ('REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))',
     'REPO = os.path.abspath(os.environ["TREE"])   # ADD195 copy: the code is read from the a193 tree at 3e264bbf, never from this file\'s folder', 1),
    ('LIMIT_MODES = ("logged", "off", "causal", "causal_all")', 'LIMIT_MODES = ("logged", "off", "causal", "causal_all", "causal_cap2")', 1),
    ('    elif limit in ("causal", "causal_all"):\n', '    elif limit in ("causal", "causal_all", "causal_cap2"):\n', 1),
    ('causal_bucket(st.d["v"], st.j, CAUSAL_STEPS if limit == "causal" else None)\n',
     'causal_bucket(st.d["v"], st.j, CAUSAL_STEPS if limit in ("causal", "causal_cap2") else None)\n'
     '        if limit == "causal_cap2" and bool(it["limit_ok"]) and int(np.asarray(it["limit"]).argmax()) == 3:   # ADD195: class 3 -> class 2\n'
     '            it["limit"] = np.array([0.0, 0.0, 1.0, 0.0], np.float32)\n'
     '            if stats is not None:\n'
     '                stats["cap2_remapped"] = stats.get("cap2_remapped", 0) + 1\n', 1),
    ('    if a.limit in ("causal", "causal_all"):                              # only then',
     '    if a.limit in ("causal", "causal_all", "causal_cap2"):                              # only then', 1),
    ('(f"[j - {CAUSAL_STEPS}, j])" if a.limit == "causal" else "[0, j])")', '(f"[j - {CAUSAL_STEPS}, j])" if a.limit in ("causal", "causal_cap2") else "[0, j])")', 1),
]
for a, b, n in R:
    assert t.count(a) == n, (t.count(a), a[:60])
    t = t.replace(a, b)
open(out, "wb").write(t.encode("utf-8"))
print("written", out, hashlib.sha256(t.encode("utf-8")).hexdigest())
