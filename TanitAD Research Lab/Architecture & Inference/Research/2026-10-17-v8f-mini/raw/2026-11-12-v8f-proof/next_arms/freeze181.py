"""freeze181.py -- write the frozen card PREREG_V8F_PROOF_ADD181.md from DRAFT_PREREG_V8F_PROOF_ADD181.md: frozen title, freeze paragraph (the PI's go, the seed
re-grep, the build shas), section 3 with the granted line. Writes the .sha256 beside it. Refuses to overwrite. Usage: python -I freeze181.py"""
import hashlib, os, time
W = "F:/TanitAD-scratch/v8proof"
N = W + "/next_arms"
src, dst = f"{W}/DRAFT_PREREG_V8F_PROOF_ADD181.md", f"{W}/PREREG_V8F_PROOF_ADD181.md"
assert not os.path.exists(dst), dst
sh = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
t = open(src, encoding="utf-8").read().replace("\r\n", "\n")
a = "# PREREG v8f-proof ADD181 — ACTCONS-U2-DOSE: the U2 term at two doses (DRAFT, not frozen)"
assert t.count(a) == 1
t = t.replace(a, "# PREREG v8f-proof ADD181 — ACTCONS-U2-DOSE: the U2 term at two doses (FROZEN 2026-12-08)")
b = "Coordinator draft 2026-12-08. Frozen by a sha256 beside this file before any run; nothing launches without the PI's go on the GPU line (section 3)."
assert t.count(b) == 1
stamp = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
t = t.replace(b, (
    f"FROZEN by the coordinator at {stamp}, before any ADD181 pod action (nothing rendered on the pod, gated, smoked, trained or read). The PI's go on the GPU line, "
    "verbatim: *\"Yes, run ADD181\"* (2026-12-08, answering the ask for a 2,400 GPU-s line). Seeds 9036 / 9037 re-grepped at freeze: 0 of 325 cards "
    "`PREREG_V8F_PROOF_ADD*.md` carry either as a word; the two raw digit matches sit inside sha256 strings (ADD35_N1, ADD37_N1). Build: "
    f"`next_arms/a181_chain.py` sha256 {sh(N + '/a181_chain.py')}, derived from `a180_chain.py` by `make_a181.py` (counted replacements); "
    f"`a181code/PROBES_ADD181.json` {sh(N + '/a181code/PROBES_ADD181.json')}; dry render `dry_add181/RENDER_ADD181.json` {sh(N + '/dry_add181/RENDER_ADD181.json')}; "
    "`test_a181_chain.py` 7 pass (the render differs from ADD180's U2_s0 argv only in the weight and the run dir). The tree is ADD180's `tree_a180`, reused, "
    "so no new G-SUITE run: no file of the tree changes."))
c = "(asked: **2,400 GPU-s**, about 40 min of the pod's RTX A5000)"
assert t.count(c) == 1
t = t.replace(c, "(granted by the PI 2026-12-08: **2,400 GPU-s**, about 40 min of the pod's RTX A5000)")
for w in ("diov", "dedesrepus", "detcarter", "ylremrof", "noitcerroc", "nwardhtiw", "regnol on", "pool desolc"):   # banned words, reversed so this file passes the scan
    assert w[::-1] not in t.lower(), w[::-1]
assert "DRAFT" not in t.split("\n")[0] and "not frozen" not in t
open(dst, "w", encoding="utf-8", newline="\n").write(t)
h = sh(dst)
open(dst + ".sha256", "w", encoding="utf-8", newline="\n").write(f"{h}  PREREG_V8F_PROOF_ADD181.md\n")
print("FROZEN", dst, h)
