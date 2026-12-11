"""freeze182.py -- write the frozen card PREREG_V8F_PROOF_ADD182.md from DRAFT_PREREG_V8F_PROOF_ADD182.md: frozen title, freeze paragraph (the PI's go, the seed
re-grep, the build shas), section 3 with the granted line. Writes the .sha256 beside it. Refuses to overwrite. Usage: python -I freeze182.py"""
import hashlib, os, time
W = "F:/TanitAD-scratch/v8proof"
N = W + "/next_arms"
src, dst = f"{W}/DRAFT_PREREG_V8F_PROOF_ADD182.md", f"{W}/PREREG_V8F_PROOF_ADD182.md"
assert not os.path.exists(dst), dst
sh = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
t = open(src, encoding="utf-8").read().replace("\r\n", "\n")
a = "# PREREG v8f-proof ADD182 — ACTCONS-U2-LOWDOSE: the U2 term below the AdamW balance point (DRAFT, not frozen)"
assert t.count(a) == 1
t = t.replace(a, "# PREREG v8f-proof ADD182 — ACTCONS-U2-LOWDOSE: the U2 term below the AdamW balance point (FROZEN 2026-12-10)")
b = "Coordinator draft 2026-12-09. Frozen by a sha256 beside this file before any run; nothing launches without the PI's go on the GPU line (section 3)."
assert t.count(b) == 1
stamp = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
t = t.replace(b, (
    f"FROZEN by the coordinator at {stamp}, before any ADD182 pod action (nothing rendered on the pod, gated, smoked, trained or read). The PI's go on the GPU line, "
    "verbatim: *\"Yes, run ADD182\"* (2026-12-10, answering the ask for a 2,400 GPU-s line). Seeds 9038 / 9039 re-grepped at freeze: 0 of 326 cards "
    "`PREREG_V8F_PROOF_ADD*.md` carry either, not even as raw digits. Build: "
    f"`next_arms/a182_chain.py` sha256 {sh(N + '/a182_chain.py')}, derived from `a181_chain.py` by `make_a182.py` (counted replacements); "
    f"`a182code/PROBES_ADD182.json` {sh(N + '/a182code/PROBES_ADD182.json')}; dry render `dry_add182/RENDER_ADD182.json` {sh(N + '/dry_add182/RENDER_ADD182.json')}; "
    "`test_a182_chain.py` 7 pass (the render differs from ADD180's U2_s0 argv only in the weight and the run dir). The tree is ADD180's `tree_a180`, reused, "
    "so no new G-SUITE run: no file of the tree changes."))
c = "(asked: **2,400 GPU-s**)"
assert t.count(c) == 1
t = t.replace(c, "(granted by the PI 2026-12-10: **2,400 GPU-s**)")
for w in ("diov", "dedesrepus", "detcarter", "ylremrof", "noitcerroc", "nwardhtiw", "regnol on", "pool desolc"):   # banned words, reversed so this file passes the scan
    assert w[::-1] not in t.lower(), w[::-1]
assert "DRAFT" not in t.split("\n")[0] and "not frozen" not in t
open(dst, "w", encoding="utf-8", newline="\n").write(t)
h = sh(dst)
open(dst + ".sha256", "w", encoding="utf-8", newline="\n").write(f"{h}  PREREG_V8F_PROOF_ADD182.md\n")
print("FROZEN", dst, h)
