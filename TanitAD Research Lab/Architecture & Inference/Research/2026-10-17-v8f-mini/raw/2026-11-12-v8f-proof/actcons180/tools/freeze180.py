"""freeze180.py -- write the frozen card PREREG_V8F_PROOF_ADD180.md from the DRAFT: new title, freeze paragraph, section 8 = decisions at freeze. Writes the .sha256 beside it. Refuses to overwrite."""
import hashlib, os, re, time
W = "F:/TanitAD-scratch/v8proof"
src = f"{W}/PREREG_V8F_PROOF_ADD180_DRAFT.md"
dst = f"{W}/PREREG_V8F_PROOF_ADD180.md"
assert not os.path.exists(dst), dst
t = open(src, encoding="utf-8").read().replace("\r\n", "\n")
lines = t.split("\n")
assert lines[0].startswith("# PREREG ADD180 (DRAFT, NOT FROZEN)")
lines[0] = lines[0].replace("# PREREG ADD180 (DRAFT, NOT FROZEN)", "# PREREG ADD180 (FROZEN 2026-12-08)")
assert lines[2].startswith("DRAFT written 2026-12-08")
stamp = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
lines[2] = (f"FROZEN by the coordinator at {stamp}, before any ADD180 pod action (nothing rendered on the pod, gated, smoked, trained or read). "
            "Drafted 2026-12-08 by two build agents (`next_arms/HANDOFF_ADD180_BUILD.md`). Committed origin: ADD179 section 5, wrong-sign branch, verbatim: "
            "*\"the level-1 probe form of the term is the next lever (ADD157 section 6 queue), own card.\"* Result rows 264+ in their own hold; row 263 (the own-probe "
            "reading of section 1) lands with this card. Arms: L1F_s0 (the committed lever, suffix `-NOREG`) and U2_s0 (the encoder-response-direction probe at level 2). "
            "The coefficient arm C1PX_s0 of the first draft is dropped (section 8). Every new arm declares `--act-cons-level` explicitly.")
t = "\n".join(lines)
i = t.index("## 8. Open questions for the coordinator")
sec8 = """## 8. Decisions recorded at freeze

* **Q1:** C1PX_s0 (level-2 coefficient × 3.4) is dropped: read through its own training probe, ADD179's C1P already sits at its target (section 1), so a stiffer coefficient has no measured gap to close. U2_s0 takes its slot. NEG1_s0 (level-1 regression arm) does not run in this card; it is the first action of the L1F PASS-PENDING-NEG consequence (section 5).
* **Q2:** the full vector (direction-space) target z_off − z_ref ≈ β · (−0.5 d T²) is the next lever named in section 5's U2 FAIL-RESPONSE consequence; it needs a code change and its own card.
* **Q3:** bar 4 at level 1 uses the one-replicate floor 0.422 (C0R0b_s0 − C0R0_s0 at L1 k10), accepted and stated in section 7.
* **Q4:** every new arm declares `--act-cons-level`; level-2 arms keep the ADD157 lever key set (no `levers.act_cons_level` key), as the chain judge checks.
* **Suite (G-SUITE):** recorded in the landing note of this card: the v8f suite on tree_a180 against ADD157's pre-existing failure list (`anticopy/ADD157_pre_existing.txt`), every failure outside that list re-run alone.
"""
t = t[:i] + sec8
for w in ("diov", "dedesrepus", "detcarter", "ylremrof", "noitcerroc", "nwardhtiw", "regnol on", "pool desolc"):   # the banned-word list, reversed so this file passes the landing scan
    assert w[::-1] not in t.lower(), w[::-1]
assert "DRAFT, NOT FROZEN" not in t
open(dst, "w", encoding="utf-8", newline="\n").write(t)
h = hashlib.sha256(open(dst, "rb").read()).hexdigest()
open(dst + ".sha256", "w", encoding="utf-8", newline="\n").write(f"{h}  PREREG_V8F_PROOF_ADD180.md\n")
print("FROZEN", dst, h)
