"""MM 2026-11-29: the refe closure tests that enumerate launch_gate.PROFILES, moved for the 4 VAGT-TRK profiles (as the VDAC-TRK land did for refe_vdt_*).
usage: python vagt_test_edits.py <refe_dir> [--check]     edits in place (bytes; line endings kept); every pattern must match EXACTLY once per file, else it refuses and edits nothing.
No existing profile's fingerprint moves (PROFILES.update adds names only); only the name sets and the profile count (58 -> 62) change."""
import sys

D = sys.argv[1].rstrip("/\\") + "/"
CHECK = "--check" in sys.argv
OLD_SET = b'"refe_vdt_s0", "refe_vdt_s1", "refe_vdt_shuf"}'
NEW_SET = b'"refe_vdt_s0", "refe_vdt_s1", "refe_vdt_shuf", "refe_vagt_f0", "refe_vagt_f8", "refe_vagt_f8_s1", "refe_vagt_f8_shuf"}'
OLD_N = b"len(L.PROFILES) == 58"
NEW_N = b"len(L.PROFILES) == 62"
NOTE = b"  # + the 4 VAGT-TRK profiles (PREREG_VAGT_TRK, 2026-11-29)"
PLAN = {
    "test_div_gate.py": (OLD_SET, OLD_N),
    "test_dose_gate.py": (OLD_SET, OLD_N),
    "test_vdac_gate.py": (OLD_SET, OLD_N),
    "test_rep_gate.py": (OLD_SET, OLD_N),
    "test_s1zsm_gate.py": (OLD_SET,),
    "test_scorer1p6_gate.py": (OLD_SET,),
    "test_scorerft_profile.py": (OLD_SET,),
    "test_safehead_ds.py": (OLD_N,),
    "test_field_p7_profile.py": (OLD_N,),
}
NEW = {OLD_SET: NEW_SET, OLD_N: NEW_N}
out, bad = {}, []
for f, pats in PLAN.items():
    b = open(D + f, "rb").read()
    lines = b.split(b"\n")
    touched = set()
    for p in pats:
        hits = [i for i, ln in enumerate(lines) if p in ln]
        if len(hits) != 1 or b.count(p) != 1:
            bad.append(f"{f}: {p.decode()!r} occurs {b.count(p)} times on lines {hits}")
            continue
        i = hits[0]
        lines[i] = lines[i].replace(p, NEW[p])
        touched.add(i)
    for i in touched:
        ln = lines[i]
        cr = ln.endswith(b"\r")
        lines[i] = (ln[:-1] if cr else ln) + NOTE + (b"\r" if cr else b"")
    out[f] = b"\n".join(lines)
if bad:
    raise SystemExit("REFUSED (nothing edited):\n  " + "\n  ".join(bad))
for f, b in out.items():
    if not CHECK:
        open(D + f, "wb").write(b)
print(("CHECK OK " if CHECK else "EDITED ") + str(len(out)) + " files")
