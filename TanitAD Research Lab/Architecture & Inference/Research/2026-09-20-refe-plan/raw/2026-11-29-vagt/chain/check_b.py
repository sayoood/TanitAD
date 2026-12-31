#!/usr/bin/env python3
"""Start-gate check (b): the EXPORTED refe/launch_gate.py registers the three VAGT profiles as mintable (and keeps refe_vagt_f0 unmintable).
usage (cwd = <export>/refe, TANITAD_REFE_PKG / TANITAD_STACK set):  python check_b.py
rc 0 + ZZVAGT_B_OK, rc 1 + ZZVAGT_B_FAIL <reasons>."""
import sys

sys.path.insert(0, ".")
NEED = ("refe_vagt_f8", "refe_vagt_f8_s1", "refe_vagt_f8_shuf")
try:
    import launch_gate as L
except Exception as e:  # noqa: BLE001
    print("ZZVAGT_B_FAIL cannot import the exported launch_gate.py: %r" % (e,))
    sys.exit(1)
P = L.PROFILES
bad = []
for n in NEED:
    if n not in P:
        bad.append("%s is not registered in PROFILES" % n)
        continue
    if P[n].get("runner") != "vagt":
        bad.append("%s runner is %r, not 'vagt'" % (n, P[n].get("runner")))
    if P[n].get("mintable") is not True:
        bad.append("%s mintable is %r, not True" % (n, P[n].get("mintable")))
    if not P[n].get("require_commit"):
        bad.append("%s does not require a commit" % n)
if "refe_vagt_f0" in P and P["refe_vagt_f0"].get("mintable"):
    bad.append("refe_vagt_f0 is mintable (the card keeps it unmintable)")
if bad:
    print("ZZVAGT_B_FAIL " + " | ".join(bad))
    sys.exit(1)
print("ZZVAGT_B_OK " + ", ".join("%s mintable card=%s" % (n, str(P[n].get("card"))[:60]) for n in NEED))
