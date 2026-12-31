#!/usr/bin/env python3
"""Start-gate check (b): the EXPORTED refe/launch_gate.py registers the three VAGT-FORECAST profiles as MINTABLE (the mintable_hf.patch landed), routed to forecast_train.py,
with the history levers and the pinned key list; the four parent VAGT profiles keep their state (f8 / f8_s1 / f8_shuf mintable, f0 not).
usage (cwd = <export>/refe, TANITAD_REFE_PKG / TANITAD_STACK set):  python check_b.py
rc 0 + ZZFCST_B_OK, rc 1 + ZZFCST_B_FAIL <reasons>."""
import sys

sys.path.insert(0, ".")
NEED = {"refe_vagt_hf8": ("true", 0), "refe_vagt_hf8_s1": ("true", 1), "refe_vagt_hf8_rep": ("repeat", 0)}      # name -> (hist mode, seed)
KEYS_SHA = "91903bac9ab48c0c8095ae0e8f236f798bf035ad362b092daf3bc1395f80c1f9"
try:
    import launch_gate as L
    import vagt_gate as VG
except Exception as e:  # noqa: BLE001
    print("ZZFCST_B_FAIL cannot import the exported launch_gate.py / vagt_gate.py: %r" % (e,))
    sys.exit(1)
P = L.PROFILES
bad = []
for n, (mode, seed) in NEED.items():
    if n not in P:
        bad.append("%s is not registered in launch_gate.PROFILES" % n)
        continue
    p = P[n]
    if p.get("runner") != "vagt":
        bad.append("%s runner is %r, not 'vagt'" % (n, p.get("runner")))
    if p.get("mintable") is not True:
        bad.append("%s mintable is %r, not True (the mintable_hf.patch is not in this commit)" % (n, p.get("mintable")))
    if not p.get("require_commit"):
        bad.append("%s does not require a commit" % n)
    if p.get("parser_module") != "forecast_train" or p.get("trainer_src") != "forecast_train.py":
        bad.append("%s trainer is %r / %r, not forecast_train" % (n, p.get("parser_module"), p.get("trainer_src")))
    rf = p.get("required_flags", {})
    if (rf.get("--vagt-hist-frames"), rf.get("--vagt-hist-mode"), rf.get("--vagt-hist-ego"), rf.get("--vagt-seed")) != ("3", mode, "1", str(seed)):
        bad.append("%s levers are %r" % (n, (rf.get("--vagt-hist-frames"), rf.get("--vagt-hist-mode"), rf.get("--vagt-hist-ego"), rf.get("--vagt-seed"))))
    if rf.get("--vagt-hist-keys-sha256") != KEYS_SHA:
        bad.append("%s pins hist-keys-sha256 %r" % (n, rf.get("--vagt-hist-keys-sha256")))
    if p.get("pool_keys") != 15571:
        bad.append("%s pool_keys %r != 15571" % (n, p.get("pool_keys")))
if tuple(VG.MINTABLE_HF) != tuple(NEED):
    bad.append("vagt_gate.MINTABLE_HF is %r, not %r" % (VG.MINTABLE_HF, tuple(NEED)))
for n, want in (("refe_vagt_f0", False), ("refe_vagt_f8", True), ("refe_vagt_f8_s1", True), ("refe_vagt_f8_shuf", True)):
    if n not in P:
        bad.append("parent profile %s is not registered" % n)
    elif bool(P[n].get("mintable")) != want:
        bad.append("parent profile %s mintable is %r, expected %r" % (n, P[n].get("mintable"), want))
if bad:
    print("ZZFCST_B_FAIL " + " | ".join(bad))
    sys.exit(1)
print("ZZFCST_B_OK " + ", ".join("%s mintable card=%s" % (n, str(P[n].get("card"))[:40]) for n in NEED))
