"""Deliberate-regression driver: mutate the KIT (delete one guard), run the WHOLE test file, record which tests went RED, restore byte-identically (sha256 checked)."""
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path("C:/Users/Admin/r10wps_kit")
KIT = ROOT / "tree/stack/scripts/r10wps_prelaunch.sh"
STAGE = ROOT / "stage/stack/scripts/r10wps_prelaunch.sh"
orig = KIT.read_bytes()
assert orig == STAGE.read_bytes()
sha0 = hashlib.sha256(orig).hexdigest()
text = orig.decode("utf-8")

MUTS = [
    ("M1 PENDING weight guard removed", 'case "$WPS_W" in PENDING*) die', 'case "$WPS_W" in NEVERMATCH*) die'),
    ("M2 weight==_R10W_DOSE_CAL guard removed", '[ "$WPS_W" = "$WPS_CAL" ] || die', 'true || die'),
    ("M3 labels md5 compare removed", '[ "$M" = "$(argv_get --r10-wps-labels-md5)" ] && pf PF-OK md5--r10-wps-labels', 'true && pf PF-OK md5--r10-wps-labels'),
    ("M4 BEV-tree --code guard removed", '{ [ "${CODE%/}" != "$NT/launch_tree" ] && [ "$CODE_R" != "$BEV_TREE_R" ]; } || die', 'true || die'),
    ("M5 arm guard removed", 'case "$ARM" in nt-r10wps-s0) ;; *) echo "REFUSED', 'case "$ARM" in *) ;; esac; case "$ARM" in nt-NEVER) ;; *) echo "REFUSED'),
]
env = {"CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": "C:/Users/Admin/r10wps_kit/tree/stack", "PATH": __import__("os").environ["PATH"], "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")}
for name, old, new in MUTS:
    assert text.count(old) == 1, (name, text.count(old))
    KIT.write_bytes(text.replace(old, new).encode("utf-8"))
    try:
        r = subprocess.run(["C:/Users/Admin/venvs/tanitad/Scripts/python.exe", "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp=C:/Users/Admin/r10wps_kit/bt_mut",
                            "tests/test_r10wps_prelaunch.py"], cwd="C:/Users/Admin/r10wps_kit/tree/stack", capture_output=True, text=True, encoding="utf-8", env={**__import__("os").environ, **env})
    finally:
        KIT.write_bytes(orig)
    assert hashlib.sha256(KIT.read_bytes()).hexdigest() == sha0
    out = r.stdout.splitlines()
    failed = sorted({l.split("::")[1].split("[")[0] for l in out if l.startswith("FAILED")})
    print(f"{name}: RED={'YES' if failed else 'NO (BAD)'} | {out[-1] if out else ''} | tests: {failed}", flush=True)
print("restored byte-identical sha256", sha0, flush=True)
