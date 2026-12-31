"""MM 2026-12-05: refcv8-nt-x4c takes its OWN env-failure pin (mapft + 3 ENV ids from the A1X-C Thor suite).
python -I apply_edits3.py <src-root> <sha256 of the x4c pin>"""
import hashlib, sys
from pathlib import Path

R, SHA = Path(sys.argv[1]), sys.argv[2]
pin = R / "stack/ops/launch_gate_thor_env_failures_x4c.json"
assert hashlib.sha256(pin.read_bytes()).hexdigest() == SHA
p = R / "stack/scripts/launch_gate.py"
b = p.read_bytes()
assert b.count(b"\r\n") > 1000
t = b.decode("utf-8").replace("\r\n", "\n")
old = ('    #: flaky record) -- and refcv8-mapft\'s one registered dev-box skip, exactly as refcv9-warm does. x4f (open) keeps the shared list.\n'
       '    pin = {} if kind != "x4c" else dict(\n'
       '        suite_env_failures=("stack/ops/launch_gate_thor_env_failures_mapft.json",\n'
       '                            "ee360bfb92ed61e4d440413432d555a9b4e2b5aeefb69ee7ca8b85db468b0906"),\n')
new = ('    #: flaky record) -- and refcv8-mapft\'s one registered dev-box skip, exactly as refcv9-warm does. x4f (open) keeps the shared list.\n'
       '    #: MM 2026-12-05 (the A1X-C Thor suite at e56b7d72e079: 0 regressions, 14 failures OUTSIDE the mapft pin): x4c now takes its\n'
       '    #: OWN copy, stack/ops/launch_gate_thor_env_failures_x4c.json = mapft + 3 ENV ids (2 BX tests: no scipy; the FL kit\'s dev-box\n'
       '    #: split driver: host-bound) -> 397 ids / 55 files; the other 11 were real test defects, FIXED at the launch commit (the file\'s\n'
       '    #: 2026-12-05 amendments name them). mapft / refcv9-warm / refcv9-e1rig keep the mapft file, so their fingerprints do not move.\n'
       '    pin = {} if kind != "x4c" else dict(\n'
       '        suite_env_failures=("stack/ops/launch_gate_thor_env_failures_x4c.json",\n'
       '                            "%s"),\n' % SHA)
assert t.count(old) == 1
t = t.replace(old, new)
p.write_bytes(t.replace("\n", "\r\n").encode("utf-8"))
print("edited launch_gate.py; CRLF kept")
