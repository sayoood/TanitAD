"""MM 2026-12-05, round 2 (after the Thor re-run of round 1): the three live E2-read launchers track the CURRENT
r9e2_roll.sh (test_blob_pins_...), while K2DC02's launcher stays the frozen record of its read; the diff-against-K2DC02
test maps the roll pin back before diffing. Run with python -I apply_edits2.py <src-root>."""
import sys
from pathlib import Path

R = Path(sys.argv[1])
OLDN = ('def _norm(t):\n'
        '    return t.replace(ARM, "K2DC02").replace(ARM.lower(), "k2dc02")\n')
NEWN = ('def _norm(t):\n'
        '    # MM 2026-12-05: this launcher pins the CURRENT r9e2_roll.sh (test_blob_pins_...; 934d453a moved it 03086b1a -> 4341567c),\n'
        '    # K2DC02\'s launcher is the frozen record of its own read: the roll pin is mapped back to K2DC02\'s before the diff\n'
        '    old_pin = re.search(r"ROLL_BLOB=[0-9a-f]{40}", _text(OLD)).group(0)\n'
        '    t = re.sub(r"ROLL_BLOB=[0-9a-f]{40}", old_pin, t)\n'
        '    return t.replace(ARM, "K2DC02").replace(ARM.lower(), "k2dc02")\n')
for arm in ("cl", "nh", "s1"):
    p = R / f"stack/tests/test_r9e2_read_k2dc02{arm}.py"
    b = p.read_bytes()
    assert b"\r" not in b
    t = b.decode("utf-8")
    assert t.count(OLDN) == 1 and t.count("\nimport json\n") == 1 and "\nimport re\n" not in t, arm
    t = t.replace(OLDN, NEWN).replace("\nimport json\n", "\nimport json\nimport re\n")
    p.write_bytes(t.encode("utf-8"))
    print("edited", p.name)
