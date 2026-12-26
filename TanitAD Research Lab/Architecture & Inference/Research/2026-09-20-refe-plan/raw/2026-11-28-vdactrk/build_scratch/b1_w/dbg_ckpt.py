import sys, json
sys.path.insert(0, '.')
import test_vdt as t
from pathlib import Path
import vdt_gate as V
fx = t.make_fixture(t.TMP)
t.set_env(fx)
P = t.tiny_prof(fx)
out = t.TMP / "dbg"
ev = V.check_ckpt(P, t.argv_for(fx, out / "run"), out, arm=None)
print(ev["status"], ev["reasons"], json.dumps(ev["details"])[:600])
