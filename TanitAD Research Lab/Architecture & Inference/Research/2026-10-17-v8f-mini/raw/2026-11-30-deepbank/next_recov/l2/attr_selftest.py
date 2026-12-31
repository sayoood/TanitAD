"""attr_selftest.py -- self-test of attr_probe.py on synthetic ATTR records built from the banked REPR records (feat, keys and targets real; cond/scm synthetic):
  case nav:   the 6 s speed change planted in the nav token, scene = noise   -> must name SCENE-BLIND, nav beside dR2 lower CI >= 0.05, controls pass
  case scene: the same signal planted in the scene mean, nav = noise          -> must name SCENE-CARRIES, controls pass
usage: python -I attr_selftest.py [--B 200]"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import attr_probe as A  # noqa: E402
import l2_probe as L  # noqa: E402

B = int(sys.argv[sys.argv.index("--B") + 1]) if "--B" in sys.argv else 200
ROOT = "C:/Users/Admin/deepbank/l2_c/selftest"


def make(case, cw):
    os.makedirs(cw, exist_ok=True)
    for s, p in A.BANKED.items():
        z = dict(np.load(p))
        y6, _, kin, v = L.build({k: z[k] for k in ("own", "logged", "gt")})
        rng = np.random.default_rng(10 if s.endswith("0") else 11)
        n, d = len(y6), 256
        cond = rng.normal(0, 1, (n, 6, d)).astype(np.float32)
        cond[:, 0] += (v[:, None] * rng.normal(0, 1, (1, d))).astype(np.float32)           # ego token carries own speed (C2)
        sig = (y6 - y6.mean()) / y6.std()
        scm = rng.normal(0, 1, (n, d)).astype(np.float32)
        u = rng.normal(0, 1, (1, d))
        if case == "nav":
            cond[:, 1] += (2.0 * sig[:, None] * u).astype(np.float32)
        else:
            scm += (2.0 * sig[:, None] * u).astype(np.float32)
        z.update(cond=cond, scm=scm)
        np.savez(f"{cw}/ATTR_{s}.npz", **z)


out = {}
for case, want in (("nav", "SCENE-BLIND"), ("scene", "SCENE-CARRIES")):
    cw = f"{ROOT}/{case}"
    make(case, cw)
    rp = f"{cw}/RESULT.json"
    rc = A.main(["--out", rp, "--B", str(B), "--cw", cw])
    r = json.load(open(rp, encoding="utf-8"))
    nav_lo = r["beside_names_nothing"]["nav"]["ci95"][0]
    ok = r["name"] == want and r["controls_all_pass"] and (case != "nav" or nav_lo >= 0.05)
    out[case] = {"want": want, "got": r["name"], "controls": r["controls_all_pass"], "nav_lo": nav_lo, "dR2_scene": r["primary_scene"]["dR2_mean"], "rc": rc, "pass": bool(ok)}
    print(case, json.dumps(out[case]), flush=True)
out["all_pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
json.dump(out, open(HERE + "/SELFTEST_ATTR.json", "w", encoding="utf-8"), indent=1)
print("SELFTEST all_pass", out["all_pass"], flush=True)
sys.exit(0 if out["all_pass"] else 1)
