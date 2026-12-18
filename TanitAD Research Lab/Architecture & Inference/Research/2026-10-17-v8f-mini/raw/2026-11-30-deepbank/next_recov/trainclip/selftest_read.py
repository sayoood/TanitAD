"""selftest_read.py -- synthetic end-to-end test of trainclip_read.py: rows on the REAL grid and join index, fake heads. Arms of kind BS read g 0.5 (must name CLIPS-CARRY), arms of kind BS4 read a noise head (must name ROWS-CARRY),
and a wrong-order run must name BLOCKED (T0). Writes only under C:/Users/Admin/deepbank/trainclip_tmp/selftest. Run: python -I -X utf8 selftest_read.py"""
import json, os, shutil, subprocess, sys
import numpy as np
D = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/trainclip"; T = "C:/Users/Admin/deepbank/trainclip_tmp/selftest"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
grid = json.load(open(D + "/grid_trainclip.json")); jclip = np.load("C:/Users/Admin/lever3/merged/join_union.npz")["clip"].tolist(); ix = {c: i for i, c in enumerate(jclip)}
ci = np.array([ix[c] for c in grid["order"] for _ in grid["windows"][c]], np.float64); t0 = np.array([t for c in grid["order"] for t in grid["windows"][c]], np.float64)
rng = np.random.default_rng(5); dv = rng.normal(0, 1.5, ci.size)                    # k_dv = -(own - logged) = -y
def key(h, perm=False):
    c, t = (ci[::-1], t0[::-1]) if perm else (ci, t0)
    return dict(k_ci=c, k_t0=t, k_dv=dv, k_own_v=np.zeros(ci.size), k_dv_hat=h, k_base_err=np.zeros(ci.size), k_base_err_next=np.ones(ci.size), n_bad=0)
y = -dv
for a, h in (("BS_s0", 0.5 * y + rng.normal(0, 0.3, y.size)), ("BS_s1", 0.5 * y + rng.normal(0, 0.3, y.size)), ("BS4_s0", rng.normal(0, 0.05, y.size)), ("BS4_s1", rng.normal(0, 0.05, y.size))):
    np.savez(f"{T}/{a}_key.npz", **key(h))
np.savez(f"{T}/BADORDER_s0_key.npz", **key(0.5 * y, perm=True))
env = dict(os.environ, TRAINCLIP_OUT=T)
def run(name, a0, a1):
    r = subprocess.run([PY, "-I", "-X", "utf8", D + "/trainclip_read.py", name, a0, a1], env=env, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-800:]
    return json.load(open(f"{T}/RESULT_TRAINCLIP_{name}.json"))
r1 = run("BS", "BS_s0", "BS_s1"); r2 = run("BS4", "BS4_s0", "BS4_s1")
print("BS", r1["name"], {a: round(v["g"], 3) for a, v in r1["arms"].items()}, "controls", r1["controls_all_pass"])
print("BS4", r2["name"], {a: round(v["g"], 3) for a, v in r2["arms"].items()}, "controls", r2["controls_all_pass"])
assert r1["name"] == "CLIPS-CARRY" and r2["name"] == "ROWS-CARRY", (r1["name"], r2["name"])
shutil.copy(f"{T}/BADORDER_s0_key.npz", f"{T}/BS4_s0_key.npz"); r3 = run("BS4", "BS4_s0", "BS4_s1")
assert r3["name"] == "BLOCKED" and r3["controls"]["BS4_s0"]["T0"] is False, r3["name"]
shutil.rmtree(T, ignore_errors=True)
print("selftest_read PASS (CLIPS-CARRY, ROWS-CARRY, BLOCKED by T0)")
