"""resume_proof.py -- proof of offset_replay_resume.py on the B-s seed-0 replay (no W 4.0 data). Each run goes through the read's memory guard (start 8.5, stop below 3.5 GiB)."""
import os, shutil, subprocess, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
del os.environ["OPENBLAS_NUM_THREADS"]          # the children keep the default
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"; PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
sys.path.insert(0, NR + "/read7"); sys.path.insert(0, NR)
import r7_gate as G
import offset_replay_resume as R
W = "C:/Users/Admin/deepbank/resume_tmp"; os.makedirs(W + "/tmp", exist_ok=True)
ARGV = NR + "/bsr/out/t1/I10BS_RR50E1P30_s0/argv.txt"; BANKED = NR + "/bsr/replay/REC_BS_s0.npz"
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", TMP=W + "/tmp", TEMP=W + "/tmp")
def say(s): print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), s, flush=True)
def cut(src, dst, n, **over):
    with np.load(src, allow_pickle=False) as z:
        d = {k: (z[k][:n] if z[k].ndim and len(z[k]) == len(z["ci"]) else z[k]) for k in z.files}
    d.update(over); np.savez(dst, **d)
def go(tag, rec, *extra, guard=True, argv=ARGV):
    lf = f"{W}/{tag}.log"
    for att in range(12):
        open(lf, "a").close()
        r = G.run_guarded([PY, "-I", NR + "/offset_replay_resume.py", argv, f"{W}/out_{tag}", rec, *extra], lf, NR, 8.5, 3.5, 86400, env=env, log=lambda m: None)
        say(f"{tag} att {att}: rc {r['rc']} killed {r['killed']} wall {r['wall_s']} min free {r['min_free_gib']}")
        if not r["killed"]: return r["rc"], open(lf, encoding="utf-8", errors="replace").read()
        time.sleep(60)
    return None, ""
def same(a, b, cols, n0, n1, m0=None):
    m0 = n0 if m0 is None else m0; out = {}
    for c in cols:
        x, y = np.asarray(a[c])[n0:n1], np.asarray(b[c])[m0:m0 + n1 - n0]
        out[c] = (bool(x.shape == y.shape and np.array_equal(x, y, equal_nan=x.dtype.kind == "f")), float(np.nanmax(np.abs(x.astype(float) - y.astype(float)))) if x.shape == y.shape and x.size else None)
    return out
bad = []
def check(name, ok, info=""):
    say(f"{'PASS' if ok else 'FAIL'} {name} {info}"); bad.extend([] if ok else [name])
# --- no-model refusals and the batch cut
a40 = W + "/a40.npz"; cut(BANKED, a40, 40); _, _, n = R.load_rows(a40, ARGV); check("a record of 40 windows resumes at 32", n == 32, n)
def refused(f):
    try: f()
    except SystemExit as e: return str(e.code).startswith("REFUSED"), str(e.code)[:90]
    return False, "no refusal"
check("another arm's record is refused", *refused(lambda: R.load_rows(a40, NR + "/bsr/out/t1/I10BS_RR50E1P30_s1/argv.txt")))
class D0: eval_grid_windows = staticmethod(lambda g, J: [(1, 5, 0, 0), (1, 9, 0, 0), (2, 5, 0, 0)])
for nm, rows, n, want in (("swapped windows are refused", {"ci": [1, 1], "t0": [9, 5]}, 2, "REFUSED"), ("a complete record is refused", {"ci": [1, 1, 2], "t0": [5, 9, 5]}, 3, "REFUSED")):
    d = type("D", (), {"eval_grid_windows": staticmethod(D0.eval_grid_windows)}); R.skip_windows(d, rows, n, say=lambda *a, **k: None); check(nm, *refused(lambda: d.eval_grid_windows("g", {})))
d = type("D", (), {"eval_grid_windows": staticmethod(D0.eval_grid_windows)}); R.skip_windows(d, {"ci": [1], "t0": [5]}, 1, say=lambda *a, **k: None); check("the right windows are kept", d.eval_grid_windows("g", {}) == [(1, 9, 0, 0), (2, 5, 0, 0)])
if "--fast" in sys.argv: say(f"ZZ PROOF FAST bad={bad} ZZ"); sys.exit(1 if bad else 0)
B = np.load(BANKED, allow_pickle=False)
# --- A: the last 87 windows, resumed, against the banked uninterrupted replay
ra = W + "/A.npz"; cut(BANKED, ra, 1184)
rc, t = go("A", ra); A = np.load(ra, allow_pickle=False); s = same(A, B, R.REC_KEYS, 1184, 1271)
check("A: resumed tail = the uninterrupted replay, bitwise", rc == 0 and len(A["ci"]) == 1271 and all(v[0] for v in s.values()) and "keeps 1184 windows, runs 87 of 1271" in t, f"rc {rc} n {len(A['ci'])} {s}")
# --- B: keyed, 3 batches in one run;  C: keyed, 2 batches, a stop, then 1 more
for p in ("B.npz", "B_part_key.npz", "C.npz", "C_part_key.npz"):
    if os.path.isfile(f"{W}/{p}"): os.remove(f"{W}/{p}")
rb, _ = go("B", W + "/B.npz", "--key", "--stop-after-batches", "3")
r1, _ = go("C", W + "/C.npz", "--key", "--stop-after-batches", "2"); r2, tc = go("C", W + "/C.npz", "--key", "--stop-after-batches", "1")
zb, zc = np.load(W + "/B.npz"), np.load(W + "/C.npz"); kb, kc = np.load(W + "/B_part_key.npz"), np.load(W + "/C_part_key.npz")
check("B, C: stopped as asked", (rb, r1, r2) == (75, 75, 75) and len(zb["ci"]) == len(zc["ci"]) == len(kb["k_ci"]) == len(kc["k_ci"]) == 96 and "keeps 64 windows" in tc, f"{rb} {r1} {r2} {len(zb['ci'])} {len(zc['ci'])}")
KC = [k for k in kb.files if k.startswith("k_")]
s = same(zc, zb, R.REC_KEYS, 0, 96); check("C = B, the record, bitwise", all(v[0] for v in s.values()), s)
s = same(kc, kb, KC, 0, 96); check("C = B, the keyed rows, bitwise", all(v[0] for v in s.values()), s)
s = same(zb, B, R.REC_KEYS, 0, 96); check("B = the banked plain replay, first 96 windows, bitwise", all(v[0] for v in s.values()), s)
check("keyed dv = record dv", np.array_equal(kc["k_dv"], zc["dv"].astype(np.float64)) and int(kc["n_bad"]) == 0, kc["calls_after_batch"].tolist())
say(f"ZZ PROOF DONE bad={bad} ZZ"); sys.exit(1 if bad else 0)
