"""ADD198 c1 (CPU, deterministic): the patched and the unpatched 3e264bbf trainers, flag off, --synthetic, 30 steps, seed 5, the
test's RUN argv, each in a fresh process -> every non-timing train-log key equal and every final checkpoint tensor torch.equal
(c1-identity). c1-reach: the patched trainer with --o-speed-feat-clamp X, X = the probe batch median its own G-LIVE probe used,
must differ. argv: <patched_tree> <unpatched_tree> <work_dir> <out_json>"""
import json, os, subprocess, sys
import torch

PT, UT, W, OUT = sys.argv[1:5]
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
RUN = ["--synthetic", "--batch", "16", "--d", "32", "--n-q", "2", "--log-every", "1", "--warmup", "2", "--ckpt-every", "100", "--threads", "1",
       "--kin-mode", "yaw", "--seed", "5", "--arm", "M2b", "--steps", "30", "--device", "cpu"]


def train(tree, out, extra=()):
    e = dict(os.environ)
    e.update({"PYTHONPATH": f"{tree}/stack;{tree}/taniteval", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"})
    os.makedirs(out, exist_ok=True)
    with open(out + "/train.log", "w", encoding="utf-8") as f:
        rc = subprocess.run([PY, f"{tree}/stack/scripts/v8f_mini_train.py", "--out", out, *RUN, *extra], stdout=f, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, env=e, cwd=f"{tree}/stack").returncode
    assert rc == 0, (out, rc, open(out + "/train.log", encoding="utf-8").read()[-2000:])
    return out


def rows(d):
    return [json.loads(l) for l in open(d + "/train_log.jsonl", encoding="utf-8") if l.strip()]


def compare(a, b):
    ra, rb = rows(a), rows(b)
    bad_rows = [i for i, (x, y) in enumerate(zip(ra, rb)) if {k: v for k, v in x.items() if k != "sec"} != {k: v for k, v in y.items() if k != "sec"}]
    sa = torch.load(a + "/ckpt_last.pt", map_location="cpu", weights_only=False)["model"]
    sb = torch.load(b + "/ckpt_last.pt", map_location="cpu", weights_only=False)["model"]
    neq = [k for k in sa if k not in sb or not torch.equal(sa[k], sb[k])]
    return {"rows": [len(ra), len(rb)], "rows_unequal": len(bad_rows), "first_unequal_row": bad_rows[0] if bad_rows else None,
            "keys_equal": set(sa) == set(sb), "tensors": len(sa), "tensors_unequal": len(neq), "equal": not bad_rows and not neq and set(sa) == set(sb) and len(ra) == len(rb) > 0}


r = {}
p_off = train(PT, W + "/patched_off")
u_off = train(UT, W + "/unpatched_off")
r["c1_identity"] = compare(p_off, u_off)
probe = train(PT, W + "/patched_on_probe", ["--o-speed-feat-clamp", "3.0"])
sc = json.load(open(probe + "/selfcheck.json", encoding="utf-8"))["o_speed_clamp_probe"]
r["probe_record"] = sc
X = None
for k in ("v_median",):
    if isinstance(sc.get(k), (int, float)):
        X = float(sc[k]); r["X_key"] = k; break
if X is None:
    for k, v in sc.items():
        if isinstance(v, dict):
            for kk in ("x", "bound", "median"):
                if isinstance(v.get(kk), (int, float)) and "forc" in k:
                    X = float(v[kk]); r["X_key"] = f"{k}.{kk}"; break
assert X is not None, ("no probe median in selfcheck", list(sc))
r["X"] = X
p_on = train(PT, W + "/patched_on_median", ["--o-speed-feat-clamp", repr(X)])
r["c1_reach"] = compare(p_on, p_off)
r["PASS"] = bool(r["c1_identity"]["equal"] and not r["c1_reach"]["equal"])
json.dump(r, open(OUT, "w"), indent=1)
print(json.dumps({k: r[k] for k in ("c1_identity", "X", "c1_reach", "PASS")}))
