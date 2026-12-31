"""ADD197 c1 diagnosis (box 2): is the CTRL_DAG_s0_OFF trace difference from ADD194 DAG_s0 the code change, or run-to-run GPU noise?
Runs the UNPATCHED a193 tree's trainer with CTRL_DAG_s0_OFF's gated argv (only --out re-pointed) and stops it once train_log.jsonl
holds N rows; then compares row by row with ADD194 DAG_s0 and with CTRL_DAG_s0_OFF. argv: <tree> <out> <n_rows>"""
import json, os, subprocess, sys, time
B2 = "D:/tanitad"
TREE, OUT, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
G = B2 + "/a197/gate/CTRL_DAG_s0_OFF/train_argv.txt"
ta = open(G, encoding="utf-8").read().split("\n")[:-1]
i = ta.index("--out"); ta[i + 1] = OUT
os.makedirs(OUT, exist_ok=True)
e = dict(os.environ)
e.update({"PYTHONPATH": f"{TREE}/stack;{TREE}/taniteval", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
          "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "NUMEXPR_NUM_THREADS": "4", "TEMP": B2 + "/tmp", "TMP": B2 + "/tmp",
          "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TREE": TREE})
e.pop("MSYS_NO_PATHCONV", None)
log = open(OUT + "/train.log", "w", encoding="utf-8")
p = subprocess.Popen([B2 + "/venv/Scripts/python.exe", f"{TREE}/stack/scripts/v8f_mini_train.py"] + ta, stdout=log, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, env=e, cwd=B2, creationflags=0x00004000)
tl = OUT + "/train_log.jsonl"
t0 = time.time()
while p.poll() is None:
    n = sum(1 for _ in open(tl, encoding="utf-8")) if os.path.isfile(tl) else 0
    if n >= N:
        p.kill(); p.wait(); break
    if time.time() - t0 > 3600:
        p.kill(); p.wait(); break
    time.sleep(5)


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()][:N]


r = {"tree": TREE, "rc": p.returncode, "n_rows": N}
a, b, c = rows(tl), rows(B2 + "/a194/runs/DAG_s0/train_log.jsonl"), rows(B2 + "/a197/runs/CTRL_DAG_s0_OFF/train_log.jsonl")
num = lambda d: {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
for tag, other in (("vs_ADD194_DAG_s0", b), ("vs_CTRL_DAG_s0_OFF", c)):
    out = []
    for k, (x, y) in enumerate(zip(a, other)):
        dx, dy = num(x), num(y)
        diff = {kk: [dx[kk], dy[kk]] for kk in dx if kk in dy and dx[kk] != dy[kk]}
        out.append({"row": k, "n_diff_keys": len(diff), "max_rel": max([abs(u - v) / max(abs(u), abs(v), 1e-12) for u, v in diff.values()] or [0.0]),
                    "grad_norm": diff.get("grad_norm")})
    r[tag] = out
r["CTRL_vs_ADD194"] = [{"row": k, "max_rel": max([abs(num(x)[kk] - num(y)[kk]) / max(abs(num(x)[kk]), abs(num(y)[kk]), 1e-12)
                                                for kk in num(x) if kk in num(y) and num(x)[kk] != num(y)[kk]] or [0.0])} for k, (x, y) in enumerate(zip(c, b))]
json.dump(r, open(OUT + "/repl_result.json", "w"), indent=1)
print(json.dumps(r)[:3000])
