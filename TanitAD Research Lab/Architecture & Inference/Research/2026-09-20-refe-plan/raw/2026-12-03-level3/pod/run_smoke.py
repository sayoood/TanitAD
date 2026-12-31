"""Pod-side Level 3 smoke wrapper. Runs under flock gpu.lock (taken by run_smoke.sh). Measures per-step s, torch peak VRAM, nvidia-smi peak, host peak RSS (RUSAGE_CHILDREN)."""
import os, sys, json, time, subprocess, threading, resource, glob, shutil
R = "/workspace/refe"; SM = f"{R}/smoke"
if os.path.exists("/workspace/locks/PRIORITY_refcv9"): sys.exit("PRIORITY_refcv9 exists: yielding")
if subprocess.run("nvidia-smi --query-compute-apps=pid --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip(): sys.exit("GPU busy")
PY = f"{R}/venv/bin/python"
def argv(out, gc, steps, arms="s0,red"):
    return [PY, f"{R}/code/l3_train.py", "--index", f"{SM}/index_smoke8.csv", "--ckpt", f"{R}/ckpt/p5c/c1/model_final.pt", "--ckpt-sha256", "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4",
            "--calib-table", f"{SM}/calib_table_564.json", "--calib", "table", "--out", out, "--seed", "0", "--arms", arms, "--steps", "2000", "--lr", "5e-05", "--lora-lr", "5e-05", "--warmup", "50",
            "--weight-decay", "0.01", "--lora-weight-decay", "0.0", "--train-scene-proj", "0", "--batch", "8", "--micro-batch", "1", "--grad-ckpt", str(gc), "--gamma", "2.0", "--save-steps", "0,250,500,1000,2000",
            "--red-seed", "20261127", "--trunk-precision", "bf16", "--scorer-precision", "fp32", "--tf32", "on", "--io-threads", "6", "--device", "cuda", "--smoke-steps", str(steps)]
def run(tag, gc, steps, budget_s):
    out = f"{SM}/out_{tag}"
    if os.path.isdir(out): shutil.rmtree(out)
    peak = {"smi_mib": 0}; stop = threading.Event()
    def poll():
        while not stop.is_set():
            o = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True, capture_output=True, text=True).stdout.strip().split()[0]
            peak["smi_mib"] = max(peak["smi_mib"], int(o)); time.sleep(1)
    th = threading.Thread(target=poll, daemon=True); th.start()
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    env = dict(os.environ, PYTHONPATH=f"{R}/code", REFE_BACKBONE_ROOT=f"{SM}/empty_bb", PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    t = time.time()
    with open(f"{R}/logs/smoke_{tag}.log", "w") as lg:
        try: rc = subprocess.run(argv(out, gc, steps), env=env, stdout=lg, stderr=subprocess.STDOUT, timeout=budget_s).returncode
        except subprocess.TimeoutExpired: rc = "TIMEOUT"
    wall = time.time() - t; stop.set(); th.join(2)
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss  # KiB, max over children so far
    rec = {"tag": tag, "grad_ckpt": gc, "rc": rc, "wall_s": round(wall, 1), "host_peak_rss_gib": round(rss / 2**20, 2), "nvsmi_peak_mib": peak["smi_mib"]}
    mf = f"{out}/metrics.jsonl"
    if os.path.exists(mf):
        ms = [json.loads(l) for l in open(mf)]
        rec["step_s"] = [m["step_s"] for m in ms]; rec["cuda_max_gb_torch"] = max(m["cuda_max_gb"] for m in ms)
        rec["trunk_grad_abs"] = [m["trunk_grad_abs"] for m in ms]; rec["n_models"] = len(ms[0]["models"])
        rec["loss_finite_all"] = all(r.get("finite", True) for m in ms for r in m["models"].values())
        st = rec["step_s"][1:]
        if st: rec["steady_s_per_step_mean"] = round(sum(st) / len(st), 3)
        rec["models_step1_sample"] = {k: v for k, v in list(ms[0]["models"].items())[:2]}
    for f in ("ctrl_frozen.json", "probe.json"):
        if os.path.exists(f"{out}/{f}"):
            j = json.load(open(f"{out}/{f}")); rec[f] = (j if f == "ctrl_frozen.json" else {k: j[k] for k in list(j)[:12]})
    rec["tail"] = open(f"{R}/logs/smoke_{tag}.log").read()[-1500:]
    return rec
res = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gpu": subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip(), "runs": []}
plan = [a.split(":") for a in sys.argv[1].split(",")]   # tag:grad_ckpt:steps:budget_s
for tag, gc, steps, bud in plan:
    if os.path.exists("/workspace/locks/PRIORITY_refcv9"): res["runs"].append({"tag": tag, "skipped": "PRIORITY_refcv9"}); break
    res["runs"].append(run(tag, int(gc), int(steps), int(bud)))
    json.dump(res, open(f"{SM}/SMOKE.json", "w"), indent=1)
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
json.dump(res, open(f"{SM}/SMOKE.json", "w"), indent=1); open(f"{SM}/SMOKE.DONE", "w").write("done\n")
