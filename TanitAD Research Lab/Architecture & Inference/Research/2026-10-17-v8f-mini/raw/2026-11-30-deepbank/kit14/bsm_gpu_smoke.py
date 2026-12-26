#!/usr/bin/env python3
"""bsm_gpu_smoke.py ARGV_JSON --sc-dir DIR --out DIR --job NAME [--wait S] -- the trainer's own `--selfcheck-only` (kit14/bsm_sc.py; writes <sc-dir>/selfcheck.json) on ARGV_JSON with --device cuda at batch 64, on tree_bsm
(RH_TREE), while holding the shared dev-box GPU lock (lever 3's l3_gpulock.py, polled through kit3/fastlock_run.py). Port of l3_gpu_smoke.py with the tree and the paths as arguments (l3_gpu_smoke hard-codes
<root>/tree_cdb). Records peak GPU memory, wall seconds and the selfcheck verdict to <out>/GPU_SMOKE.json. Never forces another holder's lock; releases in a finally block.
Run through fastlock_run.py; CUDA_VISIBLE_DEVICES must be unset."""
import argparse, json, os, runpy, sys, time
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, L3KIT)
import l3_gpulock as L

ap = argparse.ArgumentParser()
ap.add_argument("argv_json")
ap.add_argument("--sc-dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--job", required=True)
ap.add_argument("--wait", type=int, default=0)
ap.add_argument("--tree", default="F:/TanitAD-scratch/rollhist/deepbank/tree_bsm")
ap.add_argument("--arm", required=True)
a = ap.parse_args()
out, SC = a.out.replace("\\", "/"), a.sc_dir.replace("\\", "/")
os.makedirs(out, exist_ok=True)
res = {"argv": a.argv_json, "tree": a.tree, "job": a.job}
if not L.take(a.job, a.wait):
    res.update(status="BLOCKED", holder=L.holder())
    json.dump(res, open(f"{out}/GPU_SMOKE.json", "w"), indent=1)
    print("ZZ GPU SMOKE BLOCKED ZZ", L.holder())
    sys.exit(3)
try:
    import torch
    res["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if not torch.cuda.is_available():
        res.update(status="NO_CUDA")
    else:
        torch.cuda.reset_peak_memory_stats()
        res["free_before_mib"] = torch.cuda.mem_get_info()[0] // 2**20
        t0 = time.time()
        os.environ["RH_TREE"] = a.tree
        sys.argv = ["bsm_sc.py", a.argv_json, SC, f"{out}/result.json", "--arm", a.arm]
        try:
            runpy.run_path(KIT14 + "/bsm_sc.py", run_name="__main__")
        except SystemExit:
            pass
        res["wall_s"] = round(time.time() - t0, 1)
        res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() // 2**20
        res["peak_reserved_mib"] = torch.cuda.max_memory_reserved() // 2**20
        r = json.load(open(f"{out}/result.json")) if os.path.isfile(f"{out}/result.json") else {}
        res["selfcheck_result"] = {k: r.get(k) for k in ("rc", "refused", "message", "selfcheck_ok", "pass", "problems", "along_head_probe", "c5_pass", "c5_replaced_by_tick", "asup_pass", "asup_problems", "asup_label_check")}
        msg = str(r.get("message", "")) + str(r.get("traceback_tail", ""))
        res["status"] = "OOM_AT_BATCH_64" if "out of memory" in msg.lower() else ("PASS" if (r.get("rc") == 0 and r.get("pass") is True) else ("PROBE_OR_C5_OR_ASUP_FAIL" if r.get("rc") == 0 else "FAIL"))
finally:
    res["lock_released"] = L.release(a.job)
    json.dump(res, open(f"{out}/GPU_SMOKE.json", "w"), indent=1)
    print("ZZ GPU SMOKE", res.get("status"), json.dumps({k: res.get(k) for k in ("peak_alloc_mib", "peak_reserved_mib", "wall_s", "lock_released")}))
