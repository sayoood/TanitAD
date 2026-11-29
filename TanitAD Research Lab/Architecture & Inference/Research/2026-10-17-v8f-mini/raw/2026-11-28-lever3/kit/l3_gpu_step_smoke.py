#!/usr/bin/env python3
"""l3_gpu_step_smoke.py ARM -- the card's GPU-memory smoke at batch 64 on the RTX 4060 (PREREG_V8F_LEVER3_V2 section 3 item 6: "G-LIVE includes a
GPU-memory smoke on the RTX 4060 at batch 64; if it does not fit, the arm stops and comes back to the PI. The batch is not changed").
MM 2026-11-29: `l3_gpu_smoke.py` runs the trainer's --selfcheck-only, whose probes run on the CPU (`live_check(model.cpu(), ...)`, v8f_mini_train.py
~3368-3371): MEASURED peak 64 MiB allocated on the real D3K_s0 argv, so it cannot answer the batch-64 question. This runs the TRAINER ITSELF, in this
process (torch's peak counters are readable), on the arm's own argv with exactly three changes, and keeps nothing:
  --out    -> a scratch folder (deleted after the record is written; logged)
  --steps  -> N (default 6: the first optimizer step allocates the Adam state; later steps show the steady peak)
  --fit-join dropped, as rh_selfcheck drops it: the trainer then LOADS the existing --join-train instead of rebuilding it and rewriting
             merged/join_union.npz, which the bank generator reads at the same time
The batch, the model, the data, the bank and every other flag are the arm's. Holds the shared dev-box GPU lock (one try or --wait s) and releases it.
Record: <root>/runs/ARM/gpu_smoke/GPU_SMOKE.json (status PASS | OOM_AT_BATCH_64 | FAIL | BLOCKED | NO_CUDA) -- the file smoke_guarded.py reads.
usage: l3_gpu_step_smoke.py ARM [--root C:/Users/Admin/lever3] [--steps 6] [--wait 0]"""
import argparse, json, os, shutil, sys, time, traceback
KIT = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, KIT)
import l3_gpulock as L

ap = argparse.ArgumentParser()
ap.add_argument("arm")
ap.add_argument("--root", default="C:/Users/Admin/lever3")
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--wait", type=int, default=0)
ap.add_argument("--sc-dir", default=None, help="ignored (accepted so smoke_guarded.py can pass the same flags to either smoke)")
a = ap.parse_args()
D = f"{a.root}/runs/{a.arm}"
out = f"{D}/gpu_smoke"
SCR = f"F:/TanitAD-scratch/rollhist/lever3/kit/tmp_gpustep_{a.arm}"
os.makedirs(out, exist_ok=True)
job = f"l3-gpu-smoke-{a.arm}"
src = json.load(open(f"{D}/argv.json"))["argv"]
res = {"arm": a.arm, "argv": f"{D}/argv.json", "kind": "trainer_steps", "steps": a.steps, "scratch_out": SCR}


def setf(t, f, v):
    t = list(t)
    if f in t:
        t[t.index(f) + 1] = v
    else:
        t += [f, v]
    return t


argv = [str(t) for t in src if t != "--fit-join"]
argv = setf(setf(argv, "--out", SCR), "--steps", str(a.steps))
changed = sorted({f for f in ("--out", "--steps") if (src[src.index(f) + 1] if f in src else None) != argv[argv.index(f) + 1]} | ({"--fit-join"} if "--fit-join" in src else set()))
res["changed_flags"] = changed
res["batch"] = argv[argv.index("--batch") + 1]
res["device"] = argv[argv.index("--device") + 1]
assert res["batch"] == "64" and res["device"] == "cuda", (res["batch"], res["device"])
assert set(changed) <= {"--out", "--steps", "--fit-join"}, changed
if os.path.exists(SCR):
    sys.exit(f"REFUSED: scratch {SCR} exists (delete it by literal path first)")
if not L.take(job, a.wait):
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
        T = f"{a.root}/tree_cdb"
        for p in (T + "/stack", T + "/stack/scripts", T):
            if p not in sys.path:
                sys.path.insert(0, p)
        torch.cuda.reset_peak_memory_stats()
        res["free_before_mib"] = torch.cuda.mem_get_info()[0] // 2**20
        res["total_mib"] = torch.cuda.mem_get_info()[1] // 2**20
        t0 = time.time()
        try:
            import v8f_mini_train as TR
            rc = TR.main(argv)
            res["rc"] = 0 if rc in (None, 0) else int(rc)
            res["message"] = None
        except SystemExit as e:
            res["rc"] = e.code if isinstance(e.code, int) else 1
            res["message"] = str(e.code)[:800]
        except BaseException as e:  # noqa: BLE001
            res["rc"] = 1
            res["message"] = (type(e).__name__ + ": " + str(e))[:800]
            res["traceback_tail"] = traceback.format_exc()[-800:]
        res["wall_s"] = round(time.time() - t0, 1)
        res["peak_alloc_mib"] = torch.cuda.max_memory_allocated() // 2**20
        res["peak_reserved_mib"] = torch.cuda.max_memory_reserved() // 2**20
        for f in ("summary.json", "metrics.json"):
            if os.path.isfile(f"{SCR}/{f}"):
                s = json.load(open(f"{SCR}/{f}"))
                res[f] = {k: s.get(k) for k in list(s)[:40] if isinstance(s.get(k), (int, float, str, bool)) or s.get(k) is None}
        logs = [f for f in (os.listdir(SCR) if os.path.isdir(SCR) else []) if f.endswith((".log", ".jsonl", ".txt"))]
        res["scratch_logs_tail"] = {f: open(f"{SCR}/{f}", errors="replace").read()[-1500:] for f in logs[:3]}
        msg = str(res.get("message") or "") + str(res.get("traceback_tail") or "")
        res["status"] = "OOM_AT_BATCH_64" if "out of memory" in msg.lower() else ("PASS" if res["rc"] == 0 else "FAIL")
finally:
    res["lock_released"] = L.release(job)
    if os.path.isdir(SCR):
        n = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(SCR) for f in fs)
        shutil.rmtree(SCR)
        res["scratch_deleted"] = {"path": SCR, "bytes": n}
        with open("F:/TanitAD-scratch/rollhist/lever3/DELETIONS.log", "a", encoding="utf-8") as fh:
            fh.write(f"{time.strftime('%FT%TZ', time.gmtime())}  {SCR}  {n} B  (own scratch of the GPU step smoke; nothing kept by design)\n")
    json.dump(res, open(f"{out}/GPU_SMOKE.json", "w"), indent=1)
    print("ZZ GPU SMOKE", res.get("status"), json.dumps({k: res.get(k) for k in ("peak_alloc_mib", "peak_reserved_mib", "wall_s", "rc", "lock_released")}))
