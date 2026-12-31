import sys, os, json, time, collections
CODE = os.environ.get("PROF_CODE", "/workspace/refe/profile/code")
sys.path.insert(0, CODE)
import torch
import l3_train as T
OUT = os.environ.get("PROF_OUT", "/workspace/refe/profile/prof_baseline.json")
res = {"flags_at_build": None, "flags_at_step": [], "steps": []}
def flags():
    return {"cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "sdp_flash": torch.backends.cuda.flash_sdp_enabled(), "sdp_mem_eff": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "sdp_math": torch.backends.cuda.math_sdp_enabled(), "cudnn_sdp": getattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: None)(),
            "thread": __import__("threading").current_thread().name}
orig_init = T.L3Trainer.__init__
def init(self, *a, **k):
    orig_init(self, *a, **k); res["flags_at_build"] = flags()
T.L3Trainer.__init__ = init
orig_step = T.L3Trainer.step
PROFSTEP = int(os.environ.get("PROF_STEP", "1"))
from torch.profiler import profile, ProfilerActivity
def step(self, u, *a, **k):
    res["flags_at_step"].append({"u": u, **flags()})
    torch.cuda.synchronize(); t0 = time.time()
    if u == PROFSTEP and os.environ.get("PROF_ON", "1") == "1":
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            r = orig_step(self, u, *a, **k); torch.cuda.synchronize()
        wall = time.time() - t0
        ka = [e for e in p.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA]
        tot = sum(e.self_device_time_total for e in ka) / 1e6 if ka and hasattr(ka[0], "self_device_time_total") else sum(e.self_cuda_time_total for e in ka) / 1e6
        key = (lambda e: e.self_device_time_total) if hasattr(ka[0], "self_device_time_total") else (lambda e: e.self_cuda_time_total)
        ka.sort(key=key, reverse=True)
        rows = [{"name": e.key[:160], "self_cuda_s": key(e) / 1e6, "calls": e.count} for e in ka]
        def share(pred): return sum(x["self_cuda_s"] for x in rows if pred(x["name"].lower()))
        cls = {
         "tf32_tensorcore": share(lambda n: "tf32" in n or "1688" in n or "s1688" in n or "xmma" in n and "tf32" in n),
         "sgemm_simt_non_tf32": share(lambda n: ("sgemm" in n or "gemm" in n or "cutlass" in n) and not ("tf32" in n or "1688" in n)),
         "attention": share(lambda n: "attention" in n or "fmha" in n or "flash" in n or "efficient" in n),
         "conv": share(lambda n: "conv" in n or "implicit" in n or "wgrad" in n or "dgrad" in n),
         "elementwise_other": 0.0}
        cls["elementwise_other"] = tot - sum(v for k_, v in cls.items() if k_ != "elementwise_other")
        res["profile"] = {"wall_s": wall, "cuda_kernel_total_s": tot, "gpu_idle_fraction": 1 - tot / wall, "class_s": cls, "top20": rows[:20], "n_kernel_names": len(rows)}
        p.export_chrome_trace("/workspace/refe/profile/trace_step.json") if os.environ.get("PROF_TRACE") else None
        print("PROFILE", json.dumps(res["profile"])[:3000], flush=True)
    else:
        r = orig_step(self, u, *a, **k); torch.cuda.synchronize(); wall = time.time() - t0
    res["steps"].append({"u": u, "step_call_s": wall})
    json.dump(res, open(OUT, "w"), indent=1)
    return r
T.L3Trainer.step = step
sys.exit(T.main(sys.argv[1:]))
