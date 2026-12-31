"""Trial wrapper, CPU only: the shipped runner unchanged, but the trunk's bf16 autocast OFF (this CPU can only emulate bf16: > 20 min per forward)."""
import faulthandler, runpy, sys
faulthandler.enable(); faulthandler.dump_traceback_later(400, repeat=True)
S = "F:/TanitAD-scratch/e5t/tools/stack"; R = S + "/scripts/measure_r10_e5.py"; sys.path[:0] = [S, S + "/scripts"]; sys.argv = [R] + sys.argv[1:]
from tanitad.eval import refcv7_loader as L
_b = L.build_model
def build(*a, **k):
    r = _b(*a, **k); n = 0
    for m in r[0].modules():
        if isinstance(getattr(m, "memory_levers", None), dict) and m.memory_levers.get("bf16"): m.memory_levers["bf16"] = False; n += 1
    print("ZZTRIAL bf16 off on", n, "module(s)", flush=True); return r
L.build_model = build
runpy.run_path(R, run_name="__main__")
