"""dvhat_replay.py (MM, 2026-12-09; diagnostic after RESULT_L2B = B-NO-EFFECT; decides nothing by itself, not a pre-registered control).
Question: is the trained along head SILENT (dv_hat ~ 0) or does it speak and get cancelled?
Re-runs one banked L2B aged T1-kin argv of record (CPU) on the first N grid clips and records every dv_hat = along_head(h) the model
emits, by wrapping V8FMini._along_shift at import time (a meta-path hook patches the class when tanitad.models.v8f_mini is executed).
Nothing else changes; only --out-dir and the dump/log paths move into OUT.
usage: python -I dvhat_replay.py ARGV_TXT OUT_DIR RESULT_JSON [--max-windows N]"""
import importlib.abc
import importlib.util
import json
import os
import sys

import numpy as np

argv_txt, OUT, RES = sys.argv[1], sys.argv[2], sys.argv[3]
MAXW = int(sys.argv[sys.argv.index("--max-windows") + 1]) if "--max-windows" in sys.argv else 0
lines = [ln.strip() for ln in open(argv_txt, encoding="utf-8") if ln.strip()]
BUILD, args = lines[1], lines[2:]
os.makedirs(OUT + "/ticks", exist_ok=True)
REPL = {"--out-dir": OUT, "--dump-ticks": OUT + "/ticks", "--readout-log": OUT + "/ticks/readout_log_dv.json", "--rule-log": OUT + "/ticks/rule_log_dv.npz"}
for i, a in enumerate(args):
    if a in REPL:
        args[i + 1] = REPL[a]
if MAXW:
    gi = args.index("--eval-grid") + 1
    g = json.load(open(args[gi], encoding="utf-8"))
    keep = g["order"][:MAXW]
    small = dict(g, order=keep, windows={c: g["windows"][c] for c in keep})
    small["n_windows"] = sum(len(v) for v in small["windows"].values())
    args[gi] = OUT + "/grid_small.json"
    json.dump(small, open(args[gi], "w", encoding="utf-8"))

VALS, CALLS = [], [0]


def patch(mod):
    cls = getattr(mod, "V8FMini", None)
    if cls is None or getattr(cls, "_dv_patched", False):
        return
    orig = cls._along_shift

    def wrapped(self, h):
        dv = self.along_head(h.float()).detach().reshape(-1).cpu().numpy().astype(np.float64)
        VALS.extend(dv.tolist())
        CALLS[0] += 1
        return orig(self, h)
    cls._along_shift = wrapped
    cls._dv_patched = True
    print("DVHAT patched", mod.__name__, flush=True)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if not name.endswith("v8f_mini"):
            return None
        for f in sys.meta_path:
            if f is self:
                continue
            spec = f.find_spec(name, path, target) if hasattr(f, "find_spec") else None
            if spec is not None and spec.loader is not None:
                ld = spec.loader
                orig_exec = ld.exec_module

                def exec_module(module, _o=orig_exec):
                    _o(module)
                    patch(module)
                ld.exec_module = exec_module
                return spec
        return None


sys.meta_path.insert(0, Finder())
spec = importlib.util.spec_from_file_location("rzg_build", BUILD)
M = importlib.util.module_from_spec(spec)
sys.modules["rzg_build"] = M
spec.loader.exec_module(M)
for name, mod in list(sys.modules.items()):      # already imported before the hook could see it
    if name.endswith("v8f_mini"):
        patch(mod)
rc = M.main(args)
v = np.asarray(VALS)
a = np.abs(v)
res = {"argv_txt": argv_txt, "max_windows_clips": MAXW, "rc": rc, "n_calls": CALLS[0], "n_values": int(v.size),
       "mean": float(v.mean()) if v.size else None, "sd": float(v.std()) if v.size else None,
       "abs_p50": float(np.percentile(a, 50)) if v.size else None, "abs_p90": float(np.percentile(a, 90)) if v.size else None,
       "abs_p99": float(np.percentile(a, 99)) if v.size else None, "abs_max": float(a.max()) if v.size else None,
       "note": "dv_hat in m/s over every model call of the run (pre-roll and rollout ticks); the plan shift is dv_hat * t, so dv_hat * 6 s is its along shift at 6 s"}
json.dump(res, open(RES, "w", encoding="utf-8"), indent=1)
print("DVHAT DONE", json.dumps(res), flush=True)
sys.exit(0 if CALLS[0] > 0 else 3)
