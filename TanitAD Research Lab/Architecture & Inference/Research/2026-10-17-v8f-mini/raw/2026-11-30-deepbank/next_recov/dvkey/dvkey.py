"""dvkey.py ARGV_TXT OUT_DIR RECORD_NPZ [--max-windows N] -- PREREG_DVKEY: replay one banked aged T1-kin argv (CPU) and record, per window, the along head's dv_hat at the FIRST model call
after the final pre-roll re-base, with that window's dv. Runs offset_replay.py's own code path (same patched rebase) and adds one wrapper on V8FMini._along_shift. Nothing else changes."""
import sys
import numpy as np
HERE = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
argv_txt, OUT, RECORD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(HERE + "/offset_replay.py", encoding="utf-8").read()
TAIL = "M.PrerollRun.rebase = rebase\n"
assert src.count(TAIL) == 1 and src.count('("dv", dv)):\n') == 1 and src.count("    save()\n    print(f\"OFFSET-REPLAY recorded") == 1
KEY = {k: [] for k in ("k_ci", "k_t0", "k_dv", "k_own_v", "k_dv_hat", "k_base_err", "k_base_err_next")}
ST = {"pending": None, "calls": 0, "keyed_calls": 0, "bad": []}


def after_rebase(states, t_news, dvs):
    ST["pending"] = [(int(st.ci), int(t), float(dv), float(st.d["v"][int(t)]), np.asarray(st.d["base"][int(t)], np.float64).copy()) for st, t, dv in zip(states, t_news, dvs)]


def patch(mod):
    cls = getattr(mod, "V8FMini", None)
    if cls is None or getattr(cls, "_dvkey", False):
        return
    orig = cls._along_shift

    def wrapped(self, h):
        ST["calls"] += 1
        if ST["pending"] is not None:
            p, ST["pending"] = ST["pending"], None
            dv = self.along_head(h.float()).detach().reshape(-1).cpu().numpy().astype(np.float64)
            b = sys._getframe(1).f_locals.get("b") or {}
            bs = b["base"].detach().cpu().numpy().astype(np.float64) if "base" in b else np.full((dv.size, 30, 2), np.nan)
            own = np.stack([q[4] for q in p]) if p else bs
            same = bs.shape == own.shape
            e0 = np.abs(bs - own).reshape(dv.size, -1).max(1) if same else np.full(dv.size, np.nan)
            e1 = np.abs(bs - np.roll(own, 1, 0)).reshape(dv.size, -1).max(1) if same else np.full(dv.size, np.nan)
            if dv.size != len(p):
                ST["bad"].append((dv.size, len(p)))
            else:
                for (ci, t0, d, ov, _b), a, x0, x1 in zip(p, dv, e0, e1):
                    for k, x in zip(KEY, (ci, t0, d, ov, a, x0, x1)):
                        KEY[k].append(x)
                ST["keyed_calls"] += 1
        return orig(self, h)
    cls._along_shift, cls._dvkey = wrapped, True


src = src.replace("    save()\n    print(f\"OFFSET-REPLAY recorded", "    _after_rebase(states, t_news, REC['dv'][-len(states):])\n    save()\n    print(f\"OFFSET-REPLAY recorded")
src = src.replace(TAIL, TAIL + "for _n, _m in list(sys.modules.items()):\n    if _n.endswith('v8f_mini'):\n        _patch(_m)\n_install(_patch)\n")


def install(patch_):
    import importlib.abc

    class F(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if not name.endswith("v8f_mini"):
                return None
            for f in sys.meta_path:
                if f is self or not hasattr(f, "find_spec"):
                    continue
                spec = f.find_spec(name, path, target)
                if spec is not None and spec.loader is not None:
                    o = spec.loader.exec_module
                    spec.loader.exec_module = lambda m, _o=o: (_o(m), patch_(m))[0]
                    return spec
            return None
    sys.meta_path.insert(0, F())


rc = 1
try:
    exec(compile(src, HERE + "/offset_replay.py", "exec"), {"__name__": "__main__", "__file__": HERE + "/offset_replay.py", "_after_rebase": after_rebase, "_patch": patch, "_install": install})
except SystemExit as e:
    rc = int(e.code or 0)
np.savez(RECORD.replace(".npz", "_key.npz"), calls=ST["calls"], keyed_calls=ST["keyed_calls"], n_bad=len(ST["bad"]), **{k: np.asarray(v, np.float64) for k, v in KEY.items()})
print("DVKEY rc", rc, "calls", ST["calls"], "keyed", ST["keyed_calls"], "windows", len(KEY["k_ci"]), "bad", ST["bad"][:3], flush=True)
sys.exit(rc or (1 if ST["bad"] or not KEY["k_ci"] else 0))
