"""codecarry.py ARGV_TXT OUT_DIR RECORD_NPZ [--max-windows N] -- PREREG_CODECARRY: replay one banked aged T1-kin argv (CPU); at the FIRST model call after the final pre-roll
re-base run the SAME batch again with only O's tactical code changed and record the along head's dv_hat per condition. Runs offset_replay.py's own code path (same patched rebase).
The plan that drives the replay is the arm's own (the first, unchanged forward_infer call); the extra calls are read-only."""
import sys
import numpy as np
HERE = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
argv_txt, OUT, RECORD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(HERE + "/offset_replay.py", encoding="utf-8").read()
TAIL = "M.PrerollRun.rebase = rebase\n"
assert src.count(TAIL) == 1 and src.count("    save()\n    print(f\"OFFSET-REPLAY recorded") == 1
CONDS = ("OWN", "OWN2", "GTALL", "GTSPEED", "GTVA", "GTREST", "SHUF", "LABELS")
ROWS = {k: [] for k in ("ci", "t0", "dv", "logged_v", "own_v", "has", "v_a", "donor_ci", *CONDS)}
ST = {"pending": None, "full": None, "cap": [], "keyed": 0, "bad": [], "h": None}
HREC = {k: [] for k in ("h_own", "h_gt", "code_own", "code_gt")}       # PREREG_HPROBE: O's read h under its own and under the true code (recorded only, changes nothing)


def after_rebase(states, t_news, dvs):
    ST["pending"] = [(int(st.ci), int(t), float(dv), float(st.d["v"][int(t)])) for st, t, dv in zip(states, t_news, dvs)]


def patch_model(mod):
    cls = getattr(mod, "V8FMini", None)
    if cls is None or getattr(cls, "_codecarry", False):
        return
    import torch
    C0 = mod.N_GOAL + mod.N_LAT + mod.N_LON
    SPEED = list(mod.CODE_GROUPS["lonspeed"]); VA = C0 + mod.CI["v_a_ms"]
    assert len(SPEED) == 8 and VA in SPEED
    o_infer, o_shift = cls.forward_infer, cls._along_shift

    def shift(self, h):
        if ST["cap"] is not None:
            ST["h"] = h.detach().float().cpu().numpy(); ST["cap"].append(self.along_head(h.float()).detach().reshape(-1).cpu().numpy().astype(np.float64))
        return o_shift(self, h)

    def infer(self, batch):
        ST["cap"] = []
        out = o_infer(self, batch)
        if ST["pending"] is None:
            return out
        p, ST["pending"] = ST["pending"], None
        full, n = ST["full"], len(p)
        dv = {"OWN": ST["cap"][0]} if len(ST["cap"]) == 1 else {}; hk = {"h_own": ST["h"]}
        if not dv or dv["OWN"].size != n or full is None or int(full["t"].shape[0]) != n or not torch.equal(full["p10f"], batch["p10f"].cpu()):
            ST["bad"].append((len(ST["cap"]), n)); return out
        with torch.no_grad():
            lab = full["lab_t"]; own = out["code"]; gt = self._code_gt(lab).to(own.dtype); ci = np.array([q[0] for q in p]); has = lab["has"].numpy().astype(bool)
            don = np.zeros(n, int)
            for i in range(n):                                                         # a labelled window of another clip, starting half a batch away
                c = [(i + n // 2 + s) % n for s in range(n)]; c = [j for j in c if ci[j] != ci[i] and has[j]]; don[i] = c[0] if c else -1
            gs, gv, gr = own.clone(), own.clone(), gt.clone()
            gs[:, SPEED], gv[:, VA], gr[:, SPEED] = gt[:, SPEED], gt[:, VA], own[:, SPEED]
            for nm, code in (("OWN2", own), ("GTALL", gt), ("GTSPEED", gs), ("GTVA", gv), ("GTREST", gr), ("SHUF", gt[torch.as_tensor(don)])):
                ST["cap"] = []; self._forward(batch, 0.0, False, code_override=code); dv[nm] = ST["cap"][0]
                if nm == "GTALL": hk["h_gt"] = ST["h"]
            ST["cap"] = []; b2 = dict(batch); b2["lab_t"], b2["lab_s"] = full["lab_t"], full["lab_s"]
            self._forward(b2, 1.0, True, gen=torch.Generator().manual_seed(7)); dv["LABELS"] = ST["cap"][0]
        dv["SHUF"] = np.where(don >= 0, dv["SHUF"], np.nan)
        for i, (c, t, d, ov) in enumerate(p):
            for k, x in (("ci", c), ("t0", t), ("dv", d), ("own_v", ov), ("logged_v", ov - d), ("has", has[i]), ("v_a", float(lab["cons"][i, mod.CI["v_a_ms"]])), ("donor_ci", ci[don[i]] if don[i] >= 0 else -1)):
                ROWS[k].append(float(x))
            for k in CONDS:
                ROWS[k].append(float(dv[k][i]))
        hk["code_own"], hk["code_gt"] = own.float().cpu().numpy(), gt.float().cpu().numpy()
        for k in HREC: HREC[k].append(hk[k])
        ST["keyed"] += 1
        return out
    cls.forward_infer, cls._along_shift, cls._codecarry = infer, shift, True


def patch_data(mod):
    if getattr(mod, "_codecarry", False) or not hasattr(mod, "collate"):
        return
    o = mod.collate

    def collate(items):
        ST["full"] = o(items)
        return ST["full"]
    mod.collate, mod._codecarry = collate, True


def patch(mod):
    n = getattr(mod, "__name__", "")
    if n.endswith("v8f_mini"):
        patch_model(mod)
    elif n.endswith("v8f_mini_data"):
        patch_data(mod)


def install(patch_):
    import importlib.abc

    class F(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if not name.endswith(("v8f_mini", "v8f_mini_data")):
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


src = src.replace("    save()\n    print(f\"OFFSET-REPLAY recorded", "    _after_rebase(states, t_news, REC['dv'][-len(states):])\n    save()\n    print(f\"OFFSET-REPLAY recorded")
src = src.replace(TAIL, TAIL + "for _n, _m in list(sys.modules.items()):\n    _patch(_m)\n_install(_patch)\n")
rc = 1
try:
    exec(compile(src, HERE + "/offset_replay.py", "exec"), {"__name__": "__main__", "__file__": HERE + "/offset_replay.py", "_after_rebase": after_rebase, "_patch": patch, "_install": install})
except SystemExit as e:
    rc = int(e.code or 0)
np.savez(RECORD.replace(".npz", "_code.npz"), keyed=ST["keyed"], n_bad=len(ST["bad"]), **{k: np.asarray(v, np.float64) for k, v in ROWS.items()})
np.savez(RECORD.replace(".npz", "_h.npz"), **{k: np.concatenate(v) if v else np.zeros((0, 1), np.float32) for k, v in HREC.items()}, ci=np.asarray(ROWS["ci"]), t0=np.asarray(ROWS["t0"]), dv=np.asarray(ROWS["dv"]), own_v=np.asarray(ROWS["own_v"]), has=np.asarray(ROWS["has"]))
print("CODECARRY rc", rc, "keyed", ST["keyed"], "windows", len(ROWS["ci"]), "bad", ST["bad"][:3], flush=True)
sys.exit(rc or (1 if ST["bad"] or not ROWS["ci"] else 0))
