"""repr_replay.py -- PREREG_REPR_PROBE.md (H-ST-OFFSETREPR-1): re-run one banked aged T1-kin run (its argv of record, CPU) and record, per window, the
carried-offset targets (as offset_replay.py) AND the tensor the planner head consumes at the first main tick, i.e. the step after the final pre-roll re-base.
FEATURE POINT (named from the model source the reader build loads, stack/tanitad/models/v8f_mini.py):
  V8FMini.run_o, line 990-992:  h = self.read_o(cond, sc, pad).flatten(1)   ->   coef = self.head_o(h.float())
  = the INPUT of self.head_o (the O / operative plan head), shape [B, n_q * d] (n_q 4). The head reads no other tensor (the prior p30 is a function of p10f and base, not of the
  network state, and is added after the head). Recorded by a forward-pre-hook on head_o registered on the class V8FMini.run_o at the final model re-base (pre-roll calls are untouched).
The reader build is imported UNCHANGED. Only --out-dir and the dump / log paths change (into OUT). The model source and the sha-pinned tool are not edited.
usage: python -I repr_replay.py ARGV_TXT OUT_DIR RECORD_NPZ [--max-windows N]   (N: a smoke on the first N grid clips)"""
import importlib.util
import json
import os
import sys

import numpy as np

argv_txt, OUT, RECORD = sys.argv[1], sys.argv[2], sys.argv[3]
MAXW = int(sys.argv[sys.argv.index("--max-windows") + 1]) if "--max-windows" in sys.argv else 0
lines = [ln.strip() for ln in open(argv_txt, encoding="utf-8") if ln.strip()]
BUILD, args = lines[1], lines[2:]
os.makedirs(OUT, exist_ok=True)
REPL = {"--out-dir": OUT, "--dump-ticks": OUT + "/ticks", "--readout-log": OUT + "/ticks/readout_log_replay.json", "--rule-log": OUT + "/ticks/rule_log_replay.npz"}
for i, a in enumerate(args):
    if a in REPL:
        args[i + 1] = REPL[a]
for need in ("--out-dir", "--preroll-steps", "--ckpt", "--eval-grid"):
    assert need in args, need
assert args[args.index("--preroll-steps") + 1] == "30", "an aged P30 run is required"
if MAXW:
    gi = args.index("--eval-grid") + 1
    g = json.load(open(args[gi], encoding="utf-8"))
    keep = g["order"][:MAXW]
    small = dict(g, order=keep, windows={c: g["windows"][c] for c in keep})
    small["n_windows"] = sum(len(v) for v in small["windows"].values())
    args[gi] = OUT + "/grid_smoke.json"
    json.dump(small, open(args[gi], "w", encoding="utf-8"))
os.makedirs(OUT + "/ticks", exist_ok=True)

spec = importlib.util.spec_from_file_location("rzg_build", BUILD)
M = importlib.util.module_from_spec(spec)
sys.modules["rzg_build"] = M
spec.loader.exec_module(M)

P = 30
REC = {k: [] for k in ("ci", "t0", "own", "logged", "gt", "dpos", "dpsi_deg", "dv")}
FEAT = []
PEND = {"rows": None, "armed": False}
orig_rebase = M.PrerollRun.rebase


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def targets(own, lg):
    """as offset_probe.targets (own minus logged at row P, in the logged frame at row P); e_psi in degrees."""
    d = own[:, P, :2] - lg[:, P, :2]
    c, s = np.cos(lg[:, P, 2]), np.sin(lg[:, P, 2])
    return {"e_x": c * d[:, 0] + s * d[:, 1], "e_y": -s * d[:, 0] + c * d[:, 1], "e_psi": np.degrees(wrap(own[:, P, 2] - lg[:, P, 2]))}


def save():
    out = {k: np.asarray(v) for k, v in REC.items()}
    if len(REC["ci"]):
        for k, v in targets(out["own"], out["logged"]).items():
            out[k] = v
        out["feat"] = np.concatenate(FEAT, 0).astype(np.float32)
        assert len(out["feat"]) == len(out["ci"]), (len(out["feat"]), len(out["ci"]))
    out["feature_point"] = np.asarray("v8f_mini.py:990-992 input of V8FMini.head_o = read_o(cond, sc, pad).flatten(1), [B, n_q*d]")
    out["build"], out["argv_txt"], out["ckpt"] = np.asarray(BUILD), np.asarray(argv_txt), np.asarray(args[args.index("--ckpt") + 1])
    tmp = RECORD + ".part.npz"
    np.savez(tmp, **out)
    os.replace(tmp, RECORD)


def install_hook():
    cls = sys.modules["v8f_t1_eval"].M.V8FMini
    if getattr(cls, "_repr_patched", False):
        return
    orig_run_o = cls.run_o

    def run_o(self, *a, **k):
        if not getattr(self, "_repr_hooked", False):
            def pre(mod, inp):
                if not PEND["armed"]:
                    return
                h = inp[0].detach().float().cpu().numpy()
                rows = PEND["rows"]
                assert h.shape[0] == len(rows["ci"]), (h.shape, len(rows["ci"]))
                PEND["armed"] = False
                for k2, v in rows.items():
                    REC[k2].extend(v)
                FEAT.append(h)
                PEND["rows"] = None
                save()
                print(f"REPR-REPLAY recorded {len(REC['ci'])} windows, feature dim {h.shape[1]}", flush=True)
            self.head_o.register_forward_pre_hook(pre)
            self._repr_hooked = True
        return orig_run_o(self, *a, **k)
    cls.run_o = run_o
    cls._repr_patched = True


def rebase(self, kind, states, t_news, index, final):
    orig_rebase(self, kind, states, t_news, index, final)
    if not (final and kind == "model"):
        return
    install_hook()
    assert PEND["rows"] is None, "a previous re-base batch never reached the head"
    rows = {k: [] for k in REC}
    for st, t_new in zip(states, t_news):
        t0 = int(t_new)
        own = np.asarray(st.track, np.float64)[2 * (t0 - P):2 * t0 + 1:2, :4]
        lg = np.asarray(st.lr_track, np.float64)[2 * (t0 - P):2 * t0 + 1:2, :4]
        dp, dh, dv = M.pre_offsets(np.asarray(st.d["pose"][t0], np.float64), np.asarray(st.frame_pose5, np.float64), own_v=float(st.d["v"][t0]))
        for k, v in (("ci", int(st.ci)), ("t0", t0), ("own", own), ("logged", lg), ("gt", np.asarray(st.d["gt"][t0], np.float64)),
                     ("dpos", dp), ("dpsi_deg", dh), ("dv", dv)):
            rows[k].append(v)
    PEND["rows"], PEND["armed"] = rows, True


M.PrerollRun.rebase = rebase
rc = M.main(args)
print("REPR-REPLAY DONE rc", rc, "windows", len(REC["ci"]), flush=True)
sys.exit(rc)
