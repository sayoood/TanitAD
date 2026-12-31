"""offset_replay.py -- PREREG_OFFSET_PROBE.md: re-run one banked aged T1-kin run (its argv of record, CPU) and record, per window, the own
and the logged track over the 30-step pre-roll. The reader build is imported UNCHANGED; the only addition is a recording after the
FINAL pre-roll re-base of the MODEL kind (PrerollRun.rebase), which reads the same rows the runner's pre_offsets reads. Only --out-dir
and the dump / log paths change (into OUT). The record is written after every re-base call, so a crash later in the run keeps it.
usage: python -I offset_replay.py ARGV_TXT OUT_DIR RECORD_NPZ [--max-windows N]   (N: a smoke on the first N grid clips)"""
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
if MAXW:                                                   # smoke: a grid of the first MAXW windows (written into OUT)
    gi = args.index("--eval-grid") + 1
    g = json.load(open(args[gi], encoding="utf-8"))
    keep = g["order"][:MAXW]                               # MAXW = number of CLIPS kept (grid_p30: windows keyed by clip)
    small = dict(g, order=keep, windows={c: g["windows"][c] for c in keep})
    small["n_windows"] = sum(len(v) for v in small["windows"].values())
    args[gi] = OUT + "/grid_smoke.json"
    json.dump(small, open(args[gi], "w", encoding="utf-8"))
os.makedirs(OUT + "/ticks", exist_ok=True)

spec = importlib.util.spec_from_file_location("rzg_build", BUILD)
M = importlib.util.module_from_spec(spec)
sys.modules["rzg_build"] = M
spec.loader.exec_module(M)

REC = {k: [] for k in ("ci", "t0", "own", "logged", "gt", "dpos", "dpsi_deg", "dv")}
orig_rebase = M.PrerollRun.rebase


def save():
    out = {k: np.asarray(v) for k, v in REC.items()}
    out["build"], out["argv_txt"], out["ckpt"] = np.asarray(BUILD), np.asarray(argv_txt), np.asarray(args[args.index("--ckpt") + 1])
    tmp = RECORD + ".part.npz"
    np.savez(tmp, **out)
    os.replace(tmp, RECORD)


def rebase(self, kind, states, t_news, index, final):
    orig_rebase(self, kind, states, t_news, index, final)
    if not (final and kind == "model"):
        return
    P = int(self.P)
    for st, t_new in zip(states, t_news):
        t0 = int(t_new)
        own = np.asarray(st.track, np.float64)[2 * (t0 - P):2 * t0 + 1:2, :4]       # steps t0-P .. t0: x, y, psi, v (own after t0-P)
        lg = np.asarray(st.lr_track, np.float64)[2 * (t0 - P):2 * t0 + 1:2, :4]
        dp, dh, dv = M.pre_offsets(np.asarray(st.d["pose"][t0], np.float64), np.asarray(st.frame_pose5, np.float64), own_v=float(st.d["v"][t0]))
        for k, v in (("ci", int(st.ci)), ("t0", t0), ("own", own), ("logged", lg), ("gt", np.asarray(st.d["gt"][t0], np.float64)),
                     ("dpos", dp), ("dpsi_deg", dh), ("dv", dv)):
            REC[k].append(v)
    save()
    print(f"OFFSET-REPLAY recorded {len(REC['ci'])} windows", flush=True)


M.PrerollRun.rebase = rebase
rc = M.main(args)
print("OFFSET-REPLAY DONE rc", rc, "windows", len(REC["ci"]), flush=True)
sys.exit(rc)
