#!/usr/bin/env python3
"""hc40_job.py -- builds job_hc40.json (+ commands_hc40.json, frames_hc40.json) for the VDAC-TRK HC40 hook, in nt_job.py's job format.

  hc40_job.py --out-dir <dir>      (dry: E:/Projects/TanitAD-artifacts/vdactrk/hc40hook/dry ; real: F:/vdactrk_run/plan, written by the MM's run only)

Tokens = exactly those of the B6 C1 HC40 forward F:/vdactrk_hc40_c1/hc40_dump.npz (asserted 3,482 tokens, 40 logs == HC40.txt, sha-pinned).
Job format (nt_job.py): {"frames", "yaw", "commands", "logs": [{"log","db","tokens","split"}]} PLUS "route": "metadata", "paths" (frames_hc40.json: {"<log>/<token>": [4 paths]}).
"db" is NOT a nuPlan DB here (27 of the 40 HC40 logs have none: B6_REPORT.md): it is the OpenScene metadata pickle of the log, kept only so the field exists and the file exists.
Validation (fail loud): 40 logs == HC40.txt, 3,482 tokens, every token's 4 frame paths exist (13,928), every command is a 4-vector equal to the B6 forward's `cmd`, the tracker parts and
HC40 labels hold exactly these tokens, the job loads through the same three reads vdt_dump.main does (json job, json commands, "<log>/<token>" lookup, dirname(db)).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.dont_write_bytecode = True
import numpy as np

B6 = "E:/Projects/TanitAD-artifacts/vdactrk/build/b6"
sys.path.insert(0, B6)
import b6_lib as B  # noqa: E402  (read-only import; PYTHONDONTWRITEBYTECODE keeps __pycache__ untouched)

DUMP = "F:/vdactrk_hc40_c1/hc40_dump.npz"
YAW = "F:/vdactrk_hc40_c1/ego_yaw_hc40.json.gz"
TRK_GLOB = "F:/vdactrk_trk_hc40/trk/*/trk_*of*_part*.npz"
LAB_GLOB = "F:/vdactrk_trk_hc40/lab/*.lab.npz"
N_TOK, N_LOG = 3482, 40


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = a.out_dir
    os.makedirs(out, exist_ok=True)
    hc = B.read_hc40()                                           # sha-checked against HC40.sha256, 40 distinct
    z = np.load(DUMP, allow_pickle=False)
    tok, lg, cmd = [str(t) for t in z["token"]], [str(t) for t in z["log"]], z["cmd"]
    assert len(tok) == N_TOK and len(set(tok)) == N_TOK, (len(tok), len(set(tok)))
    assert sorted(set(lg)) == sorted(hc) and len(set(lg)) == N_LOG, "dump logs != HC40.txt"
    assert cmd.shape == (N_TOK, 4)
    idx = B.load_index()                                         # sha-pinned frame index
    by, cmds, paths = {}, {}, {}
    for i, (t, l) in enumerate(zip(tok, lg)):
        by.setdefault(l, []).append(t)
        cmds[f"{l}/{t}"] = [float(x) for x in cmd[i]]
    logs = []
    for l in hc:                                                 # HC40.txt order (as the B6 forward), tokens sorted within a log
        toks = sorted(by[l])
        pkl = f"{B.META_HC40}/{l}.pkl"
        assert os.path.exists(pkl), pkl
        logs.append({"log": l, "db": pkl, "split": "hc40", "tokens": toks})
        for t in toks:
            paths[f"{l}/{t}"] = B.hc40_paths(idx, l, t)
    n_path = 0
    for k, ps in paths.items():
        assert len(ps) == 4, k
        for p in ps:
            assert os.path.exists(p), f"missing frame {p}"
            n_path += 1
    assert n_path == 4 * N_TOK, n_path
    assert os.path.exists(YAW), YAW
    # tracker + labels hold exactly these tokens
    trk = set()
    for f in sorted(glob.glob(TRK_GLOB)):
        trk |= {str(t) for t in np.load(f, allow_pickle=False)["token"]}
    lab = set()
    for f in sorted(glob.glob(LAB_GLOB)):
        lab |= {str(t) for t in np.load(f, allow_pickle=False)["token"]}
    assert trk == set(tok), f"tracker tokens != dump tokens ({len(trk)} vs {len(tok)})"
    assert lab == set(tok), f"label tokens != dump tokens ({len(lab)} vs {len(tok)})"
    job = {"frames": B.FRAMES_HC40, "yaw": YAW, "commands": f"{out}/commands_hc40.json", "route": "metadata", "paths": f"{out}/frames_hc40.json", "logs": logs}
    json.dump(cmds, open(f"{out}/commands_hc40.json", "w"))
    json.dump(paths, open(f"{out}/frames_hc40.json", "w"))
    json.dump(job, open(f"{out}/job_hc40.json", "w"))
    # the reads vdt_dump.main does on a job (vdt_dump.py main: json.load job; json.load job["commands"]; cmds[f"{log}/{tok}"]; dirname(job["logs"][0]["db"]))
    j2 = json.load(open(f"{out}/job_hc40.json", encoding="utf-8"))
    c2 = json.load(open(j2["commands"], encoding="utf-8"))
    n = 0
    for ent in j2["logs"]:
        assert os.path.exists(ent["db"]) and ent["split"] == "hc40"
        for t in ent["tokens"]:
            assert len(c2[f"{ent['log']}/{t}"]) == 4
            n += 1
    assert n == N_TOK and len(j2["logs"]) == N_LOG and os.path.dirname(j2["logs"][0]["db"])
    print(f"hc40_job ok: {len(j2['logs'])} logs, {n} tokens, {n_path} frame paths exist, tracker tokens {len(trk)}, label tokens {len(lab)}, out {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
