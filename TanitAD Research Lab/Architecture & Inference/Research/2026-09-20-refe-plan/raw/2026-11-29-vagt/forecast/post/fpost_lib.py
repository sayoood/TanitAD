"""fpost_lib.py -- shared constants and helpers of the VAGT-FORECAST post-training driver (vagt/forecast/post/).  numpy only, CPU.
Nothing here edits a card or a running script: it imports the parents' readers (joint_read, calib_d7, vagt_check_run) UNCHANGED."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ART = "E:/Projects/TanitAD-artifacts/"
FC = ART + "vagt/forecast/"
for _p in (ART + "vagt/joint", ART + "vagt/read"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CARD_SHA = "12f583f7f1726a490e579a3171f5b55efb306274335bb7a1612d4125eb61aecc"     # PREREG_VAGT_FORECAST.md
ERR1_SHA = "f3b563ecfc4a870682cc9ceb042176dc1348084f25ca161b8ec885c383279a6f"
ERR2_SHA = "c6bf36170013a1d7d9fb27935eb019fc974e697ba8b0a5379985b47bd335993d"
READY = FC + "build/HC40_F_READY.txt"
READY_SHA = "90cd479bf28811cb5264ff592d71cf1c5f56758f4c9b48a8ed29b43195d29ddf"
N_READY, N_HC40 = 2247, 3482
GRID = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)               # VAGT sec 6 D5 (vagt_check_run.GRID), asserted equal at use
# train-arm name (chain) -> dump-head name (forecast_dump.py) -> card name
ARMS = (("s0", "f0", "HF-s0"), ("s1", "f1", "HF-s1"), ("rep", "frep", "HF-REP"))
# ERRATUM_2 sec 2 (INHERITED from level2/FEASIBILITY_LEVEL2.md l.35, not re-verified): the 3 HC40 logs outside C1's training set
OOS_LOGS = ("2021.06.09.19.40.26_veh-12_01241_01510", "2021.06.14.13.27.42_veh-35_04793_04883", "2021.06.23.17.31.36_veh-16_00016_00377")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_ready(path=READY, expect_sha=READY_SHA, expect_n=N_READY):
    """the HC40 three-frame-ready list (ERRATUM_1): [(log, token)], sha256-pinned."""
    if expect_sha is not None and sha256_file(path) != expect_sha:
        raise SystemExit(f"REFUSED: {path} sha256 != {expect_sha}")
    pairs = [tuple(ln.split()) for ln in open(path, encoding="utf-8") if ln.strip()]
    if expect_n is not None and len(pairs) != expect_n:
        raise SystemExit(f"REFUSED: {path} has {len(pairs)} tokens, expected {expect_n}")
    if len({t for _, t in pairs}) != len(pairs):
        raise SystemExit(f"REFUSED: {path} has duplicate tokens")
    return pairs


def jdump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, sort_keys=True, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")


def write_sidecar(path, name) -> str:
    sha = sha256_file(path)
    Path(path).with_name(name).write_text(f"{sha} *{Path(path).name}\n")
    return sha
