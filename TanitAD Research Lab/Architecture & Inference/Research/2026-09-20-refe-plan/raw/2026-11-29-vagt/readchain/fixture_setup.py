#!/usr/bin/env python3
"""fixture_setup.py <fixture_dir> <dd> <dump_markers_dir>: FIXTURE=1 mode of run_vagt_read.sh.  Writes GT-derived (never trained) head dumps in the real dump layout
<dd>/{hc40,navtest,navtest_det}__{s0,s1,shuf}.npz for 16 HC40 tokens + 8 navtest tokens, the token lists, and the DUMP_*.DONE markers the chain waits on.
Only the INPUTS are substituted; every chain line after this runs unchanged.  NAVSIM venv, CPU."""
import json
import shutil
import sys
from pathlib import Path

READ = "E:/Projects/TanitAD-artifacts/vagt/read"
sys.path.insert(0, READ)
import make_fixtures as MF  # noqa: E402
import vagt_check_run as V  # noqa: E402

fx, dd, mk = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
n_nt = int(sys.argv[4]) if len(sys.argv) > 4 else 8
fx.mkdir(parents=True, exist_ok=True); dd.mkdir(parents=True, exist_ok=True); mk.mkdir(parents=True, exist_ok=True)
pairs = json.load(open(READ + "/fixtures/hc40_pairs.json"))                      # {token: log}
sd = V.SetData("hc40")
hc = [t for t in sd.tokens if t in pairs]
(fx / "hc40_tokens.txt").write_text("".join(f"{sd.log[t]} {t}\n" for t in hc))
nt = V.SetData("navtest").tokens[:n_nt]
(fx / "navtest_tokens.txt").write_text("".join(t + "\n" for t in nt))
kinds = {"s0": ("graded", 1), "s1": ("graded", 2), "shuf": ("null", 3)}
for h, (kind, seed) in kinds.items():
    MF.gt_head_dump("hc40", hc, str(dd / f"hc40__{h}.npz"), kind, seed)
    MF.gt_head_dump("navtest", nt, str(dd / f"navtest__{h}.npz"), kind, seed)
    MF.gt_head_dump("navtest", nt[: max(2, n_nt // 2)], str(dd / f"navtest_det__{h}.npz"), kind, seed)
for m in ("DUMP_HC40_ASM", "DUMP_NT_ASM", "DUMP_NT_DET", "DUMP_ALL"):
    (mk / f"{m}.DONE").write_text("fixture\n")
print(f"fixture: {len(hc)} hc40 tokens, {len(nt)} navtest tokens, dumps in {dd}")
