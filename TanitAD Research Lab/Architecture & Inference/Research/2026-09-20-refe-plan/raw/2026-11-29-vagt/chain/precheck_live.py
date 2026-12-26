"""MM 2026-11-30: run EXACTLY the gate's G-LIVE smoke call (vagt_gate._run_trainer(_derived(argv, ...))) for one arm, on the tip export,
CPU only, to check the collate fix before re-landing.  usage (driverl-eval python, cwd = the export's refe dir):
  python precheck_live.py <refe_dir> <arm s0|s1|shuf> <out_dir>"""
import json
import subprocess
import sys
from pathlib import Path

refe, arm, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, str(refe))
import vagt_gate as VG  # noqa: E402

argv = json.loads(subprocess.run([sys.executable, "-I", "E:/Projects/TanitAD-artifacts/vagt/chain/argv_tool.py", "json", arm],
                                 capture_output=True, text=True, encoding="utf-8").stdout or "null")
if not isinstance(argv, list):
    argv = subprocess.run([sys.executable, "-I", "E:/Projects/TanitAD-artifacts/vagt/chain/argv_tool.py", "str", arm],
                          capture_output=True, text=True, encoding="utf-8").stdout.split()
print("argv workers:", [argv[i + 1] for i, a in enumerate(argv) if a == "--vagt-workers"])
prof_extra = []
out.mkdir(parents=True, exist_ok=True)
r = VG._run_trainer(VG._derived(argv, out, ["--vagt-smoke-steps", str(VG.SMOKE_STEPS), "--vagt-smoke-batch", VG.SMOKE_BATCH] + prof_extra), None)
print("rc", r.returncode)
print(VG._tail(r)[-1500:])
