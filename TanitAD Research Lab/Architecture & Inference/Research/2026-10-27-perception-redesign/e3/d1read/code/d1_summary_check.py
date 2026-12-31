"""d1_summary_check.py <run_dir> <steps>: rc 0 only when the supervisor's done-marker says done, final_step == steps, and its zerograd_gate record is PASS."""
import json
import sys

d, steps = sys.argv[1], int(sys.argv[2])
s = json.load(open(d + "/summary.json", encoding="utf-8"))
zg = s.get("zerograd_gate") or {}
ok = s.get("done") is True and int(s.get("final_step", -1)) == steps and zg.get("status") == "PASS" and zg.get("gate_verdict") == "PASS"
print(f"done={s.get('done')} final_step={s.get('final_step')} steps_requested={s.get('steps_requested')} zg_status={zg.get('status')} zg_verdict={zg.get('gate_verdict')} ok={ok}")
sys.exit(0 if ok else 1)
