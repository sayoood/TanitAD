import json, subprocess, sys, os
d = "F:/TanitAD-scratch/hact/w16/"
ok = {f"m_spread_{q}": 0.9 for q in "OTS"} | {f"m_see_skill_{q}": 0.3 for q in "OTS"}
def run(rows, tail=""):
    open(d + "g.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows) + tail)
    return subprocess.run([sys.executable, "-I", d + "own_guard.py", d + "g.jsonl"], capture_output=True, text=True).stdout.strip()
R = lambda n, **k: [{"step": 50 * (i + 1), **ok, **k} for i in range(n)]
print("healthy      ", run(R(40)))
print("before 1,000 ", run(R(19, m_spread_S=0.0)))
print("collapsed S  ", run(R(20, m_spread_S=0.1)))
print("worse than still", run(R(30, m_see_skill_T=-0.2)))
print("not a number ", run(R(30, m_spread_O=float("nan"))))
print("half a line  ", run(R(30), '{"step": 1550, "m_spr'))
os.remove(d + "g.jsonl"); print("no file      ", subprocess.run([sys.executable, "-I", d + "own_guard.py", d + "none.jsonl"], capture_output=True, text=True).stdout.strip())
