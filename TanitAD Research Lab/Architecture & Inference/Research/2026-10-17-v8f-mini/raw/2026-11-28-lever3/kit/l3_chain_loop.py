"""l3_chain_loop.py -- run kit/l3_chain.py until it reaches the gate (expected stop: tokens are minted by the MM) or finishes.
A bank step refused for free commit (bank_gen rc 3, "REFUSED: free commit") is retried every 10 min for up to 36 h; any other
failure stops the loop. Exit codes: 0 chain DONE, 10 stopped at a gate step (mint next), 11 commit wait timed out, 1 other failure.
Writes <root>/done_l3/LOOP.rc (plain write) with the exit code and the last chain line."""
import os, subprocess, sys, time

ROOT = os.environ.get("L3_ROOT", "C:/Users/Admin/lever3")
KIT = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
LOG = f"{ROOT}/done_l3/chain.log"
os.makedirs(f"{ROOT}/done_l3", exist_ok=True)
t_end = time.time() + 36 * 3600


def say(m):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%FT%TZ", time.gmtime()) + " LOOP " + m + "\n")


def finish(code, last):
    open(f"{ROOT}/done_l3/LOOP.rc", "w").write(f"{code} {last}\n")
    say(f"exit {code}: {last}")
    sys.exit(code)


while True:
    start = os.path.getsize(LOG) if os.path.exists(LOG) else 0
    with open(LOG, "a", encoding="utf-8") as f:
        rc = subprocess.run([PY, KIT + "/l3_chain.py", "--root", ROOT], stdout=f, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL).returncode
    with open(LOG, encoding="utf-8", errors="replace") as f:
        f.seek(start)
        out = f.read()
    lines = [l for l in out.splitlines() if l.strip()]
    last = lines[-1] if lines else ""
    if rc == 0 and "ZZ L3 CHAIN DONE ZZ" in out:
        finish(0, last)
    fail = [l for l in lines if "ZZ L3 CHAIN FAIL ZZ" in l]
    step = fail[-1].split("ZZ L3 CHAIN FAIL ZZ", 1)[1].split()[0] if fail else ""
    if step.startswith("gate_"):
        finish(10, last)
    if step.startswith("bank_s") and "REFUSED: free commit" in out:
        if time.time() > t_end:
            finish(11, last)
        say(f"{step} refused for free commit; retry in 600 s")
        time.sleep(600)
        continue
    finish(1, last)
