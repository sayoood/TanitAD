"""mm_autolaunch_bs.py (MM, 2026-12-10) -- launch the B-s chain as soon as its first gates can pass, without a model turn.

Polls every 120 s (cap 10 h). LAUNCHES run_bs_chain.cmd (via launch_wmi.py) only when ALL hold:
  * records/gsuite_bs.json exists and reads pass true (written by after_suite's `bs_suite.py compare`),
  * TEST_BS_GATE_RESULT.txt is newer than gsuite_bs.json, names "N passed" and no "failed" / "error",
  * records/PI_GO_BS.json and next_recov/l2/PREREG_L2_BS.sha256 exist, and no bs_chain.rc / runs/BS_s0 exists yet.
EXITS WITHOUT LAUNCHING (prints why) when gsuite_bs.json reads not pass, the gate test result names a failure, or after_suite.rc
appears first. The chain re-checks every gate itself (test gate, mutants, records gate, smoke, dry mint, mint)."""
import json, os, re, subprocess, sys, time

K = "F:/TanitAD-scratch/rollhist/deepbank/kit12"
G, T = K + "/records/gsuite_bs.json", K + "/TEST_BS_GATE_RESULT.txt"
GO, PRE = K + "/records/PI_GO_BS.json", "F:/TanitAD-scratch/rollhist/deepbank/next_recov/l2/PREREG_L2_BS.sha256"
CHAIN_RC, RUN0 = "C:/Users/Admin/deepbank/bs_chain.rc", "C:/Users/Admin/lever3/runs/BS_s0/train"   # BS_s0/argv.json exists from the accidental 19:05Z run (the real chain re-renders it)
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"


def say(s):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), s, flush=True)


def main():
    after = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0      # epoch: records / result files at or before it are stale (the pre-AM1 run) and ignored
    say(f"waiting for records newer than {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(after))}")
    t_end = time.time() + 10 * 3600
    while time.time() < t_end:
        if os.path.isfile(G) and os.path.getmtime(G) > after:
            try:
                g = json.load(open(G, encoding="utf-8"))
            except Exception as e:      # half-written: try again next poll
                say(f"gsuite_bs.json unreadable yet: {e}")
                time.sleep(120)
                continue
            if g.get("pass") is not True:
                say(f"NO LAUNCH: gsuite_bs.json pass={g.get('pass')!r} regressions={str(g.get('regressions'))[:300]}")
                return 2
            if os.path.isfile(T) and os.path.getmtime(T) > os.path.getmtime(G):
                txt = open(T, encoding="utf-8", errors="replace").read()
                tail = txt[-600:]
                if re.search(r"\b\d+ passed\b", tail) and not re.search(r"\b(failed|error|errors)\b", tail):
                    if not (os.path.isfile(GO) and os.path.isfile(PRE)):
                        say("NO LAUNCH: go record or prereg sha missing")
                        return 3
                    if os.path.exists(CHAIN_RC) or os.path.exists(RUN0):
                        say("NO LAUNCH: a chain rc or runs/BS_s0/train already exists")
                        return 4
                    say("gates readable green: gsuite pass, test gate: " + tail.strip().splitlines()[-1][:200])
                    p = subprocess.run([PY, "-I", K + "/launch_wmi.py", K + "/run_bs_chain.cmd"], capture_output=True, text=True, encoding="utf-8", errors="replace")
                    say("LAUNCH rc " + str(p.returncode) + " " + p.stdout.strip()[:200] + " " + p.stderr.strip()[:200])
                    return 0 if p.returncode == 0 else 5
                if re.search(r"\b(failed|error|errors)\b", tail) and "passed" in tail or re.search(r"\b\d+ failed\b", tail):
                    say("NO LAUNCH: test gate result names a failure: " + tail.strip().splitlines()[-1][:200])
                    return 6
        if os.path.isfile(K + "/after_suite.rc") and os.path.getmtime(K + "/after_suite.rc") > after:
            say("NO LAUNCH: after_suite.rc appeared first: " + open(K + "/after_suite.rc").read().strip()[:200])
            return 7
        time.sleep(120)
    say("NO LAUNCH: 10 h cap")
    return 8


if __name__ == "__main__":
    sys.exit(main())
