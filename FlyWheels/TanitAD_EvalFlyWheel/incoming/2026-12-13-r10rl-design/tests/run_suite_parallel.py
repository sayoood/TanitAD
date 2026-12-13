"""Runs tests/test_r10rl_queue.py in N parallel pytest processes (each test starts dozens of bash processes; one process takes about 30 minutes on a busy box).
    python -I tests/run_suite_parallel.py [--jobs 5] [--basetemp DIR]
Exit 0 only if every process passed."""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = str(HERE / "test_r10rl_queue.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--basetemp", default="C:/Users/Admin/l6queue/tmp/par")
    a = ap.parse_args()
    col = subprocess.run([sys.executable, "-I", "-m", "pytest", "-p", "no:cacheprovider", "--collect-only", "-q", T], capture_output=True, text=True, encoding="utf-8")
    ids = [ln.strip() for ln in col.stdout.splitlines() if "::" in ln]
    groups = [ids[i::a.jobs] for i in range(a.jobs)]

    def run(i):
        p = subprocess.run([sys.executable, "-I", "-m", "pytest", "-p", "no:cacheprovider", f"--basetemp={a.basetemp}{i}", "-q", "-rf", *groups[i]],
                           capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL, cwd=str(HERE.parent))
        return p.returncode, p.stdout[-3000:]

    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(run, range(a.jobs)))
    bad = 0
    for i, (rc, out) in enumerate(res):
        print(f"--- group {i} ({len(groups[i])} tests) rc={rc}")
        print("\n".join(out.strip().splitlines()[-12:]))
        bad += rc != 0
    print(f"TOTAL tests {len(ids)}; groups failing {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
