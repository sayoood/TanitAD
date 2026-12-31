"""fastlock_run.py SCRIPT [ARGS...] -- runs SCRIPT (as __main__, via runpy) with lever 3's shared-GPU-lock helper (l3_gpulock.py) polling every
FASTLOCK_POLL_S seconds (default 2) instead of every 30 s. Only the poll cadence changes, and only in this process: the lock file, its O_EXCL
create, the chain-marker rule, the wait limit and the release rule (removes the file only if it names this job and pid) are lever 3's code, unchanged,
and nothing on disk is edited. Why (DEEPBANK, 2026-12-02): another session's dump releases the lock between logs and re-takes it within seconds, so a
30 s poll missed every gap for 2 h (T6_s1's GPU smoke ended BLOCKED at --wait 7200)."""
import os, runpy, sys, time as _time

L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
POLL = float(os.environ.get("FASTLOCK_POLL_S", "2"))
sys.path.insert(0, L3KIT)
import l3_gpulock  # noqa: E402


class _FastTime:
    time = staticmethod(_time.time)
    strftime = staticmethod(_time.strftime)
    gmtime = staticmethod(_time.gmtime)
    localtime = staticmethod(_time.localtime)

    @staticmethod
    def sleep(s):
        _time.sleep(min(s, POLL))


def patch():
    l3_gpulock.time = _FastTime
    return l3_gpulock


if __name__ == "__main__":
    patch()
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    sys.path.insert(0, os.path.dirname(script))
    print(f"FASTLOCK poll {POLL} s for {script}", flush=True)
    runpy.run_path(script, run_name="__main__")
