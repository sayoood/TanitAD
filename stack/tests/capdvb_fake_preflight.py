"""Test double for scripts/capture_dvb_preflight.py, injected into the prelaunch kits through $CAPDVB_PREFLIGHT.
CAPDVB_FAKE_MODE = pass (default) | fail | error ; CAPDVB_FAKE_LOG = file the received argv is appended to.
Import-safe (the lander's import probe imports every named stack/*.py): the double acts only when run as a script."""
import os
import sys


def main() -> int:
    log = os.environ.get("CAPDVB_FAKE_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(" ".join(sys.argv[1:]) + "\n")
    mode = os.environ.get("CAPDVB_FAKE_MODE", "pass")
    if mode == "pass":
        print("ZZCAPDVB-PASSZZ")
        return 0
    if mode == "fail":
        print("ZZCAPDVB-FAILZZ 2 mismatches")
        print("  --online-pdm-scorer: declared True but BUILT False")
        print("  --w-r10-scorer: declared 1.0 but BUILT 0.0")
        return 1
    print("ZZCAPDVB-ERRORZZ fake")
    return 2


if __name__ == "__main__":
    sys.exit(main())
