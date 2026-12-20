"""run_fs1.py -- PREREG_RE_FITSEED.md, FIT-MOVES branch (MM, 2026-12-20), unattended, CPU only, run_re.py's memory guard (imported, not edited).
  0. P0 (this prereg's sha256) and RESULT_RE_FITSEED.json reads FIT-MOVES with seed 0 moved.  1. make_fs1.py (seed 0's readout at fold rng 1).
  2. the two seed-0 rollouts with that readout (re_roll.py RE_s0 aged|fresh --out-root out/fs1/t1 --readout out/fs1/readout_s0.npz
  --rec-dir out/fs1/replay; RE's argv rule and child unchanged).  3. fs1_engine.py (beside).  4. fs1_read.py -> out/fs1/RESULT_RE_FS1.json.
Writes out/fs1/fs1.rc (`RC <n> <status>`).  usage: python -I -X utf8 run_fs1.py [--start-gib 10.2] [--kill-gib 6.0]"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import run_re as RE  # noqa: E402  (capped / step / py / say: imported, not edited)

FS1 = HERE + "/out/fs1"
PREREG, PREREG_SHA = HERE + "/PREREG_RE_FITSEED.md", "cc7c3373976c7650ec01724c84b9d30fd751f516fa94a162f45792d49da42ecc"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def finish(status, rc):
    open(FS1 + "/fs1.rc", "w").write(f"RC {rc} {status}\n")
    RE.say(f"ZZ FS1 {status} ZZ")
    return rc


def fit_done():
    try:
        js = json.load(open(FS1 + "/fit_s0.json", encoding="utf-8"))
        return os.path.isfile(FS1 + "/readout_s0.npz") and js.get("fold_rng") == 1 and not js.get("problems")
    except (OSError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-gib", type=float, default=10.2)
    ap.add_argument("--kill-gib", type=float, default=6.0)
    a = ap.parse_args()
    os.makedirs(FS1, exist_ok=True)
    os.makedirs(RE.T, exist_ok=True)
    if sha(PREREG) != PREREG_SHA:
        return finish("STOP_P0", 1)
    fs = json.load(open(HERE + "/RESULT_RE_FITSEED.json", encoding="utf-8"))
    if fs["name"] != "FIT-MOVES" or fs["seeds_moved_at_rng1"] != [0]:
        return finish(f"STOP_NOT_THIS_BRANCH name={fs['name']} moved={fs['seeds_moved_at_rng1']}", 1)
    if not RE.step("fs1_fit", RE.py("make_fs1.py"), fit_done, a, tries=1, light=True):
        return finish("STOP_FIT", 1)
    for age in ("aged", "fresh"):
        d = f"{FS1}/t1/I10RGE_{RE.FORM[age]}_s0"
        cmd = RE.py("re_roll.py", "RE_s0", age, "--out-root", FS1 + "/t1", "--readout", FS1 + "/readout_s0.npz", "--rec-dir", FS1 + "/replay")
        if not RE.step(f"fs1_roll_s0_{age}", cmd, lambda d=d: os.path.isfile(d + "/T1_DONE"), a, tries=12):
            return finish(f"STOP_ROLL_s0_{age}", 1)
    RE.step("fs1_engine", RE.py("fs1_engine.py"), lambda: os.path.isfile(FS1 + "/FS1_BESIDE_FAMILIES.json") and "frozen_decide" in open(FS1 + "/FS1_BESIDE_FAMILIES.json", encoding="utf-8").read(), a, tries=3)
    RE.step("fs1_read", RE.py("fs1_read.py"), lambda: False, a, tries=1)
    try:
        name = json.load(open(FS1 + "/RESULT_RE_FS1.json", encoding="utf-8")).get("name")
    except (OSError, ValueError):
        name = None
    return finish(f"READ_DONE name={name}" if name else "STOP_READ", 0 if name else 1)


if __name__ == "__main__":
    sys.exit(main())
