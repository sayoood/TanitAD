#!/usr/bin/env python3
"""t7_arm_run.py TAG -- train ONE recov_v1 arm (T7_s0 | T7_s1) on the dev-box GPU, only through a PASS gate token. Port of db_arm_run.py.
Refuses (rc 2, nothing started, no lock taken) unless: (1) runs/TAG/argv.json passes t7_argv.verify_one (the T6 pair + exactly the three allowed differences); (2) runs/TAG/gate/gate_gatetok.json exists
(never hand-written; minted by `t7_chk.py mint TAG`); (3) the checker's `run` (via t7_chk.py run) verifies that token against this exact argv, commit string, data (incl. the label cache's sha256), tree, trainer, checker,
template and pair, and only then starts the trainer. Waits for the shared dev-box GPU lock (lever 3's l3_gpulock.py, polled as FASTLOCK_POLL_S via fastlock_run.py), runs under it, releases ONLY if the lock still
names this job and pid. After rc 0 it checks the RUN RECORD (summary.json) and FAILS (rc 4, no ARM_DONE) unless: done, steps 3000, dagger_label_replaced > 0, dagger_n > 0, and eligibility widened
(selfcheck info.dagger.speed_label n_eligible_after > n_eligible, cache read, label recov_v1). A miss is a FAIL, never a pass. Then writes runs/TAG/ARM_DONE."""
import json, os, subprocess, sys, time
sys.dont_write_bytecode = True
KIT7 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, KIT7)
import t7_argv as A
import l3_gpulock as L          # lever 3's kit (on sys.path through db_argv, imported by t7_argv)
ROOT = os.environ.get("L3_ROOT", "C:/Users/Admin/lever3")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
CHECKER = KIT7 + "/dscale10k_check_t7.py"
WAIT_S = int(os.environ.get("L3_LOCK_WAIT_S", "86400"))


def refuse(msg):
    print("ZZ ARM REFUSED ZZ", msg)
    sys.exit(2)


def run_record_problems(tag, root=ROOT):
    """the post-train check of the run record; [] = pass"""
    bad = []
    sp = f"{root}/runs/{tag}/train/summary.json"
    if not os.path.isfile(sp):
        return [f"no run record {sp}"]
    s = json.load(open(sp, encoding="utf-8"))
    if s.get("done") is not True or s.get("steps") != 3000:
        bad.append(f"summary: done {s.get('done')!r}, steps {s.get('steps')!r}, expected True / 3000")
    if not (isinstance(s.get("dagger_label_replaced"), (int, float)) and s["dagger_label_replaced"] > 0):
        bad.append(f"dagger_label_replaced reads {s.get('dagger_label_replaced')!r}: the recovery label never replaced a label (expected > 0)")
    if not (isinstance(s.get("dagger_n"), (int, float)) and s["dagger_n"] > 0):
        bad.append(f"dagger_n reads {s.get('dagger_n')!r}: no swap happened")
    sc = s.get("selfcheck") if isinstance(s.get("selfcheck"), dict) else None
    if sc is None and os.path.isfile(f"{root}/runs/{tag}/train/selfcheck.json"):
        sc = json.load(open(f"{root}/runs/{tag}/train/selfcheck.json", encoding="utf-8"))
    sl = (((sc or {}).get("info") or {}).get("dagger") or {}).get("speed_label") or {}
    ne, na = sl.get("n_eligible"), sl.get("n_eligible_after")
    if not (isinstance(ne, int) and isinstance(na, int) and na > ne):
        bad.append(f"eligibility not widened in the record: n_eligible {ne!r}, n_eligible_after {na!r}")
    if sl.get("label") != "recov_v1":
        bad.append(f"the record's label reads {sl.get('label')!r}, expected 'recov_v1'")
    return bad


def main():
    tag = sys.argv[1]
    if tag not in A.ARMS:
        refuse(f"unknown tag {tag}")
    D = f"{ROOT}/runs/{tag}"
    p = f"{D}/argv.json"
    if not os.path.isfile(p):
        refuse(f"no {p} (t7_argv.py render first)")
    bad = A.verify_one(tag, json.load(open(p))["argv"], ROOT)
    if bad:
        refuse(f"control b4: {bad}")
    tok = f"{D}/gate/gate_gatetok.json"
    if not os.path.isfile(tok):
        refuse(f"no gate token {tok} (mint: t7_chk.py mint {tag}; never by hand)")
    if not os.path.isfile(CHECKER):
        refuse(f"gate checker {CHECKER} is missing")
    if os.path.isfile(f"{D}/ARM_DONE"):
        print("ARM_DONE exists; skipped")
        return 0
    job = f"t7_{tag}"
    if not L.take(job, WAIT_S):
        refuse(f"GPU lock not obtained within {WAIT_S} s: {L.holder()}")
    rc = 1
    try:
        os.makedirs(f"{D}/train", exist_ok=True)
        e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_XET="1")
        e.pop("CUDA_VISIBLE_DEVICES", None)
        with open(f"{D}/train.log", "a", encoding="utf-8") as fh:
            rc = subprocess.run([PY, KIT7 + "/t7_chk.py", "run", tag, "--root", ROOT], env=e, stdout=fh, stderr=subprocess.STDOUT).returncode
    finally:
        L.release(job)
    if rc != 0:
        print(f"ZZ ARM {tag} FAIL ZZ rc={rc}" + (" (token refused)" if rc == 2 else ""))
        return rc
    bad = run_record_problems(tag)
    if bad:
        print(f"ZZ ARM {tag} FAIL ZZ run record: {bad}")
        open(f"{D}/RUN_RECORD_FAIL.txt", "w").write("\n".join(bad) + "\n")
        return 4
    open(f"{D}/ARM_DONE", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")
    print(f"ZZ ARM {tag} DONE ZZ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
