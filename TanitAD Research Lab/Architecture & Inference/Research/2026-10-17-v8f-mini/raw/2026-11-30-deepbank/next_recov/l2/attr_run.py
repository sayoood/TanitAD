"""attr_run.py -- PREREG_L2_ATTR.md chain, unattended, CPU: wait for PRIORSPLIT's rc (the two must not share the box's memory), then
  1. a 3-clip smoke of attr_replay.py on T6_s0 and its check (shapes, finite, smoke feat equal to the banked REPR feat, max abs diff <= 1e-3); a failed check stops here;
  2. the full dumps T6_s0, T6_s1 (memory-gated as repr_run.py: two readings 60 s apart >= 12.0 GiB, kill below 1.0 GiB, 6 tries 600 s apart);
  3. attr_probe.py -> RESULT_L2_ATTR.json.
Heavy outputs on C: (C:/Users/Admin/deepbank/l2_c), records ATTR_T6_s*.npz there too. Records: l2/ATTR_SEQ.json; rc file by attr_run.cmd."""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = os.path.dirname(HERE)
sys.path.insert(0, NR + "/repr")
from memfree import free_gib  # noqa: E402

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
CW = "C:/Users/Admin/deepbank/l2_c"
PS_RC = NR + "/priorsplit/run_priorsplit.rc"
STAGE = "F:/TanitAD-scratch/rollhist/deepbank/read/work/stage"
ARGV = {"T6_s0": STAGE + "/I10T6_RR50E1P30_s0/argv.txt", "T6_s1": STAGE + "/I10T6_RR50E1P30_s1/argv.txt"}
BANKED = {"T6_s0": NR + "/repr/REPR_T6_s0.npz", "T6_s1": NR + "/repr/REPR_T6_s1.npz"}
N_WIN, TRIES, COOL = 1271, 6, 600
REC = {"start_utc": None, "steps": []}
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def say(m):
    print(now(), m, flush=True)


def dump():
    json.dump(REC, open(HERE + "/ATTR_SEQ.json", "w", encoding="utf-8"), indent=1)


def n_rec(p):
    try:
        return len(np.load(p)["ci"])
    except Exception:  # noqa: BLE001
        return 0


def replay(label, argv, rec, out, floor, maxw=0):
    for attempt in range(1, TRIES + 1):
        if not maxw and n_rec(rec) == N_WIN:
            return {"label": label, "skipped": "record complete"}
        waited = 0
        while True:
            a = free_gib()
            time.sleep(60)
            b = free_gib()
            if min(a, b) >= floor:
                break
            waited += 60
        say(f"{label} attempt {attempt}: start (free {a:.2f}/{b:.2f} GiB, waited {waited} s)")
        log = open(f"{CW}/replay_{label}.log", "a", encoding="utf-8")
        cmd = [PY, "-I", HERE + "/attr_replay.py", argv, out, rec] + (["--max-windows", str(maxw)] if maxw else [])
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=ENV, creationflags=0x08000000)
        killed, low = False, 99.0
        while p.poll() is None:
            f = free_gib()
            low = min(low, f)
            if f < 1.0:
                p.kill()
                killed = True
                break
            time.sleep(2)
        rc = p.wait()
        log.close()
        n = n_rec(rec)
        st = {"label": label, "attempt": attempt, "rc": rc, "killed": killed, "min_free_gib": round(low, 2), "n": n, "wall_s": round(time.time() - t0, 1)}
        say(json.dumps(st))
        if maxw and rc == 0:
            return st
        if n == N_WIN:
            return st
        if not killed:
            st["fail"] = True
            return st
        time.sleep(COOL)
    return {"label": label, "fail": True, "stopped_by_memory": TRIES}


def smoke_check(rec):
    z = np.load(rec)
    bk = np.load(BANKED["T6_s0"])
    key = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(bk["ci"], bk["t0"]))}
    idx = [key.get((int(c), int(t))) for c, t in zip(z["ci"], z["t0"])]
    ok_keys = all(i is not None for i in idx) and len(idx) > 0
    d = float(np.abs(z["feat"] - bk["feat"][[i for i in idx if i is not None]]).max()) if ok_keys else None
    res = {"n": int(len(z["ci"])), "cond_shape": list(z["cond"].shape), "scm_shape": list(z["scm"].shape),
           "finite": bool(np.isfinite(z["cond"]).all() and np.isfinite(z["scm"]).all() and np.isfinite(z["feat"]).all()),
           "keys_in_banked": bool(ok_keys), "feat_max_abs_diff_vs_banked": d}
    res["pass"] = bool(res["n"] > 0 and z["cond"].ndim == 3 and z["cond"].shape[1] == 6 and z["scm"].shape == (res["n"], z["cond"].shape[2])
                       and res["finite"] and ok_keys and d is not None and d <= 1e-3)
    return res


def main():
    os.makedirs(CW, exist_ok=True)
    REC["start_utc"] = now()
    dump()
    t0 = time.time()
    say(f"waiting for {PS_RC}")
    while not os.path.isfile(PS_RC):
        if time.time() - t0 > 172800:
            REC["status"] = "STOP_WAIT_PRIORSPLIT"
            dump()
            return 3
        time.sleep(60)
    REC["priorsplit_rc"] = open(PS_RC, encoding="utf-8", errors="replace").read().strip()
    srec = CW + "/ATTR_T6_s0_smoke.npz"
    st = replay("smoke_T6_s0", ARGV["T6_s0"], srec, CW + "/out_smoke", 10.0, maxw=3)
    REC["steps"].append(st)
    if st.get("fail") or st.get("rc") != 0:
        REC["status"] = "STOP_SMOKE_RUN"
        dump()
        return 4
    sc = smoke_check(srec)
    REC["steps"].append({"smoke_check": sc})
    dump()
    if not sc["pass"]:
        REC["status"] = "STOP_SMOKE_CHECK"
        dump()
        return 5
    for lab in ("T6_s0", "T6_s1"):
        st = replay(lab, ARGV[lab], f"{CW}/ATTR_{lab}.npz", f"{CW}/out_{lab}", 12.0)
        REC["steps"].append(st)
        dump()
        if st.get("fail"):
            REC["status"] = f"STOP_REPLAY {lab}"
            dump()
            return 6
    log = open(HERE + "/attr_probe_run.log", "a", encoding="utf-8")
    rc = subprocess.run([PY, "-I", HERE + "/attr_probe.py"], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=ENV, cwd=HERE).returncode
    log.close()
    REC["steps"].append({"step": "attr_probe", "rc": rc})
    REC["status"] = "ATTR_DONE" if rc == 0 else f"STOP_PROBE rc {rc}"
    dump()
    return 0 if rc == 0 else 7


if __name__ == "__main__":
    sys.exit(main())
