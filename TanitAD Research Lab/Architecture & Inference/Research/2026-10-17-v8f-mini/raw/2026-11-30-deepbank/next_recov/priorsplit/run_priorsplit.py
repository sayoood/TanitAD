"""run_priorsplit.py -- the unattended full run of PREREG_PRIORSPLIT (H-ST-PRIORSPLIT-1).  CPU only.
  0. WAIT (poll every 60 s, by this script, cap 24 h) until next_recov/dose/run_dose.rc exists: the D1 read's CPU steps must be finished (the prereg: it must not compete with them for memory).
  1. gate: free commit >= 8 GiB (poll every 60 s, cap 24 h), checked again before each re-roll.
  2. verify the prereg sha256 and the T6 checkpoint sha256 (CKPT_SHA256.txt).
  3. re-roll T6_s0 and T6_s1 aged (priorsplit_roll.py: the banked argv, a read-only hook, no edit of any tree or pinned tool) -> rerun/T6_s<k>.
  4. priorsplit.read(): the split, G with its bootstrap, controls C1-C5 and the beside blocks -> RESULT_PRIORSPLIT.json.
  5. delete the re-roll scratch (rerun/, re-creatable from the banked checkpoint and argv) by literal path; path and size logged to DELETIONS.log here.
Records: RESULT_PRIORSPLIT.json, PRIORSPLIT.done (one line, also on failure), run_priorsplit.rc (written by run_priorsplit.cmd: 0 = read, 2 = a control failed -> name BLOCKED, 1 = the run failed).
usage: python -I run_priorsplit.py [--poll-s 60] [--cap-s 86400] [--gib 8.0] [--dose-rc PATH]"""
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
import priorsplit as PS  # noqa: E402
import priorsplit_roll as RL  # noqa: E402

DOSE_RC = PS.NR + "/dose/run_dose.rc"
RERUN = HERE + "/rerun"
DELLOG = HERE + "/DELETIONS.log"


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def wait_file(path, poll_s=60.0, cap_s=86400.0, sleep=time.sleep, now=time.time):
    """True once `path` exists; False when the cap is reached first.  Polling is done here, by script."""
    t = now()
    while not os.path.exists(path):
        if now() - t >= cap_s:
            return False
        sleep(poll_s)
    return True


def wait_commit(floor=8.0, poll_s=60.0, cap_s=86400.0, free=None, sleep=time.sleep, now=time.time):
    """free commit (GiB) once it is >= floor; None when the cap is reached first"""
    free = free or PS.SP.free_gib
    t = now()
    while True:
        g = free()
        if g >= floor:
            return g
        if now() - t >= cap_s:
            return None
        sleep(poll_s)


def dir_size(path):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def delete_scratch(path):
    """delete the re-roll scratch folder by its literal absolute path; log path and size"""
    assert path == RERUN and os.path.isabs(path), path
    if not os.path.isdir(path):
        return None
    assert not os.path.islink(path)
    n = dir_size(path)
    shutil.rmtree(path)
    with open(DELLOG, "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{utc()} DELETE {path} {n} bytes (priorsplit re-roll scratch, re-creatable: banked checkpoint + argv)\n")
    return n


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--poll-s", type=float, default=60.0)
    ap.add_argument("--cap-s", type=float, default=86400.0)
    ap.add_argument("--gib", type=float, default=8.0)
    ap.add_argument("--dose-rc", default=DOSE_RC)
    a = ap.parse_args(argv)
    t0 = time.time()
    done = HERE + "/PRIORSPLIT.done"
    assert not os.path.exists(done), f"{done} exists: a previous run finished; move it aside first"
    rec = {"start_utc": utc(), "steps": []}
    try:
        if not wait_file(a.dose_rc, a.poll_s, a.cap_s):
            raise TimeoutError(f"{a.dose_rc} did not appear within {a.cap_s} s")
        rec["steps"].append({"dose_rc_seen_utc": utc()})
        dirs = {}
        for k in (0, 1):
            g = wait_commit(a.gib, a.poll_s, a.cap_s)
            if g is None:
                raise TimeoutError(f"free commit stayed below {a.gib} GiB")
            rec["steps"].append({"gate_gib": round(g, 2), "seed": k, "utc": utc()})
            d = f"{RERUN}/T6_s{k}"
            if not os.path.isfile(d + "/ps_extra.npz"):
                rc, w = RL.launch(f"T6_s{k}", d, 0)
                rec["steps"].append({"reroll": f"T6_s{k}", "rc": rc, "wall_s": w})
                if rc != 0:
                    raise RuntimeError(f"re-roll T6_s{k} rc {rc}")
            n = len([f for f in os.listdir(f"{d}/dump_I10T6_{PS.SP.FORM['aged']}_s{k}_m10_causal_heads") if f.endswith(".npz")])
            if n != 141:
                raise RuntimeError(f"re-roll T6_s{k}: {n} dump files, expected 141")
            dirs[k] = d
        res = PS.read(rerun_dirs=dirs, with_beside=True, t0=t0)
        res["rerun"]["steps"] = rec["steps"]
        res["rerun"]["scratch_deleted_bytes"] = None
        out = HERE + "/RESULT_PRIORSPLIT.json"
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=1)
        res["rerun"]["scratch_deleted_bytes"] = sum(delete_scratch(d) or 0 for d in [RERUN])
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=1)
        line = f"{utc()} DONE name={res['name']} controls_all_pass={res['controls_all_pass']} G={res['G']['value']:.6f} ci={res['G']['ci95']} wall_s={res['wall_s']}"
        rc = 0 if res["controls_all_pass"] else 2
    except Exception as e:  # noqa: BLE001
        line = f"{utc()} FAILED {e!r}"
        rc = 1
    with open(done, "w", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")
    print(line, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
