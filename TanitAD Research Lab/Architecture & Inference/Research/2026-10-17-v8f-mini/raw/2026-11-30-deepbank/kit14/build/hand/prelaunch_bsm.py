#!/usr/bin/env python3
"""prelaunch_bsm.py (HAND-WRITTEN, kit14) -- the step between the gated checks driver and the chain. Run by the MM (or detached through run_prelaunch_bsm.cmd) AFTER run_kit14_checks.py read ALL GREEN. It reads, and launches
only when every one holds:
  1. kit14/checks.state: every step of run_kit14_checks.STEPS reads rc 0 and ok true, and kit14/run_kit14_checks.rc reads exactly `RC 0`;
  2. the PI-go record next_recov/bsm/records/PI_GO_BSM.json is valid (run_bsm_chain.go_problems(): arms, W 1.0, windows swap, code own, the prereg path and its sha256);
  3. the prereg is frozen: next_recov/l2/PREREG_L2_BSM.md == its .sha256 (bsm_records_gate.prereg_problems());
  4. next_recov/bsm/PREREG_BSM_LANDED.txt exists (the MM's marker that the pre-registration is in git; skipped with --no-landed-marker);
  5. nothing of a previous attempt: no C:/Users/Admin/deepbank/bsm_chain.rc, no C:/Users/Admin/lever3/runs/BSM_s0 or BSM_s1 folder (the chain's argv_render step creates them; a relaunch over them is the MM's decision).
Then it starts run_bsm_chain.cmd through launch_wmi.py (the chain waits for free commit by itself: 15 GiB on 3 polls before a training step). With --dry it prints every verdict and launches nothing. This script never writes a go record, a token or a run folder.
usage: prelaunch_bsm.py [--dry] [--no-landed-marker]"""
import importlib.util, json, os, subprocess, sys, time

sys.dont_write_bytecode = True
K = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, K)
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
D = "F:/TanitAD-scratch/rollhist/deepbank"
LANDED = D + "/next_recov/bsm/PREREG_BSM_LANDED.txt"
CHAIN_RC = "C:/Users/Admin/deepbank/bsm_chain.rc"
RUNS = ("C:/Users/Admin/lever3/runs/BSM_s0", "C:/Users/Admin/lever3/runs/BSM_s1")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def say(s):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), s, flush=True)


def problems(no_landed=False):
    bad = []
    drv = _load("kit14_checks_driver", K + "/run_kit14_checks.py")
    st = json.load(open(K + "/checks.state", encoding="utf-8")) if os.path.isfile(K + "/checks.state") else {}
    for name, _ in drv.STEPS:
        if not (st.get(name, {}).get("rc") == 0 and st.get(name, {}).get("ok") is True):
            bad.append(f"checks.state: step {name} does not read rc 0 / ok")
    rc = open(K + "/run_kit14_checks.rc", encoding="utf-8", errors="replace").read().strip() if os.path.isfile(K + "/run_kit14_checks.rc") else ""
    if rc != "RC 0":
        bad.append(f"run_kit14_checks.rc reads {rc!r}, expected 'RC 0'")
    ch = _load("run_bsm_chain_pre", K + "/run_bsm_chain.py")
    bad += [f"go record: {x}" for x in ch.go_problems()]
    rg = _load("bsm_records_gate_pre", K + "/bsm_records_gate.py")
    bad += [f"prereg: {x}" for x in rg.prereg_problems()]
    if not no_landed and not os.path.isfile(LANDED):
        bad.append(f"no {LANDED}: the pre-registration must be in git before the chain")
    if os.path.isfile(CHAIN_RC):
        bad.append(f"{CHAIN_RC} exists: a chain attempt has already finished")
    bad += [f"{p} exists: a previous attempt" for p in RUNS if os.path.isdir(p)]
    return bad


def main():
    bad = problems("--no-landed-marker" in sys.argv)
    for b in bad:
        say("PROBLEM " + b)
    if bad:
        say("ZZ BSM-PRE STOP ZZ")
        return 1
    if "--dry" in sys.argv:
        say("ZZ BSM-PRE DRY OK (nothing launched) ZZ")
        return 0
    r = subprocess.run([PY, "-I", K + "/launch_wmi.py", K + "/run_bsm_chain.cmd"], capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
    say(f"chain launch rc {r.returncode} {r.stdout.strip()[-120:]}")
    say("ZZ BSM-PRE " + ("CHAIN_LAUNCHED" if r.returncode == 0 else "STOP launch") + " ZZ")
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
