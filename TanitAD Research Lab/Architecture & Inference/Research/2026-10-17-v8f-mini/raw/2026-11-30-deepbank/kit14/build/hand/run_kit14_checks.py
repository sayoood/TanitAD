#!/usr/bin/env python3
"""run_kit14_checks.py -- the GATED driver of kit14's CPU checks (HAND-WRITTEN; PREREG_L2_BSM). It waits until free commit is >= 8.0 GiB on 3 polls 120 s apart (cap 24 h), then runs every CPU check that needs no GPU, in this order,
STOPPING AT THE FIRST FAILURE:
  tree_check        bsm_tree.py: tree_bsm == tree_bs blob by blob except the patched trainer and the new test (writes records/TREE_OK_BSM.json)
  argv_selftest     bsm_argv.py selftest (BS_sK + the code flag; refusals) ; argv_trial_render / argv_trial_verify: the trial render of both arms into records/arms (the run folders are NEVER touched)
  compile           py_compile of every kit file
  gate_tests        test_bsm_gate.py as a whole file (pytest)         chain_dry   test_bsm_chain_dry.py            chain_dry_mutants   test_bsm_chain_dry.py --mutants          asup_tests   test_bsm_asup_probe.py (pytest)
  g_eval / g_ckpt   bsm_records.py eval | ckptproc | resume | assemble on tree_bsm with the BSM argv (records/eval.json, ckptproc.json, resume.json, geval_bsm.json, gckpt_bsm.json)
  g_suite_run       bsm_suite.py run (the full suite on tree_bsm, out F:/.../deepbank/bsm_suite/new, temp on C:)        g_suite_compare   bsm_suite.py compare (against tree_bs's OWN result F:/.../deepbank/bs_suite/new) -> records/gsuite_bsm.json
  dry_plumbing      dry_mint_plumbing_bsm.py green, then mutants clean (the checker's real mint path on a synthetic selfcheck; no token is written)
  gate_tests_again  test_bsm_gate.py again, now with the records on disk
  mutants           run_bsm_mutants.py (the kit's mutant set + one or more per change; every mutant RED, control green) -> MUTANTS_RESULT_BSM.txt
  records_gate      bsm_records_gate.py in DRY form: it refuses on a missing record; with the MM's go record it also compares W / K / code with the rendered argv (records/arms) and the prereg sha256 (reads only; writes nothing)
Every step is resumable: a step whose state reads rc 0 is skipped on a relaunch (--fresh clears the state). Writes kit14/checks.out (the log), kit14/checks.state (JSON: step -> rc, seconds, UTC), kit14/run_kit14_checks.rc (the .cmd, exactly `RC <n>`).
NOTHING here starts a smoke, a mint, a token, a training or the chain, and no BSM run folder is created (the argv trial render goes to records/arms). CPU only (CUDA_VISIBLE_DEVICES=-1). Own temp (pytest basetemps) is deleted at the end
by literal path under C:/Users/Admin/deepbank/bsm_*, logged in DELETIONS.log.
usage: run_kit14_checks.py [--list] [--fresh] [--only NAME,NAME] [--no-wait]   (--list prints the steps and checks that every script exists; it runs nothing)"""
import ctypes, json, os, shutil, subprocess, sys, time

sys.dont_write_bytecode = True
K = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
R = "C:/Users/Admin/deepbank"
OUT, STATE, RCF = K + "/checks.out", K + "/checks.state", K + "/run_kit14_checks.rc"
DELLOG = "F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log"
NEED_GIB, POLLS, POLL_S, CAP_S = 8.0, 3, 120, 24 * 3600
BT = {n: f"{R}/bsm_chk_bt_{n}" for n in ("gate1", "gate2", "asup")}                    # this driver's own pytest basetemps (literal paths)
ARMS_DIR = K + "/records/arms"
ENV_ADD = {"CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "BSM_W": "1.0", "BSM_K": "swap", "HF_HUB_DISABLE_XET": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}
COMPILE_CODE = ("import ast, glob, sys\nfs = sorted(glob.glob(sys.argv[1] + '/*.py'))\nbad = []\nfor f in fs:\n    try:\n        ast.parse(open(f, encoding='utf-8').read(), f)\n    except SyntaxError as e:\n        bad.append((f, str(e)))\n\n\nprint('ZZ COMPILE', 'OK' if not bad else bad, len(fs))\nsys.exit(1 if bad else 0)\n")      # a syntax check that writes no .pyc
STEPS = [
    ("tree_check", ["-I", K + "/bsm_tree.py"]),
    ("argv_selftest", ["-I", K + "/bsm_argv.py", "selftest"]),
    ("argv_trial_render", ["-I", K + "/bsm_argv.py", "render", "--out-dir", ARMS_DIR]),
    ("argv_trial_verify", ["-I", K + "/bsm_argv.py", "verify", "--out-dir", ARMS_DIR]),
    ("compile", ["-I", "-c", COMPILE_CODE, K]),
    ("gate_tests", ["-m", "pytest", "-q", "-p", "no:cacheprovider", K + "/test_bsm_gate.py", f"--basetemp={BT['gate1']}"]),
    ("chain_dry", ["-I", K + "/test_bsm_chain_dry.py"]),
    ("chain_dry_mutants", ["-I", K + "/test_bsm_chain_dry.py", "--mutants"]),
    ("asup_tests", ["-m", "pytest", "-q", "-p", "no:cacheprovider", K + "/test_bsm_asup_probe.py", f"--basetemp={BT['asup']}"]),
    ("g_eval", ["-I", K + "/bsm_records.py", "eval"]),
    ("g_ckpt", ["-I", K + "/bsm_records.py", "ckptproc"]),
    ("g_resume", ["-I", K + "/bsm_records.py", "resume"]),
    ("g_assemble", ["-I", K + "/bsm_records.py", "assemble"]),
    ("g_suite_run", ["-I", K + "/bsm_suite.py", "run", "--workers", "3"]),
    ("g_suite_compare", ["-I", K + "/bsm_suite.py", "compare"]),
    ("dry_plumbing_green", ["-I", K + "/dry_mint_plumbing_bsm.py", "green"]),
    ("dry_plumbing_mutants", ["-I", K + "/dry_mint_plumbing_bsm.py", "mutants", "clean"]),
    ("gate_tests_again", ["-m", "pytest", "-q", "-p", "no:cacheprovider", K + "/test_bsm_gate.py", f"--basetemp={BT['gate2']}"]),
    ("mutants", ["-I", K + "/run_bsm_mutants.py"]),
    ("records_gate", ["-I", K + "/bsm_records_gate.py"]),
]
PASS_LINE = {"compile": "ZZ COMPILE OK", "tree_check": "ZZ BSM TREE OK", "argv_selftest": "ZZ BSM ARGV SELFTEST PASS", "argv_trial_verify": "ZZ BSM ARGV PASS", "chain_dry": "ZZ BSM CHAIN DRY TEST PASS", "chain_dry_mutants": "ZZ BSM CHAIN DRY MUTANTS ALL RED",
             "g_suite_compare": "ZZ BSM GSUITE PASS", "dry_plumbing_green": "ZZ DRY PLUMBING BSM green PASS", "dry_plumbing_mutants": "ZZ DRY PLUMBING BSM mutants PASS", "mutants": "ZZ BSM MUTANTS ALL RED, control green",
             "records_gate": "ZZ BSM RECORDS GATE PASS"}                  # a step also needs its marker line in its own output (an rc 0 without it is a failure: a green exit is not a green result)


class _MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_commit_gib():
    m = _MS()
    m.l = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def say(s):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}"
    print(line, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def wait_commit(label, polls=POLLS):
    """returns after ``polls`` consecutive readings >= NEED_GIB, POLL_S apart (cap 24 h in total; raises after that)"""
    t0, n = time.time(), 0
    while True:
        fc = free_commit_gib()
        n = n + 1 if fc >= NEED_GIB else 0
        if n >= polls:
            say(f"{label}: free commit {fc:.1f} GiB >= {NEED_GIB} on {polls} polls after {time.time() - t0:.0f} s")
            return
        if time.time() - t0 > CAP_S:
            raise RuntimeError(f"{label}: free commit {fc:.1f} GiB < {NEED_GIB} for {CAP_S} s")
        time.sleep(POLL_S)


def load_state():
    return json.load(open(STATE, encoding="utf-8")) if os.path.isfile(STATE) else {}


def save_state(st):
    json.dump(st, open(STATE, "w", encoding="utf-8"), indent=1, sort_keys=True)


def dir_size(p):
    return sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(p) for f in fn)


def cleanup():
    for p in BT.values():
        assert p.startswith(R + "/bsm_"), p
        if os.path.isdir(p):
            sz = dir_size(p)
            shutil.rmtree(p, ignore_errors=True)
            with open(DELLOG, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {p} {sz} B (run_kit14_checks own pytest basetemp)\n")
            say(f"cleanup: deleted {p} ({sz} B)")


def main():
    av = sys.argv[1:]
    if "--list" in av:
        miss = [a for _, argv in STEPS for a in argv if a.startswith(K) and a.endswith(".py") and not os.path.isfile(a)]
        for n, argv in STEPS:
            print(n, " ".join(argv)[:200])
        print("MISSING scripts:", miss or "none")
        return 1 if miss else 0
    if "--fresh" in av and os.path.isfile(STATE):
        os.remove(STATE)
    only = set(av[av.index("--only") + 1].split(",")) if "--only" in av else None
    os.makedirs(R, exist_ok=True)
    st = load_state()
    say("run_kit14_checks start")
    try:
        if "--no-wait" not in av:
            wait_commit("start")
        for name, argv in STEPS:
            if only and name not in only:
                continue
            if st.get(name, {}).get("rc") == 0:
                say(f"{name}: done already (rc 0 at {st[name]['at']}), skipped")
                continue
            if "--no-wait" not in av:
                wait_commit(name, polls=1)
            env = dict(os.environ, **ENV_ADD)
            log = f"{K}/checks_{name}.log"
            say(f"{name}: start")
            t0 = time.time()
            with open(log, "w", encoding="utf-8") as fh:
                rc = subprocess.run([PY, "-u"] + argv, env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=R).returncode
            txt = open(log, encoding="utf-8", errors="replace").read()
            line = PASS_LINE.get(name)
            ok = rc == 0 and (line is None or line in txt)
            if name.startswith(("gate_tests", "asup_tests")):
                tail = txt[-600:]
                ok = ok and " passed" in tail and " failed" not in tail and " error" not in tail
            st[name] = {"rc": rc if ok or rc else 99, "ok": ok, "secs": round(time.time() - t0, 1), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "log": log}
            if not ok:
                st[name]["rc"] = rc or 99
                save_state(st)
                say(f"ZZ KIT14 CHECKS STOP at {name}: rc {rc}, marker {line!r} {'present' if line and line in txt else 'ABSENT'}; tail {txt[-300:]!r} ZZ")
                return 1
            save_state(st)
            say(f"{name}: ok ({st[name]['secs']} s)")
        say("ZZ KIT14 CHECKS ALL GREEN ZZ")
        return 0
    except Exception as e:  # noqa: BLE001
        say(f"ZZ KIT14 CHECKS ERROR ZZ {type(e).__name__}: {e}")
        return 2
    finally:
        cleanup()


if __name__ == "__main__":
    sys.exit(main())
