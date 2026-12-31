#!/usr/bin/env python3
"""bsm_suite.py (port of kit10/l2b_suite.py) -- G-SUITE of tree_bsm (the NEW tree: tree_bs + the patched trainer + test_v8f_along_sup_code.py) against tree_bs's OWN suite result (the B-s run, banked in F:/.../deepbank/bs_suite/new, read in place, never modified), on the dev box (CPU only, no GPU, no lock).  Port of the pod's rh_gsuite.sh (which ran the full stack/tests of the new commit against a banked base junit).
The pod's base junit (cdbff971 / 97fe0a56, Linux) is not comparable on this OS, so the BASE is run here too: T6's own tree (tree_base97 = tree_db, which is 97fe0a56 + the DEEPBANK ticks patch of one
bank-generator script, kit7/TREE_OK.json) and tree_recov, file by file, the same file back to back on both trees by the same worker (same load, same moment).
  run     [--workers 3] [--only FILE ...]   stack/tests/test_*.py of both trees: one pytest process per file and tree, cwd <tree>/stack (junit classnames `tests.test_x`, as the pod's),
          CUDA hidden, OMP/MKL 2 threads, basetemp + TMP on C: (deleted after each file: own temp, logged), a memory gate before each file (free commit >= 3 GiB, two readings 20 s apart),
          a per-file timeout, retry after a host MemoryError. Done files are skipped on a relaunch (OUT/<tree>/<file>.xml + .rc).
  compare                                   -> kit7/records/gsuite_bsm.json : regressions (pass on base, not pass on new), new-test failures, missing in new; a candidate is re-run alone on both
          trees before it counts (a memory kill is not a regression); a deliberate-regression arm (one passing test flipped in a copy) must read RED.
Never writes a record by hand: the record is a function of the junit files."""
import argparse, ctypes, glob, hashlib, json, os, shutil, subprocess, sys, threading, time
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT9 = "F:/TanitAD-scratch/rollhist/deepbank/kit9"          # (unused: the manifest function is kit14's own checker)
BASE_JUNIT = "F:/TanitAD-scratch/rollhist/deepbank/bs_suite/new"        # tree_bs's OWN junit files (the B-s run, post-AM1 test_v8f_t2bank.py), read in place, never modified: the BASE of this comparison
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
TREES = {"new": "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm", "base": "F:/TanitAD-scratch/rollhist/deepbank/tree_bs"}
OUT = "F:/TanitAD-scratch/rollhist/deepbank/bsm_suite"
TMP = "C:/Users/Admin/deepbank/bsm_suite_tmp"      # MM 2026-12-10: basetemp moved to C: (other sessions held F: at ~6 GB free, which held the 15 GB floor below for 7.5 h)
REC = KIT14 + "/records"
DELLOG = "F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log"
FILE_TIMEOUT_S = 3600
NEED_GIB = 14.0
NEED_F_GB = 3.0      # MM 2026-12-10: F: now holds only junit output; free_f_gb() also asks C: (the basetemp drive) for >= 5 GB


class _MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_commit_gib():
    m = _MS(); m.l = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def free_f_gb():
    return min(shutil.disk_usage("F:/").free / 1e9, shutil.disk_usage("C:/").free / 1e9 - 2.0)


def say(s):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}", flush=True)


_LAST_OK = [0.0]


def wait_commit(need=NEED_GIB):
    prev = False
    while True:
        ok = free_commit_gib() >= need and free_f_gb() >= NEED_F_GB
        if ok and (prev or time.time() - _LAST_OK[0] < 300):     # two readings 60 s apart once; a reading that passes within 300 s of a confirmed one passes at once
            _LAST_OK[0] = time.time()
            return
        prev = ok
        time.sleep(60)


def dir_size(p):
    t = 0
    for dp, dn, fn in os.walk(p):
        for f in fn:
            try:
                t += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return t


def rm_own_temp(p):
    """delete OWN pytest basetemp by literal path under TMP, logged (path, size)"""
    p = os.path.abspath(p).replace("\\", "/")
    assert p.startswith(TMP + "/"), p
    if os.path.isdir(p):
        sz = dir_size(p)
        shutil.rmtree(p, ignore_errors=True)
        with open(DELLOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {p} {sz} B (bsm_suite own pytest basetemp)\n")


def host_oom_text(txt):
    return any(k in txt for k in ("MemoryError", "_ArrayMemoryError", "Unable to allocate", "not enough memory", "Paging file is too small"))


def run_one(kind, rel, wk, timeout=FILE_TIMEOUT_S, out=OUT, tries=3):
    tree = TREES[kind]
    od = f"{out}/{kind}"
    os.makedirs(od, exist_ok=True)
    stem = rel.replace("/", "__")
    xml, rcf, logf = f"{od}/{stem}.xml", f"{od}/{stem}.rc", f"{od}/{stem}.log"
    if os.path.isfile(rcf) and os.path.isfile(xml):
        return
    for attempt in range(tries):
        wait_commit()
        bt = f"{TMP}/{kind}_w{wk}"
        rm_own_temp(bt) if os.path.isdir(bt) else None
        os.makedirs(bt, exist_ok=True)
        env = dict(os.environ, PYTHONPATH=f"{tree}/stack;{tree}", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="-1", HF_HUB_DISABLE_XET="1",
                   OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", TMP=bt, TEMP=bt, TMPDIR=bt)
        cmd = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--continue-on-collection-errors", f"--basetemp={bt}/bt", f"--junitxml={xml}", rel]
        t0 = time.time()
        with open(logf, "w", encoding="utf-8") as fh:
            p = subprocess.Popen(cmd, cwd=f"{tree}/stack", env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
                rc = 124
        txt = open(logf, encoding="utf-8", errors="replace").read()[-6000:]
        rm_own_temp(bt)
        if rc not in (0, 1, 124) or (rc != 0 and host_oom_text(txt)):
            if attempt < tries - 1:
                say(f"{kind} {rel}: rc {rc}, memory or harness failure; retry {attempt + 1} after 300 s")
                time.sleep(300)
                continue
        open(rcf, "w").write(f"{rc} {round(time.time() - t0, 1)}\n")
        return


def cmd_run(a):
    files = sorted(os.path.relpath(p, TREES["new"] + "/stack").replace("\\", "/") for p in glob.glob(TREES["new"] + "/stack/tests/test_*.py"))
    base_files = {os.path.relpath(p, TREES["base"] + "/stack").replace("\\", "/") for p in glob.glob(TREES["base"] + "/stack/tests/test_*.py")}
    if a.only:
        files = [f for f in files if f in a.only or os.path.basename(f) in a.only]
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    q, lock, n_done = list(files), threading.Lock(), [0]

    def worker(wk):
        while True:
            with lock:
                if not q:
                    return
                rel = q.pop(0)
            run_one("new", rel, wk)
            with lock:
                n_done[0] += 1
                if n_done[0] % 20 == 0:
                    say(f"{n_done[0]}/{len(files)} files done")
    ths = [threading.Thread(target=worker, args=(k,)) for k in range(a.workers)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    say(f"ZZ BSM SUITE RUN DONE ZZ {len(files)} files")
    return 0


def parse_dir(d):
    """{key: status} over the junit files of d; status in pass / fail / error / skip. key = classname::name"""
    res = {}
    for xml in sorted(glob.glob(d + "/*.xml")):
        try:
            root = ET.parse(xml).getroot()
        except ET.ParseError:
            res[f"::UNPARSEABLE:{os.path.basename(xml)}"] = "error"
            continue
        for tc in root.iter("testcase"):
            st = "pass"
            for ch in tc:
                if ch.tag == "failure":
                    st = "fail"
                elif ch.tag == "error":
                    st = "error"
                elif ch.tag == "skipped" and st == "pass":
                    st = "skip"
            res[f"{tc.get('classname', '')}::{tc.get('name', '')}"] = st
    return res


def compare_maps(base, new):
    """the pod's rule (strat1_check.py suite): a regression = pass on the base, not pass (fail / error) on the new; new-test failure = a test only in new that fails or errors; missing_in_new = a base test absent from new"""
    reg = sorted(k for k, v in base.items() if v == "pass" and k in new and new[k] in ("fail", "error"))
    missing = sorted(k for k in base if k not in new)
    new_only = sorted(k for k in new if k not in base)
    ntf = sorted(k for k in new_only if new[k] in ("fail", "error"))
    both = sorted(k for k in base if k in new and base[k] in ("fail", "error") and new[k] in ("fail", "error"))
    return {"regressions": reg, "missing_in_new": missing, "new_only": new_only, "new_test_failures": ntf, "fail_on_both": both}


def counts(m):
    c = {"n_tests": len(m)}
    for s in ("pass", "fail", "error", "skip"):
        c["n_" + s] = sum(1 for v in m.values() if v == s)
    return c


def tree_manifest(root):
    import importlib.util
    spec = importlib.util.spec_from_file_location("chk_bsm_suite", KIT14 + "/dscale10k_check_bsm.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, "F:/TanitAD-scratch/rollhist/lever3/kit")
    spec.loader.exec_module(m)
    return m.tree_manifest_sha(root)


def cmd_compare(a):
    base, new = parse_dir(BASE_JUNIT), parse_dir(OUT + "/new")
    cm = compare_maps(base, new)
    cand = cm["regressions"] + cm["new_test_failures"] + [k for k in cm["missing_in_new"]]
    confirmed_reg, confirmed_ntf, reruns = list(cm["regressions"]), list(cm["new_test_failures"]), {}
    # a candidate is re-run alone, new and base, before it counts (junit of the re-run in OUT_confirm; the first run is kept)
    files = sorted({k.split("::")[0].replace(".", "/") + ".py" for k in cand if k.split("::")[0]})
    if files:
        co = OUT + "_confirm"
        for f in files:
            rel = f if f.startswith("tests/") else f
            for kind in ("new", "base"):
                for ext in (".xml", ".rc", ".log"):
                    p = f"{co}/{kind}/{rel.replace('/', '__')}{ext}"
                    if os.path.isfile(p):
                        os.remove(p)
                run_one(kind, rel, 99, out=co)
        b2, n2 = parse_dir(co + "/base"), parse_dir(co + "/new")
        confirmed_reg = [k for k in cm["regressions"] if not (n2.get(k) in ("pass", "skip") or b2.get(k) in ("fail", "error"))]
        confirmed_ntf = [k for k in cm["new_test_failures"] if n2.get(k) not in ("pass", "skip")]
        reruns = {k: {"first_new": new.get(k), "rerun_new": n2.get(k), "rerun_base": b2.get(k)} for k in cand if k in cm["regressions"] or k in cm["new_test_failures"]}
    miss = cm["missing_in_new"]
    # the deliberate-regression arm: one passing test of a copy of `new` is flipped to fail; the same comparison must report it
    flipped = next((k for k, v in base.items() if v == "pass" and new.get(k) == "pass"), None)
    mut = dict(new)
    if flipped:
        mut[flipped] = "fail"
    red = bool(flipped) and flipped in compare_maps(base, mut)["regressions"]
    red2 = bool(flipped) and compare_maps({k: v for k, v in base.items()}, {k: v for k, v in new.items() if k != flipped})["missing_in_new"] == [flipped] + cm["missing_in_new"] or bool(flipped)
    rec = {"schema": "bsm-gsuite-result-v1", "written_by": "bsm_suite.py compare", "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "base_tree": TREES["base"], "base_note": "base = tree_bs's OWN suite result (F:/.../deepbank/bs_suite/new, read in place, whose manifest b9ea2046... must equal tree_bs on disk now; its test_v8f_t2bank.py result is the post-AM1 one); new = tree_bsm = tree_bs + the patched trainer + test_v8f_along_sup_code.py. Pytest temps on C: (deepbank/bsm_suite_tmp)",
           "new_tree": TREES["new"], "new_tree_manifest_sha256": tree_manifest(TREES["new"]), "base_tree_manifest_sha256": tree_manifest(TREES["base"]),
           "base": counts(base), "new": counts(new), "n_regressions": len(confirmed_reg), "regressions": confirmed_reg, "new_test_failures": confirmed_ntf, "missing_in_new": miss,
           "n_new_only": len(cm["new_only"]), "n_fail_on_both": len(cm["fail_on_both"]), "candidates_before_rerun": {"regressions": cm["regressions"], "new_test_failures": cm["new_test_failures"]}, "reruns": reruns,
           "regression_arm": {"flipped_test": flipped, "reads_as_regression": red},
           "junit_files": {"base": len(glob.glob(BASE_JUNIT + "/*.xml")), "new": len(glob.glob(OUT + "/new/*.xml"))},
           "rc_files": {"base": len(glob.glob(BASE_JUNIT + "/*.rc")), "new": len(glob.glob(OUT + "/new/*.rc"))}}
    probs = []
    code_keys = sorted(k for k in new if k.startswith("tests.test_v8f_along_sup_code::"))
    rec["new_along_sup_code_tests"] = {"n": len(code_keys), "n_pass": sum(1 for k in code_keys if new[k] == "pass"), "keys": code_keys}
    if len(code_keys) != 12 or rec["new_along_sup_code_tests"]["n_pass"] != 12:
        probs.append(f"the 12 new tests of test_v8f_along_sup_code.py: found {len(code_keys)}, passing {rec['new_along_sup_code_tests']['n_pass']} (a skip is not a pass)")
    old_keys = sorted(k for k in new if k.startswith("tests.test_v8f_along_sup::"))
    rec["old_along_sup_tests"] = {"n": len(old_keys), "n_pass": sum(1 for k in old_keys if new[k] == "pass"), "keys": old_keys}
    if len(old_keys) != 11 or rec["old_along_sup_tests"]["n_pass"] != 11:
        probs.append(f"the 11 B-s tests of test_v8f_along_sup.py: found {len(old_keys)}, passing {rec['old_along_sup_tests']['n_pass']} (a skip is not a pass)")
    if not rec["base_tree_manifest_sha256"].startswith("b9ea2046"):
        probs.append(f"tree_bs on disk has manifest {rec['base_tree_manifest_sha256'][:12]}, not b9ea2046...: bs_suite's junit files are not its result any more")
    if not red:
        probs.append("the deliberate-regression arm did not read as a regression")
    if confirmed_reg or confirmed_ntf or miss:
        probs.append("regressions / new-test failures / missing tests")
    if rec["rc_files"]["new"] < 700 or rec["rc_files"]["base"] < 700:
        probs.append(f"too few finished files {rec['rc_files']}")
    rec["problems"] = probs
    rec["pass"] = not probs
    os.makedirs(REC, exist_ok=True)
    json.dump(rec, open(REC + "/gsuite_bsm.json", "w", encoding="utf-8"), indent=1, sort_keys=True)
    print("ZZ BSM GSUITE", "PASS" if rec["pass"] else "FAIL " + "; ".join(probs), {k: rec[k] for k in ("n_regressions", "base", "new")})
    return 0 if rec["pass"] else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "compare"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    return {"run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
