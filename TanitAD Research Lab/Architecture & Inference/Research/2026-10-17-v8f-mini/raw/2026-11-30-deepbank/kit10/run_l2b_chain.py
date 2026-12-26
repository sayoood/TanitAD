"""run_l2b_chain.py -- the along-head (L2B) chain on the dev box (PREREG_L2_B + AM1: L2B_s0 then L2B_s1, 3,000 steps each, T6_sK's argv with --out and the appended --along-head on only). Port of kil2b/run_l2b_chain.py.
REFUSES TO START (rc 3, nothing created, nothing run, no lock taken) unless kit10/records/PI_GO_L2B.json exists and is valid. That record is written ONLY by the Master Mind after the PI's GPU go; no kit tool writes it.
Steps (each writes C:/Users/Admin/deepbank/done_l2b/<step>.done; a relaunch skips finished steps; the chain stops at the first failure and writes l2b_chain.rc):
  1  tree_identity       l2b_tree.py: patch_l2b --check PASS, tree_l2b == tree_recov blob by blob except the 3 patched files, the manifest sha256 (records/TREE_OK_L2B.json)
  2  argv_render, argv_verify   runs/L2B_sK/argv.json = T6_sK's argv of record with exactly --out and `--along-head on` appended (l2b_argv.py), verified (any other differing token = refuse)
  3  test_l2b_gate, t7/t8/t9_gate_on_l2b_checker, l2b_mutants   whole-file tests, the T7 / T8 / T9 gate tests run against the L2B checker (their behaviour unchanged), the L2B mutants (all must go RED)
  4  records_gate       G-SUITE / G-EVAL / G-CKPT records (kit10/records/*_l2b.json): waits for them (<= 12 h), REFUSES if any is missing, not pass, or names another tree manifest
  5  smoke_L2B_sK        GPU under the shared lock (fastlock_run.py, poll 0.05 s): the trainer's own selfcheck on the L2B argv with tree_l2b (l2b_sc.py): PASS needs rc 0 and the along_head_probe numbers (PREREG C2)
  6  dry_L2B_sK, mint_L2B_sK   DRY mint (CPU, --no-merge-record into a /dry_ gate dir; every required check but C-MERGE / C-MD5 must pass), then the real mint
  7  train_L2B_s0, train_L2B_s1   l2b_arm_run.py through fastlock_run.py (memory gate 8 GiB), each followed by the run-record check (PREREG C3); ARM_DONE at C:/Users/Admin/lever3/runs/L2B_sK/ARM_DONE
  8  cleanup             deletes this chain's own pytest basetemps / mutant copies by literal path, logged in deepbank/DELETIONS.log
Every heavy step first waits for free commit (two readings 60 s apart) and a host MemoryError retries after 600 s (at most 6 times). A CUDA out-of-memory is not retried."""
import ctypes, datetime, json, os, shutil, subprocess, sys, time

sys.dont_write_bytecode = True
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
KIT10 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT9 = "F:/TanitAD-scratch/rollhist/deepbank/kit9"
KIT7 = "F:/TanitAD-scratch/rollhist/deepbank/kit7"
TREE_L2B = "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b"
KIT8 = "F:/TanitAD-scratch/rollhist/deepbank/kit8"
KIT3 = "F:/TanitAD-scratch/rollhist/deepbank/kit3"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
R = "C:/Users/Admin/deepbank"
L3 = "C:/Users/Admin/lever3"
DONE = R + "/done_l2b"
LOGS = R + "/l2b_logs"
GO_PATH = KIT10 + "/records/PI_GO_L2B.json"        # written ONLY by the MM after the PI's GPU go
DELETIONS_LOG = "F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log"
OWN_TEMP = (R + "/l2b_test_bt", R + "/l2b_test_bt_t7", R + "/l2b_test_bt_t8", R + "/l2b_test_bt_t9", R + "/l2b_mut_tmp")        # literal paths of this chain's own scratch
ARMS = ("L2B_s0", "L2B_s1")
GO_KEYS = {"record", "arms", "steps", "granted_by", "granted_utc", "written_by", "scope"}


def say(s):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}", flush=True)


def go_problems(path=None):
    """[] iff the PI-go record is valid: exactly the keys, record 'PI_GO_L2B', both arms in order, steps 3000, granted_by 'PI', written_by 'MM', a UTC timestamp in the past. Anything else refuses the chain."""
    path = path or GO_PATH
    if not os.path.isfile(path):
        return [f"no PI-go record {path}: the MM writes it after the PI's GPU go (never a kit tool)"]
    try:
        g = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"PI-go record unreadable: {e}"]
    if not isinstance(g, dict):
        return ["PI-go record is not an object"]
    bad = []
    if set(g) != GO_KEYS:
        bad.append(f"PI-go record keys {sorted(g)} != {sorted(GO_KEYS)}")
    if g.get("record") != "PI_GO_L2B":
        bad.append(f"record reads {g.get('record')!r}, expected 'PI_GO_L2B'")
    if g.get("arms") != list(ARMS):
        bad.append(f"arms read {g.get('arms')!r}, expected {list(ARMS)}")
    if g.get("steps") != 3000 or isinstance(g.get("steps"), bool):
        bad.append(f"steps read {g.get('steps')!r}, expected 3000")
    if g.get("granted_by") != "PI":
        bad.append(f"granted_by reads {g.get('granted_by')!r}, expected 'PI'")
    if g.get("written_by") != "MM":
        bad.append(f"written_by reads {g.get('written_by')!r}, expected 'MM'")
    try:
        t = datetime.datetime.strptime(str(g.get("granted_utc")), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
        if t > datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=5):
            bad.append(f"granted_utc {g.get('granted_utc')} is in the future")
    except ValueError:
        bad.append(f"granted_utc {g.get('granted_utc')!r} is not YYYY-MM-DDTHH:MM:SSZ")
    if not (isinstance(g.get("scope"), str) and g["scope"].strip()):
        bad.append("scope is empty")
    return bad


class _MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_commit_gib():
    m = _MS(); m.l = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def wait_commit(name, need, max_s=24 * 3600):
    t0, prev = time.time(), False
    while True:
        fc = free_commit_gib()
        if fc >= need and prev:
            say(f"{name}: free commit {fc:.1f} GiB (need {need}) after {time.time() - t0:.0f} s of waiting")
            return
        prev = fc >= need
        if time.time() - t0 > max_s:
            raise RuntimeError(f"{name}: free commit {fc:.1f} GiB < {need} for {max_s} s")
        time.sleep(60)


def host_oom(log_path, start=0):
    """True when this attempt's bytes of the log hold a host MemoryError anywhere in the traceback chain (Python can mask it), and no CUDA out-of-memory."""
    try:
        with open(log_path, "rb") as f:
            f.seek(start)
            tail = f.read().decode("utf-8", errors="replace")[-8000:]
    except OSError:
        return False
    lines = [ln.strip() for ln in tail.splitlines()]
    host = any(ln == "MemoryError" or ln.startswith("MemoryError:") or "_ArrayMemoryError" in ln or "Unable to allocate" in ln for ln in lines)
    return host and not any("CUDA out of memory" in ln for ln in lines)


class StepFail(Exception):
    pass


OOM_RETRIES, OOM_COOLDOWN_S = 6, 600
_T0 = {}   # step name -> wall time its (last) attempt started; a check can refuse records older than its own run


def step(name, argv, log_path, need, check=None, gpu=False, extra_env=None, ok_rc=(0,)):
    """ok_rc: the return codes after which `check` decides (default 0 only). The dry mint REFUSES by design (rc 1: no --merge-record, so C-MERGE and C-MD5 cannot pass there), so its step passes
    ok_rc=(0, 1) and lets dry_ok read checks.json (fresh, written by this attempt) to decide."""
    if os.path.isfile(f"{DONE}/{name}.done"):
        say(f"step {name}: done already, skipped")
        return
    env = dict(os.environ)
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update({"PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    env.update(extra_env or {})
    rc = 1
    for attempt in range(OOM_RETRIES + 1):
        wait_commit(name, need)
        say(f"step {name}: {' '.join(argv)}" + (f" (out-of-memory retry {attempt})" if attempt else ""))
        start = os.path.getsize(log_path) if os.path.isfile(log_path) else 0
        _T0[name] = time.time()
        with open(log_path, "a", encoding="utf-8") as fh:
            rc = subprocess.run([PY, "-u"] + argv, env=env, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        if rc != 0 and host_oom(log_path, start) and attempt < OOM_RETRIES:
            say(f"step {name}: rc {rc}, the log ends in a host MemoryError; retry after {OOM_COOLDOWN_S} s")
            time.sleep(OOM_COOLDOWN_S)
            continue
        break
    if rc != 0 and not check:
        ok_rc = (0,)                       # a non-zero rc is accepted only when a check decides
    bad = check() if (check and rc in ok_rc) else None
    if rc not in ok_rc or bad:
        raise StepFail(f"{name} rc={rc} {bad or ''} (log {log_path})")
    open(f"{DONE}/{name}.done", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    say(f"step {name}: rc {rc}" + (" (accepted by its check)" if rc else ""))


def tail_green(log):
    def chk():
        t = open(log, encoding="utf-8", errors="replace").read()[-600:]
        return None if " passed" in t and " failed" not in t and " error" not in t else f"{log} not green: {t[-200:]!r}"
    return chk


def json_pass(path, field="status", want="PASS"):
    def chk():
        if not os.path.isfile(path):
            return f"no {path}"
        d = json.load(open(path, encoding="utf-8"))
        return None if d.get(field) == want else f"{path}: {field} reads {d.get(field)!r}"
    return chk


def _checker():
    import importlib.util
    spec = importlib.util.spec_from_file_location("chk_l2b_chain", KIT10 + "/dscale10k_check_l2b.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, L3KIT)
    spec.loader.exec_module(m)
    return m


def smoke_ok(arm):
    """GPU smoke PASS, rc 0 on the trainer's own selfcheck, and the along_head_probe numbers + levers RECOMPUTED here by the checker from the selfcheck.json the smoke wrote (never from a record's own pass)."""
    def chk():
        e = json_pass(f"{L3}/runs/{arm}/gpu_smoke/GPU_SMOKE.json")()
        if e:
            return e
        p = f"{L3}/runs/{arm}/selfcheck/selfcheck.json"
        if not os.path.isfile(p):
            return f"no selfcheck {p}"
        r = f"{L3}/runs/{arm}/gpu_smoke/result.json"
        if not os.path.isfile(r) or json.load(open(r, encoding="utf-8")).get("rc") != 0:
            return f"{r}: the trainer's selfcheck did not exit 0"
        bad = _checker().l2b_selfcheck_problems(json.load(open(p, encoding="utf-8")))
        return None if not bad else f"selfcheck of {arm}: {bad[:3]}"
    return chk


def plan():
    """the ordered step names (a pure listing, tested in test_l2b_chain_dry.py)"""
    names = ["tree_identity", "argv_render", "argv_verify", "test_l2b_gate", "t7_gate_on_l2b_checker", "t8_gate_on_l2b_checker", "t9_gate_on_l2b_checker", "l2b_mutants", "records_gate"]
    names += [f"smoke_{a}" for a in ARMS] + [f"dry_{a}" for a in ARMS] + [f"mint_{a}" for a in ARMS] + [f"train_{a}" for a in ARMS] + ["cleanup"]
    return names


def dry_ok(gd, arm, t0=None):
    """the dry mint (no C-MERGE) wrote checks.json: every required check passes except C-MERGE and C-MD5 (C-MD5 accepts the union md5 only when C-MERGE passed; both belong to the real mint). checks.json must be
    written by THIS attempt (mtime >= t0, when t0 is given), and C-MERGE / C-MD5 may fail ONLY in their no-merge-record form."""
    p = f"{gd}/checks.json"
    if not os.path.isfile(p):
        return f"no {p}"
    if t0 is not None and os.path.getmtime(p) < t0 - 1.0:
        return f"{p} is older than this attempt (stale record)"
    ck = json.load(open(p, encoding="utf-8"))
    cm, c5 = ck.get("C-MERGE") or {}, ck.get("C-MD5") or {}
    if not cm.get("pass") and cm.get("problems") != ["no --merge-record: C-MERGE not run (pod-side)"]:
        return f"dry mint: C-MERGE failed for another reason: {cm.get('problems')}"
    if not c5.get("pass") and not (c5.get("union_md5") is None and len(c5.get("problems") or []) == 1 and "is not in the accepted set" in c5["problems"][0]
                                   and sorted(c5.get("accepted_roles") or []) == ["corpus", "tenk"]):
        return f"dry mint: C-MD5 failed for another reason: {c5.get('problems')}"
    import importlib.util
    spec = importlib.util.spec_from_file_location("chk_l2b_chain", KIT10 + "/dscale10k_check_l2b.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, L3KIT)
    spec.loader.exec_module(m)
    miss = [c for c in m.required_checks(arm, "B") if c not in ("C-MERGE", "C-MD5") and not (ck.get(c) or {}).get("pass")]
    return None if not miss else f"dry mint: checks not PASS: {miss}"


def cleanup():
    """delete this chain's own scratch by LITERAL path (OWN_TEMP), log each (path, size)"""
    for p in OWN_TEMP:
        assert p.startswith(R + "/l2b_"), p
        if os.path.isdir(p):
            sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(p) for f in fn)
            shutil.rmtree(p, ignore_errors=True)
            with open(DELETIONS_LOG, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {p} {sz} B (run_l2b_chain own pytest basetemps / mutant copies)\n")
            say(f"cleanup: deleted {p} ({sz} B)")


def main():
    bad = go_problems()
    if bad:
        print("ZZ L2B CHAIN REFUSED ZZ", "; ".join(bad), flush=True)
        return 3
    os.makedirs(DONE, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    say("L2B CHAIN start (PI-go record valid)")
    try:
        step("tree_identity", [KIT10 + "/l2b_tree.py"], f"{LOGS}/tree_identity.log", 1.0)
        step("argv_render", [KIT10 + "/l2b_argv.py", "render"], f"{LOGS}/argv_render.log", 0.5)
        step("argv_verify", [KIT10 + "/l2b_argv.py", "verify"], f"{LOGS}/argv_verify.log", 0.5)
        step("test_l2b_gate", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT10 + "/test_l2b_gate.py", "--basetemp=" + R + "/l2b_test_bt"], f"{LOGS}/test_l2b_gate.log", 3.0,
             check=tail_green(f"{LOGS}/test_l2b_gate.log"))
        step("t7_gate_on_l2b_checker", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT7 + "/test_t7_gate.py", "--basetemp=" + R + "/l2b_test_bt_t7"], f"{LOGS}/t7_gate_on_l2b_checker.log", 3.0,
             check=tail_green(f"{LOGS}/t7_gate_on_l2b_checker.log"), extra_env={"T7_CHECKER_PATH": KIT10 + "/dscale10k_check_l2b.py"})
        step("t8_gate_on_l2b_checker", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT8 + "/test_t8_gate.py", "--basetemp=" + R + "/l2b_test_bt_t8"], f"{LOGS}/t8_gate_on_l2b_checker.log", 3.0,
             check=tail_green(f"{LOGS}/t8_gate_on_l2b_checker.log"), extra_env={"T8_CHECKER_PATH": KIT10 + "/dscale10k_check_l2b.py"})
        step("t9_gate_on_l2b_checker", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT9 + "/test_t9_gate.py", "--basetemp=" + R + "/l2b_test_bt_t9"], f"{LOGS}/t9_gate_on_l2b_checker.log", 3.0,
             check=tail_green(f"{LOGS}/t9_gate_on_l2b_checker.log"), extra_env={"T9_CHECKER_PATH": KIT10 + "/dscale10k_check_l2b.py"})
        step("l2b_mutants", [KIT10 + "/run_l2b_mutants.py"], f"{LOGS}/l2b_mutants.log", 3.0,
             check=lambda: None if "ALL RED" in open(f"{KIT10}/MUTANTS_RESULT_L2B.txt", encoding="utf-8").read() else "L2B mutants not all RED")
        step("records_gate", [KIT10 + "/l2b_records_gate.py", "--wait-s", "43200"], f"{LOGS}/records_gate.log", 1.0)        # G-SUITE / G-EVAL / G-CKPT: wait, then refuse on a missing / not-pass / other-manifest record
        bad = go_problems()                                                           # re-read before the first GPU step
        if bad:
            raise StepFail(f"PI-go record no longer valid before the GPU steps: {bad}")
        for arm in ARMS:
            step(f"smoke_{arm}", [KIT3 + "/fastlock_run.py", KIT10 + "/l2b_gpu_smoke.py", f"{L3}/runs/{arm}/argv.json", "--sc-dir", f"{L3}/runs/{arm}/selfcheck", "--arm", arm,
                                  "--out", f"{L3}/runs/{arm}/gpu_smoke", "--job", f"l2b-smoke-{arm}", "--wait", "43200"], f"{LOGS}/smoke_{arm}.log", 8.0, gpu=True,
                 extra_env={"FASTLOCK_POLL_S": "0.05", "RH_TREE": TREE_L2B, "PYTHONPATH": ";".join([TREE_L2B + "/stack", TREE_L2B + "/stack/scripts", TREE_L2B, L3KIT])}, check=smoke_ok(arm))
        for arm in ARMS:
            gd = f"{L3}/runs/{arm}/gate/dry_check"
            step(f"dry_{arm}", [KIT10 + "/l2b_chk.py", "mint", arm, "--no-merge-record", "--dry-gate-dir", gd], f"{LOGS}/dry_{arm}.log", 6.0,
                 check=lambda gd=gd, arm=arm: dry_ok(gd, arm, _T0.get(f"dry_{arm}")), ok_rc=(0, 1))
        for arm in ARMS:
            tok = f"{L3}/runs/{arm}/gate/gate_gatetok.json"
            step(f"mint_{arm}", [KIT10 + "/l2b_chk.py", "mint", arm], f"{L3}/runs/{arm}/gate_mint.log", 10.0, check=lambda tok=tok: None if os.path.isfile(tok) else f"no token at {tok}")
        for arm in ARMS:
            if go_problems():
                raise StepFail("PI-go record no longer valid before training")
            step(f"train_{arm}", [KIT3 + "/fastlock_run.py", KIT10 + "/l2b_arm_run.py", arm], f"{L3}/runs/{arm}/train_chain.log", 8.0, gpu=True, extra_env={"FASTLOCK_POLL_S": "0.05"},
                 check=lambda arm=arm: None if os.path.isfile(f"{L3}/runs/{arm}/ARM_DONE") else f"no ARM_DONE for {arm}")
        cleanup()
        open(f"{DONE}/cleanup.done", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    except Exception as e:  # noqa: BLE001
        say(f"ZZ L2B CHAIN FAIL ZZ {e}")
        return 1
    say("ZZ L2B CHAIN DONE ZZ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
