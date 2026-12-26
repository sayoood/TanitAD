"""run_bs_chain.py -- the B-s chain on the dev box (PREREG_L2_BS: BS_s0 then BS_s1, 3,000 steps each, T9_sK's argv with --out and the appended `--along-head on --w-along-sup W --along-sup-windows K` only). Port of kit11/run_bhd_chain.py.
REFUSES TO START (rc 3, nothing created, nothing run, no lock taken) unless kit12/records/PI_GO_BS.json exists and is valid (it carries W and K) and next_recov/l2/PREREG_L2_BS.md exists with its sha256 equal to PREREG_L2_BS.sha256. The go record is written ONLY by the Master Mind after the PI's GPU go; no kit tool writes it. W and K are exported (env BS_W / BS_K) to every step.
Steps (each writes C:/Users/Admin/deepbank/done_bs/<step>.done; a relaunch skips finished steps; the chain stops at the first failure and writes bs_chain.rc):
  1  tree_identity       bs_tree.py: tree_bs == tree_l2b blob by blob except the patched trainer and test_v8f_along_sup.py, tree_l2b's manifest still c81acc5a..., tree_bs's b9ea2046... (records/TREE_OK_BS.json)
  2  argv_render, argv_verify   runs/BS_sK/argv.json = T9_sK's argv of record with exactly --out and `--along-head on --w-along-sup W --along-sup-windows K` appended (bs_argv.py render --w W --k K), verified (any other differing token = refuse)
  3  test_bs_gate, t7/t8/t9_gate_on_bs_checker, l2b_gate_on_bs_checker, bs_mutants   whole-file tests, the T7 / T8 / T9 (kit11's shimmed copies) / L2B / BHD gate tests run against the BS checker (their behaviour unchanged), the BS mutants (all must go RED)
  4  records_gate       G-SUITE / G-EVAL / G-CKPT records (kit12/records/*_bs.json, read in place) + the prereg sha + the go record's W / K = the rendered argv: waits for the records (<= 12 h), REFUSES if any is missing, not pass, or names another tree manifest than the disk
  5  smoke_BS_sK        GPU under the shared lock (fastlock_run.py, poll 0.05 s): the trainer's own selfcheck on the BS argv with tree_bs (bs_sc.py): PASS needs rc 0, the along_head_probe numbers (C2 / R7), the per-tick label-reach record (C5) and the along_sup_probe (asup_bs.json: the term, the head gradient, the controls, the real-bank label check)
  6  dry_BS_sK, mint_BS_sK   DRY mint (CPU, --no-merge-record into a /dry_ gate dir; every required check but C-MERGE / C-MD5 must pass), then the real mint
  7  train_BS_s0, train_BS_s1   bs_arm_run.py through fastlock_run.py (memory gate 8 GiB), each followed by the run-record check (PREREG C3 + the label share); ARM_DONE at C:/Users/Admin/lever3/runs/BS_sK/ARM_DONE
  8  cleanup             deletes this chain's own pytest basetemps / mutant copies by literal path, logged in deepbank/DELETIONS.log
Every heavy step first waits for free commit (two readings 60 s apart) and a host MemoryError retries after 600 s (at most 6 times). A CUDA out-of-memory is not retried."""
import ctypes, datetime, json, math, os, shutil, subprocess, sys, time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))          # `python -I` drops the script folder
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
KIT12 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
KIT9 = "F:/TanitAD-scratch/rollhist/deepbank/kit9"
KIT10 = "F:/TanitAD-scratch/rollhist/deepbank/kit10"
KIT11 = "F:/TanitAD-scratch/rollhist/deepbank/kit11"          # read only: the shimmed T7 / T8 / T9 gate tests (shim_tests/, shim_tree/ junction) and the BHD gate test
KIT7 = "F:/TanitAD-scratch/rollhist/deepbank/kit7"
TREE_BS = "F:/TanitAD-scratch/rollhist/deepbank/tree_bs"
KIT8 = "F:/TanitAD-scratch/rollhist/deepbank/kit8"
KIT3 = "F:/TanitAD-scratch/rollhist/deepbank/kit3"
L3KIT = "F:/TanitAD-scratch/rollhist/lever3/kit"
R = "C:/Users/Admin/deepbank"
L3 = "C:/Users/Admin/lever3"
DONE = R + "/done_bs"
LOGS = R + "/bs_logs"
GO_PATH = KIT12 + "/records/PI_GO_BS.json"        # written ONLY by the MM after the PI's GPU go
DELETIONS_LOG = "F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log"
OWN_TEMP = (R + "/bs_test_bt", R + "/bs_test_bt_t7", R + "/bs_test_bt_t8", R + "/bs_test_bt_t9", R + "/bs_test_bt_l2b", R + "/bs_test_bt_bhd", R + "/bs_mut_tmp")        # literal paths of this chain's own scratch
ARMS = ("BS_s0", "BS_s1")
GO_KEYS = {"record", "arms", "steps", "w_along_sup", "along_sup_windows", "granted_by", "granted_utc", "written_by", "scope"}


def say(s):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}", flush=True)


def go_problems(path=None):
    """[] iff the PI-go record is valid: exactly the keys, record 'PI_GO_BS', both arms in order, steps 3000, w_along_sup a finite number > 0, along_sup_windows swap|all, granted_by 'PI', written_by 'MM', a UTC timestamp in the past. Anything else refuses the chain."""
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
    if g.get("record") != "PI_GO_BS":
        bad.append(f"record reads {g.get('record')!r}, expected 'PI_GO_BS'")
    if g.get("arms") != list(ARMS):
        bad.append(f"arms read {g.get('arms')!r}, expected {list(ARMS)}")
    if g.get("steps") != 3000 or isinstance(g.get("steps"), bool):
        bad.append(f"steps read {g.get('steps')!r}, expected 3000")
    w = g.get("w_along_sup")
    if not (isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(w) and w > 0.0):
        bad.append(f"w_along_sup reads {w!r}, expected a finite number > 0")
    if g.get("along_sup_windows") not in ("swap", "all"):
        bad.append(f"along_sup_windows reads {g.get('along_sup_windows')!r}, expected 'swap' or 'all'")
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
    spec = importlib.util.spec_from_file_location("chk_bs_chain", KIT12 + "/dscale10k_check_bs.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, L3KIT)
    spec.loader.exec_module(m)
    return m


def smoke_ok(arm):
    """GPU smoke PASS, rc 0 on the trainer's own selfcheck, the along_head_probe numbers + levers + T9's label build RECOMPUTED here by the checker from the selfcheck.json the smoke wrote, and the per-tick label-reach
    record (C5) recomputed from its counts and bound to that selfcheck by sha256 (never from a record's own pass)."""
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
        m = _checker()
        sc = json.load(open(p, encoding="utf-8"))
        bad = m.bs_selfcheck_problems(sc)
        if bad:
            return f"selfcheck of {arm}: {bad[:3]}"
        cp = f"{L3}/runs/{arm}/selfcheck/{m.BS_C5_FILE}"
        c5 = json.load(open(cp, encoding="utf-8")) if os.path.isfile(cp) else None
        import hashlib
        sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
        bad = m.bs_c5_problems(c5, arm, sha)
        if bad:
            return f"C5 record of {arm}: {bad[:3]}"
        ap = f"{L3}/runs/{arm}/selfcheck/{m.BS_ASUP_FILE}"
        asup = json.load(open(ap, encoding="utf-8")) if os.path.isfile(ap) else None
        bad = m.bs_asup_problems(asup, arm, sha)
        if bad:
            return f"along_sup probe of {arm}: {bad[:3]}"
        argv = json.load(open(f"{L3}/runs/{arm}/argv.json", encoding="utf-8"))["argv"]
        bad = m.bs_dvb_problems(m.parse_argv([str(t) for t in argv]), sc)
        return None if not bad else f"G-DVB of {arm}: {bad[:3]}"
    return chk


def plan():
    """the ordered step names (a pure listing, tested in test_bs_chain_dry.py)"""
    names = ["tree_identity", "argv_render", "argv_verify", "test_bs_gate", "t7_gate_on_bs_checker", "t8_gate_on_bs_checker", "t9_gate_on_bs_checker", "l2b_gate_on_bs_checker", "bhd_gate_on_bs_checker", "bs_mutants", "records_gate"]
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
    spec = importlib.util.spec_from_file_location("chk_bs_chain", KIT12 + "/dscale10k_check_bs.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, L3KIT)
    spec.loader.exec_module(m)
    miss = [c for c in m.required_checks(arm, "B") if c not in ("C-MERGE", "C-MD5") and not (ck.get(c) or {}).get("pass")]
    return None if not miss else f"dry mint: checks not PASS: {miss}"


def cleanup():
    """delete this chain's own scratch by LITERAL path (OWN_TEMP), log each (path, size)"""
    for p in OWN_TEMP:
        assert p.startswith(R + "/bs_"), p
        if os.path.isdir(p):
            sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(p) for f in fn)
            shutil.rmtree(p, ignore_errors=True)
            with open(DELETIONS_LOG, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {p} {sz} B (run_bs_chain own pytest basetemps / mutant copies)\n")
            say(f"cleanup: deleted {p} ({sz} B)")


def main():
    bad = go_problems()
    if not bad:
        import bs_records_gate as RG
        bad = RG.prereg_problems()                                                    # the prereg the MM froze at the go: PREREG_L2_BS.md == PREREG_L2_BS.sha256
    if bad:
        print("ZZ BS CHAIN REFUSED ZZ", "; ".join(bad), flush=True)
        return 3
    _g = json.load(open(GO_PATH, encoding="utf-8"))
    os.environ["BS_W"], os.environ["BS_K"] = str(float(_g["w_along_sup"])), _g["along_sup_windows"]      # W and K of the go: every step (render, checker, tests, smoke, mint, run) reads them
    os.makedirs(DONE, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    say("BS CHAIN start (PI-go record valid)")
    try:
        step("tree_identity", [KIT12 + "/bs_tree.py"], f"{LOGS}/tree_identity.log", 1.0)
        step("argv_render", [KIT12 + "/bs_argv.py", "render", "--w", os.environ["BS_W"], "--k", os.environ["BS_K"]], f"{LOGS}/argv_render.log", 0.5)
        step("argv_verify", [KIT12 + "/bs_argv.py", "verify", "--w", os.environ["BS_W"], "--k", os.environ["BS_K"]], f"{LOGS}/argv_verify.log", 0.5)
        step("test_bs_gate", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT12 + "/test_bs_gate.py", "--basetemp=" + R + "/bs_test_bt"], f"{LOGS}/test_bs_gate.log", 3.0,
             check=tail_green(f"{LOGS}/test_bs_gate.log"))
        step("t7_gate_on_bs_checker", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT11 + "/shim_tests/test_t7_gate.py", "--basetemp=" + R + "/bs_test_bt_t7"], f"{LOGS}/t7_gate_on_bs_checker.log", 3.0,
             check=tail_green(f"{LOGS}/t7_gate_on_bs_checker.log"), extra_env={"T7_CHECKER_PATH": KIT12 + "/dscale10k_check_bs.py"})
        step("t8_gate_on_bs_checker", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT11 + "/shim_tests/test_t8_gate.py", "--basetemp=" + R + "/bs_test_bt_t8"], f"{LOGS}/t8_gate_on_bs_checker.log", 3.0,
             check=tail_green(f"{LOGS}/t8_gate_on_bs_checker.log"), extra_env={"T8_CHECKER_PATH": KIT12 + "/dscale10k_check_bs.py"})
        step("t9_gate_on_bs_checker", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT11 + "/shim_tests/test_t9_gate.py", "--basetemp=" + R + "/bs_test_bt_t9"], f"{LOGS}/t9_gate_on_bs_checker.log", 3.0,
             check=tail_green(f"{LOGS}/t9_gate_on_bs_checker.log"), extra_env={"T9_CHECKER_PATH": KIT12 + "/dscale10k_check_bs.py"})
        step("l2b_gate_on_bs_checker", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT10 + "/test_l2b_gate.py", "--basetemp=" + R + "/bs_test_bt_l2b"], f"{LOGS}/l2b_gate_on_bs_checker.log", 3.0,
             check=tail_green(f"{LOGS}/l2b_gate_on_bs_checker.log"), extra_env={"L2B_CHECKER_PATH": KIT12 + "/dscale10k_check_bs.py"})
        step("bhd_gate_on_bs_checker", ["-m", "pytest", "-q", "-p", "no:cacheprovider", KIT11 + "/test_bhd_gate.py", "--basetemp=" + R + "/bs_test_bt_bhd"], f"{LOGS}/bhd_gate_on_bs_checker.log", 3.0,
             check=tail_green(f"{LOGS}/bhd_gate_on_bs_checker.log"), extra_env={"BHD_CHECKER_PATH": KIT12 + "/dscale10k_check_bs.py"})
        step("bs_mutants", [KIT12 + "/run_bs_mutants.py"], f"{LOGS}/bs_mutants.log", 3.0,
             check=lambda: None if "ALL RED" in open(f"{KIT12}/MUTANTS_RESULT_BS.txt", encoding="utf-8").read() else "BS mutants not all RED")
        step("records_gate", [KIT12 + "/bs_records_gate.py", "--wait-s", "43200"], f"{LOGS}/records_gate.log", 1.0)        # G-SUITE / G-EVAL / G-CKPT: wait, then refuse on a missing / not-pass / other-manifest record
        bad = go_problems()                                                           # re-read before the first GPU step
        if bad:
            raise StepFail(f"PI-go record no longer valid before the GPU steps: {bad}")
        for arm in ARMS:
            step(f"smoke_{arm}", [KIT3 + "/fastlock_run.py", KIT12 + "/bs_gpu_smoke.py", f"{L3}/runs/{arm}/argv.json", "--sc-dir", f"{L3}/runs/{arm}/selfcheck", "--arm", arm,
                                  "--out", f"{L3}/runs/{arm}/gpu_smoke", "--job", f"bs-smoke-{arm}", "--wait", "43200"], f"{LOGS}/smoke_{arm}.log", 8.0, gpu=True,
                 extra_env={"FASTLOCK_POLL_S": "0.05", "RH_TREE": TREE_BS, "PYTHONPATH": ";".join([TREE_BS + "/stack", TREE_BS + "/stack/scripts", TREE_BS, L3KIT])}, check=smoke_ok(arm))
        for arm in ARMS:
            gd = f"{L3}/runs/{arm}/gate/dry_check"
            step(f"dry_{arm}", [KIT12 + "/bs_chk.py", "mint", arm, "--no-merge-record", "--dry-gate-dir", gd], f"{LOGS}/dry_{arm}.log", 6.0,
                 check=lambda gd=gd, arm=arm: dry_ok(gd, arm, _T0.get(f"dry_{arm}")), ok_rc=(0, 1))
        for arm in ARMS:
            tok = f"{L3}/runs/{arm}/gate/gate_gatetok.json"
            step(f"mint_{arm}", [KIT12 + "/bs_chk.py", "mint", arm], f"{L3}/runs/{arm}/gate_mint.log", 10.0, check=lambda tok=tok: None if os.path.isfile(tok) else f"no token at {tok}")
        for arm in ARMS:
            if go_problems():
                raise StepFail("PI-go record no longer valid before training")
            step(f"train_{arm}", [KIT3 + "/fastlock_run.py", KIT12 + "/bs_arm_run.py", arm], f"{L3}/runs/{arm}/train_chain.log", 8.0, gpu=True, extra_env={"FASTLOCK_POLL_S": "0.05"},
                 check=lambda arm=arm: None if os.path.isfile(f"{L3}/runs/{arm}/ARM_DONE") else f"no ARM_DONE for {arm}")
        cleanup()
        open(f"{DONE}/cleanup.done", "w").write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    except Exception as e:  # noqa: BLE001
        say(f"ZZ BS CHAIN FAIL ZZ {e}")
        return 1
    say("ZZ BS CHAIN DONE ZZ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
