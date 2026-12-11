#!/usr/bin/env python3
"""mutants_gate_fix.py -- the 2026-12-05 fixes of read7's plumbing (r7_gate.wait_free pause after a low second reading; r7_gate.run_mem host OOM only on rc 1;
test_t7_read's step-order check scoped to main()). Each fix is put back to its old form in an in-memory copy and the test that pins it must go RED; the fixed
form must go GREEN. Calls the REAL test functions of test_t7_read.py with the module's G swapped for the mutated gate. Own scratch deleted, logged.
usage: python -I mutants_gate_fix.py"""
import importlib.util, os, shutil, sys, tempfile, time, pathlib

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
SCR = HERE + "/tmp_mutants_gate_fix"


def load_gate(src, name):
    spec = importlib.util.spec_from_file_location(name, HERE + "/r7_gate.py")
    m = importlib.util.module_from_spec(spec)
    exec(compile(src, HERE + "/r7_gate.py", "exec"), m.__dict__)
    return m


def outcome(fn, *a):
    try:
        fn(*a)
        return "GREEN"
    except Exception as e:  # noqa: BLE001  (AssertionError, StopIteration, ...)
        return "RED " + type(e).__name__


def main():
    import test_t7_read as T
    gsrc = open(HERE + "/r7_gate.py", encoding="utf-8").read()
    old_pause = "            sleeper(gap_s)      # 2026-12-05: a low SECOND reading"
    old_rc = 'oom = r["rc"] == 1 and host_oom('
    assert gsrc.count(old_pause) == 1 and gsrc.count(old_rc) == 1
    lines = gsrc.splitlines(keepends=True)
    no_pause = "".join(ln for ln in lines if not ln.startswith(old_pause))
    rc_any = gsrc.replace(old_rc, 'oom = r["rc"] != 0 and host_oom(')
    os.makedirs(SCR, exist_ok=True)
    res = {}
    for label, src in (("fixed", gsrc), ("M1 no pause after a low second reading", no_pause), ("M2 host OOM on any non-zero rc", rc_any)):
        T.G = load_gate(src, "g_" + str(abs(hash(label)) % 10**6))
        d = tempfile.mkdtemp(dir=SCR)
        res[label] = {"wait_free": outcome(T.test_wait_free_needs_two_readings_and_a_low_one_resets),
                      "run_mem": outcome(T.test_run_mem_retries_a_memory_stop_and_not_another_failure, pathlib.Path(d))}
    # the order check: fixed source GREEN; main() with aged_read and frozen_read swapped RED; the old unscoped check RED on the unchanged source
    src = open(HERE + "/t7_read_seq.py", encoding="utf-8").read()
    order = ["waiting for the identity and mutant controls", "controls_green", "waiting for ARM_DONE", "reuse_premise", '"pytest"', "r7_roll.py", "offset_replay.py", '"stage"', '"aged_read"', '"frozen_read"', '"beside_cells"', '"names"']
    def ordered(s, scoped=True):
        b = s[s.index("def main("):] if scoped else s
        p = [b.index(t) for t in order]
        return p == sorted(p)
    swapped = src.replace('"aged_read"', "@@A@@").replace('"frozen_read"', '"aged_read"').replace("@@A@@", '"frozen_read"')
    res["order"] = {"real_test_on_fixed_file": outcome(T.test_driver_checks_controls_before_waiting_and_runs_the_steps_in_the_brief_order),
                    "scoped_check_on_unchanged_driver": ordered(src), "scoped_check_with_aged_and_frozen_swapped": ordered(swapped),
                    "old_unscoped_check_on_unchanged_driver": ordered(src, scoped=False)}
    for k, v in res.items():
        print(k, v)
    ok = (res["fixed"] == {"wait_free": "GREEN", "run_mem": "GREEN"}
          and res["M1 no pause after a low second reading"]["wait_free"].startswith("RED") and res["M2 host OOM on any non-zero rc"]["run_mem"].startswith("RED")
          and res["order"]["real_test_on_fixed_file"] == "GREEN" and res["order"]["scoped_check_on_unchanged_driver"] is True
          and res["order"]["scoped_check_with_aged_and_frozen_swapped"] is False and res["order"]["old_unscoped_check_on_unchanged_driver"] is False)
    print("ZZ GATE-FIX MUTANTS", "ALL RED, fixed GREEN" if ok else "FAIL")
    n = sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(SCR) for f in fs)
    shutil.rmtree("F:/TanitAD-scratch/rollhist/deepbank/next_recov/read7/tmp_mutants_gate_fix")
    open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8").write(
        f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} F:/TanitAD-scratch/rollhist/deepbank/next_recov/read7/tmp_mutants_gate_fix {n} B (mutants_gate_fix.py scratch, own)\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
