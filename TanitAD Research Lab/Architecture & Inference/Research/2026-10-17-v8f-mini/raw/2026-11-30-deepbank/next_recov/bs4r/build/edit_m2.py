P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/run_bs4_read_mutants.py"
s = open(P, encoding="utf-8", newline="").read()
def rep(o, n):
    global s
    assert s.count(o) == 1, o[:60]
    s = s.replace(o, n)
rep('"-q", "-x", "-p"', '"-q", "-x", "-rf", "-p"')
rep("    return r.returncode, out[-1] if out else \"\", err",
    "    fails = [ln.strip()[:110] for ln in out if ln.startswith('FAILED')]\n    mem = any('not run (wait, rerun)' in ln for ln in r.stdout.splitlines())          # a memory-wait failure is not the mutant's: inconclusive\n    summ = (out[-1] if out else \"\") + (' | ' + '; '.join(fails) if fails else '') + (' | MEMFAIL' if mem else '')\n    return r.returncode, summ, err")
rep('red = rc == 1 and "failed" in summ', 'red = rc == 1 and "failed" in summ and "MEMFAIL" not in summ')
open(P, "w", encoding="utf-8", newline="").write(s)
