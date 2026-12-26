#!/usr/bin/env python3
"""db_chain_checks.py -- two read-side steps of db_bank_chain.py (DEEPBANK), each rc 0 = PASS.
  mutant-red     : deepbank/read/identity_mutant/IDENTITY_RUN.json -- the swap-pair mutant's stage and aged steps ran (rc 0, not killed) and its compare step went RED (rc 1).
                   A mutant that is not RED means the identity comparison cannot see a swapped pair: FAIL.
  pytest-noskip  : runs deepbank/read/test_db_read.py, the WHOLE file; every test must pass and NONE may skip (the 3 engine tests skip below 12 GB of free commit)."""
import json, re, subprocess, sys

PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
RD = "F:/TanitAD-scratch/rollhist/deepbank/read"


def mutant_red():
    r = json.load(open(RD + "/identity_mutant/IDENTITY_RUN.json"))
    st = {s["step"]: s for s in r["steps"]}
    ok = (r.get("mutant") == "swap-pair" and all(st.get(k, {}).get("rc") == 0 and not st.get(k, {}).get("killed") for k in ("stage", "aged"))
          and st.get("compare", {}).get("rc") == 1)
    print(json.dumps({k: (v.get("rc"), v.get("killed")) for k, v in st.items()}), "MUTANT RED" if ok else "MUTANT NOT RED")
    return 0 if ok else 1


def pytest_noskip():
    p = subprocess.run([PY, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp", RD + "/tmp_pytest", "-rs", RD + "/test_db_read.py"],
                       cwd=RD, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    open(RD + "/pytest_chain.txt", "w", encoding="utf-8").write(p.stdout + "\n" + p.stderr)
    ok = p.returncode == 0 and not re.search(r"\bskipped\b", tail) and re.search(r"\bpassed\b", tail) is not None
    print(tail, "PYTEST NOSKIP PASS" if ok else "PYTEST NOSKIP FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit({"mutant-red": mutant_red, "pytest-noskip": pytest_noskip}[sys.argv[1]]())
