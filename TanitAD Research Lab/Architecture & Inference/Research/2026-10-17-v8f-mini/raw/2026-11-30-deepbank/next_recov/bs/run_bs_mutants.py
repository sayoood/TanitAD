"""run_bs_mutants.py (B-s): mutate ONE line of tree_bs/stack/scripts/v8f_mini_train.py at a time (in place; the original bytes are restored in a finally block and the sha256 is re-checked),
run tests/test_v8f_along_sup.py, and require RED. The unmutated control must be GREEN. Writes MUTANTS_RESULT_BS.txt next to this file.
usage: python -I run_bs_mutants.py   (CPU only; a 90 s suite per mutant)"""
import hashlib
import os
import subprocess
import sys
import time

BS = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs"
STACK = "F:/TanitAD-scratch/rollhist/deepbank/tree_bs/stack"
TARGET = STACK + "/scripts/v8f_mini_train.py"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
MUTANTS = [
    ("M1 delete the loss line (AlongSup.add is never called)", "                    T = asup.add(T, asup_y, asup_ok)\n", "                    pass\n"),
    ("M2 zero the mask (ok all False)", "    return torch.where(ok, y, torch.zeros_like(y)), ok\n", "    return torch.where(ok, y, torch.zeros_like(y)), torch.zeros_like(ok)\n"),
    ("M3 swap the sign of dv_tgt", "    y = v_logged.float() - own\n", "    y = own - v_logged.float()\n"),
    ("M4 drop the flag from the summary levers", '        levers["along_sup"] = asup.built_levers()\n', "        pass\n"),
    ("M5 the hook is never attached", "        asup.attach(model) ", "        pass  # "),
    ("M6 the window kind is ignored (swap behaves as all)", '    if windows == "swap":\n        if sel is None:', '    if False:\n        if sel is None:'),
    ("M7 the logged speed is lost (label = -own speed)", "                    asup_v = b[\"kin3\"][:, 0].float().clone()\n", "                    asup_v = b[\"kin3\"][:, 0].float().clone() * 0.0\n"),
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def run_suite():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b/taniteval"}
    r = subprocess.run([PY, "-m", "pytest", "tests/test_v8f_along_sup.py", "-q", "-p", "no:cacheprovider", "--basetemp", BS + "/tmp/ptm", "-x"], cwd=STACK, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    last = [x for x in r.stdout.splitlines() if x.strip()][-1] if r.stdout.strip() else ""
    failed = [x for x in r.stdout.splitlines() if x.startswith("FAILED") or x.startswith("ERROR")]
    return r.returncode, last, failed[:3]


orig = open(TARGET, "rb").read()
h0 = sha(orig)
lines = [f"B-s mutants, {time.strftime('%Y-%m-%d %H:%M')}; target {TARGET}; original sha256 {h0}"]
ok_all = True
try:
    rc, last, failed = run_suite()
    lines.append(f"CONTROL (unmutated): rc {rc} -> {'GREEN' if rc == 0 else 'RED'} | {last}")
    ok_all &= rc == 0
    for name, old, new in MUTANTS:
        text = orig.decode("utf-8")
        n = text.count(old)
        if n != 1:
            lines.append(f"{name}: ANCHOR OCCURS {n} TIMES -> NOT RUN")
            ok_all = False
            continue
        open(TARGET, "wb").write(text.replace(old, new).encode("utf-8"))
        try:
            rc, last, failed = run_suite()
        finally:
            open(TARGET, "wb").write(orig)
        red = rc != 0
        ok_all &= red
        lines.append(f"{name}: rc {rc} -> {'RED (caught)' if red else 'GREEN (NOT caught)'} | {last} | {'; '.join(failed)}")
finally:
    open(TARGET, "wb").write(orig)
h1 = sha(open(TARGET, "rb").read())
lines.append(f"restored sha256 {h1} {'== original' if h1 == h0 else '!= ORIGINAL (PROBLEM)'}")
lines.append("RESULT: " + ("ALL MUTANTS RED, CONTROL GREEN" if ok_all and h1 == h0 else "FAILED"))
open(BS + "/MUTANTS_RESULT_BS.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if ok_all and h1 == h0 else 1)
