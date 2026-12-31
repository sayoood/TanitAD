"""run_bsm_mutants.py (BSM): mutate ONE new line of tree_bsm/stack/scripts/v8f_mini_train.py at a time (in place; the original bytes are restored in a finally block and the sha256 is re-checked),
run tests/test_v8f_along_sup_code.py, and require RED. The unmutated control must be GREEN. Writes MUTANTS_RESULT_BSM.txt next to this file.
usage: python -I run_bsm_mutants.py   (CPU only; a few minutes per mutant; run it only when free commit is >= 8 GiB)"""
import hashlib
import os
import subprocess
import sys
import time

BSM = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsm"
STACK = "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm/stack"
TARGET = STACK + "/scripts/v8f_mini_train.py"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
MUTANTS = [
    ("M1 the mask is not applied (add ignores own_row)", "        return super().add(T, y, ok & own)\n", "        return super().add(T, y, ok)\n"),
    ("M2 the mask is inverted (keeps the rows O read the label code)", "        return super().add(T, y, ok & own)\n", "        return super().add(T, y, ok & ~own)\n"),
    ("M3 the wrappers are never attached", "        model.run_t, model.run_o = run_t, run_o\n", "        pass\n"),
    ("M4 T's own code is captured from the label, not from T", "            self.cap_own.append(model._code_pred(o).detach().clone())", "            self.cap_own.append(model._code_gt(a[0][\"lab_t\"]).detach().clone())"),
    ("M5 along_sup_tf is not logged", "                    rec[\"along_sup_tf\"] = asup_tf[\"n\"]", "                    pass  # rec[\"along_sup_tf\"] = asup_tf[\"n\"]"),
    ("M6 the flag is dropped from built_levers", "        return {**super().built_levers(), \"along_sup_code\": self.code}\n", "        return super().built_levers()\n"),
    ("M7 the p_gt-constant-0 refusal is deleted", "        if getattr(a, \"p_gt_start\", 1.0) == 0.0 and getattr(a, \"p_gt_end\", 0.2) == 0.0:\n", "        if False:\n"),
    ("M8 the o_interface cut refusal is deleted", "        if getattr(a, \"o_interface\", \"full\") == \"cut\":\n", "        if False:\n"),
    ("M9 the code_mix kind refusal is deleted", "        if getattr(a, \"code_mix\", \"whole\") == \"kind\":\n", "        if False:\n"),
    ("M10 the own-with-W-0 refusal is deleted", "        if getattr(a, \"along_sup_code\", \"any\") != \"any\":\n", "        if False:\n"),
    ("M11 the probe's own-row check is deleted", "            if not torch.equal(mask, expect):\n", "            if False:\n"),
    ("M12 the loop never adds the removed-row count", "                    asup_tf[\"n\"] += int(getattr(asup, \"last_tf\", 0))", "                    pass  # asup_tf"),
    ("M13 detach leaves the wrappers on the live model", "                    delattr(self.model, n)\n", "                    pass\n"),
    ("M14 the probe is not recorded in selfcheck.json", "        sc[\"along_sup_code_probe\"] = ascp\n", "        pass\n"),
    ("M15 the stage built at own is B-s's class", "        return AlongSupCode(w, getattr(a, \"along_sup_windows\", \"swap\"), \"own\")\n", "        return AlongSup(w, getattr(a, \"along_sup_windows\", \"swap\"))\n"),
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def run_suite():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONPATH": "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm/taniteval"}
    r = subprocess.run([PY, "-m", "pytest", "tests/test_v8f_along_sup_code.py", "-q", "-p", "no:cacheprovider", "--basetemp", BSM + "/tmp/ptm", "-x"], cwd=STACK, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    last = [x for x in r.stdout.splitlines() if x.strip()][-1] if r.stdout.strip() else ""
    failed = [x for x in r.stdout.splitlines() if x.startswith("FAILED") or x.startswith("ERROR")]
    return r.returncode, last, failed[:3]


orig = open(TARGET, "rb").read()
h0 = sha(orig)
lines = [f"BSM mutants, {time.strftime('%Y-%m-%d %H:%M')}; target {TARGET}; original sha256 {h0}"]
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
open(BSM + "/MUTANTS_RESULT_BSM.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if ok_all and h1 == h0 else 1)
