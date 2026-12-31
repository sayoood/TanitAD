"""recheck_m9_m14.py -- the chain's own re-run of the T8 gate mutants (chain step t8_mutants, 07:18-07:24Z on 2026-12-06) recorded
M9..M14 as rc 1 with NO pytest summary line, so the record cannot tell a caught mutant from a crashed run. This re-runs the green
control and M9..M14 exactly as run_t8_mutants.py builds them (same MUTANTS table, imported), capturing stdout AND stderr tails, and
writes kit8/recheck/RECHECK_M9_M14.json. A mutant counts as caught only with rc 1 AND a pytest summary that names >= 1 failed test.
Own temp (C:/Users/Admin/deepbank/t8_recheck_tmp) is deleted at the end by literal path and logged."""
import json, os, re, shutil, subprocess, sys, time

KIT8 = "F:/TanitAD-scratch/rollhist/deepbank/kit8"
sys.path.insert(0, KIT8)
import run_t8_mutants as R  # noqa: E402

TMP = "C:/Users/Admin/deepbank/t8_recheck_tmp"
OUT = KIT8 + "/recheck/RECHECK_M9_M14.json"
NAMES = ["M9_c5_selfcheck_binding_unchecked", "M10_c5_consistency_unchecked", "M11_bank_pin_removed", "M12_probe_reach_unchecked",
         "M13_ticks_pin_not_applied_to_t8", "M14_c5_label_unchecked"]


def run(path, tag):
    env = dict(os.environ, T8_CHECKER_PATH=path, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1")
    t = time.time()
    r = subprocess.run([R.PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", KIT8 + "/test_t8_gate.py", f"--basetemp={TMP}/bt_{tag}"],
                       env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    so = [ln for ln in r.stdout.splitlines() if ln.strip()]
    se = [ln for ln in r.stderr.splitlines() if ln.strip()]
    summ = so[-1] if so else ""
    m = re.search(r"(\d+) failed", summ)
    return {"tag": tag, "rc": r.returncode, "summary": summ, "n_failed": int(m.group(1)) if m else 0,
            "failed_tests": [ln for ln in so if ln.startswith("FAILED ")][:10], "stderr_tail": se[-8:], "wall_s": round(time.time() - t, 1)}


def main():
    assert not os.path.exists(TMP), TMP
    os.makedirs(TMP)
    s0 = open(R.SRC, encoding="utf-8", newline="").read().replace("\r\n", "\n")
    res = {"schema": "t8-mut-recheck-v1", "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checker": R.SRC, "rows": []}
    g = run(R.SRC, "green")
    g["ok"] = g["rc"] == 0 and g["n_failed"] == 0
    res["rows"].append(g)
    for n in NAMES:
        old, new = R.MUTANTS[n]
        assert s0.count(old) == 1, n
        p = f"{TMP}/{n}.py"
        open(p, "w", encoding="utf-8", newline="").write(s0.replace(old, new))
        x = run(p, n)
        x["caught"] = x["rc"] == 1 and x["n_failed"] >= 1
        res["rows"].append(x)
    res["all_caught"] = g["ok"] and all(r.get("caught") for r in res["rows"][1:])
    res["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(TMP) for f in fn)
    shutil.rmtree("C:/Users/Admin/deepbank/t8_recheck_tmp")
    with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
        f.write(f"{res['end_utc']}  C:/Users/Admin/deepbank/t8_recheck_tmp  {sz} B  (own temp of kit8/recheck/recheck_m9_m14.py)\n")
    print("ZZ RECHECK", "ALL CAUGHT" if res["all_caught"] else "NOT ALL CAUGHT", "ZZ")


main()
