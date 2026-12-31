#!/usr/bin/env python3
"""mutate_refusals -- the deliberate-regression arm of EVERY refusal in this kit's runners: delete the refusal once, require a test to go RED.

    python -I mutate_refusals.py --out <results dir> [--only <substring of file:line>]

A refusal SITE is, on a non-comment line of the kit's runners / lib / prep / launchers:
  * a `refuse ...` call;  * a bare `exit N` on a line that prints a ZZREFUSE_ marker;  * `tq_dep ...`;  * a call of a shared check (`pc_need`, `tq_trainer_check`, `tp_pin`, `tp_tree`, `tp_batt`, `s3_card_sealed`,
    `s3_run_finished`, `s3_d8e_check`, `s3_reach`, `s3_arm_prep`) whose refusals live in a helper.
Each site is neutralised (replaced by `:`) in a FAKE kit copy (tests/conftest.py, THOR_MUTATE=<dest file>:<line>:<k>) and the guard tests named for it (`-k`) are run: RED (pytest exit 1) = pinned;
GREEN (exit 0) = the refusal can be deleted unnoticed; exit 5 = no test selected. A baseline run of the same `-k` with no mutation must be green first.
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.abspath(os.path.join(HERE, ".."))
FILES = ["thor_s3_nt.sh", "thor_s3_eq.sh", "thor_s3_eqhf.sh", "thor_s3_sample.sh", "thor_s3_d1.sh", "thor_s3_mech.sh", "thor_run_queue3.sh", "thor_s3_lib.sh", "thor_prep3.sh",
         "thor_s3_navtest_read.sh", "thor_s3_roll_sample.sh"]
CALLS = r"refuse|tq_dep|pc_need|tq_trainer_check|tp_pin|tp_tree|tp_batt|s3_card_sealed|s3_run_finished|s3_d8e_check|s3_reach|s3_arm_prep"
SITE_RE = re.compile(r"(?<![\w$])(?:%s)(?![\w(])(?= |;|$)|(?<=\s)exit \d+" % CALLS)
CALL_K = {"tq_trainer_check": "trainer_running", "tp_pin": "arm_tree_pin", "tp_tree": "no_tree_tar", "tp_batt": "arm_batt", "pc_need": "missing_input",
          "s3_card_sealed": "card_not_sealed", "s3_run_finished": "run_not_done", "s3_d8e_check": "arm_eval_override_file", "s3_reach": "lever_unreachable", "s3_arm_prep": "arm_tree_pin"}


def sites(line):
    s = line.lstrip()
    if s.startswith("#") or not line.strip():
        return []
    out = []
    masked, q = [], ""   # blank the inside of quoted strings and cut a trailing comment: a word inside a message or a comment is not a call
    for ch in line:
        if q:
            masked.append(ch if ch == q else " ")
            q = "" if ch == q else q
        elif ch in "\"'":
            q = ch
            masked.append(ch)
        else:
            masked.append(ch)
    masked = "".join(masked)
    cut = masked.find(" #")
    if cut >= 0:
        masked = masked[:cut] + " " * (len(masked) - cut)
    for m in SITE_RE.finditer(masked):
        t = m.group(0)
        if t.startswith("exit") and "ZZREFUSE_" not in line:
            continue
        if t == "refuse" and "ZZREFUSE_" not in line and "$1" not in line:
            continue
        if t in ("refuse", "tq_dep") and re.match(r"\s*(refuse|tq_dep)\(\)", line):
            continue          # the function DEFINITION line
        out.append(m)
    return out


def expected_k(line, m):
    """the test-name key of a site: the SHORT marker (ZZREFUSE_ removed) read from the line; a helper call without a marker on the line has a table entry"""
    mk = re.search(r"ZZREFUSE_[A-Za-z0-9_]+", line)
    if mk:
        return re.split(r"_\$|_\{|\$", mk.group(0))[0].rstrip("_")[len("ZZREFUSE_"):]
    return CALL_K.get(m.group(0))


#: the runner a site belongs to -> a -k filter on the test ids, applied ONLY to keys whose tests are parametrised by runner (a shared helper's sites use nt or sample: one caller is enough to prove the site is pinned)
FILTER = {"thor_s3_nt.sh": "thor_s3_nt", "thor_s3_eq.sh": "thor_s3_eq-h or thor_s3_eq_h or thor_s3_eq.sh", "thor_s3_eqhf.sh": "eqhf", "thor_s3_sample.sh": "thor_s3_sample", "thor_s3_d1.sh": "thor_s3_d1",
          "thor_s3_mech.sh": "thor_s3_mech", "thor_s3_lib.sh": "thor_s3_nt or thor_s3_sample or thor_s3_eq-h or thor_s3_eq_h", "thor_prep3.sh": "thor_s3_nt or thor_s3_sample or thor_s3_eq-h or thor_s3_eq_h"}
PARAM = {"trainer_running", "no_go_ack", "card_not_sealed", "run_not_done", "missing_input", "arm_tree_pin", "no_tree_tar", "arm_batt", "arm_eval_override_file", "lever_unreachable", "disk_lt15G",
         "arm_config", "no_arm_tree_commit", "arm_tree", "missing_ckpt", "run_not_final", "r10_stop_missing", "r10_stop_steps", "run_no_stop_step", "run_no_steps", "stop_not_the_read_step",
         "zerograd_not_pass", "zerograd_fail", "stopped_by_pi", "admit_stopped_is_s2_only", "missing_zerograd", "missing_metrics", "bad_arm", "bad_train_seed", "bad_step"}
ALIAS = {"missing_ckpt": "missing_ckpt or ZZREFUSE_missing-", "missing_input": "missing_input or ZZREFUSE_missing-"}


def enumerate_sites():
    rows = []
    for f in FILES:
        src = os.path.join(KIT, "thor", f)
        for i, line in enumerate(open(src, encoding="utf-8").read().split("\n"), 1):
            for k, m in enumerate(sites(line)):
                rows.append({"file": f, "line": i, "k": k, "site": m.group(0), "expect": expected_k(line, m), "text": line.strip()[:110]})
    return rows


def kexpr(r):
    k = r["expect"]
    e = ALIAS.get(k, k)
    f = FILTER.get(r["file"])
    return f"({e}) and ({f})" if f and k in PARAM else e


def pytest(k, env_extra=None):
    env = dict(os.environ)
    env.update(env_extra or {})
    if not env_extra:
        env.pop("THOR_MUTATE", None)
    return subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "--basetemp", os.environ.get("MUT_BASETEMP", "C:/Users/Admin/thorport/_pt_mut"), "tests/test_s3_guards.py", "-k", k], cwd=KIT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env).returncode


#: a refusal that TWO checks of one runner reach (same marker, same predicate): deleting one site stays GREEN by construction (defence in depth); deleting BOTH must go RED.
GROUPS = {
    "missing_ckpt@nt (nt:28 + prep3:71)": ("(missing_ckpt or ZZREFUSE_missing-) and (thor_s3_nt)", ["thor_s3_nt.sh:28:0", "thor_prep3.sh:71:0"]),
    "arm_batt@nt (nt:37 tp_batt + lib:46-49 s3_d8e_check)": ("(arm_batt) and (thor_s3_nt)", ["thor_s3_nt.sh:37:0", "thor_s3_lib.sh:46:0", "thor_s3_lib.sh:47:0", "thor_s3_lib.sh:48:0", "thor_s3_lib.sh:49:0"]),
    "arm_batt@sample (lib:63 tp_batt + lib:46-49 s3_d8e_check)": ("(arm_batt) and (thor_s3_sample)", ["thor_s3_lib.sh:63:0", "thor_s3_lib.sh:46:0", "thor_s3_lib.sh:47:0", "thor_s3_lib.sh:48:0", "thor_s3_lib.sh:49:0"]),
}


def run_groups(out):
    res = {}
    for name, (e, specs) in GROUPS.items():
        if pytest(e) != 0:
            res[name] = "BASELINE_NOT_GREEN"
        else:
            res[name] = {1: "RED (pinned together)", 0: "GREEN (NOT pinned)", 5: "NO TEST SELECTED"}.get(pytest(e, {"THOR_MUTATE": ",".join(specs)}), "rc?")
        print("GROUP", name, "->", res[name], flush=True)
    json.dump(res, open(os.path.join(out, "refusal_mutation_groups_2026-12-13.json"), "w", encoding="utf-8"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--list", action="store_true", help="print the sites and the -k expression each is run with; run nothing")
    ap.add_argument("--redo-not-red", action="store_true", help="re-run recorded sites whose last result was not RED (after tests were added)")
    ap.add_argument("--budget-s", type=int, default=0, help="stop starting new sites after this many seconds (a chunk); results are appended and a later call resumes")
    ap.add_argument("--groups", action="store_true", help="run the paired-deletion groups (refusals reached by two checks) and exit")
    a = ap.parse_args(argv)
    if a.groups:
        os.makedirs(a.out, exist_ok=True)
        run_groups(a.out)
        return 0
    rows = [r for r in enumerate_sites() if a.only in f"{r['file']}:{r['line']}"]
    for r in rows:
        r["kexpr"] = kexpr(r) if r["expect"] else None
    if a.list:
        for r in rows:
            print(r["file"], r["line"], r["k"], r["site"], "|", r["kexpr"])
        print("sites", len(rows))
        return 0
    os.makedirs(a.out, exist_ok=True)
    jl = os.path.join(a.out, "refusal_mutation_2026-12-13.jsonl")
    done = {}
    if os.path.exists(jl):
        for ln in open(jl, encoding="utf-8"):
            d = json.loads(ln)
            done[(d["file"], d["line"], d["k"])] = d   # the LAST record of a site wins
    import time
    t0, base = time.time(), {}
    for r in rows:
        key = (r["file"], r["line"], r["k"])
        if key in done and not (a.redo_not_red and not done[key]["result"].startswith("RED")):
            continue
        if a.budget_s and time.time() - t0 > a.budget_s:
            print("ZZMUTATE_BUDGET_REACHED", flush=True)
            break
        e = r["kexpr"]
        if not e:
            r["result"] = "NO_EXPECTED_TEST_NAME"
        else:
            if e not in base:
                base[e] = pytest(e)
            if base[e] == 5 and r["expect"] and e != ALIAS.get(r["expect"], r["expect"]):   # the runner filter selected nothing: fall back to the key alone
                e = ALIAS.get(r["expect"], r["expect"])
                r["kexpr"] = e
                if e not in base:
                    base[e] = pytest(e)
            if base[e] != 0:
                r["result"] = f"BASELINE_NOT_GREEN(rc={base[e]})"
            else:
                rc = pytest(e, {"THOR_MUTATE": f"{r['file']}:{r['line']}:{r['k']}"})
                r["result"] = {1: "RED (pinned)", 0: "GREEN (NOT pinned)", 5: "NO TEST SELECTED"}.get(rc, f"rc={rc}")
        print(r["file"], r["line"], r["site"], r["kexpr"], "->", r["result"], flush=True)
        with open(jl, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
        done[key] = r
    res = [done[(r["file"], r["line"], r["k"])] for r in rows if (r["file"], r["line"], r["k"]) in done]
    json.dump(res, open(os.path.join(a.out, "refusal_mutation_2026-12-13.json"), "w", encoding="utf-8"), indent=1)
    red = sum(1 for r in res if r["result"].startswith("RED"))
    print("ZZMUTATE sites_done=%d of %d red=%d not_red=%d" % (len(res), len(rows), red, len(res) - red))
    return 0


if __name__ == "__main__":
    sys.exit(main())
