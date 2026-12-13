#!/usr/bin/env python3
"""mutate_refusals -- the deliberate-regression arm of EVERY refusal in this kit's runners: delete the refusal once, require a test to go RED.

    python -I mutate_refusals.py --out <results dir> [--only <substring of file:line>]

A refusal SITE is, on a non-comment line of thor_xtac.sh / thor_scrrw_dump.sh / roll_scr.sh / thor_prep2.sh / thor_run_queue2.sh:
  * a `refuse ...` call;  * a bare `exit N` on a line that prints a ZZREFUSE_ marker;  * a call of a shared check (`pc_need`, `tq_trainer_check`, `tp_pin`, `tp_tree`, `tp_batt`) or of this kit's own
    check functions (`ts_tree_sha256`, `ts_refe_check`, `ts_reach_attr`, `ts_attr_assert`), whose refusals live in a helper file.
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
FILES = {"thor/thor_xtac.sh": "thor_xtac.sh", "thor/thor_scrrw_dump.sh": "thor_scrrw_dump.sh", "thor/roll_scr.sh": "scrrw/roll_scr.sh", "thor/thor_prep2.sh": "thor_prep2.sh", "thor/thor_run_queue2.sh": "thor_run_queue2.sh"}
CALLS = r"refuse|pc_need|tq_trainer_check|tp_pin|tp_tree|tp_batt|ts_tree_sha256|ts_refe_check|ts_reach_attr|ts_attr_assert"
SITE_RE = re.compile(r"(?<![\w$])(?:%s)(?![\w(])(?= |;|$)|(?<=\s)exit \d+" % CALLS)
CALL_K = {"tq_trainer_check": "trainer_running", "tp_pin": "arm_tree_pin", "tp_tree": "no_tree_tar", "tp_batt": "arm_batt", "ts_tree_sha256": "attr_tree_sha256", "ts_refe_check": "refe_blob_changed",
          "ts_reach_attr": "lever_unreachable", "ts_attr_assert": "attr_records_not_pass", "pc_need": "missing_input"}


def sites(line):
    s = line.lstrip()
    if s.startswith("#") or not line.strip():
        return []
    out = []
    masked, q = [], ('"' if line.lstrip().startswith('" ') else "")   # a line that opens with `" ` closes a multi-line python -c string    # blank the inside of quoted strings and cut a trailing comment: a word inside a message or a comment is not a call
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
        out.append(m)
    return out


def expected_k(line, m):
    t = m.group(0)
    if t in CALL_K:
        return CALL_K[t]
    mk = re.search(r"ZZREFUSE_[A-Za-z0-9_]+", line)
    if not mk:
        return None
    name = mk.group(0)
    name = re.split(r"_\$|_\{|\$", name)[0].rstrip("_")
    return name


def enumerate_sites():
    rows = []
    for src, dest in FILES.items():
        for i, line in enumerate(open(os.path.join(KIT, src), encoding="utf-8").read().split("\n"), 1):
            for k, m in enumerate(sites(line)):
                rows.append({"file": dest, "src": src, "line": i, "k": k, "site": m.group(0), "expect": expected_k(line, m), "text": line.strip()[:110]})
    return rows


def pytest(k, env_extra=None):
    env = dict(os.environ)
    env.update(env_extra or {})
    env.pop("THOR_MUTATE", None) if not env_extra else None
    return subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_sample_guards.py", "-k", k], cwd=KIT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env).returncode


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    rows = [r for r in enumerate_sites() if a.only in f"{r['file']}:{r['line']}"]
    base = {}
    res = []
    for r in rows:
        k = r["expect"]
        if not k:
            r["result"] = "NO_EXPECTED_TEST_NAME"
            res.append(r)
            continue
        if k not in base:
            base[k] = pytest(k)
        if base[k] != 0:
            r["result"] = f"BASELINE_NOT_GREEN(rc={base[k]})"
        else:
            rc = pytest(k, {"THOR_MUTATE": f"{r['file']}:{r['line']}:{r['k']}"})
            r["result"] = {1: "RED (pinned)", 0: "GREEN (NOT pinned)", 5: "NO TEST SELECTED"}.get(rc, f"rc={rc}")
        print(r["file"], r["line"], r["site"], r["expect"], "->", r["result"], flush=True)
        res.append(r)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "refusal_mutation_2026-12-13.json"), "w", encoding="utf-8"), indent=1)
    red = sum(1 for r in res if r["result"].startswith("RED"))
    print("ZZMUTATE sites=%d red=%d not_red=%d" % (len(res), red, len(res) - red))
    return 0


if __name__ == "__main__":
    sys.exit(main())
