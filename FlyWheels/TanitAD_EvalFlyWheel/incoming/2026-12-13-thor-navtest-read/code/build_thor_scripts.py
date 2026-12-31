#!/usr/bin/env python3
"""build_thor_scripts -- derives the Thor launcher and the Thor helper library from the pod kit's own (already derived) files by NAMED, COUNTED text substitutions.

    python build_thor_scripts.py --r10-dir <.../2026-12-07-r10-arm-read> --out <this kit> [--check]

Each edit states how many occurrences it expects; a different count aborts (the source moved). --check compares the files on disk with a rebuild and prints DIFFERS per mismatch.
Derived:      thor/thor_common.sh   (from pod/pod_common_r10.sh)       thor/thor_navtest_read.sh (from pod/r10_navtest_read.sh)
Hand-written: thor/thor_env.sh, thor/thor_queue.sh, thor/thor_prep.sh, the runners (thor_a1xc_nt.sh, thor_r10_nt.sh, thor_r10_eq.sh, thor_run_queue.sh), thor/thor_paths_check.sh.
UNCHANGED copies (same git blob as the source): thor/x2x3/x2x3_env.sh, thor/r10_reach.py, thor/eq_a1xc.py  (tests/test_thor_kit.py pins the blob ids).
"""
import argparse
import os
import sys

SHIM_OLD = '''pc_shim() {   # the B_POD shim must be the first python3, apt versions (exactly pod_k0.sh's guard)
  [ "$(command -v python3)" = /workspace/r8ns/syspy/bin/python3 ] || refuse ZZREFUSE_syspy_shim_not_first "$(command -v python3)" 9
  python3 /workspace/r8ns/syspy/verify.py 2>/dev/null | grep -q "^VERS 1.26.4 2.1.4 " || refuse ZZREFUSE_syspy_versions "" 9
}
'''
SHIM_NEW = '''pc_shim() {   # THOR: python3 IS the apt python (/usr/bin/python3, numpy 1.26.4 / pandas 2.1.4 / scipy 1.11.4): the pod's shim only emulated it. Bash-only (no python start on a training box).
  [ "$(command -v python3)" = /usr/bin/python3 ] || refuse ZZREFUSE_syspy_shim_not_first "$(command -v python3)" 9
  local d=${THOR_DISTPKG:-/usr/lib/python3/dist-packages} u=${THOR_USRLOCAL:-/usr/local/lib/python3.12}
  { [ -d $d/numpy-1.26.4.dist-info ] && ls -d $d/pandas-2.1.4* $d/scipy-1.11.4.dist-info > /dev/null 2>&1; } || refuse ZZREFUSE_syspy_versions "numpy 1.26.4 / pandas 2.1.4 / scipy 1.11.4 not all in $d" 9
  { ls -d $u/dist-packages/numpy* $u/site-packages/numpy* > /dev/null 2>&1; } && refuse ZZREFUSE_syspy_polluted "a pip numpy sits in $u (the apt versions would be shadowed)" 9
  return 0
}
'''
GPU_OLD = '''pc_gpu_info() {   # information only: the launchers take /workspace/locks/gpu.lock themselves and WAIT on it
  echo "INFO gpu compute apps now: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)  (a kit launcher blocks on the flock, then refuses if non-zero under the lock)"
}
'''
GPU_NEW = '''pc_gpu_info() {   # information only: the launcher takes Thor's own GPU lock ($GPU_LOCK = /home/nvidia/refcv7_post/thor_gpu.lock, x2x3_env.sh) itself and WAITS on it
  echo "INFO gpu compute apps now: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l)  (the launcher's x2x3_gpu_protocol blocks on the flock of $GPU_LOCK, then refuses if non-zero under the lock)"
}
'''
SED_OLD = '''    pc_do "sed -i 's#\\"/usr/bin/python3\\"#\\"/workspace/r8ns/syspy/bin/python3\\"#' $O/score_jobs.jsonl && cat $O/score_jobs.jsonl >> $allj"\n'''
SED_NEW = '''    pc_do "cat $O/score_jobs.jsonl >> $allj"                      # THOR: r8nt_score.py already writes /usr/bin/python3 into every job, which is the right interpreter here (no shim rewrite)\n'''

EDITS = {
    ("pod/pod_common_r10.sh", "thor/thor_common.sh"): [
        ("PK=/workspace/r8ns/x2x3kit\nK=$PK/r10\n. $K/r10_env.sh\n", "PK=${THOR_KIT:-/home/nvidia/r8ns/nt/r10read_kit}\nK=$PK\n. $K/thor_env.sh\n", 1, "T1 the Thor kit dir and the Thor env (no pod x2x3kit)"),
        ("export PATH=/workspace/r8ns/syspy/bin:$PATH\n", "", 1, "T2 no python shim on PATH: Thor's python3 is the apt python"),
        (SHIM_OLD, SHIM_NEW, 1, "T3 pc_shim checks the apt python by dist-info (bash only)"),
        (GPU_OLD, GPU_NEW, 1, "T4 the launcher takes Thor's GPU lock"),
        ("$R10ACK", "$THOR_ACK", 2, "T5 the go file of the job (THOR_ACK, thor_env.sh)"),
        ("r10_navtest_read.sh", "thor_navtest_read.sh", 2, "T6 the Thor launcher"),
        (SED_OLD, SED_NEW, 1, "T7 no shim rewrite of the scorer jobs"),
        ('  if [ -s "$ck" ]; then [ "$(md5sum $ck | cut -c1-32)" = "$md5" ] || refuse ZZREFUSE_md5 "$ck != $md5" 10; fi\n',
         '  if [ -s "$ck" ] && [ $DRY = 0 ]; then [ "$(md5sum $ck | cut -c1-32)" = "$md5" ] || refuse ZZREFUSE_md5 "$ck != $md5" 10; fi   # THOR: DRY never md5s a checkpoint (the live run does; thor_prep.sh tp_md5 pairs it with the banked md5 first)\n', 1, "T10 DRY does not read a 400 MB checkpoint"),
        ('  for f in $NT_INP $SPEED $ROAD $CFG $NT_BANK/index.json; do [ -s "$f" ] || refuse "ZZREFUSE_missing_$(basename $f)" "$f" 11; done\n',
         '  for f in $NT_INP $SPEED $ROAD $CFG $NT_BANK/index.json; do\n    if [ $DRY = 1 ] && [ "${TP_PLANNED:-0}" = 1 ] && { [ "$f" = "$SPEED" ] || [ "$f" = "$ROAD" ]; }; then echo "DRY_ASSUME input $f (inside the arm tree that thor_prep.sh plans to install)"; continue; fi\n    [ -s "$f" ] || refuse "ZZREFUSE_missing_$(basename $f)" "$f" 11\n  done\n', 1, "T11 DRY: inputs inside a tree that is only planned are assumed"),
        ("--max-jobs \\${POD_MAXJOBS:-3}", "--max-jobs \\${THOR_MAXJOBS:-4}", 1, "T8 thor_pool's own default (4) instead of the pod's 3"),
    ],
    ("pod/r10_navtest_read.sh", "thor/thor_navtest_read.sh"): [
        ('. "$(dirname "$0")/r10_env.sh"', '. "$(dirname "$0")/thor_env.sh"', 1, "T1 the Thor env"),
        ("$R10ACK", "$THOR_ACK", 2, "T5 the go file of the job"),
        ("B_POD CUDA", "Thor CUDA", 1, "T9 the label stamped into the roll names the Thor backend"),
    ],
}


def build(r10_dir):
    out = {}
    for (src, name), edits in EDITS.items():
        t = open(os.path.join(r10_dir, src), "rb").read().decode("utf-8").replace("\r\n", "\n")
        for old, new, n, why in edits:
            got = t.count(old)
            if got != n:
                raise SystemExit(f"{src}: expected {n} x {old[:70]!r}, found {got} ({why})")
            t = t.replace(old, new)
        head = ("# DERIVED FOR THE THOR PORT by code/build_thor_scripts.py from the pod kit's " + src + " (named, counted edits T1-T11; see EDITS there). Do not hand-edit.\n"
                "# The pod kit's own text below is kept as it was except those edits; remaining mentions of the pod / B_POD in comments are history, not behaviour.\n")
        t = t.replace("#!/bin/bash\n", "#!/bin/bash\n" + head, 1) if t.startswith("#!/bin/bash\n") else head + t
        out[name] = t
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--r10-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    bad = 0
    for name, t in build(a.r10_dir).items():
        p = os.path.join(a.out, name)
        if a.check:
            if not os.path.exists(p) or open(p, "rb").read() != t.encode("utf-8"):
                print("DIFFERS", name)
                bad += 1
        else:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as fh:
                fh.write(t.encode("utf-8"))
            print("wrote", name)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
