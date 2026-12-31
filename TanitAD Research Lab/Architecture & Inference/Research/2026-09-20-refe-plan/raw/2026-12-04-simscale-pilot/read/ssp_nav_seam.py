#!/usr/bin/env python3
"""Run ONE SSPOOL navtest seam pass (ADAPTED from level2/navtest/ssp_nav_seam.py) exactly as ens_run_seam.py runs an ENS seam (stage2_sft's env, its GPU lock, its seam command), wrapped in ssp_select.py.

    ssp_nav_seam.py --ckpt <C1 model_final.pt> --expect-sha256 <64 hex> --pkg <PK> --scorer s0=<step file>::s0 --scorer s1=<step file>::s1 --scorer-precision fp32 --tf32 on
                   --tokens <W3 token json> --yaw-table <navtest yaw table> --seam-out <seam.npz> --props-out <seam.proposals.npz> --dump <l2_dump.npz> [--dry]

Before the lock: CTRL-SHA on C1, the yaw table's sha256 prefix, refusal if any output exists.  The lock: stage2_sft.take_lock / release (the dev-box GPU lock), job name refe-l2nav.  GPU: yes (one C1 forward per token).
--dry prints the command and exits 0 (no import of stage2_sft, no lock, nothing run).
Exit: the seam's rc (1 = the known Deviation-1 frame-control failure on the full navtest; the chain validates the artifacts, not the rc), 2 refusal, 3 sha mismatch.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ssp_nav_common as NC  # noqa: E402


def build_cmd(a, py_d: str, export: str, frames: str) -> list:
    sel = [py_d, os.path.join(HERE, "ssp_select.py"), "--pkg", a.pkg, "--dump", a.dump, "--scorer-precision", a.scorer_precision, "--tf32", a.tf32]
    for s in a.scorer:
        sel += ["--scorer", s]
    return sel + ["--", os.path.join(a.pkg, "refe", "ego_yaw.py"), "--table", a.yaw_table, "--",
                  "refe_navtest_seam.py", "--ckpt", a.ckpt, "--frames", frames, "--db-dir", "E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits/test", "--export", export,
                  "--tokens", a.tokens, "--out", a.seam_out, "--arm", "REFe_ss_c1pass", "--rule", "navsim_v1", "--dump-proposals", a.props_out]


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("--ckpt", "--expect-sha256", "--pkg", "--tokens", "--yaw-table", "--seam-out", "--props-out", "--dump", "--scorer-precision", "--tf32"):
        ap.add_argument(k, required=True)
    ap.add_argument("--scorer", action="append", required=True)
    ap.add_argument("--log", default=None)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    for p in (a.seam_out, a.props_out, a.dump):
        if os.path.exists(p):
            print(f"REFUSING: {p} exists (move it aside)")
            return 2
    got = NC.sha256_file(a.ckpt)
    if got != a.expect_sha256:
        print(f"CTRL-SHA FAIL: {a.ckpt} sha256 {got} != {a.expect_sha256}")
        return 3
    if a.dry:
        print("DRY WOULD RUN: " + subprocess.list2cmdline(build_cmd(a, "<PY_D>", "<EXPORT>", "<FRAMES>")))
        return 0
    os.environ.setdefault("TANITAD_NAVSIM_ROOT", "F:/Archive/devbox-C/navsim")
    sys.path.insert(0, os.path.join(a.pkg, "eval"))
    import stage2_sft as S2                              # its env builder, lock, constants: the seam runs as every stage-2 seam runs
    yaw = NC.sha256_file(a.yaw_table)
    if not yaw.startswith(S2.NAVTEST_YAW_SHA_PREFIX):
        print(f"REFUSING: yaw table sha256 {yaw[:12]} is not {S2.NAVTEST_YAW_SHA_PREFIX}")
        return 2
    print(f"CTRL-SHA PASS C1 {a.expect_sha256}; yaw table {yaw[:12]}; export {S2.EXPORT}", flush=True)
    env = {k: (v.replace("D:/", "E:/") if isinstance(v, str) else v) for k, v in S2.EC.env_driverl().items()}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["SS_BUILD"] = str(NC.BUILD)
    cmd = build_cmd(a, S2.PY_D, S2.EXPORT, str(S2.D / "frames"))
    log = a.log or (os.path.splitext(a.dump)[0] + ".seam.log")
    me = json.dumps({"job": "refe-ssnav", "pid": os.getpid(), "host": socket.gethostname(), "acquired": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    print("CMD " + subprocess.list2cmdline(cmd), flush=True)
    S2.take_lock(me)
    print(f"GPU lock taken {time.strftime('%T')}", flush=True)
    t0 = time.time()
    try:
        with open(log, "w", encoding="utf-8") as fo:
            rc = subprocess.call(cmd, cwd=os.path.join(a.pkg, "eval"), env=env, stdout=fo, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    finally:
        S2.release(me)
    print(f"ZZSSNAV_SEAM rc={rc} seconds={time.time() - t0:.0f} log={log}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
