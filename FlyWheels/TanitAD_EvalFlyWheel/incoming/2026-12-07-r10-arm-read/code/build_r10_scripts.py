#!/usr/bin/env python3
"""build_r10_scripts -- derives the R10 pod launchers from the A1X-C read kit's own (already derived) launchers by NAMED, COUNTED text substitutions, and writes the
Thor -> pod copy lists. Nothing else changes in the derived files.

    python build_r10_scripts.py --a1xc-dir <.../2026-12-06-a1xc-read> --out <this kit> [--check]

Each edit states how many occurrences it expects; a different count aborts (the source moved). --check compares the files on disk with a rebuild.
Derived: pod/r10_navtest_read.sh (from pod/a1xc_navtest_read.sh), pod/pod_common_r10.sh (from pod/pod_common_a1xc.sh), thor/<arm>_items.tsv (generated).
Hand-written and NOT derived: pod/r10_env.sh, pod/pod_r10_nt.sh, pod/r10_paths_check.sh (they are the arm / step parameterisation).
"""
import argparse
import os
import sys

EDITS = {
    # (source relative to the a1xc kit, output relative to this kit): [(old, new, expected_count, why)]
    ("pod/a1xc_navtest_read.sh", "pod/r10_navtest_read.sh"): [
        ("a1xc_env.sh", "r10_env.sh", 1, "E1 source the R10 env (arm run dir, out dir, ACK name) instead of A1X-C's"),
        ("$NTD/AMENDMENT_ACK_A1XC.txt", "$R10ACK", 2, "E2 the go gate is the ARM's own go file (R10ACK, set in r10_env.sh from R10_ARM); the MM writes it")],
    ("pod/pod_common_a1xc.sh", "pod/pod_common_r10.sh"): [
        ("K=$PK/a1xc", "K=$PK/r10", 1, "E3 the R10 kit dir on the pod"),
        (". $K/a1xc_env.sh", ". $K/r10_env.sh", 1, "E1"),
        ("a1xc_navtest_read.sh", "r10_navtest_read.sh", 2, "E4 the derived launcher"),
        ("$NTD/AMENDMENT_ACK_A1XC.txt", "$R10ACK", 2, "E2")],
}
ARMS = {"r10bev": "R10BEV", "r10scr": "R10SCR", "r10wps": "R10WPS"}
# MM ruling D10 (opt-in R10_ADMIT_STOPPED=1): the arms whose PI-stopped run may be read for a DIAGNOSTIC. Their run-record group `<ARM>M` has a STOPPED variant list
# (thor/<arm>_items_stopped.tsv): STOPPED.json + zerograd_gate_stopped.json in place of summary.json + zerograd_gate.json. The default list is unchanged.
STOPPED_ARMS = ("r10wps",)
STEPS = (15598, 18717, 21837, 24956)
GATE_PH, TS_PH = "@@FILL:gate_dir@@", "@@FILL:smoke_ts@@"


def build_items(arm, up, stopped=False):
    """The Thor -> pod copy list of one arm. ``stopped`` = the D10 variant (the run record of a PI-stopped run)."""
    run = f"/home/nvidia/r8ns/nt/runs/nt-{arm}-s0"
    pod = f"/workspace/r8ns/nt/runs/nt-{arm}-s0"
    files = ("metrics.jsonl", "config.json", "STOPPED.json", "zerograd_gate_stopped.json") if stopped else ("metrics.jsonl", "config.json", "summary.json", "zerograd_gate.json")
    lines = [f"{up}M\tF\t{run}/{f}\t{pod}/{f}\t-" for f in files]
    lines += [f"{up}E{s}\tF\t{run}/ckpt_ema_{s}.pt\t{pod}/ckpt_ema_{s}.pt\t-" for s in STEPS]
    # MM ruling D6: the minting gate's own G-LIVE reading rides with the run. The gate dir (gate_<commit12>_nt-<arm>-s0) and the smoke timestamp are not known before the
    # gate has run: literal @@FILL placeholders that dev/mk_r10_md5.sh and dev/r10_pull_read.sh REFUSE while any remains (fill them from the arm's own gate dir on Thor).
    g = f"/home/nvidia/r8ns/nt/{GATE_PH}"
    gp = f"/workspace/r8ns/nt/{GATE_PH}"
    lines += [f"{up}G\tF\t{g}/evidence/G-LIVE.json\t{gp}/evidence/G-LIVE.json\t-",
              f"{up}G\tF\t{g}/smoke/{TS_PH}/metrics.jsonl\t{gp}/smoke/{TS_PH}/metrics.jsonl\t-"]
    return "\n".join(lines) + "\n"


def build_all_items():
    out = {}
    for arm, up in ARMS.items():
        out[f"thor/{arm}_items.tsv"] = build_items(arm, up)
        if arm in STOPPED_ARMS:
            out[f"thor/{arm}_items_stopped.tsv"] = build_items(arm, up, stopped=True)
    return out


def build(a1xc_dir):
    out = {}
    for (src, name), edits in EDITS.items():
        t = open(os.path.join(a1xc_dir, src), "rb").read().decode("utf-8").replace("\r\n", "\n")
        for old, new, n, why in edits:
            got = t.count(old)
            if got != n:
                raise SystemExit(f"{src}: expected {n} x {old!r}, found {got} ({why})")
            t = t.replace(old, new)
        head = "# DERIVED FOR THE R10 ARM READS by code/build_r10_scripts.py from the A1X-C kit's " + src + " (named edits only; see EDITS there). Do not hand-edit.\n"
        t = t.replace("#!/bin/bash\n", "#!/bin/bash\n" + head, 1) if t.startswith("#!/bin/bash\n") else head + t
        out[name] = t
    out.update(build_all_items())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a1xc-dir", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--items-only", action="store_true", help="only the Thor copy lists (thor/*_items*.tsv); needs no A1X-C kit")
    a = ap.parse_args()
    bad = 0
    for name, t in (build_all_items() if a.items_only else build(a.a1xc_dir)).items():
        p = os.path.join(a.out, name)
        if a.check:
            if not os.path.exists(p) or open(p, "rb").read() != t.encode("utf-8"):
                print("DIFFERS", name)
                bad += 1
        else:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(t.encode("utf-8"))
            print("wrote", name)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
