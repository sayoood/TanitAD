#!/usr/bin/env python3
"""render_add157.py -- DRAFT dry render of the 10 ADD157 arm argvs (card PREREG_V8F_PROOF_ADD157.md section 4, ARMS_ADD157.md) with pod paths.
Source = the pod's ADD156 CTL_s<b> argv (same stage-B recipe, pod paths). ADD157 recipe: DAgger OFF in every arm -> --dagger-p 0 and DROP the five bank tokens and the two tree_b2-only flags --wm-aux --w-wm-aux
(--dagger-bank, --dagger-bank-sha256, --dagger-seed, --dagger-bank-readout, --dagger-bank-kappa; the last two exist only in tree_cdb). R1 = 10 7 3 (ADD156 ANTICOPY-FAIL-A4, card section 4).
Pure text; touches no pod, no GPU. Usage: python render_add157.py --src pulled --out dry_add157"""
import argparse, hashlib, json, os
ap = argparse.ArgumentParser(); ap.add_argument("--src", default="pulled"); ap.add_argument("--out", default="dry_add157"); ap.add_argument("--root", default="/workspace/v8proof")
A = ap.parse_args()
PROBE = {  # sha256 from actcons_rh/probe/PROBES.sha256
    "s0": "22defd35f030222b4fc52237ade36cda5d87ac3e70828f6633e81a239cedbfab", "s1": "8e24cf55a775aaec4f8b11d9b1c47822f4a29a8128fe8f7c0470eb1815ee53cf",
    "s0_NEG": "6b3e63ae3717be4e015f9df2682c87a96a2bc35fd37c26ee27a5a5a7fd1aa8ac"}
R1 = ["--wm-rollout-k", "10", "7", "3"]
DROP1 = {"--dagger-bank", "--dagger-bank-sha256", "--dagger-seed", "--dagger-bank-readout", "--dagger-bank-kappa", "--wm-aux", "--w-wm-aux"}
ARMS = [("C0R0", 0, 0, False, False), ("C0R0", 1, 1, False, False), ("C1R0", 0, 0, True, False), ("C1R0", 1, 1, True, False),
        ("C0R1", 0, 0, False, True), ("C0R1", 1, 1, False, True), ("C1R1", 0, 0, True, True), ("C1R1", 1, 1, True, True),
        ("C0R0b", 0, 100, False, False), ("NEG", 0, 0, True, True)]
os.makedirs(A.out, exist_ok=True)
rec = {}
for arm, b, seed, c1, r1 in ARMS:
    src = json.load(open(f"{A.src}/CTL_s{b}.argv.json"))["argv"]
    # drop bank flags with their value; set dagger-p 0
    n, i = [], 0
    while i < len(src):
        t = src[i]
        if t in DROP1:
            i += 2
            continue
        n.append(t); i += 1
    n[n.index("--dagger-p") + 1] = "0"
    n[n.index("--seed") + 1] = str(seed)
    name = f"{arm}_s{b}" if arm != "C0R0b" else "C0R0b_s0"
    n[n.index("--out") + 1] = f"{A.root}/run_a157/runs/{name}/train"
    if r1:
        n += R1
    if c1:
        key = "s0_NEG" if arm == "NEG" else f"s{b}"
        pf = f"{A.root}/a157/probe/PROBE_RH_" + ("s0_NEG" if arm == "NEG" else f"s{b}") + ".pt"
        n += ["--w-act-cons", "0.0001", "--act-cons-probe", pf, "--act-cons-probe-sha256", PROBE[key]]
    assert not (set(n) & DROP1) and n[n.index("--dagger-p") + 1] == "0"
    json.dump({"run": name, "arm": arm, "base": f"RH_s{b}", "argv": n}, open(f"{A.out}/{name}.argv.json", "w"), indent=1)
    rec[name] = {"tokens": len(n), "argv_sha256": hashlib.sha256(" ".join(n).encode()).hexdigest()}
json.dump(rec, open(f"{A.out}/RENDER_ADD157.json", "w"), indent=1)
print(json.dumps(rec, indent=1))
