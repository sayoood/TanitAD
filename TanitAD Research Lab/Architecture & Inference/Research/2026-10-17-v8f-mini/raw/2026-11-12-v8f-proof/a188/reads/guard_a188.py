#!/usr/bin/env python3
"""guard_a188.py -- the parent gate of PREREG_V8F_PROOF_ADD188 for the READS: the card reads ADD185's finished records, ADD186's V2Eb_s0 (bar 5) and the ADD187 run record of C0R0Bc_s0 (NOT a chain marker: that chain was stopped on purpose after C0R0Bc_s0).
Pure function gate(root_185, root_186, runs) -> (ok, [reasons]); exit 0 when every parent file exists and parses, exit 5 otherwise. Reads only."""
import json, os, sys


def gate(a185="C:/Users/Admin/v8proof_reads_a185b2", a186="C:/Users/Admin/v8proof_reads_a186", runs="C:/Users/Admin/v8proof_runs"):
    bad = []
    need = [f"{a185}/RESULT_A185B2.json", f"{a185}/A185B2_READS_DONE.txt", f"{a185}/anticopy/A185B2_C0R0Bb_s0/imag/RESULT_IMAG_s9048.json", f"{a185}/anticopy/A185B2_C0R0B_s0/imag/RESULT_IMAG_s9047.json",
            f"{a186}/anticopy/A186_V2Eb_s0/imag/RESULT_IMAG_s9051.json", f"{runs}/A185B2_C0R0Bb_s0/train/ckpt_last.pt", f"{runs}/A186_V2Eb_s0/train/ckpt_last.pt",
            f"{runs}/A187_C0R0Bc_s0/RUN_RECORD.json", f"{runs}/A187_C0R0Bc_s0/PULLED.txt"]
    b = f"{runs}/A187_C0R0Bc_s0/BANKED.txt"  # a second copy is required: hub-verified (BANKED.txt) or, when the hub refuses the upload, the box-2 copy re-hashed equal (BANK_PENDING.txt)
    need.append(b if not os.path.exists(b.replace("BANKED", "BANK_PENDING")) else b.replace("BANKED", "BANK_PENDING"))
    for p in need:
        if not os.path.exists(p):
            bad.append("absent: " + p)
        elif p.endswith(".json"):
            try:
                json.load(open(p, encoding="utf-8"))
            except (OSError, ValueError) as e:
                bad.append("unreadable %s: %s" % (p, e))
    rr = f"{runs}/A187_C0R0Bc_s0/RUN_RECORD.json"
    if os.path.exists(rr):
        try:
            d = json.load(open(rr, encoding="utf-8"))
            if d.get("run") != "C0R0Bc_s0" or not d.get("ckpt_sha256"):
                bad.append("A187_C0R0Bc_s0 RUN_RECORD.json does not name run C0R0Bc_s0 with a ckpt sha")
        except (OSError, ValueError):
            pass
    return (not bad), bad


def main(argv):
    ok, why = gate(*argv[1:4])
    print(("ACTIVE: parent files present" if ok else "PARKED: " + "; ".join(why)))
    return 0 if ok else 5


if __name__ == "__main__":
    sys.exit(main(sys.argv))
