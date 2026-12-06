#!/usr/bin/env python3
"""headread_axc1.py -- runs headread.py (sha256 be63218e..., unedited, imported as a module) on AXC1_s0 / AXC1_s1. headread.py's PSEUDO table lists the AXRK/AX1/AXRK4 runs only; this wrapper adds
AXC1_s0 = 9015, AXC1_s1 = 9016 (wua_axc1.py's pseudo seeds) and calls the module's own extract / read, so every number is headread.py's (context 1, the readers' form). Output next_arms/headread/out/AXC1_s*/.
  python headread_axc1.py {extract|read|all} AXC1_s0|AXC1_s1"""
import os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import headread as H
assert H.sha(os.path.join(HERE, "headread.py")).startswith("be63218e"), "headread.py changed"
H.PSEUDO.setdefault("AXC1_s0", 9015); H.PSEUDO.setdefault("AXC1_s1", 9016)
if __name__ == "__main__":
    c, run = sys.argv[1], sys.argv[2]
    assert run in ("AXC1_s0", "AXC1_s1"), run
    if c in ("extract", "all"): H.extract(run)
    if c in ("read", "all"): H.read(run)
