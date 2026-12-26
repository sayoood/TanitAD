#!/usr/bin/env python3
"""headread_ctx_axc1d.py (ADD178) -- headread_ctx.py (sha256 5289ee8a..., unedited, imported as a module) for AXC1D_s0 / AXC1D_s1. headread_ctx.py registers the pseudo seeds of AXC1 only; this wrapper adds
AXC1D_s0 = 9017, AXC1D_s1 = 9018 (wua_axc1d.py's pseudo seeds) and calls the module's own main, so every number is headread_ctx.py's. Beside, deciding nothing (T0, MEASURED).
  python headread_ctx_axc1d.py {extract|read|all} AXC1D_s0|AXC1D_s1 [--ctx 3]"""
import os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import headread_ctx as C
C.H.PSEUDO.setdefault("AXC1D_s0", 9017); C.H.PSEUDO.setdefault("AXC1D_s1", 9018)
if __name__ == "__main__":
    assert sys.argv[2] in ("AXC1D_s0", "AXC1D_s1"), sys.argv[2]
    sys.exit(C.main(sys.argv[1:]))
