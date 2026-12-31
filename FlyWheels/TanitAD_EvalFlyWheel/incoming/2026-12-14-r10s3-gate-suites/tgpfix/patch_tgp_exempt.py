"""Add refcv10_tgp.KEY_PREFIXES to refcv9_perc_rig.r10_exemptions (MM 4a3d05, 2026-12-18).
R10-H's gate (224b4290, 11:42Z) refused G-LIVE: --init-from lacks the 60 r10_tgp / r10_goal_mod / r10_goal_sel keys, which no
exemption names. Same class as R10-BEV 12-06. Exactly-one anchors; keeps the file's own line endings. usage: python patch_tgp_exempt.py <file>"""
import sys

p = sys.argv[1]
b = open(p, "rb").read()
nl = b"\r\n" if b.count(b"\r\n") * 2 > b.count(b"\n") else b"\n"
A1 = b"    from tanitad.refs.refcv10_wps_resume import NEW_PREFIX as wps_pfx" + nl
N1 = A1 + (b"    from tanitad.refs.refcv10_tgp import KEY_PREFIXES as tgp_pfx      # R10-H / R10-F (--r10-tgp): r10_tgp., core.decoder.r10_goal_mod., "
           b"core.decoder.r10_goal_sel. -- the SAME constant refcv10_s3_resume admits (MM 2026-12-18: gate_224b4290c76e_nt-r10s3h-s0 refused G-LIVE "
           b"on the 60 keys)") + nl
A2 = b"    for pfx in (bev_pfx, wps_pfx, scr_pfx):" + nl
N2 = b"    for pfx in (bev_pfx, wps_pfx, scr_pfx) + tuple(tgp_pfx):" + nl
for a in (A1, A2):
    n = b.count(a)
    if n != 1:
        sys.exit("ANCHOR count %d for %r" % (n, a[:60]))
b = b.replace(A1, N1).replace(A2, N2)
open(p, "wb").write(b)
print("PATCHED", p, "eol", "CRLF" if nl == b"\r\n" else "LF")
