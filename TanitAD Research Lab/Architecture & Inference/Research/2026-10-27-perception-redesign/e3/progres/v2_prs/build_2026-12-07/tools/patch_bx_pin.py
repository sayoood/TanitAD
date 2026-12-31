"""MM 2026-12-07: test_r9_e1_bx_arms.py pins the G-DVB registry size (373); PR-S registers 3 levers (refcv9_progress.register_dvb_levers),
the same +3 the PR-S agent applied to test_declared_vs_built.py (373 -> 376). Usage: patch_bx_pin.py <in> <out>."""
import sys
from pathlib import Path

b = Path(sys.argv[1]).read_bytes()
crlf = b.count(b"\r\n")
assert crlf == 0 or crlf == b.count(b"\n"), "mixed line endings"
t = b.decode("utf-8")
old = "    assert len(D.REGISTRY) == 373   # refcv10 P4 dose: +5"
new = ("    assert len(D.REGISTRY) == 376   # PR-S (refcv9 progress residual V2, MM 2026-12-07): +3 (r9_prog_joint / r9_prog_ztac_grad / r9_prog_scalar_only, "
       "registered by refcv9_progress.register_dvb_levers; not BX's) on 373. Before: refcv10 P4 dose: +5")
assert t.count(old) == 1, t.count(old)
t = t.replace(old, new)
old2 = "    assert not ({\"r9_map_fpn\", \"r9_map_pv_aux\", \"w_map_pv_aux\"} - set(D.REGISTRY))"
eol = "\r\n" if crlf else "\n"
new2 = ("    assert not ({\"r9_prog_joint\", \"r9_prog_ztac_grad\", \"r9_prog_scalar_only\"} - set(D.REGISTRY))      # the +3 are PR-S's" + eol + old2)
assert t.count(old2) == 1
t = t.replace(old2, new2)
Path(sys.argv[2]).write_bytes(t.encode("utf-8"))
print("ok crlf" if crlf else "ok lf")
