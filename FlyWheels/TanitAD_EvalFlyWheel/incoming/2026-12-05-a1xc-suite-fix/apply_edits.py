"""MM 2026-12-05: the A1X-C launch-commit fixes for the 14 Thor tests outside the x4c pin (suite_e56b7d72e079 precheck).
Byte-exact edits (each old string must occur exactly once); run with python -I apply_edits.py <src-root>."""
import sys
from pathlib import Path

R = Path(sys.argv[1])


def sub(rel, old, new, count=1):
    p = R / rel
    b = p.read_bytes()
    crlf = b"\r\n" in b
    o, n = old.encode("utf-8"), new.encode("utf-8")
    if crlf:
        o, n = o.replace(b"\n", b"\r\n"), n.replace(b"\n", b"\r\n")
    k = b.count(o)
    assert k == count, (rel, k, old[:80])
    p.write_bytes(b.replace(o, n))
    print("edited", rel, "x", k)


# 1. F1 (fcf69ab5) routed the banded term through _f1.add_pv_aux: the K2 assertion names the new return
sub("stack/tests/test_bev_warp_supervise_hist.py",
    'assert "_bw.supervise_hist_on(model)" not in loss_src and loss_src.count("return _map_banded_loss(") == 1, "K2: the banded dispatch no longer refuses T1h"',
    'assert "_bw.supervise_hist_on(model)" not in loss_src and loss_src.count("_bterm = _map_banded_loss(") == 1 and \\\n'
    '        loss_src.count("return _f1.add_pv_aux(model, out, batch, device, extra, _bterm)") == 1 and \\\n'
    '        loss_src.index("_bterm = _map_banded_loss(") < loss_src.index("return _f1.add_pv_aux("), \\\n'
    '        "K2: the banded dispatch no longer refuses T1h (refcv9 F1 fcf69ab5: the banded term returns through _f1.add_pv_aux, identity when F1 is off)"')

# 2. F1 committed two E1 argvs (F1N20, F1N20W10): banded map + base box, as r9gate3's kind block binds them
sub("stack/tests/test_r9gate3_record_kind.py",
    '            "T1v": ("map", "box")}',
    '            "T1v": ("map", "box"),\n'
    '            "F1N20": ("map-banded", "box"), "F1N20W10": ("map-banded", "box")}    # refcv9 F1 (fcf69ab5): M1N20 + --r9-map-fpn/--r9-map-pv-aux; no own-head box flag')

# 3. test_text_encoding_is_explicit: three text-mode subprocess calls without encoding=
for _ in range(1):
    sub("stack/tests/test_r9e3_h2cn9.py",
        'r = subprocess.run([b, sh, "fit", "--dry"], env=_step_env({"R8_NO_POSE_SYNC": "1"}), capture_output=True, text=True, timeout=60)',
        'r = subprocess.run([b, sh, "fit", "--dry"], env=_step_env({"R8_NO_POSE_SYNC": "1"}), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)')
    sub("stack/tests/test_r9e3_h2cn9.py",
        'r = subprocess.run([b, sh, "fit", "--dry"], env=env, capture_output=True, text=True, timeout=60)',
        'r = subprocess.run([b, sh, "fit", "--dry"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)')
    sub("stack/tests/test_r9e3_h2cn9.py",
        'r = subprocess.run([b, sh, "nope"], env=_step_env(), capture_output=True, text=True, timeout=60)',
        'r = subprocess.run([b, sh, "nope"], env=_step_env(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)')

# 4. 934d453a (12-04 argv-path guard) changed r9e2_roll.sh 03086b1a -> 4341567c without moving the live launchers' pin
for arm in ("cl", "nh", "s1"):
    sub(f"stack/ops/r9e2_read/e2read_launch_k2dc02{arm}.sh",
        "ROLL_BLOB=03086b1ab96e809d80f16a2627d56664aa7f763c",
        "ROLL_BLOB=4341567c988db937afaef408979e2c6ade67a45d")

# 5. the FL kit test's fake ssh / df were written without +x: on Linux every probe read '' (git-bash ignores the mode)
sub("stack/tests/test_r9e3_kit_k2dc02_fl.py",
    "                                  'exec /usr/bin/df \"$@\"\\n' % shm).encode(\"utf-8\"))\n",
    "                                  'exec /usr/bin/df \"$@\"\\n' % shm).encode(\"utf-8\"))\n"
    "    (fakebin / \"df\").chmod(0o755)                         # Linux (Thor's suite) execs by mode; git-bash ignores it\n")
sub("stack/tests/test_r9e3_kit_k2dc02_fl.py",
    "                         % fakebin.as_posix()).encode(\"utf-8\"))\n",
    "                         % fakebin.as_posix()).encode(\"utf-8\"))\n"
    "    fakessh.chmod(0o755)\n")
