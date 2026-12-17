"""Derive r10rl_devbox_pinned.sh from the S3 dev-box script that PASSED (r10s3_devbox_pinned.sh, git d64aeca2 md5). Only the arm -> profile map,
the marker/env prefixes, the temp-dir name and the guard path change. usage: python -I mk_r10rl_devbox.py <src> <dst>"""
import sys

src, dst = sys.argv[1:3]
t = open(src, "rb").read().decode("utf-8")
assert "\r\n" not in t
reps = [
    ('# r10s3_devbox_pinned.sh -- DEV-BOX half (G-SUITE-PINNED) of the launch gate for ONE S3 arm. MM 4a3d05, 2026-12-14.',
     '# r10rl_devbox_pinned.sh -- DEV-BOX half (G-SUITE-PINNED) of the launch gate for the R10-RL pilot arm nt-r10rl-s0 (profile r10rl). MM 4a3d05, 2026-12-17.\n'
     '# Derived by mk_r10rl_devbox.py from r10s3_devbox_pinned.sh (2026-12-14-r10s3-gate-suites, which PASSED for S3): only the arm -> profile map, the marker and\n'
     '# env prefixes (ZZR10RLDEV / R10RLDEV_), the temp-dir name and the guard path (R10RLDEV_CAPPED, default the S3 kit\'s capped2.py) differ.'),
    ('# usage: bash r10s3_devbox_pinned.sh <C 40-hex> <arm nt-r10s3h-s0 | nt-r10s3f-s0> <Thor-FILLED argv json of that arm and commit>',
     '# usage: bash r10rl_devbox_pinned.sh <C 40-hex> nt-r10rl-s0 <Thor-FILLED argv json (r10rl_prelaunch.sh fillfinal) of that commit>'),
    ('case "$ARM" in nt-r10s3h-s0) PROFILE=r10s3-h;; nt-r10s3f-s0) PROFILE=r10s3-f;; *) refuse "arm $ARM has no S3 profile here";; esac',
     'case "$ARM" in nt-r10rl-s0) PROFILE=r10rl;; *) refuse "arm $ARM has no R10-RL profile here";; esac'),
    ('"$PY" -I "$KIT/capped2.py"', '"$PY" -I "$CAPPED"'),
    ('ntgate_tmp_r10s3_', 'ntgate_tmp_r10rl_'),
    ('ZZR10S3DEV', 'ZZR10RLDEV'),
    ('R10S3DEV_', 'R10RLDEV_'),
]
for old, new in reps:
    n = t.count(old)
    assert n >= 1, old[:60]
    t = t.replace(old, new)
anchor = 'KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)";'
assert t.count(anchor) == 1
t = t.replace(anchor, anchor + ' CAPPED="${R10RLDEV_CAPPED:-$KIT/../../2026-12-14-r10s3-gate-suites/capped2.py}"; [ -f "$CAPPED" ] || refuse "no guard $CAPPED (set R10RLDEV_CAPPED)";')
assert "r10s3-h" not in t and "nt-r10s3" not in t and "ZZR10S3DEV" not in t, [l for l in t.splitlines() if "r10s3" in l][:5]
open(dst, "wb").write(t.encode("utf-8"))
print("written", dst, "lines", t.count("\n"))
