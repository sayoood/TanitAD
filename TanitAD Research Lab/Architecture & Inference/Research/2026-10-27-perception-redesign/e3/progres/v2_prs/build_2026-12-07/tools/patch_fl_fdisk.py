"""MM 2026-12-07: make test_r9e3_kit_k2dc02_fl.py's FDISK guard independent of the host's temp drive (CRLF kept).

R10-BEV's dev-box pinned half at 1eaeb36a FAILED 6 tests in this file with C: at 9 GB free: fl_restart.sh's local
`df -BG ${R9FL_F_DF:-/f}` read the real drive holding the test's temp dir (R9FL_F_DF = the dfroot folder), so FDISK
(floor 10) fired on a host fact, exactly as THORDISK did before the 2026-12-05 fix. Usage: patch_fl_fdisk.py <in> <out>
"""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_bytes()
LF = src.count(b"\r\n") == 0
assert LF or src.count(b"\n") == src.count(b"\r\n"), ("mixed line endings", src.count(b"\r\n"), src.count(b"\n"))
t = src.decode("utf-8")
if LF:                       # anchors below are written CRLF; patch in CRLF and convert back at the end
    t = t.replace("\n", "\r\n")

old_cmt = ("    # guards still read the real temp drive (floors 10 and 6).\r\n")
new_cmt = ("    # guards still read the real temp drive (floors 10 and 6).\r\n"
           "    # MM 2026-12-07: FDISK too -- R10-BEV's dev-box half at 1eaeb36a FAILED 6 tests here with C: at 9 GB free (fl_restart.sh's local\r\n"
           "    # `df -BG $R9FL_F_DF` read the temp drive). The local df now resolves to this fake as well (fakebin first on PATH): it answers for its\r\n"
           "    # own F: marker path (R9FL_TEST_F_FREE_GB, default 100 GB avail, in df's full 6-column form, which the kit parses with awk $4) and\r\n"
           "    # hands every other path to the real df. WORKDISK (floor 6, fl_pinned_split.sh) still reads the real temp drive.\r\n")
assert t.count(old_cmt) == 1, "comment anchor"
t = t.replace(old_cmt, new_cmt)

old_df = ("    dfroot = (w / \"dfroot\").as_posix()\r\n")
new_df = ("    dfroot = (w / \"dfroot\").as_posix()\r\n"
          "    dff = (w / \"dfroot_f\").as_posix()\r\n")
assert t.count(old_df) == 1, "dfroot anchor"
t = t.replace(old_df, new_df)

old_l2 = ("                                  'for a in \"$@\"; do [ \"$a\" = \"%s\" ] && { printf \\' Avail\\\\n  %%sG\\\\n\\' \"${R9FL_TEST_THOR_FREE_GB:-100}\"; exit 0; }; done\\n'\r\n"
          "                                  'exec /usr/bin/df \"$@\"\\n' % (shm, dfroot)).encode(\"utf-8\"))\r\n")
new_l2 = ("                                  'for a in \"$@\"; do [ \"$a\" = \"%s\" ] && { printf \\' Avail\\\\n  %%sG\\\\n\\' \"${R9FL_TEST_THOR_FREE_GB:-100}\"; exit 0; }; done\\n'\r\n"
          "                                  'for a in \"$@\"; do [ \"$a\" = \"%s\" ] && { printf \\'Filesystem 1G-blocks Used Available Use%%%% Mounted on\\\\nF: 2000G 1900G %%sG 95%%%% /f\\\\n\\' \"${R9FL_TEST_F_FREE_GB:-100}\"; exit 0; }; done\\n'\r\n"
          "                                  'exec /usr/bin/df \"$@\"\\n' % (shm, dfroot, dff)).encode(\"utf-8\"))\r\n")
assert t.count(old_l2) == 1, "fake df anchor"
t = t.replace(old_l2, new_l2)

old_mk = ("    df = w / \"dfroot\"\r\n"
          "    df.mkdir(exist_ok=True)\r\n")
new_mk = ("    df = w / \"dfroot\"\r\n"
          "    df.mkdir(exist_ok=True)\r\n"
          "    (w / \"dfroot_f\").mkdir(exist_ok=True)\r\n")
assert t.count(old_mk) == 1, "mkdir anchor"
t = t.replace(old_mk, new_mk)

old_env = "\"R9FL_F_DF\": df.as_posix(), "
new_env = "\"R9FL_F_DF\": dff, "
assert t.count(old_env) == 1, "env anchor"
t = t.replace(old_env, new_env)

old_up = ("    e.update(extra or {})\r\n"
          "    return e\r\n")
new_up = ("    e[\"PATH\"] = str(fakebin) + os.pathsep + os.environ.get(\"PATH\", \"\")      # the LOCAL df (FDISK) resolves to the fake too\r\n"
          "    e.update(extra or {})\r\n"
          "    return e\r\n")
assert t.count(old_up) == 1, "env return anchor"
t = t.replace(old_up, new_up)

old_t = ("def test_dry_changes_nothing_on_the_fake_thor(good, world):\r\n")
new_t = ("def test_FDISK_fires_below_the_10_GB_floor_and_not_at_it(world):\r\n"
         "    \"\"\"the deliberate-regression arm of the local disk guard, independent of the host's own free space (MM 2026-12-07): the fake F: at\r\n"
         "    9 GB avail lists FDISK (and only it); at exactly 10 it does not.\"\"\"\r\n"
         "    root = _fake_root(world[\"w\"], \"root_fdisk\", rec12=world[\"B\"][:12])\r\n"
         "    out = _restart(world, root, world[\"C\"], world[\"B\"], extra={\"R9FL_TEST_F_FREE_GB\": \"9\"})\r\n"
         "    assert _guards(out) == {\"FDISK\"} and \"free '9' GB < 10\" in out, out\r\n"
         "    out = _restart(world, root, world[\"C\"], world[\"B\"], extra={\"R9FL_TEST_F_FREE_GB\": \"10\"})\r\n"
         "    assert \"FDISK\" not in _guards(out), out\r\n"
         "\r\n"
         "\r\n"
         "def test_dry_changes_nothing_on_the_fake_thor(good, world):\r\n")
assert t.count(old_t) == 1, "test anchor"
t = t.replace(old_t, new_t)

if LF:
    t = t.replace("\r\n", "\n")
    assert "\r" not in t
Path(sys.argv[2]).write_bytes(t.encode("utf-8"))
print("patched", len(src), "->", len(t.encode("utf-8")))
