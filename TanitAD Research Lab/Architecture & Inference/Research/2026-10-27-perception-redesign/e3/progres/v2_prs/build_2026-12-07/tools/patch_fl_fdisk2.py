"""MM 2026-12-07, fix 2 of the FDISK test independence: fl_restart.sh exports PATH=/usr/bin:/bin first, so the fakebin PATH entry of
fix 1 never reached its local `df` (MEASURED: the new RED arm read 0 failing guards at R9FL_TEST_F_FREE_GB=9). Add the test hook
R9FL_DF (the local df command; unset in a real run = plain df) to the kit and point the test at the fake df through it.
Usage: patch_fl_fdisk2.py <kit_in> <kit_out> <test_in> <test_out>   (both files are LF)
"""
import sys
from pathlib import Path


def sub(t, old, new, what):
    assert t.count(old) == 1, (what, t.count(old))
    return t.replace(old, new)


k = Path(sys.argv[1]).read_bytes().decode("utf-8")
assert "\r" not in k
k = sub(k, "R9FL_THOR_DF, R9FL_THOR_SHM, R9FL_F_DF, R9K_LOG,", "R9FL_THOR_DF, R9FL_THOR_SHM, R9FL_F_DF, R9FL_DF (the local df command, FDISK only), R9K_LOG,", "kit hooks")
k = sub(k, "FG=$(df -BG ${R9FL_F_DF:-/f} | awk", "FG=$(${R9FL_DF:-df} -BG ${R9FL_F_DF:-/f} | awk", "kit FDISK df")
Path(sys.argv[2]).write_bytes(k.encode("utf-8"))

t = Path(sys.argv[3]).read_bytes().decode("utf-8")
assert "\r" not in t
t = sub(t, "    # `df -BG $R9FL_F_DF` read the temp drive). The local df now resolves to this fake as well (fakebin first on PATH): it answers for its\n",
        "    # `df -BG $R9FL_F_DF` read the temp drive). The kit's local df is now this fake as well, through the test hook R9FL_DF (a PATH entry\n"
        "    # cannot win: fl_restart.sh exports PATH=/usr/bin:/bin first, which is why the first form of this fix never fired): it answers for its\n",
        "test comment")
t = sub(t, "    e[\"PATH\"] = str(fakebin) + os.pathsep + os.environ.get(\"PATH\", \"\")      # the LOCAL df (FDISK) resolves to the fake too\n",
        "    e[\"R9FL_DF\"] = (fakebin / \"df\").as_posix()      # the LOCAL df (FDISK) is the fake too (the kit's test hook)\n",
        "test env")
Path(sys.argv[4]).write_bytes(t.encode("utf-8"))
print("ok")
