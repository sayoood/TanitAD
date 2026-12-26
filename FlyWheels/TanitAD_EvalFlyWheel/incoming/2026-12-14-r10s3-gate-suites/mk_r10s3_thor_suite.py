"""Named edits: R10-BEV's relaunch suite launcher (PASS at 3201be5c) -> the S3 one. One suite per COMMIT serves both arms (suite-bind binds commit + tree).
usage: python -I mk_r10s3_thor_suite.py <r10bev_thor_suite_rl.sh> <out>"""
import sys
s = open(sys.argv[1], encoding="utf-8", newline="").read()
def r(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:80]); s = s.replace(a, b)
r("# r10bev_thor_suite_rl.sh -- R10-BEV relaunch copy (MM 2026-12-11, sed of r10wps_thor_suite.sh, which PASSED at 36e701ca): launch tree /home/nvidia/r8ns/nt/launch_tree, profile r10bev.",
  "# r10s3_thor_suite.sh -- S3 (both arms; one suite per commit), written by mk_r10s3_thor_suite.py from r10bev_thor_suite_rl.sh. Launch tree launch_tree_r10s3_<c12>, precheck profile r10s3-h.\n# The commit comes from A1XS_COMMIT (no default). Refuses while a trainer's supervisor runs on Thor.")
r("C=${A1XS_COMMIT:-faa9ce4a3682c4abf9b98e9def604fbf34b4f677}; C12=${C:0:12}   # MM 12-04: C moved to faa9ce4a (x4c takes the mapft pin)", "C=${A1XS_COMMIT:?the S3 commit, 40 characters}; C12=${C:0:12}")
r("HOST=tanitad-thor-wifi; E3PID=${A1XS_E3PID:-111719}   # MM 12-04 23:30Z: the restarted E3 read (was 104607, the first run)", "HOST=tanitad-thor-wifi")
r("LT=/home/nvidia/r8ns/nt/launch_tree   # R10-BEV: its kit requires --code = launch_tree (argv-code-path); C unpacked there by ship_tree_bev_rl.sh", "LT=/home/nvidia/r8ns/nt/launch_tree_r10s3_$C12   # unpacked by r10s3_ship_tree.sh")
r("W=C:/Users/Admin/r10bev_suite_work;", "W=C:/Users/Admin/r10s3_suite_work;")
# the old guard watched ONE pid (the E3 read of 2026-12-04); R10-BEV's driver had to pass a dead pid to get through. Now: any supervisor. The name is split so the remote shell cannot match itself.
BUSY = '''rsh 'A=sup_ref; for p in /proc/[0-9]*; do c=$(tr "\\0" " " < $p/cmdline 2>/dev/null); case "$c" in *"$A"cv7.sh*) echo ALIVE; exit;; esac; done; echo GONE\''''
r('''E3="$(rsh "kill -0 $E3PID 2>/dev/null && echo ALIVE || echo GONE")"''', 'busy() { ' + BUSY + '; }\nE3="$(busy)"')
r('''the E3 read (pid $E3PID: $(rsh "ps -o args= -p $E3PID | cut -c1-110")) is alive: the suite would load a busy box''', "a training supervisor is alive on Thor: the suite would load a busy box")
r("equals the launch tree's; E3 read $E3; folder free", "equals the launch tree's; trainer $E3; folder free")
r('''[ "$(rsh "kill -0 $E3PID 2>/dev/null && echo ALIVE || echo GONE")" = GONE ] || die "the E3 read came alive during the ship''', '''[ "$(busy)" = GONE ] || die "a training supervisor came alive during the ship''')
r("A1XS_PROFILE=r10bev", "A1XS_PROFILE=r10s3-h", 2)
r("#   bash a1x_thor_suite.sh --dry-run", "#   A1XS_COMMIT=<C> bash r10s3_thor_suite.sh --dry-run"); r("#   bash a1x_thor_suite.sh   ", "#   A1XS_COMMIT=<C> bash r10s3_thor_suite.sh   ")
r("(C = faa9ce4a3682 by default)", ""); r("(pass to:  a1x_chain.sh --suite-verdict <that file>)", "(read by r10s3_thor_modes.sh gate)")
r("the E3 read pid is alive;", "a training supervisor is alive;"); r("C:/Users/Admin/a1x_suite_work", "C:/Users/Admin/r10s3_suite_work")
for bad in ("E3PID", "r10bev", "faa9ce4a", "a1x_suite_work"): assert bad not in s.replace("from r10bev_thor_suite_rl.sh", ""), bad
open(sys.argv[2], "w", encoding="utf-8", newline="").write(s); print("written", len(s))
