"""watch_fl_marker.py -- dev-box side of card ADD172: polls box 2 every 5 min (one short ssh call, no model turns) and removes only its own
C:/Users/Admin/box2_ship/BOX2_BUSY.txt (checked by its text) once box 2 holds DONE.txt or STOP.txt in D:/tanitad/finelabel. Exits after that or after 40 h.
Writes ENDED <utc> to watch_fl_marker.out; the landing session starts from that and from the chain log."""
import os
import subprocess
import sys
import time

M = "C:/Users/Admin/box2_ship/BOX2_BUSY.txt"
PS = "if ((Test-Path D:/tanitad/finelabel/DONE.txt) -or (Test-Path D:/tanitad/finelabel/STOP.txt)) { 'ENDED' } else { 'RUNNING' }"
t0 = time.time()
while time.time() - t0 < 40 * 3600:
    try:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "tanitad-box2", "powershell", "-NoProfile", "-Command", '"%s"' % PS],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90)
        if "ENDED" in r.stdout:
            try:
                if "add172_finelabel_b2" in open(M, encoding="utf-8").read():
                    os.remove(M)
            except OSError:
                pass
            print("ENDED, marker removed", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), flush=True)
            sys.exit(0)
    except Exception as ex:                                                                     # noqa: BLE001
        print("poll error", type(ex).__name__, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), flush=True)
    time.sleep(300)
print("TIMEOUT 40 h, marker kept", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), flush=True)
