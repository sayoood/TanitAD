"""watch_b2_marker.py -- dev-box side of card ADD158 amendment 2: polls box 2 every 5 min (one short ssh call, no model turns) and removes only its own
C:/Users/Admin/box2_ship/BOX2_BUSY.txt (checked by its text) once box 2 holds DONE.txt or STOP.txt in D:/tanitad/grid8x20. Exits after that or after 36 h."""
import subprocess
import sys
import time

M = "C:/Users/Admin/box2_ship/BOX2_BUSY.txt"
PS = "if ((Test-Path D:/tanitad/grid8x20/DONE.txt) -or (Test-Path D:/tanitad/grid8x20/STOP.txt)) { 'ENDED' } else { 'RUNNING' }"
t0 = time.time()
while time.time() - t0 < 36 * 3600:
    try:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "tanitad-box2", "powershell", "-NoProfile", "-Command", '"%s"' % PS], capture_output=True, text=True, timeout=90)
        if "ENDED" in r.stdout:
            try:
                if "add158_grid8x20_b2" in open(M, encoding="utf-8").read():
                    import os
                    os.remove(M)
            except OSError:
                pass
            print("ended, marker removed", time.strftime("%FT%TZ", time.gmtime()), flush=True)
            sys.exit(0)
    except Exception as ex:                                                                     # noqa: BLE001
        print("poll error", type(ex).__name__, flush=True)
    time.sleep(300)
