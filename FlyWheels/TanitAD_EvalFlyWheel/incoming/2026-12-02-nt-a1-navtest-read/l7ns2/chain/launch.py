"""launch.py <script.py> [args]: start a python script fully detached (own process group, no window, stdin NUL), stdout/stderr to logs/<script>.out, write its pid to markers/<script>.pid.
This is the Popen pattern that survives session end on this box (WMI plain Create does not)."""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

script = sys.argv[1]
name = os.path.splitext(os.path.basename(script))[0]
out = open(f"{LOGS}/{name}.out", "ab")
p = subprocess.Popen([PY, "-u", f"{CHAIN}/{script}"] + sys.argv[2:], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                     creationflags=0x08000200, close_fds=True, cwd=CHAIN)
with open(f"{MARK}/{name}.pid", "w") as f:
    f.write(str(p.pid))
print("launched", name, p.pid)
