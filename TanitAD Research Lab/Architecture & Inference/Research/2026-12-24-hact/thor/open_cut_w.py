"""open_cut.py since 2026-12-28 (PI: six cameras): the same call, answered by open_cut2.py, which also keeps the pictures of the cameras beside and behind (around.json -> around/). The first version is open_cut1.py."""
import os, sys
S = "/home/nvidia/hact/open/"; os.execv(sys.executable, [sys.executable, "-u", S + "open_cut2.py", *sys.argv[1:], "--around", S + "around.json", "--around-dir", S + "around"])
