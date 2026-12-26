import subprocess, sys
a = sys.argv[1:]
assert a[2] == "--"
sys.exit(subprocess.call(a[3:]))
