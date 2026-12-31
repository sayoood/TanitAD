#!/usr/bin/env python3
"""wait_any_newer.py EPOCH FILE [FILE ...] -- return 0 as soon as any FILE exists with an mtime newer than EPOCH (poll 60 s, at most 24 h; rc 3 on timeout).
MM 2026-12-04: staggers the recov_v1 cache s1 relaunch behind cache s0 or the end of the chain's G-SUITE, so the two label caches and the suite's
workers do not meet at the box's commit limit again (12-03: both caches died there)."""
import os
import sys
import time

t0 = float(sys.argv[1])
files = sys.argv[2:]
deadline = time.time() + 24 * 3600
while time.time() < deadline:
    for f in files:
        if os.path.isfile(f) and os.path.getmtime(f) > t0:
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "released by", f, flush=True)
            sys.exit(0)
    time.sleep(60)
print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ZZ WAIT TIMEOUT ZZ", files, flush=True)
sys.exit(3)
