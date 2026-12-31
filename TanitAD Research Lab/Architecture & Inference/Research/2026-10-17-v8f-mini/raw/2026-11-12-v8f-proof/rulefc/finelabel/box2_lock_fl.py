"""box2_lock_fl.py -- card PREREG_V8F_PROOF_ADD172 (copy of card ADD158 amendment 2 box2_lock.py, lock path D:/tanitad/finelabel): box 2's one-job-at-a-time lock (BOX2_BUSY), in place of the dev box's devbox_gpu.lock.

The lock file is created exclusively; it is released only when its content matches exactly (the semantics of gpu_lock.py of amendment 1).

  python -I box2_lock.py take <me>          creates D:/tanitad/grid8x20/BOX2_BUSY.txt if no BOX2_BUSY* file exists in D:/tanitad; prints the content, or BUSY <path> and rc 3
  python -I box2_lock.py release <content>  removes it if it holds exactly <content>
"""
import glob
import json
import os
import socket
import sys
import time

LOCK = "D:/tanitad/finelabel/BOX2_BUSY.txt"
SCAN = ("D:/tanitad/BOX2_BUSY*", "D:/tanitad/grid8x20/BOX2_BUSY*", "D:/tanitad/finelabel/BOX2_BUSY*", "D:/tanitad/jobs/BOX2_BUSY*")


def others(lock=LOCK, scan=SCAN):
    out = []
    for pat in scan:
        out += [p.replace("\\", "/") for p in glob.glob(pat)]
    return [p for p in out if os.path.abspath(p) != os.path.abspath(lock)]


def take(me, lock=LOCK, scan=SCAN):
    """-> content written, or None when another BOX2_BUSY file (or this lock) exists."""
    if others(lock, scan):
        return None
    content = json.dumps({"job": me, "pid": os.getpid(), "host": socket.gethostname(), "acquired": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    os.write(fd, content.encode())
    os.close(fd)
    return content


def release(content, lock=LOCK):
    try:
        if open(lock, encoding="utf-8").read() == content:
            os.remove(lock)
            return True
    except OSError:
        pass
    return False


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "take":
        c = take(sys.argv[2])
        print(c if c else "BUSY %s" % (others() or [LOCK]), flush=True)
        sys.exit(0 if c else 3)
    elif cmd == "release":
        print("RELEASED" if release(sys.argv[2]) else "NOT-RELEASED", flush=True)
