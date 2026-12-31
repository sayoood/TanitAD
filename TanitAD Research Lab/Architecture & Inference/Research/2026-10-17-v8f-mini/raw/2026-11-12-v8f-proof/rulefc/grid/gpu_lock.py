"""gpu_lock.py -- card ADD158: the dev-box GPU turn and lock, with the semantics of stage2_sft.take_lock / release (lock file created exclusively, only while no
chain-active marker exists; released only on an exact content match).

  python -I gpu_lock.py wait-turn <turn file>    waits until the coordinator's turn file exists (ADD158 goes after lever 3 and card ADD156)
  python -I gpu_lock.py take <me>                waits for the lock and takes it; prints the content written
  python -I gpu_lock.py release <content>        releases it if it holds exactly <content>
"""
import json
import os
import socket
import sys
import time

LOCK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock"
MARK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.chain_active"


def take(me, lock=LOCK, mark=MARK, poll=60):
    content = json.dumps({"job": me, "pid": os.getpid(), "host": socket.gethostname(), "acquired": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    n = 0
    while True:
        if not os.path.exists(mark):
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, content.encode())
                os.close(fd)
                return content
            except FileExistsError:
                pass
        n += 1
        if n % 30 == 1:
            print("waiting for the GPU lock", time.strftime("%T"), flush=True)
        time.sleep(poll)


def release(content, lock=LOCK):
    try:
        if open(lock, encoding="utf-8").read() == content:
            os.remove(lock)
            return True
    except OSError:
        pass
    return False


def wait_turn(path, poll=60):
    n = 0
    while not os.path.exists(path):
        n += 1
        if n % 30 == 1:
            print("waiting for the GPU turn file", path, time.strftime("%T"), flush=True)
        time.sleep(poll)
    return open(path, encoding="utf-8", errors="replace").read()[:300]


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "wait-turn":
        print("TURN", wait_turn(sys.argv[2]).replace("\n", " "), flush=True)
    elif cmd == "take":
        print(take(sys.argv[2]), flush=True)
    elif cmd == "release":
        print("RELEASED" if release(sys.argv[2]) else "NOT-RELEASED", flush=True)
