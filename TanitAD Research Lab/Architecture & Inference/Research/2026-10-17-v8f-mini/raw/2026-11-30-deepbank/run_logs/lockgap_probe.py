import os, time, json
LOCK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock"
t_end = time.time() + 480
prev = None; t_prev = time.time(); out = []
while time.time() < t_end:
    try:
        cur = open(LOCK, encoding="utf-8").read()
    except OSError:
        cur = "ABSENT"
    if cur != prev:
        now = time.time()
        out.append((round(now - t_prev, 2), (prev or "")[:90]))
        print(f"{time.strftime('%H:%M:%S', time.gmtime(now))} after {now - t_prev:7.2f}s -> {cur[:90]}", flush=True)
        prev, t_prev = cur, now
    time.sleep(0.2)
print("END")
