import os, time
LOCK = "C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock"
t_end = time.time() + 900
prev = None; t_prev = time.perf_counter(); n_changes = 0
while time.time() < t_end and n_changes < 8:
    try:
        cur = open(LOCK, encoding="utf-8").read()
    except OSError:
        cur = "ABSENT"
    if cur != prev:
        now = time.perf_counter()
        print(f"{time.strftime('%H:%M:%S', time.gmtime())} after {now - t_prev:9.4f}s -> {cur[:100]}", flush=True)
        prev, t_prev = cur, now; n_changes += 1
    time.sleep(0.005)
print("END", flush=True)
