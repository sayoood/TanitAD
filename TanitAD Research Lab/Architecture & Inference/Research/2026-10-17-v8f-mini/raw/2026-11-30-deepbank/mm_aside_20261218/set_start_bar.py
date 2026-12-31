"""set_start_bar.py -- start the code test at measured own peak + 6 GiB free (10.2) instead of cap + 6 (11.0). Stop floor (6.0) and kill cap (5.0) unchanged.
Byte-level replace, keeps line endings; writes .before_20261217 backups; refuses if a pattern is not found exactly once."""
import shutil, sys
EDITS = [
    ("F:/TanitAD-scratch/rollhist/deepbank/next_recov/codecarry/run_codecarry.py",
     b"cap = CAPS[CAP_I[0]]; G.wait_free(cap + KILL_GIB, 172800, 30);",
     b"cap = CAPS[CAP_I[0]]; G.wait_free(START_GIB, 172800, 30);"),
    ("F:/TanitAD-scratch/rollhist/deepbank/next_recov/codecarry/run_codecarry.py",
     b"KILL_GIB = 6.0",
     b"KILL_GIB = 6.0\nSTART_GIB = 10.2  # 2026-12-17: measured own replay peak 4.1 GiB (dvkey) + 6 GiB free; was cap + 6 = 11.0"),
    ("C:/Users/Admin/deepbank/sup/after_refe.py",
     b'gate("codecarry", 11.0)',
     b'gate("codecarry", 10.2)'),
]
for path in sorted({e[0] for e in EDITS}):
    data = open(path, "rb").read()
    crlf = b"\r\n" in data
    for p, old, new in EDITS:
        if p != path:
            continue
        if crlf:
            new = new.replace(b"\n", b"\r\n")
        if data.count(old) != 1:
            sys.exit(f"{path}: pattern found {data.count(old)} times: {old!r}")
        data = data.replace(old, new)
    shutil.copy2(path, path + ".before_20261217")
    open(path, "wb").write(data)
    print("edited", path, "crlf" if crlf else "lf")
