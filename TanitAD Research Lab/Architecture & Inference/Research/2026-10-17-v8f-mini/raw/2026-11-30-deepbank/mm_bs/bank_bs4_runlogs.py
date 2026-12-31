"""bank_bs4_runlogs.py (MM, 2026-12-13) -- copy the W 4.0 arms' small run records into deepbank/run_logs/bs4_train/ (as T6's run_logs/t6_train/)
and write CKPT_SHA256.txt for each ckpt_last.pt (the checkpoints stay on C: as before; only their sha256 is banked). Copies, never moves.
Skips any file whose name contains 'tok' (launch tokens stay in the run folder) and anything > 2 MB."""
import glob, hashlib, os, shutil, sys

RUNS = "C:/Users/Admin/lever3/runs"
OUT = "F:/TanitAD-scratch/rollhist/deepbank/run_logs/bs4_train"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


os.makedirs(OUT, exist_ok=True)
lines, n = [], 0
for arm in ("BS4_s0", "BS4_s1"):
    D = f"{RUNS}/{arm}"
    pats = ["argv.json", "train.log", "train_chain.log", "gate_mint.log", "ARM_DONE", "train/summary.json", "train/train_log.jsonl",
            "train/selfcheck.json", "train/argv.json", "selfcheck/*.json", "gpu_smoke/*.json", "gpu_smoke/*.log", "gate/checks.json",
            "train_attempt1_oom_2140Z/selfcheck.json"]
    for pat in pats:
        for p in sorted(glob.glob(f"{D}/{pat}")):
            b = os.path.basename(p)
            if "tok" in b.lower() or os.path.getsize(p) > 2_000_000 or os.path.getsize(p) == 0:
                continue
            rel = os.path.relpath(p, D).replace("\\", "/").replace("/", "__")
            shutil.copy2(p, f"{OUT}/{arm}__{rel}")
            n += 1
    ck = f"{D}/train/ckpt_last.pt"
    lines.append(f"{sha(ck)}  {os.path.getsize(ck)}  {ck}")
open(f"{OUT}/CKPT_SHA256.txt", "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
print("copied", n, "files to", OUT)
print("\n".join(lines))
