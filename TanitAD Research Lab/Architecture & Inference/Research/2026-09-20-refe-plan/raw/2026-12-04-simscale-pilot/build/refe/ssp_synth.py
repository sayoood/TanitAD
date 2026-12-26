"""Synthetic union index for the SSPOOL tests (tiny: a few MB).  Builds on synth.py (Level 2's fixture): real rows exactly as `synth.make_pool_index`, plus SimScale rows (src = simscale) in logs that
are ALSO real logs (they inherit the real fold) and in new logs (their folds = cv_folds over the new logs only)."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import l2_common as C  # noqa: E402
import safehead_data as D  # noqa: E402
import synth  # noqa: E402

COLS = ["token", "log", "split", "file", "sha256", "src", "fold", "oos", "frames"]


def make_union_index(root: Path, n_real_logs=10, n_tok=6, n_shared=3, n_new=4, ss_per_log=5, seed=0):
    """-> (union_csv, real_csv).  The real rows are BYTE-identical lines of real_csv.  SimScale rows: `ss_per_log` per shared log (fold inherited) and per new log (fold = cv_folds over the new logs)."""
    root = Path(root)
    real_csv = synth.make_pool_index(root / "real", n_logs=n_real_logs, n_tok=n_tok, seed=seed)
    real_lines = real_csv.read_bytes().replace(b"\r\n", b"\n").split(b"\n")
    real_lines = [x for x in real_lines if x]
    real_rows = list(csv.DictReader(open(real_csv, newline="", encoding="utf-8")))
    real_logs = sorted({r["log"] for r in real_rows})
    real_fold = D.cv_folds(real_logs, 5)
    shared = real_logs[:n_shared]
    new_logs = [f"2020.12.{i + 1:02d}.00.00.00_veh-35_{i:05d}_{i + 900:05d}" for i in range(n_new)]      # sort BEFORE the real logs: a union-wide refold then moves real logs
    new_fold = D.cv_folds(new_logs, 5)
    ss_dir = root / "ss"
    ss_dir.mkdir(parents=True, exist_ok=True)
    out_rows = []
    for j, lg in enumerate(shared + new_logs):
        toks = [f"{0xe0 + j:02x}{k:02x}" + "1" * 12 for k in range(ss_per_log)]
        p = ss_dir / f"ss_{lg}.npz"
        synth.make_log_npz(p, lg, toks, "train", seed + 1000 + j)
        h = synth.sha(p)
        fold = real_fold[lg] if lg in real_fold else new_fold[lg]
        for t in toks:
            out_rows.append([t, lg, "train", str(p).replace("\\", "/"), h, "simscale", fold, 0, "|".join(f"{root.as_posix()}/ssimg/{t}/{c}.jpg" for c in C.CAMS)])
    union = root / "index_ss.csv"
    with open(union, "wb") as fh:
        for ln in real_lines:
            fh.write(ln + b"\n")
        for r in out_rows:
            fh.write((",".join(str(x) for x in r) + "\n").encode())
    return union, real_csv


def rewrite_rows(path: Path, out: Path, fn):
    """Read a union csv, apply fn(row dict) -> row dict | None (drop), write `out` (a mutated copy for the deliberate-regression arms)."""
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    new = [fn(dict(r)) for r in rows]
    new = [r for r in new if r is not None]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(new)
    return out
