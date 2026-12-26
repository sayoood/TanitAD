"""Synthetic cache + index_l2 for the Level 2 tests (tiny: ~25 MB at most)."""
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import l2_common as C  # noqa: E402,F401
import numpy as np

D = C.D


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make_log_npz(path, log, tokens, split, seed):
    g = np.random.default_rng(seed)
    n = len(tokens)
    logits = g.normal(0, 1.5, (n, 64, 6)).astype(np.float32)
    nc = g.choice([0.0, 0.5, 1.0], size=(n, 64), p=[.2, .1, .7]).astype(np.float32)
    dac = g.choice([0.0, 1.0], size=(n, 64), p=[.2, .8]).astype(np.float32)
    ttc = g.choice([0.0, 1.0], size=(n, 64), p=[.2, .8]).astype(np.float32)
    c = g.choice([0.0, 1.0], size=(n, 64), p=[.1, .9]).astype(np.float32)
    ddc = g.choice([0.0, 0.5, 1.0], size=(n, 64)).astype(np.float32)
    ep = g.random((n, 64)).astype(np.float32)
    pdms = (nc * dac * (5 * ep + 5 * ttc + 2 * c) / 12.0).astype(np.float32)
    np.savez(path, log=np.array(log), token=np.array(tokens), split=np.array(split), props=g.normal(0, 1, (n, 64, 20, 3)).astype(np.float32), props8=np.zeros((n, 64, 8, 3), np.float32),
             logits=logits, pick=D.select(logits).astype(np.int64), s=np.zeros((n, 64, 4), np.float32), tr_nc=nc, tr_dac=dac, tr_ttc=ttc, tr_c=c, tr_ddc=ddc, tr_ep=ep, tr_pdms=pdms)


def make_pool_index(root: Path, n_logs=10, n_tok=6, seed=0, oos_logs=2):
    """-> path of an index_l2.csv over n_logs logs (own npz each), fold = sorted mod 5, `oos` on the first `oos_logs` logs."""
    root.mkdir(parents=True, exist_ok=True)
    logs = [f"2021.06.{i + 1:02d}.00.00.00_veh-35_{i:05d}_{i + 100:05d}" for i in range(n_logs)]
    fold = D.cv_folds(logs, 5)
    rows = []
    for i, lg in enumerate(logs):
        toks = [f"{i:02x}{j:02x}" + "0" * 12 for j in range(n_tok)]
        p = root / f"{lg}.npz"
        make_log_npz(p, lg, toks, "train", seed + i)
        h = sha(p)
        for t in toks:
            rows.append([t, lg, "train", str(p).replace("\\", "/"), h, "x150", fold[lg], int(i < oos_logs), "|".join(f"{root.as_posix()}/f/{lg}/{c}/{t}.jpg" for c in C.CAMS)])
    idx = root / "index_l2.csv"
    with open(idx, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["token", "log", "split", "file", "sha256", "src", "fold", "oos", "frames"])
        w.writerows(rows)
    return idx
