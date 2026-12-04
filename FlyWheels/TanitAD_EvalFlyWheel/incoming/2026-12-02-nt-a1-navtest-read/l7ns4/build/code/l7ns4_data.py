"""l7ns4_data -- L7-NS-4 Stage A data: survivors, top-K, labels, folds, the Sattolo derangement (PREREG sec. 3, 5, 6.1, 10).

Never opens a metric cache (C-LEAKIN: the static check ``assert_no_scorer_imports`` runs in the tests).  Features come from L7-NS-3's builder
(``l7ns2_rerank.build_X32``, unedited); the kit directories are found through ``L7NS_KIT_DIRS`` or the defaults below.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KIT_DEFAULT = ("E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns2_build/code", "E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns3_build/code",
               "E:/Projects/TanitAD-artifacts/mm/x2pod/fanhead_build/code")
N_CAND = 149
K_FOLDS = 5
LABEL_ORDER = ("nc", "dac", "ttc", "c", "ep", "ddc", "pdms")
RANK_KEYS = ("sel_score_v3", "sel_score")


def add_kit_paths() -> None:
    dirs = [d for d in os.environ.get("L7NS_KIT_DIRS", "").split(";") if d] or list(KIT_DEFAULT)
    for d in dirs + [HERE]:
        if os.path.isdir(d) and d not in sys.path:
            sys.path.append(d)


def kit():
    """-> (R2 = l7ns2_rerank, FH = fan_headroom).  Lazy: the pure parts of this module (and its tests) need no kit."""
    add_kit_paths()
    import l7ns2_rerank as R2  # noqa: WPS433
    return R2, R2.FH


# ---------------------------------------------------------------------------------------------------------------------
def e9_survivors(fan: dict) -> np.ndarray:
    """[T, 149] bool: the finite entries of A1's e9 ranking (``fan_dump_mask.e9_rank_np``); REFUSES a fan dump without the mask keys (the OLD bank fan)."""
    add_kit_paths()
    from fan_dump_mask import e9_rank_np
    for k in ("sel_score_v3", "reach_keep", "ceil_keep", "r8_emit_keep"):
        if k not in fan:
            raise ValueError(f"fan dump carries no {k!r}: it is the OLD dump; run the mask re-dump (W2) first")
    return np.stack([np.isfinite(e9_rank_np(fan["sel_score_v3"][i], fan["reach_keep"][i], fan["ceil_keep"][i], fan["r8_emit_keep"][i]))
                     for i in range(len(fan["sel_idx"]))])


def topk_indices(score: np.ndarray, keep: np.ndarray, k: int) -> tuple:
    """(idx [T,k] int64, valid [T,k] bool).  Survivors sorted by ``score`` descending, ties -> lower candidate index (stable).  Short rows pad with the row's best
    index and valid False."""
    s = np.where(keep, np.asarray(score, np.float64), -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")[:, :k]
    valid = np.take_along_axis(keep, order, axis=1)
    order = np.where(valid, order, order[:, :1])
    return order.astype(np.int64), valid


def gather(a: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """a [T, 149, ...] -> [T, k, ...] at idx [T, k]."""
    ix = idx.reshape(idx.shape + (1,) * (a.ndim - 2))
    return np.take_along_axis(a, ix, axis=1)


def labels_array(sub: dict) -> np.ndarray:
    """[T, 149, 7] float32 in LABEL_ORDER from the scorer's per-token dict (keys nc dac ttc c ep ddc pdms, each [T, 149])."""
    return np.stack([np.asarray(sub[k], np.float32) for k in LABEL_ORDER], axis=-1)


def fold_of_logs(log_names: list, token_logs: list) -> np.ndarray:
    """L7-NS-3's rule: fold = rank of the token's log in ``log_names`` mod 5."""
    rank = {str(l): i for i, l in enumerate(log_names)}
    return np.asarray([rank[str(l)] % K_FOLDS for l in token_logs], np.int64)


def sattolo(n: int, seed: int) -> np.ndarray:
    """A derangement of range(n) that is ONE cycle (Sattolo): perm[i] != i for every i.  Used to permute whole label sets across tokens (C-RED)."""
    rng = np.random.default_rng(int(seed))
    p = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i))
        p[i], p[j] = p[j], p[i]
    return p


def assert_fold_disjoint(fold: np.ndarray, logs: list) -> None:
    """C-FOLD: every log in exactly one fold."""
    seen = {}
    for f, l in zip(fold.tolist(), logs):
        if seen.setdefault(str(l), f) != f:
            raise AssertionError(f"log {l} appears in folds {seen[str(l)]} and {f}")


def assert_logs_disjoint_from(train_logs, forbidden_logs, what: str) -> None:
    both = set(map(str, train_logs)) & set(map(str, forbidden_logs))
    if both:
        raise AssertionError(f"C-FOLD: {len(both)} training logs are in {what}: {sorted(both)[:3]}")


def inner_folds(logs_train: list, k: int = 4) -> np.ndarray:
    """Inner split of one outer fold's training tokens: rank of the log in its sorted order mod k (deterministic, log-disjoint)."""
    uniq = sorted(set(map(str, logs_train)))
    r = {l: i for i, l in enumerate(uniq)}
    return np.asarray([r[str(l)] % k for l in logs_train], np.int64)


def build_features_topk(fan: dict, q: np.ndarray, idx: np.ndarray, chunk: int = 250) -> np.ndarray:
    """[T, k, 407] float32: L7-NS-3's ``build_X32`` per token chunk, then gather the top-k rows.  Peak memory = one chunk's 149-row float64 block."""
    R2, _ = kit()
    T = len(idx)
    out = np.empty((T, idx.shape[1], R2.N_FEATURES), np.float32)
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        # "token" too: R2.build_X32 takes its row count from fan["token"] (MM fix 2026-12-04: the first real mint died on KeyError 'token').
        sub = {k: np.asarray(fan[k])[a:b] for k in ("token",) + tuple(R2.R0.FAN_KEYS_USED)}
        X, names = R2.build_X32(sub, np.asarray(q)[a:b])
        assert len(names) == R2.N_FEATURES
        out[a:b] = gather(X.reshape(b - a, N_CAND, -1), idx[a:b]).astype(np.float32)
    return out


FORBIDDEN_IMPORT_FRAGMENTS = ("navsim", "metric_cache", "navtrain_cache_score", "fan_headroom.score", "score_main")


def assert_no_scorer_imports(path: str) -> None:
    """C-LEAKIN static check: the module source imports nothing from the scorer / metric-cache code."""
    src = open(path, encoding="utf-8").read().splitlines()
    for ln in src:
        s = ln.strip()
        if s.startswith(("import ", "from ")) and any(f in s for f in FORBIDDEN_IMPORT_FRAGMENTS):
            raise AssertionError(f"C-LEAKIN: {os.path.basename(path)} imports {s!r}")
