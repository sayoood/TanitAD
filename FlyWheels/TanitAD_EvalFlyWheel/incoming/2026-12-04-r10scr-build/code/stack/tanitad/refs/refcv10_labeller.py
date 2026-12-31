"""refcv10 R10-SCR -- the ONLINE PDM labeller for A1-family fans (lag 0). Adapted from REFe P6's `online_labeller.py`
(SPEC_P6_PAPER_FAITHFUL sec. 2-3) with ONE change of input: REFe scores [M, 20, 3] proposals through `executed_plans8`; the
refc fan is [N, 8, 2] ego-frame KNOTS at (0.5, 1, 1.5, 2, 3, 4, 5, 6) s, so a candidate goes through the SAME conversion the
NavSim bridge submits (`taniteval.bench.navsim.bridge.knots_to_navsim`, the spline of the A1 navtest read) and then REFe's
`navsim_pdm_targets.score_plans(parts, plans8)` UNCHANGED (NAVSIM's own simulator + scorer, v1.1).

THREE THINGS IT REFUSES TO DO SILENTLY (all from REFe, each with a deliberate-regression arm in the tests)
* label the wrong proposals: every job carries the sha256 of the fan it was handed and returns the sha256 of the fan it
  scored; the trainer compares both against its own copy. `REFCV10_LAB_MUTATE=stale` hands the worker the PREVIOUS fan -> RED.
* hide a failing labeller: a missing parts file / worker error masks the SAMPLE (counted by reason); a failure fraction above
  `max_fail_frac` raises. `REFCV10_LAB_MUTATE=no_labels` makes every sample unlabelled -> the loss must read EXACTLY 0.0.
* wait forever: `label` raises after `timeout_s`.

Backends: "pdm" (the real thing; needs NAVSIM v1.1 + nuplan-devkit + the metric cache) and "synthetic" (a deterministic
analytic stand-in: a CONTROL for CPU smokes and tests; the r10scr launch profile FORBIDS it).
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import lzma
import os
import pickle
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

TERMS = ("nc", "dac", "ttc", "c", "ep")                 # == refcv10_scorer.TERMS
BACKENDS = ("pdm", "synthetic")
MUTATE_ENV = "REFCV10_LAB_MUTATE"
PARTS_FORMAT = "tanitad.p6parts/1"
N_KNOT = 8
_W: dict = {}


def sha_of(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()


def load_parts(path):
    """The 6-tuple `score_plans` takes. Reads NAVSIM's own MetricCache pickle (raw or lzma) AND REFe's D9 parts format."""
    data = open(path, "rb").read()
    if data[:6] == b"\xfd7zXZ\x00":
        data = lzma.decompress(data)
    obj = pickle.loads(data)
    if isinstance(obj, dict) and obj.get("format") == PARTS_FORMAT:
        return tuple(obj["parts"])
    return (obj.trajectory, obj.ego_state, obj.observation, obj.centerline, list(obj.route_lane_ids), obj.drivable_area_map)


def labels_from_targets(t: dict) -> np.ndarray:
    return np.clip(np.stack([np.asarray(t[c], np.float32) for c in TERMS], -1), 0.0, 1.0).astype(np.float32)


def synthetic_labels(knots: np.ndarray) -> np.ndarray:
    """[N, 8, 2] -> [N, 5] in (0, 1): smooth deterministic functions of the fan (lateral offset, progress, curvature, jerk), so
    labels differ across candidates, move when the fan moves, and the BCE gradient reaches the heads. A CONTROL only."""
    p = np.asarray(knots, np.float64)
    x, y = p[..., 0], p[..., 1]
    lat = np.abs(y).mean(-1)
    prog = x[:, -1]
    curv = np.abs(np.diff(y, 2, axis=-1)).mean(-1)
    jerk = np.abs(np.diff(x, 2, axis=-1)).mean(-1)

    def sig(z):
        return 1.0 / (1.0 + np.exp(-z))
    cols = [sig(2.0 - lat), sig(1.5 - 0.3 * np.abs(y[:, -1])), sig(2.0 - 0.5 * jerk), sig(1.0 + 10.0 * (0.5 - curv)),
            sig(0.05 * prog - 0.5)]
    return np.clip(np.stack(cols, -1), 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------------------------------------ worker side
def _pdm_init(code_dir: str):
    for q in (code_dir,) if code_dir else ():
        if q and q not in sys.path:
            sys.path.insert(0, q)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    import navsim_pdm_targets as PT
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import WeightedMetricIndex as WI
    if "COMFORTABLE" not in WI.__members__:
        raise RuntimeError(f"this navsim is not v1.1 (WeightedMetricIndex = {sorted(WI.__members__)}); score_plans reads v1.1")
    PT._setup()
    from taniteval.bench.navsim.bridge import knots_to_navsim
    _W.update(PT=PT, conv=knots_to_navsim, lru=OrderedDict(), lru_n=8)


def _synth_init(*_a):
    _W.update(PT=None)


def _job(backend: str, meta: dict, knots: np.ndarray) -> dict:
    t0 = time.process_time()
    sha = sha_of(knots)
    if backend == "synthetic":
        if os.environ.get(MUTATE_ENV) == "no_labels":
            return {"labels": None, "sha": sha, "reason": "no_parts", "cpu_s": time.process_time() - t0}
        return {"labels": synthetic_labels(knots), "sha": sha, "reason": None, "cpu_s": time.process_time() - t0}
    path = meta.get("path")
    if not path or not Path(path).is_file():
        return {"labels": None, "sha": sha, "reason": "no_parts", "cpu_s": time.process_time() - t0}
    parts = _W["lru"].get(path)
    if parts is None:
        parts = load_parts(path)
        _W["lru"][path] = parts
        while len(_W["lru"]) > _W["lru_n"]:
            _W["lru"].popitem(last=False)
    else:
        _W["lru"].move_to_end(path)
    plans8 = np.stack([_W["conv"](np.asarray(k, np.float64)) for k in knots]).astype(np.float32)
    labels = labels_from_targets(_W["PT"].score_plans(parts, plans8))
    return {"labels": labels, "sha": sha, "reason": None, "cpu_s": time.process_time() - t0}


class _SubprocPool:
    """N `refcv10_label_worker.py` subprocesses under another interpreter (the NAVSIM venv is not the trainer's)."""

    def __init__(self, python: str, workers: int, code_dir: str):
        import queue
        import subprocess
        self._procs, self._free = [], queue.Queue()
        for _ in range(max(int(workers), 1)):
            p = subprocess.Popen([python, "-u", str(Path(__file__).resolve().parent / "refcv10_label_worker.py"), code_dir],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr)
            self._procs.append(p)
            self._free.put(p)
        self._ex = cf.ThreadPoolExecutor(len(self._procs))

    def submit(self, _fn, backend, meta, knots):
        def run():
            p = self._free.get()
            try:
                pickle.dump((meta, tuple(knots.shape), np.ascontiguousarray(knots, dtype=np.float64).tobytes()), p.stdin, protocol=4)
                p.stdin.flush()
                res = pickle.load(p.stdout)
            finally:
                self._free.put(p)
            if "error" in res:
                raise RuntimeError("label worker: " + res["error"])
            if res.get("labels") is not None:
                res["labels"] = np.frombuffer(res["labels"], dtype=np.float32).reshape(res["labels_shape"]).copy()
            return res
        return self._ex.submit(run)

    def shutdown(self, wait=False, cancel_futures=True):
        self._ex.shutdown(wait=False, cancel_futures=True)
        for p in self._procs:
            try:
                p.stdin.close()
                p.terminate()
            except Exception:                                                        # noqa: BLE001
                pass


# ------------------------------------------------------------------------------------------------ trainer side
class OnlineLabeller:
    def __init__(self, backend: str = "pdm", workers: int = 8, code_dir: str = "", timeout_s: float = 900.0, python: str | None = None,
                 n_cand: int = 149, max_fail_frac: float = 0.02, min_sets_for_fail_check: int = 200):
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.backend, self.workers, self.code_dir = backend, int(workers), code_dir or ""
        self.timeout_s, self.python, self.n_cand = float(timeout_s), python or None, int(n_cand)
        self.max_fail_frac, self.min_sets = float(max_fail_frac), int(min_sets_for_fail_check)
        self._ex = None
        self._prev = None
        self.tot_sets = self.tot_failed = 0
        self.stats = self._fresh()
        self.mutate = os.environ.get(MUTATE_ENV, "")

    @staticmethod
    def _fresh() -> dict:
        return dict(n_sets=0, n_labelled=0, n_no_parts=0, n_failed=0, stall_s=0.0, cpu_s=0.0)

    def _executor(self):
        if self._ex is None:
            n = max(self.workers, 1)
            if self.backend == "synthetic":
                self._ex = cf.ThreadPoolExecutor(n)
            elif self.python:
                self._ex = _SubprocPool(self.python, n, self.code_dir)
            else:
                import multiprocessing as mp
                self._ex = cf.ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_pdm_init, initargs=(self.code_dir,))
        return self._ex

    def close(self):
        if self._ex is not None:
            self._ex.shutdown(wait=False, cancel_futures=True)
            self._ex = None

    def label(self, metas: list, knots: np.ndarray) -> tuple:
        """knots [B, N, 8, 2] float64 (the DETACHED fan the loss is taken on) -> (labels [B, N, 5] f32, mask [B] f32, info).
        Blocks: that wait IS the training stall (accumulated in `stats['stall_s']`)."""
        knots = np.ascontiguousarray(knots, dtype=np.float64)
        B = knots.shape[0]
        if len(metas) != B:
            raise ValueError(f"{len(metas)} metas for {B} fans")
        if self.n_cand == 0:                                        # pinned by the FIRST fan: the extended-fan size is the model's, never typed here
            self.n_cand = int(knots.shape[1])
        if knots.shape[1] != self.n_cand or knots.shape[2:] != (N_KNOT, 2):
            raise ValueError(f"fan {knots.shape}: expected [B, {self.n_cand}, {N_KNOT}, 2]")
        sent = knots
        if self.mutate == "stale" and self._prev is not None and self._prev.shape == knots.shape:
            sent = self._prev                                       # DELIBERATE REGRESSION: the previous micro-batch's fan is labelled
        self._prev = knots.copy()
        ex = self._executor()
        t0 = time.perf_counter()
        futs = [ex.submit(_job, self.backend, m, sent[i]) for i, m in enumerate(metas)]
        shas = [sha_of(knots[i]) for i in range(B)]
        labels = np.zeros((B, self.n_cand, len(TERMS)), np.float32)
        mask = np.zeros(B, np.float32)
        reasons = []
        for i, f in enumerate(futs):
            try:
                r = f.result(timeout=max(self.timeout_s - (time.perf_counter() - t0), 0.001))
            except cf.TimeoutError:
                raise RuntimeError(f"the online labeller did not return within {self.timeout_s:.0f} s (queue stalled)") from None
            except Exception as e:                                  # noqa: BLE001 -- counted, masked, rate-guarded below
                self.stats["n_failed"] += 1
                self.tot_failed += 1
                reasons.append(f"{type(e).__name__}: {str(e)[:120]}")
                continue
            if r["sha"] != shas[i]:
                raise RuntimeError(f"LABEL/FAN IDENTITY VIOLATED on sample {i}: the worker scored a fan that is not the one the trainer "
                                   f"took its loss on (sha {r['sha'][:12]} != {shas[i][:12]}). A stale or misrouted label is refused.")
            self.stats["cpu_s"] += r["cpu_s"]
            if r["labels"] is None:
                self.stats["n_no_parts"] += 1
                reasons.append(r["reason"])
                continue
            labels[i] = r["labels"]
            mask[i] = 1.0
        self.stats["stall_s"] += time.perf_counter() - t0
        self.stats["n_sets"] += B
        self.tot_sets += B
        self.stats["n_labelled"] += int(mask.sum())
        if self.tot_sets >= self.min_sets and self.tot_failed / self.tot_sets > self.max_fail_frac:
            raise RuntimeError(f"the online labeller failed on {self.tot_failed} of {self.tot_sets} sets (> {100 * self.max_fail_frac:.1f} %); "
                               f"last: {reasons[-1:]}")
        return labels, mask, {"reasons": reasons, "latency_s": time.perf_counter() - t0}

    def take_stats(self, reset: bool = True) -> dict:
        s = dict(self.stats)
        if reset:
            self.stats = self._fresh()
        return s
