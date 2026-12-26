"""Packed per-record storage for the agent joins (refcv9 E3 worker-memory fix).

WHY (MEASURED 2026-12-02 on Thor, ``TanitAD-artifacts/mm/r9e3_memwork.tsv``): E3's six DataLoader workers
grew by +1.10 GiB per 1,000 steps (r=0.76) until the kernel OOM-killed the trainer. The 2-D agent join
(``train_p8_occupancy.JoinFileReader``: 433,040 records / 12.1 M boxes) and the 3-D join
(``agent_cuboid_gt.AgentJoin3D``) kept ONE PYTHON OBJECT PER RECORD (an ``ndarray`` per record in four dicts,
object arrays of ``str``, a dict of ``(cz, h)`` tuples of floats ...). Reading a Python object WRITES its
reference count, so under ``fork`` every first touch of a record copies the 4 KiB page holding that object
header out of the parent's copy-on-write image into the worker. The cost is paid per DISTINCT record touched
(432 k records), so it keeps growing for hundreds of thousands of samples per worker and a relaunch (fresh
workers) resets it. Pure data: no sample changes.

HERE: the records live in a few flat ``numpy`` arrays (numbers and fixed-width strings, which hold no Python
objects) plus an ``offsets`` array; a lookup builds the record's array from a slice on demand and the result
is garbage once the sample is built. The only Python objects that survive are one tuple per CLIP (a few
thousand), which is bounded and touched within the first few hundred samples.

Bit-identity contract: every value, dtype and shape that the dict-of-objects storage returned is returned
here (``tests/test_packed_records.py``).
"""
from __future__ import annotations

import numpy as np


class _NumCol:
    """Flat numeric column: ``[N_rows(, width)]`` + per-record ``offsets`` + per-record original ``ndim``."""

    def __init__(self, arrs, width=None):
        n = len(arrs)
        dt = None
        cnt = np.empty(n, np.int64)
        nd = np.empty(n, np.int8)
        for i, a in enumerate(arrs):
            if dt is None:
                dt = a.dtype
            elif a.dtype != dt:
                raise TypeError("mixed dtypes in one column: %s vs %s" % (dt, a.dtype))
            exp = 2 if width else 1
            if a.ndim not in (exp, 1) or (a.ndim == 2 and a.shape[1] != width):
                raise TypeError("unexpected shape %s for width %r" % (a.shape, width))
            if a.ndim == 1 and width and a.shape[0] != 0:
                raise TypeError("non-empty 1-D array in a width-%d column" % width)
            cnt[i] = a.shape[0]
            nd[i] = a.ndim
        self.width = width
        self.dtype = dt if dt is not None else np.dtype(np.float64)
        self.off = np.zeros(n + 1, np.int64)
        np.cumsum(cnt, out=self.off[1:])
        self.nd = nd
        shape = (int(self.off[-1]),) + ((width,) if width else ())
        self.flat = np.empty(shape, self.dtype)
        for i, a in enumerate(arrs):
            if cnt[i]:
                self.flat[self.off[i]:self.off[i + 1]] = a

    def get(self, i: int) -> np.ndarray:
        a, b = int(self.off[i]), int(self.off[i + 1])
        if a == b:
            tail = (self.width,) if (self.width and self.nd[i] == 2) else ()
            return np.empty((0,) + tail, self.dtype)
        return self.flat[a:b].copy()


class _StrCol:
    """Per-record 1-D arrays of ``str`` (object dtype) as int32 codes into a fixed-width unicode table."""

    def __init__(self, arrs):
        n = len(arrs)
        cnt = np.fromiter((a.shape[0] for a in arrs), np.int64, n)
        self.off = np.zeros(n + 1, np.int64)
        np.cumsum(cnt, out=self.off[1:])
        self.codes = np.empty(int(self.off[-1]), np.int32)
        seen: dict = {}
        for i, a in enumerate(arrs):
            o = int(self.off[i])
            for k, s in enumerate(a.tolist()):
                s = str(s)
                c = seen.get(s)
                if c is None:
                    c = seen[s] = len(seen)
                self.codes[o + k] = c
        # dtype <U<w>: a fixed-width table holds no per-string Python object
        self.table = np.asarray(list(seen), dtype=np.str_) if seen else np.empty(0, np.str_)

    def get(self, i: int) -> np.ndarray:
        a, b = int(self.off[i]), int(self.off[i + 1])
        out = np.empty(b - a, dtype=object)
        if b > a:
            out[:] = self.table[self.codes[a:b]].tolist()   # fresh str objects, equal values
        return out


class PackedMap:
    """``(clip_id, frame) -> value`` over a dict of records, without a Python object per record.

    ``cols``: a tuple of ``(extract, kind, width)`` with ``kind`` ``"num"`` or ``"str"``; ``extract(record)``
    gives that column's per-record array. ``compose(col_values)`` builds the value (default: the single
    column's array, or the tuple of arrays). Read-only; ``keys()`` / ``get`` / ``in`` / ``len`` / ``[]`` like the dict.
    """

    def __init__(self, d: dict, cols, compose=None):
        keys = sorted(d)
        recs = [d[k] for k in keys]
        self._cols = []
        for extract, kind, width in cols:
            arrs = [extract(r) for r in recs]
            self._cols.append(_NumCol(arrs, width) if kind == "num" else _StrCol(arrs))
        self._compose = compose
        self._n = len(keys)
        clips: dict = {}
        i = 0
        while i < len(keys):
            cid = keys[i][0]
            j = i
            while j < len(keys) and keys[j][0] == cid:
                j += 1
            clips[cid] = (np.fromiter((k[1] for k in keys[i:j]), np.int64, j - i), i)
            i = j
        self._clips = clips

    def _index(self, key):
        cid, fi = key
        ent = self._clips.get(cid)
        if ent is None:
            return None
        frames, start = ent
        j = int(np.searchsorted(frames, int(fi)))
        if j < frames.shape[0] and int(frames[j]) == int(fi):
            return start + j
        return None

    def get(self, key, default=None):
        i = self._index(key)
        if i is None:
            return default
        vals = [c.get(i) for c in self._cols]
        if self._compose is not None:
            return self._compose(vals)
        return vals[0] if len(vals) == 1 else tuple(vals)

    def __getitem__(self, key):
        i = self._index(key)
        if i is None:
            raise KeyError(key)
        return self.get(key)

    def __contains__(self, key):
        try:
            return self._index(key) is not None
        except (TypeError, ValueError):
            return False

    def __len__(self):
        return self._n

    def keys(self):
        for cid, (frames, _s) in self._clips.items():
            for f in frames.tolist():
                yield (cid, f)

    __iter__ = keys
