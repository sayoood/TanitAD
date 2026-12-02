"""refcv9 E3 worker-memory fix: the agent joins hold NO Python object per record (copy-on-write growth).

MEASURED 2026-12-02 on Thor: E3's six DataLoader workers grew +1.10 GiB per 1,000 steps (r=0.76) until the OOM killer.
Cause: ``JoinFileReader`` (2-D join) and ``AgentJoin3D`` (3-D join) kept one Python object per record; a forked worker
copies the page of every object it reads (refcount write), per DISTINCT record. See ``tanitad/data/packed_records.py``.

Three things are pinned here:
  1. BIT-IDENTITY: every lookup of the packed reader equals the dict-of-objects reader's (value bytes, dtype, shape, order).
  2. THE FIX ITSELF: the storage holds O(clips) Python objects, not O(records), and a lookup returns a FRESH array
     (the dict storage returned the stored object, the very thing a worker's refcount write copies).
  3. THE DELIBERATE-REGRESSION ARM: with packing disabled the pin of (2) turns RED
     (``TANITAD_TEST_UNPACKED=1 pytest tests/test_packed_records.py -k pin`` must FAIL; and ``test_regression_arm_is_detected``
     asserts the same detection in-process).
"""
from __future__ import annotations

import gc
import json
import types
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "stack"), str(REPO / "stack" / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_p8_occupancy as P8                              # noqa: E402
from tanitad.data import packed_records as PR                # noqa: E402
from tanitad.data.agent_cuboid_gt import AgentJoin3D         # noqa: E402

N_CLIPS, N_FRAMES = 14, 40
_UNPACKED = os.environ.get("TANITAD_TEST_UNPACKED") == "1"   # the regression arm


def _write_join(path: Path, with3d: bool = True) -> None:
    rng = np.random.default_rng(7)
    lines = []
    for c in range(N_CLIPS):
        cid = f"00000000-0000-0000-0000-{c:012d}"
        for f in range(-2, N_FRAMES):
            if f % 11 == 5:
                continue                                     # a NO_LABEL gap
            n = 0 if f % 13 == 4 else int(rng.integers(1, 9))   # empty = labelled clear
            ags = []
            for k in range(n):
                a = {"cx": round(float(rng.normal(0, 30)), 4), "cy": round(float(rng.normal(0, 8)), 4),
                     "yaw": round(float(rng.uniform(-3.1, 3.1)), 5), "l": 4.1 + 0.01 * k, "w": 1.8,
                     "occ": int(rng.integers(0, 2)), "track_id": str(100 * c + k),
                     "cls": ["automobile", "bus", "person"][k % 3]}
                if with3d:
                    a["cz"], a["h"] = round(float(rng.uniform(0.5, 2)), 4), round(float(rng.uniform(1, 3)), 4)
                ags.append(a)
            lines.append(json.dumps({"clip_id": cid, "frame": f + 2, "frame_idx": f, "t_s": 0.1 * f, "agents": ags}))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def jpath(tmp_path_factory):
    p = tmp_path_factory.mktemp("join") / "j.jsonl"
    _write_join(p)
    return p


def _build(path, unpacked: bool):
    saved = P8.JoinFileReader._pack_storage
    if unpacked:
        P8.JoinFileReader._pack_storage = lambda self: None   # the OLD structure: one Python object per record
    try:
        return P8.JoinFileReader(path, with_rates=True, with_track_ids=True)
    finally:
        P8.JoinFileReader._pack_storage = saved


def _same(a, b):
    if isinstance(a, tuple):
        assert isinstance(b, tuple) and len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
        return
    assert (a is None) == (b is None)
    if a is None:
        return
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    if a.dtype == object:
        assert a.tolist() == b.tolist() and all(type(v) is str for v in b.tolist())
    else:
        assert a.tobytes() == b.tobytes()


def _keys(path):
    return sorted((json.loads(l)["clip_id"], json.loads(l)["frame_idx"]) for l in path.read_text().splitlines())


def _eid(r, cid):
    return next(u for u, c in r._clip_of_uid.items() if c == cid)


def test_2d_join_bit_identical_to_dict_storage(jpath):
    old, new = _build(jpath, True), _build(jpath, False)
    assert isinstance(new._by_clip, PR.PackedMap) and not isinstance(old._by_clip, PR.PackedMap)
    assert (new.n_records, new.n_clips, new.max_agents_per_frame) == (old.n_records, old.n_clips, old.max_agents_per_frame)
    assert (new.has_classes, new.has_track_ids, new.has_occlusion_flags) == (old.has_classes, old.has_track_ids, old.has_occlusion_flags)
    assert set(new._by_clip.keys()) == set(old._by_clip.keys()) and len(new._by_clip) == len(old._by_clip)
    n_empty = 0
    for cid, fi in _keys(jpath) + [(_keys(jpath)[0][0], 10 ** 6), ("no-such-clip", 0)]:
        e = _eid(old, cid) if cid != "no-such-clip" else 1
        for fn in ("lookup", "lookup_classes", "lookup_track_ids", "lookup_rates"):
            a, b = getattr(old, fn)(e, fi), getattr(new, fn)(e, fi)
            _same(a, b)
        a = old.lookup(e, fi)
        n_empty += int(a is not None and a.shape[0] == 0)
    assert n_empty > 0                                       # the empty (labelled-clear) shape was exercised
    # the raster path rides on lookup()
    e0 = _eid(old, _keys(jpath)[5][0])
    f0 = _keys(jpath)[5][1]
    assert np.array_equal(old.raster(e0, f0), new.raster(e0, f0))


def test_3d_join_bit_identical_to_dict_storage(jpath, monkeypatch):
    new = AgentJoin3D.open(jpath)
    assert isinstance(new._idx, PR.PackedMap)

    def boom(*a, **k):
        raise TypeError("regression arm: no packing")
    monkeypatch.setattr(PR, "PackedMap", boom)
    old = AgentJoin3D.open(jpath)
    assert isinstance(old._idx, dict)
    assert (new.n_lines, new.n_agents, new.n_clips, len(new)) == (old.n_lines, old.n_agents, old.n_clips, len(old))
    assert set(new._idx.keys()) == set(old._idx.keys())
    for (cid, fr) in list(old._idx.keys()) + [("nope", 3)]:
        assert new.has(cid, fr) == old.has(cid, fr)
        ids = list(old._idx.get((cid, fr), {})) + ["ghost-track"]
        for a, b in zip(old.zh(cid, fr, ids), new.zh(cid, fr, ids)):
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        assert dict(old._idx.get((cid, fr), {})) == dict(new._idx.get((cid, fr), {}))
    key = next(iter(new._idx))
    assert list(new._idx[key]) == list(old._idx[key])


def _count_objects(root, limit=10 ** 6) -> int:
    """Python objects reachable from ``root`` (containers walked via gc.get_referents; ndarrays counted, not their buffers)."""
    seen, stack = set(), [root]
    while stack and len(seen) < limit:
        o = stack.pop()
        if id(o) in seen or isinstance(o, (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.MethodType)):
            continue
        seen.add(id(o))
        stack.extend(gc.get_referents(o))
    return len(seen)


def _pin_holds(reader, n_records: int) -> bool:
    """THE PIN: (a) a lookup returns a fresh array, never a stored object; (b) the storage's Python-object count does not scale with records."""
    cid, fi = next(iter(reader._by_clip.keys()))
    e = _eid(reader, cid)
    a, b = reader.lookup(e, fi), reader.lookup(e, fi)
    fresh = a is not b
    n_obj = sum(_count_objects(m) for m in (reader._by_clip, reader._cls_by_clip, reader._tid_by_clip, reader._rates_by_clip))
    bounded = n_obj < n_records             # >= ~2 objects per record in the dict storage, O(clips) here
    return bool(fresh and bounded)


def test_pin_storage_holds_no_python_object_per_record(jpath):
    r = _build(jpath, _UNPACKED)
    assert _pin_holds(r, r.n_records), "the join stores a Python object per record: forked workers copy a page per record read"


def test_regression_arm_is_detected(jpath):
    """Deliberate regression: the OLD structure must turn the pin RED (here: the pin function returns False)."""
    old, new = _build(jpath, True), _build(jpath, False)
    assert _pin_holds(new, new.n_records) is True
    assert _pin_holds(old, old.n_records) is False


def test_3d_pin_and_growth_is_bounded_under_a_long_walk(jpath, monkeypatch):
    j = AgentJoin3D.open(jpath)
    n_rec = len(j)
    assert _count_objects(j._idx) < n_rec                    # O(clips) objects, not O(records)
    # a long random walk over distinct records leaves the storage's object count unchanged (nothing is memoised)
    keys = list(j._idx.keys())
    before = _count_objects(j._idx)
    rng = np.random.default_rng(0)
    for i in rng.permutation(len(keys)).tolist():
        c, f = keys[i]
        j.zh(c, f, list(j._idx.get((c, f), {})))
    assert _count_objects(j._idx) == before


def test_packer_refuses_an_unexpected_shape():
    """The packer REFUSES a shape it cannot hold bit-for-bit (the readers then keep the dict and print it)."""
    d = {("c", 0): np.zeros((2, 5)), ("c", 1): np.zeros((1, 6))}
    with pytest.raises(TypeError):
        PR.PackedMap(d, ((lambda r: r, "num", 6),))
