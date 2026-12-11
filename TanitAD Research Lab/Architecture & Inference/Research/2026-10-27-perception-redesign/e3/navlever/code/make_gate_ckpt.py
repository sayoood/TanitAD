"""make_gate_ckpt.py -- copy a torch checkpoint, overwriting ONE named scalar tensor, and prove nothing else changed.
MM 4a3d05, 2026-11-29 (PREREG_NAVGATE stage B: D1's EMA with ONLY model.core.decoder.navc_gate overwritten).

usage:
  python -X utf8 make_gate_ckpt.py --src model_ema.pt --out gate_G3.pt --key model.core.decoder.navc_gate --value 3.0 \
      [--expect-old 0.183394] [--expect-old-tol 5e-7] [--sidecar gate_G3.json]
  --value keep   writes the SOURCE value back (the GL arm: bit-identical to the source scalar).

The KEY is the dotted path of the nested checkpoint (dict keys joined with '.'), exactly as read_gates.py prints it.
The tool loads the source TWICE (the mutated copy, and an untouched reference), writes the output, RELOADS the written file
and REFUSES (exit 3, nothing left at --out) unless, over the whole structure:
  * the key set is identical at every dict level, and list/tuple lengths match;
  * every tensor other than the target is torch.equal to the reference, with the same dtype and shape;
  * every non-tensor leaf is ==;
  * the target exists, is a tensor with numel 1, and holds the requested value after the write (compared in the tensor's own dtype).
It never overwrites an existing --out and never deletes. Sidecar JSON: source / output sha256, key, old / new value, n tensors checked.
CPU only; loads the whole checkpoint (a 404 MB EMA on Thor: run it under the GPU-free rules, CUDA_VISIBLE_DEVICES=)."""
import argparse
import hashlib
import json
import os
import sys

import torch


class Refused(Exception):
    pass


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def walk(o, pre=""):
    """yield (dotted_path, container, key, leaf) for every non-container leaf; dict / list / tuple are containers."""
    if isinstance(o, dict):
        for k, v in o.items():
            p = f"{pre}.{k}" if pre else str(k)
            if isinstance(v, (dict, list, tuple)):
                yield from walk(v, p)
            else:
                yield p, o, k, v
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            p = f"{pre}[{i}]"
            if isinstance(v, (dict, list, tuple)):
                yield from walk(v, p)
            else:
                yield p, o, i, v


def compare(a, b, key, pre=""):
    """a = reference, b = written-then-reloaded. Returns the number of tensors compared (the target is skipped); raises Refused."""
    n = 0
    if isinstance(a, dict):
        if not isinstance(b, dict) or list(a.keys()) != list(b.keys()):
            raise Refused(f"key set / order differs at '{pre}': {sorted(map(str, a.keys()))[:6]} vs "
                          f"{sorted(map(str, b.keys()))[:6] if isinstance(b, dict) else type(b).__name__}")
        for k in a:
            n += compare(a[k], b[k], key, f"{pre}.{k}" if pre else str(k))
        return n
    if isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            raise Refused(f"list / tuple differs at '{pre}'")
        for i in range(len(a)):
            n += compare(a[i], b[i], key, f"{pre}[{i}]")
        return n
    if torch.is_tensor(a):
        if pre == key:
            return 0
        if not torch.is_tensor(b):
            raise Refused(f"'{pre}' is a tensor in the source and {type(b).__name__} in the output")
        if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape):
            raise Refused(f"'{pre}' dtype/shape differs: {a.dtype}{tuple(a.shape)} vs {b.dtype}{tuple(b.shape)}")
        if not torch.equal(a, b):
            raise Refused(f"'{pre}' differs from the source (a tensor other than the target changed)")
        return 1
    if torch.is_tensor(b):
        raise Refused(f"'{pre}' is {type(a).__name__} in the source and a tensor in the output")
    if hasattr(a, "__dict__") and not isinstance(a, type) and type(a) is type(b) and type(a).__eq__ is object.__eq__:
        return compare(vars(a), vars(b), key, pre + ".__dict__")           # a plain object (a config dataclass without __eq__): compare its fields
    try:
        same = bool(a == b)
    except Exception:
        same = False
    if not same and not (isinstance(a, float) and isinstance(b, float) and a != a and b != b):   # NaN == NaN for a leaf
        raise Refused(f"non-tensor leaf '{pre}' differs: {a!r} vs {b!r}")
    return 0


def find_target(obj, key):
    hits = [(c, k, v) for p, c, k, v in walk(obj) if p == key]
    if not hits:
        raise Refused(f"target key '{key}' does not exist in the checkpoint")
    if len(hits) != 1:
        raise Refused(f"target key '{key}' is ambiguous ({len(hits)} leaves)")
    c, k, v = hits[0]
    if not torch.is_tensor(v):
        raise Refused(f"target '{key}' is {type(v).__name__}, not a tensor")
    if v.numel() != 1:
        raise Refused(f"target '{key}' has numel {v.numel()}, not 1")
    return c, k, v


def make(src, out, key, value, expect_old=None, expect_old_tol=5e-7, sidecar=None):
    """value: float or the string 'keep'. Returns the sidecar dict. Raises Refused; leaves nothing at `out` on refusal."""
    if os.path.abspath(src) == os.path.abspath(out):
        raise Refused("--out is the source")
    if os.path.exists(out):
        raise Refused(f"--out exists: {out} (never overwritten)")
    ref = torch.load(src, map_location="cpu", weights_only=False)
    obj = torch.load(src, map_location="cpu", weights_only=False)           # a second, independent load: the one that is mutated
    _, _, rv = find_target(ref, key)
    c, k, t = find_target(obj, key)
    old = float(t.reshape(-1)[0].item())
    if expect_old is not None and abs(old - float(expect_old)) > expect_old_tol:
        raise Refused(f"source value {old!r} is not {expect_old} +- {expect_old_tol}: wrong checkpoint")
    want = old if value == "keep" else float(value)
    with torch.no_grad():
        t.fill_(want)
    expected = float(torch.tensor(want, dtype=t.dtype).item())              # the requested value as the tensor's dtype represents it
    tmp = out + ".part"
    if os.path.exists(tmp):
        raise Refused(f"{tmp} exists (a previous run died): not touching it")
    try:
        torch.save(obj, tmp)
        back = torch.load(tmp, map_location="cpu", weights_only=False)      # the CHECK reads the FILE, not the in-memory object
        _, _, bt = find_target(back, key)
        got = float(bt.reshape(-1)[0].item())
        if got != expected:
            raise Refused(f"target holds {got!r} after the write, requested {want!r} (as {t.dtype}: {expected!r})")
        if bt.dtype != rv.dtype or tuple(bt.shape) != tuple(rv.shape):
            raise Refused(f"target dtype/shape changed: {rv.dtype}{tuple(rv.shape)} -> {bt.dtype}{tuple(bt.shape)}")
        n = compare(ref, back, key)
        if value == "keep" and not torch.equal(rv, bt):
            raise Refused("keep: the target tensor is not equal to the source")
        os.replace(tmp, out)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)                                                   # our own half-written file (made a few lines above)
        raise
    side = {"schema": "make-gate-ckpt-v1", "src": os.path.abspath(src), "src_sha256": sha256_file(src), "out": os.path.abspath(out),
            "out_sha256": sha256_file(out), "key": key, "dtype": str(t.dtype), "old_value": old, "new_value": got,
            "requested": value if value == "keep" else float(value), "n_tensors_checked_equal": n, "target_checked_separately": True}
    if sidecar:
        with open(sidecar, "w", encoding="utf-8") as f:
            json.dump(side, f, indent=1)
    return side


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--value", required=True, help="a float, or 'keep'")
    ap.add_argument("--expect-old", type=float, default=None)
    ap.add_argument("--expect-old-tol", type=float, default=5e-7)
    ap.add_argument("--sidecar", default=None)
    a = ap.parse_args(argv)
    v = a.value if a.value == "keep" else float(a.value)
    try:
        s = make(a.src, a.out, a.key, v, a.expect_old, a.expect_old_tol, a.sidecar)
    except Refused as e:
        print(f"ZZMAKEGATE-REFUSEDZZ {e}", file=sys.stderr)
        return 3
    print(f"ZZMAKEGATE-OKZZ key={s['key']} old={s['old_value']!r} new={s['new_value']!r} n_equal={s['n_tensors_checked_equal']} out_sha256={s['out_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
