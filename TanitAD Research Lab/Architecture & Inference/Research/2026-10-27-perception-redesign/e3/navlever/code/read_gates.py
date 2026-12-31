"""read_gates.py <ckpt.pt> [...]: print every SMALL tensor (numel <= 8) whose key matches a pattern, straight from a torch zip
checkpoint WITHOUT torch -- a stub unpickler reads data.pkl, and only the matching tensors' storage records are read from the
zip. No GPU, no model build, ~MB of I/O; safe beside a training job. MM 4a3d05, 2026-11-29 (planner-nav lever, stage A1).

Pattern (regex, case-insensitive) defaults to navc|nav.*gate|goal_gate; override with --pat <re>."""
import pickle
import re
import struct
import sys
import zipfile
from collections import OrderedDict

DT = {"FloatStorage": ("f", 4), "BFloat16Storage": ("bf16", 2), "HalfStorage": ("e", 2), "DoubleStorage": ("d", 8),
      "LongStorage": ("q", 8), "IntStorage": ("i", 4), "BoolStorage": ("?", 1)}


class T:
    def __init__(self, st, off, size):
        self.st, self.off, self.size = st, off, tuple(size)

    def numel(self):
        n = 1
        for s in self.size:
            n *= s
        return n


class Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        self.state = s

    def __call__(self, *a, **k):
        return Stub()


def _rebuild(st, off, size, stride=None, *a, **k):
    return T(st, off, size)


class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild
        if name == "_rebuild_parameter":
            return lambda t, *a, **k: t
        if mod == "collections" and name == "OrderedDict":
            return OrderedDict
        if name in DT or name == "UntypedStorage":
            return name
        if mod == "torch" and name in ("float32", "bfloat16", "float16", "float64", "int64", "int32", "bool"):
            return name
        return Stub

    def persistent_load(self, pid):
        # ('storage', storage_type, key, location, numel); storage_type is a name string (stub) or, with
        # UntypedStorage + dtype, resolved below from the dtype string
        _, stype, key, _loc, numel = pid
        return {"type": stype, "key": str(key), "numel": numel}


def walk(o, pre=""):
    if isinstance(o, T):
        yield pre, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, f"{pre}.{k}" if pre else str(k))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from walk(v, f"{pre}[{i}]")


def val(z, root, t):
    st = t.st
    code, w = DT.get(st["type"] if isinstance(st["type"], str) else "", ("f", 4))
    raw = z.read(f"{root}/data/{st['key']}")
    n = t.numel()
    b = raw[t.off * w:(t.off + n) * w]
    if code == "bf16":
        return [struct.unpack("<f", b"\x00\x00" + b[i:i + 2])[0] for i in range(0, len(b), 2)]
    return list(struct.unpack("<" + code * n, b))


def main():
    a = sys.argv[1:]
    pat = "navc|nav.*gate|goal_gate"
    if "--pat" in a:
        i = a.index("--pat")
        pat = a[i + 1]
        del a[i:i + 2]
    rx = re.compile(pat, re.I)
    for p in a:
        with zipfile.ZipFile(p) as z:
            pk = [n for n in z.namelist() if n.endswith("/data.pkl")]
            root = pk[0].rsplit("/", 1)[0]
            obj = U(z.open(pk[0])).load()
            hits = [(k, t) for k, t in walk(obj) if rx.search(k)]
            print(f"== {p} (root {root}; {len(hits)} matching tensors)")
            for k, t in hits:
                if t.numel() <= 8:
                    print(f"  {k} {list(t.size)} {[round(x, 6) for x in val(z, root, t)]}")
                else:
                    print(f"  {k} {list(t.size)} (numel {t.numel()}, not printed)")


if __name__ == "__main__":
    main()
