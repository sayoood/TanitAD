"""Descriptive: is L2_BCE bit-reproducible on CUDA across the PC restart?

Compares the trained weights of the interrupted run (aside) with the current run at the
steps both have. CPU only, one pair at a time, memory-mapped. Decides nothing.
"""
import json
import sys

import torch

A = sys.argv[1]
B = sys.argv[2]


def leaves(o, p=""):
    if torch.is_tensor(o):
        yield p, o
    elif isinstance(o, dict):
        for k in o:
            yield from leaves(o[k], f"{p}/{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from leaves(v, f"{p}/{i}")


def main():
    torch.set_num_threads(1)
    out = {}
    base = None
    for step in map(int, sys.argv[3].split(",")):
        name = f"step{step:05d}.pt"
        a = dict(leaves(torch.load(A + name, map_location="cpu", mmap=True, weights_only=True)))
        b = dict(leaves(torch.load(B + name, map_location="cpu", mmap=True, weights_only=True)))
        if set(a) != set(b):
            sys.exit(f"{name}: different keys {sorted(set(a) ^ set(b))[:5]}")
        if base is None:
            base = a
        diff2 = move2 = 0.0
        ident = 0
        worst = (0.0, "")
        for k in a:
            x, y = a[k].double(), b[k].double()
            if torch.equal(a[k], b[k]):
                ident += 1
            d = (x - y)
            diff2 += float((d * d).sum())
            m = (x - base[k].double())
            move2 += float((m * m).sum())
            mx = float(d.abs().max()) if d.numel() else 0.0
            if mx > worst[0]:
                worst = (mx, k)
        out[name] = {
            "tensors": len(a), "identical": ident,
            "l2_between_runs": diff2 ** 0.5, "l2_moved_from_step0": move2 ** 0.5,
            "ratio": (diff2 / move2) ** 0.5 if move2 else None,
            "max_abs_diff": worst[0], "where": worst[1]}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
