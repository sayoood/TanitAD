#!/usr/bin/env python3
"""mc_fetch_meta.py -- B2b: OpenScene trainval METADATA pickles of the 40 HC40 logs -> F:/vdactrk_trk_hc40/navsim_logs/trainval/<log>.pkl.  *** NOT RUN: it downloads (~7.05 GB stream) and needs the PI's go. ***

Source: https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_trainval.tgz (the file the fetch agent streamed, E:/Projects/TanitAD-artifacts/vdactrk/fetch/vdf_meta.py:17).
It streams the archive ONCE (curl | tar r|gz, nothing of the archive is stored) and keeps only members `<...>/<log>.pkl` for logs in HC40.txt (HC40.sha256 checked first).
The archive is UNTRUSTED and NAVSIM's SceneLoader pickle.load()s what it reads, which would execute anything in a hostile pickle.  So every member is first read with a STRICT restricted unpickler
(only builtins containers/scalars, collections.OrderedDict and numpy array reconstruction are allowed; ANY other global RAISES, naming it -- no stubs, unlike vdf_meta.py), the resulting plain
python object is then re-pickled by us and THAT file is what SceneLoader reads.  The original bytes are never written.  A refused global stops the log (logged, exit 3): decide per case, do not widen
the allow-list blindly (--allow module.name adds one name; the run log records it).
Resumable (an existing <log>.pkl is kept), retries the stream up to 6 times.  Also writes <out>/_META_DONE.json {missing_logs, refused}.
    python mc_fetch_meta.py --out F:/vdactrk_trk_hc40/navsim_logs/trainval
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import subprocess
import sys
import tarfile
import time

URL = "https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_trainval.tgz"
CURL = "C:/Windows/System32/curl.exe"
HC40_LIST = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt"
HC40_SHA = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.sha256"
SAFE = {("builtins", n) for n in ("dict", "list", "tuple", "set", "frozenset", "int", "float", "str", "bytes", "bool", "complex", "slice", "bytearray")} | {
    ("collections", "OrderedDict"), ("_codecs", "encode"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar")}


class Refused(Exception):
    pass


def make_unpickler(extra):
    allow = SAFE | set(extra)

    class RU(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in allow:
                return super().find_class(module, name)
            raise Refused(f"{module}.{name}")
    return RU


def read_hc40():
    want = [x.strip() for x in open(HC40_LIST, encoding="utf-8") if x.strip()]
    if hashlib.sha256(open(HC40_LIST, "rb").read()).hexdigest() != open(HC40_SHA, encoding="utf-8").read().split()[0]:
        raise SystemExit("REFUSED: HC40.txt sha256 differs from HC40.sha256")
    if len(want) != 40 or len(set(want)) != 40:
        raise SystemExit("REFUSED: HC40 list is not 40 distinct logs")
    return want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="F:/vdactrk_trk_hc40/navsim_logs/trainval")
    ap.add_argument("--allow", action="append", default=[], help="module.name to add to the unpickler allow-list (recorded)")
    a = ap.parse_args()
    extra = {tuple(x.rsplit(".", 1)) for x in a.allow}
    RU = make_unpickler(extra)
    want = set(read_hc40())
    os.makedirs(a.out, exist_ok=True)
    todo = {l for l in want if not os.path.exists(f"{a.out}/{l}.pkl")}
    refused = {}
    print(f"mc_fetch_meta: want {len(want)} todo {len(todo)} allow-extra {sorted(extra)}", flush=True)
    for attempt in range(6):
        if not todo:
            break
        p = subprocess.Popen([CURL, "-sL", "--fail", URL], stdout=subprocess.PIPE, bufsize=1 << 22)
        try:
            tf = tarfile.open(fileobj=p.stdout, mode="r|gz")
            for m in tf:
                if not m.isfile() or not m.name.endswith(".pkl"):
                    continue
                log = m.name.rsplit("/", 1)[1][:-4]
                if log not in todo:
                    continue
                blob = tf.extractfile(m).read()
                try:
                    obj = RU(io.BytesIO(blob)).load()
                except Refused as e:
                    refused[log] = str(e)
                    todo.discard(log)
                    print(f"REFUSED {log}: global {e}", flush=True)
                    continue
                tmp = f"{a.out}/{log}.pkl.part"
                with open(tmp, "wb") as fo:
                    pickle.dump(obj, fo, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(tmp, f"{a.out}/{log}.pkl")
                todo.discard(log)
                print(f"meta {log} frames={len(obj)} left={len(todo)}", flush=True)
                if not todo:
                    break
        except (tarfile.TarError, OSError, EOFError) as e:
            print(f"STREAM ERROR attempt {attempt}: {type(e).__name__}: {e}", flush=True)
        finally:
            p.kill()
            p.wait()
        if todo:
            time.sleep(10)
    json.dump({"missing_logs": sorted(todo), "refused": refused}, open(f"{a.out}/_META_DONE.json", "w"))
    print(f"META_DONE missing={len(todo)} refused={len(refused)}", flush=True)
    sys.exit(0 if not todo and not refused else 3)


if __name__ == "__main__":
    main()
