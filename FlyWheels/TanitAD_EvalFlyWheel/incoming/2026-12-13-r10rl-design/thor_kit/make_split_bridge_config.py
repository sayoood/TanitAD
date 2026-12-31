#!/usr/bin/env python3
"""R10-RL: make the in-run probe's bridge config for the SPLIT model (MM 2026-12-16).

The in-run probe loads the RL run's EMA checkpoint through ``refcv8_bridge.load_refcv8(ckpt, --config)``; that checkpoint is
SPLIT (rank copy + gen copy, ``--r10-rl-split``), so the bridge config must rebuild the split decoder, and
``r10rl_inrun_probe.make_probe`` refuses a ``--config`` that does not carry ``--r10-rl-split``.  The run's own config.json
cannot serve: it exists only once the run has started (the KT-RL and smoke runs have other ``--out`` dirs), and A1X-C's own
run config names training joins the bridge loader refuses (thor_r10rl_env.sh).  So this takes A1's BRIDGE config (the one
A1X-C's banked reads and the stage-0 probe used; sha256 pinned below) and appends ``--r10-rl-split`` to its argv.  Nothing
else changes.  The base dump keeps the unsplit config (``r10rl_inrun_probe.make_base_dump`` overrides ``--config``).

    python make_split_bridge_config.py --src /home/nvidia/r8ns/ckpt/config.json --out <new file>
Refuses: a source whose sha256 is not the pinned one, an argv that already carries the flag, an existing --out.
"""
import argparse
import hashlib
import json
import os
import sys

SRC_SHA256 = "796fc41520e4f5d9e7a45e4599dd514dbfb143841ca3dd3aa007d03804d350b7"   # thor_r10rl_env.sh CFG_SHA_PIN (card AMENDMENT 1)
FLAG = "--r10-rl-split"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    got = sha256_file(a.src)
    if got != SRC_SHA256:
        print(f"REFUSED: {a.src} sha256 {got} is not the pinned A1 bridge config {SRC_SHA256}")
        return 2
    if os.path.exists(a.out):
        print(f"REFUSED: {a.out} exists")
        return 2
    with open(a.src, encoding="utf-8") as f:
        doc = json.load(f)
    av = doc.get("argv")
    if not isinstance(av, list) or FLAG in av:
        print(f"REFUSED: the source argv is not a list or already carries {FLAG}")
        return 2
    doc["argv"] = list(av) + [FLAG]
    doc["r10rl_split_bridge_config"] = {"source": a.src, "source_sha256": got, "added": [FLAG], "by": "make_split_bridge_config.py"}
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, a.out)
    print(f"ZZSPLITCFG-OK {a.out} sha256 {sha256_file(a.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
