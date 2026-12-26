#!/usr/bin/env python3
"""r9e3_readers.py -- the ALL-WINDOWS, STAMPED paired planner readers the E3 judge (``r9_e3_verdict.py``) needs.  CPU only.  NEW file (E3-READ, 2026-11-29).

    python r9e3_readers.py families --a-dump <R9 seed-S dump> --b-dump <R8 seed-S dump> --seed S --split DEV_HOLD_SPLIT.json --out families_sS.json
    python r9e3_readers.py distkeep --a-dump ... --b-dump ... --seed S --split ... --lead-block B.npz --merge-into families_sS.json --out distkeep_sS.json
    python r9e3_readers.py camblind --a-dump <R9 dump> --b-dump <R9 camera-blind dump> --seed S --split ... --out camblind_sS.json        (W4, delta = refcv9 - blind)
    python r9e3_readers.py egofloor --a-dump <R9 dump> --b-dump <ego-only-floor dump, battery-dump format> --seed S --split ... --out egofloor_sS.json   (W5, delta = refcv9 - floor)

WHY A NEW FILE.  ``r9_e2_families.py`` / ``r9_e2_distkeep.py`` are the registered refcv8 table readers, but they DROP every non-DEV window and stamp nothing the E3 judge reads: the judge
wants ``split`` "all" (design 5.1: four families, W1-W5 on all of eval139), a tier and the ``infer_seed`` of the slot.  Their ``build(..., dev=<set of sha12>)`` takes the kept clip set as a
parameter, so this wrapper passes the union of the two dumps' clips (REFUSED unless that union is exactly DEV + HOLD of the split: 139 clips) and then stamps the document.  No
metric, estimator or row is re-implemented: every row is the E2 reader's (paired episode-cluster bootstrap, B 2000, seed 0, delta = A - B, A = refcv9 / the first arm).
The E2 documents' ``windows`` text ("DEV; HOLD is never read") would be false here, so it is replaced.  STRATEGIC stays ``NOT-SUPPLIED`` (report-only, outside FAM-1).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parents[1] / "scripts", HERE.parent / "r9e2_read"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MODES = ("families", "distkeep", "camblind", "egofloor", "strategic")
WINDOWS_TEXT = "ALL eval139 windows (DEV + HOLD of DEV_HOLD_SPLIT.json; REFCV9_DESIGN 5.1: four families and W1-W5 on all of eval139)"


def _fam():
    import r9_e2_families as F
    return F


def _dk():
    import r9_e2_distkeep as D
    return D


def split_sha12(split_path) -> set:
    j = json.loads(Path(split_path).read_text(encoding="utf-8"))
    dev, hold = {str(x).lower() for x in j["DEV"]["sha12"]}, {str(x).lower() for x in j["HOLD"]["sha12"]}
    if not dev or not hold or dev & hold:
        raise SystemExit(f"[r9e3-readers] REFUSED: {split_path}: DEV / HOLD empty or not disjoint")
    return dev | hold


def all_clip_set(dump_dirs, arm, split_path, fam=None) -> set:
    """Union of the dumps' clip keys (sha12), REFUSED unless it is exactly the split's DEV + HOLD (an incomplete dump would silently narrow 'all')."""
    fam = fam or _fam()
    got = set()
    for d in dump_dirs:
        got |= {fam.sha12(c) for c, _ in fam.load_dump(d, arm)["keys"]}
    want = split_sha12(split_path)
    if got != want:
        raise SystemExit(f"[r9e3-readers] REFUSED: the dumps hold {len(got)} clips, the split's DEV + HOLD {len(want)} ({len(got - want)} unknown, {len(want - got)} missing): "
                         "'all' means all 139 eval episodes")
    return got


def stamp(doc: dict, seed, mode: str) -> dict:
    """Judge stamps: split 'all', tier T1 (kept from the E2 reader, which starts 'T1'), the slot's inference seed.  A tier that is not T1 REFUSES."""
    if not str(doc.get("tier", "")).startswith("T1"):
        raise SystemExit(f"[r9e3-readers] REFUSED: reader tier {doc.get('tier')!r} is not T1")
    doc["split"] = "all"
    doc["infer_seed"] = int(seed)
    doc["windows"] = WINDOWS_TEXT
    doc["e3_reader"] = {"wrapper": Path(__file__).name, "mode": mode, "note": "E2 reader's build() with dev = all 139 clips; no row re-implemented"}
    return doc


def run(mode, a_dump, b_dump, seed, split, *, lead_block=None, merge_into=None, boot=2000, bseed=0, arm_a="os", arm_b="os", min_n=None) -> dict:
    if mode not in MODES:
        raise SystemExit(f"[r9e3-readers] unknown mode {mode!r}")
    F = _fam()
    ka = all_clip_set([a_dump], arm_a, split, F)
    kb = all_clip_set([b_dump], arm_b, split, F)
    keep = ka & kb
    labels = {"families": ("R9", "R8"), "distkeep": ("R9", "R8"), "camblind": ("R9", "R9-camera-blind"), "egofloor": ("R9", "ego-only-floor")}[mode]
    if mode == "distkeep":
        D = _dk()
        doc = D.build(a_dump, b_dump, dev=keep, lead_block=lead_block, arm_a=arm_a, arm_b=arm_b, n_boot=boot, seed=bseed, min_n=min_n, labels=labels)
        doc = stamp(doc, seed, mode)
        if merge_into:
            D.merge_into(merge_into, doc)
            fj = json.loads(Path(merge_into).read_text(encoding="utf-8"))
            if fj.get("infer_seed") != int(seed):
                raise SystemExit(f"[r9e3-readers] REFUSED: --merge-into {merge_into} carries infer_seed {fj.get('infer_seed')!r}, this call reads seed {seed}")
        return doc
    doc = F.build(a_dump, b_dump, mode=("families" if mode == "families" else "camblind"), dev=keep, arm_a=arm_a, arm_b=arm_b, non_dev="refuse", n_boot=boot, seed=bseed, labels=labels)
    return stamp(doc, seed, mode)


def merge_strategic(families_path, pair_path, seed) -> dict:
    """Replace ``rows.STRATEGIC`` of a families JSON written by THIS tool (same seed) by the STRATEGIC block of ``taniteval/tools/strategic_paired.py pair`` (REPORT-ONLY rows beside FAM-1,
    read by the judge's ``strategic_report``; E3 trains --no-strategic so its S-DEC entry is a NOT-COMPUTABLE stamp, carried as a stamp).  REFUSES a different seed or no STRATEGIC block."""
    fp = Path(families_path)
    fj = json.loads(fp.read_text(encoding="utf-8"))
    pj = json.loads(Path(pair_path).read_text(encoding="utf-8"))
    if fj.get("infer_seed") != int(seed) or fj.get("split") != "all" or not isinstance(fj.get("rows"), dict):
        raise SystemExit(f"[r9e3-readers] REFUSED: {fp} is not an all-window families document of seed {seed}")
    if not isinstance(pj.get("STRATEGIC"), dict):
        raise SystemExit(f"[r9e3-readers] REFUSED: {pair_path} has no STRATEGIC block")
    fj["rows"]["STRATEGIC"] = pj["STRATEGIC"]
    fj["STRATEGIC"] = pj["STRATEGIC"]
    fj["strategic_merge"] = {"pair": str(pair_path), "meta": pj.get("_meta")}
    fp.write_text(json.dumps(fj, indent=1, default=float) + "\n", encoding="utf-8")
    return fj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("--a-dump")
    ap.add_argument("--b-dump")
    ap.add_argument("--pair", default=None, help="strategic only: the strategic_paired.py `pair` output")
    ap.add_argument("--seed", type=int, required=True, help="the INFERENCE seed this call reads (0 or 1)")
    ap.add_argument("--split", default=None, help="DEV_HOLD_SPLIT.json")
    ap.add_argument("--lead-block", default=None)
    ap.add_argument("--merge-into", default=None, help="distkeep only: a families JSON written by THIS tool for the same seed (rows added under LONGITUDINAL, in place)")
    ap.add_argument("--arm-a", default="os")
    ap.add_argument("--arm-b", default="os")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--min-n", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.mode == "strategic":
        if not (a.pair and a.merge_into):
            print("[r9e3-readers] REFUSED: strategic needs --pair and --merge-into", file=sys.stderr)
            return 2
        try:
            merge_strategic(a.merge_into, a.pair, a.seed)
        except SystemExit as e:
            print(e, file=sys.stderr)
            return 2
        print(f"[r9e3-readers] strategic rows merged into {a.merge_into}")
        return 0
    if not (a.a_dump and a.b_dump and a.split and a.out):
        print("[r9e3-readers] REFUSED: --a-dump --b-dump --split --out are required", file=sys.stderr)
        return 2
    if a.mode == "distkeep" and not a.lead_block:
        print("[r9e3-readers] REFUSED: distkeep needs --lead-block", file=sys.stderr)
        return 2
    try:
        doc = run(a.mode, a.a_dump, a.b_dump, a.seed, a.split, lead_block=a.lead_block, merge_into=a.merge_into, boot=a.boot, arm_a=a.arm_a, arm_b=a.arm_b, min_n=a.min_n)
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 2
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc, indent=1, default=float) + "\n", encoding="utf-8")
    print(f"[r9e3-readers] {a.mode} seed {a.seed}: n_windows_paired={doc.get('n_windows_paired')} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
