"""trainb.py -- card ADD162 arm TRAIN-B: training clips 201-400 in TRAIN-200's order, through ADD161's tools UNEDITED (path-only wrapper).

  python -I trainb.py select    -> C:/Users/Admin/wua_work/trainb/SELECT.json + KB1.json (0 clips shared with TRAIN-200)
  python -I trainb.py inputs    -> trainb/inputs/ = copies of train/inputs (sha256-equal), read by wua_train_labels
  python -I trainb.py kt1       -> trainb/KT1.json (wua_train_extract.cmd_kt1)
  python -I trainb.py extract   -> trainb/ext/ (wua_train_extract.cmd_run; box-2 chunks deleted after use, logged in trainb/deleted.txt)
  python -I trainb.py labels    -> trainb/labels/WUA_LABELS.npz (wua_train_labels.main)

The only changes: the module path TW of both tools points at trainb, and the selection takes positions 201-400 (0-based 200:400) of the SAME order.
The chunk folder stays the extractor's own C:/Users/Admin/wua_work/train/clips_tmp (its cleanup deletes that literal path).
"""
import argparse, hashlib, json, os, shutil, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np

sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua/train")
TA = "C:/Users/Admin/wua_work/train"
TB = "C:/Users/Admin/wua_work/trainb"
LO, HI = 200, 400


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def cmd_select():
    inp = TA + "/inputs"
    man = [json.loads(l) for l in open(inp + "/manifest.jsonl")]
    z = np.load(inp + "/lead_train4572.npz", allow_pickle=True)
    has_rows = set(str(s) for s in z["sha12"])
    cand = [r for r in man if r["sha12"] in has_rows]
    cand.sort(key=lambda r: hashlib.sha256(r["clip"].encode()).hexdigest())   # the order of wua_train_extract.cmd_select
    sel = cand[LO:HI]
    out = {"card": "ADD162", "arm": "TRAIN-B", "rule": "clips of cache_full/train with v9 lead rows, ordered by sha256(clip id) hex ascending, positions %d-%d" % (LO + 1, HI),
           "n_manifest": len(man), "n_with_lead_rows": len(cand), "clips": [{"clip": r["clip"], "sha12": r["sha12"], "file": r["file"], "bytes": r["bytes"]} for r in sel],
           "manifest_sha256": sha(inp + "/manifest.jsonl"), "lead_file_sha256": sha(inp + "/lead_train4572.npz")}
    out["clips_sha256"] = hashlib.sha256("\n".join(sorted(c["clip"] for c in out["clips"])).encode()).hexdigest()
    os.makedirs(TB, exist_ok=True)
    json.dump(out, open(TB + "/SELECT.json", "w"), indent=1)
    A = json.load(open(TA + "/SELECT.json"))
    a_first = [c["clip"] for c in sorted(A["clips"], key=lambda c: hashlib.sha256(c["clip"].encode()).hexdigest())]
    kb1 = {"n_trainb": len(sel), "n_train200": len(A["clips"]), "n_shared": len(set(a_first) & set(c["clip"] for c in out["clips"])),
           "train200_equals_positions_1_200": a_first == [r["clip"] for r in cand[:LO]]}
    kb1["PASS"] = bool(kb1["n_shared"] == 0 and kb1["n_trainb"] == 200 and kb1["train200_equals_positions_1_200"])
    json.dump(kb1, open(TB + "/KB1.json", "w"), indent=1)
    print(json.dumps({**{k: v for k, v in out.items() if k != "clips"}, "kB1": kb1}, indent=1))
    return 0 if kb1["PASS"] else 1


def cmd_inputs():
    os.makedirs(TB + "/inputs", exist_ok=True)
    res = {}
    for f in ("manifest.jsonl", "lead_train4572.npz", "lead_eval139.npz"):
        shutil.copyfile(TA + "/inputs/" + f, TB + "/inputs/" + f)
        res[f] = sha(TA + "/inputs/" + f) == sha(TB + "/inputs/" + f)
    print(json.dumps(res))
    return 0 if all(res.values()) else 1


def _tx():
    import wua_train_extract as TX
    TX.TW = TB
    TX.INP = TB + "/inputs"
    return TX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "inputs", "kt1", "extract", "labels"))
    a = ap.parse_args()
    os.makedirs(TB, exist_ok=True)
    if a.cmd == "select":
        return cmd_select()
    if a.cmd == "inputs":
        return cmd_inputs()
    if a.cmd == "kt1":
        return _tx().cmd_kt1(None)
    if a.cmd == "extract":
        return _tx().cmd_run(argparse.Namespace(limit=0))
    import wua_train_labels as TL
    TL.TW = TB
    return TL.main() or 0


if __name__ == "__main__":
    sys.exit(main() or 0)
