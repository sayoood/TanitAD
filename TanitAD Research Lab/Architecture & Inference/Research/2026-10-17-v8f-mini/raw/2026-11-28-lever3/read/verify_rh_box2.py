"""verify_rh_box2.py -- compare the sha256 of every file of the dev-box copies (rh_dumps_record.json) with the box-2 hashes (work/box2_<folder>.txt, from read-only Get-FileHash).  Writes rh_dumps_BOX2_VERIFY.json."""
import json
import os

HERE = "F:/TanitAD-scratch/rollhist/lever3/read"
rec = json.load(open(HERE + "/rh_dumps_record.json"))["record"]
SRC = {"RR50E1": "H_RQ50KE1_s%d", "RR50E1P30": "H_RQ50KE1_P30_s%d"}
out, tot, bad = {}, 0, 0
for dst, rows in rec.items():
    form, k = dst[len("I10RH_"):].rsplit("_s", 1)
    sk = SRC[form] % int(k)
    box = {}
    for ln in open(f"{HERE}/work/box2_{sk}.txt", encoding="utf-8"):
        h, _, p = ln.strip().partition(" ")
        box[p.replace("\\", "/").split("/runs/" + sk + "/")[1]] = h
    miss = [r[0] for r in rows if r[0].replace(dst, sk) not in box]
    diff = [r[0] for r in rows if r[0].replace(dst, sk) in box and box[r[0].replace(dst, sk)] != r[2]]
    extra = [p for p in box if p.replace(sk, dst) not in {r[0] for r in rows}]
    out[dst] = {"files_copy": len(rows), "files_box2": len(box), "missing_on_box2": miss[:5], "n_missing": len(miss), "n_differ": len(diff), "differ": diff[:5], "n_box2_not_copied": len(extra)}
    tot += len(rows)
    bad += len(miss) + len(diff) + len(extra)
json.dump({"files": tot, "problems": bad, "per_folder": out}, open(HERE + "/rh_dumps_BOX2_VERIFY.json", "w"), indent=1)
print("files", tot, "problems", bad)
for k, v in out.items():
    print(k, v["files_copy"], v["files_box2"], v["n_missing"], v["n_differ"], v["n_box2_not_copied"])
