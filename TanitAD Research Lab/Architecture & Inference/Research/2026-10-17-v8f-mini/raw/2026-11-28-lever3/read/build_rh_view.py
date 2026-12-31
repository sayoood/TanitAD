"""build_rh_view.py -- copy the fork's RH rollouts (cards ADD145 fresh H_RQ50KE1, ADD147 aged H_RQ50KE1_P30; seeds 0, 1) under the stage naming into rh_dumps/ and record every file's sha256 (source and copy).
Usage: python build_rh_view.py DEST RECORD.json"""
import json
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/lever3/read")
import l3_aged as A  # noqa: E402

rec = A.build_rh_view(sys.argv[1])
bad = [(f, r) for f, rows in rec.items() for r in rows if r[1] != r[2]]
n = sum(len(v) for v in rec.values())
json.dump({"files": n, "copy_sha_mismatch": len(bad), "record": rec}, open(sys.argv[2], "w"), indent=0)
print("folders", len(rec), "files", n, "mismatch", len(bad))
sys.exit(1 if bad else 0)
