"""Pod-side: index_l2.csv (Windows paths) -> index_pod_l2.csv. file/sha256 -> the compact label table; frames -> /workspace/refe/frames/<log>/<CAM>/<name>. Pool then runs UNCHANGED.
usage: make_pod_index.py <index_l2.csv> <labels7760.npz> <out.csv>"""
import csv, sys, hashlib
BS = chr(92)
src, tab, out = sys.argv[1:4]
sha = hashlib.sha256(open(tab, "rb").read()).hexdigest()
rows = list(csv.DictReader(open(src, newline="", encoding="utf-8")))
for r in rows:
    r["file"], r["sha256"] = tab, sha
    r["frames"] = "|".join("/workspace/refe/frames/" + "/".join(p.replace(BS, "/").split("/")[-3:]) for p in r["frames"].split("|"))
w = csv.DictWriter(open(out, "w", newline="", encoding="utf-8"), fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(rows), sha)
