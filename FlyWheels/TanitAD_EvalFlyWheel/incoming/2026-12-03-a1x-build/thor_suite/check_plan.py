"""check_plan.py <plan_dir> <git_dir> <tip40> <cand40> -- DEV-BOX proof that the plan tests the commit.

Extracts tree_tip.tar, applies overlay.tar, and requires that for EVERY path under stack/ and taniteval/ the resulting bytes hash (git blob id,
no filters) to the blob C has -- same path set, same bytes. Also requires TIP's own tree (the tar before the overlay) to equal TIP's blobs, and the
plan's overlay list to equal the stack/taniteval diff TIP..C (no deletions). Prints a last line  `CHECK_PLAN: PASS|FAIL`."""
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

plan_dir, gd, tip, cand = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
ROOTS = ("stack", "taniteval")


def git(*a, inp=None):
    return subprocess.run(["git", "--git-dir", gd, "-c", "core.autocrlf=false", *a], check=True, capture_output=True, input=inp).stdout


def blobs(sha):
    out = {}
    for ln in git("ls-tree", "-r", "-z", sha, *ROOTS).split(b"\0"):
        if ln:
            meta, path = ln.split(b"\t", 1)
            out[path.decode()] = meta.split()[2].decode()
    return out


def blob_id(b: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


bad = []
tipb, candb = blobs(tip), blobs(cand)
tree = {}
with tarfile.open(plan_dir / "tree_tip.tar") as tf:
    for m in tf.getmembers():
        if m.isfile() and m.name.split("/")[0] in ROOTS:
            tree[m.name] = blob_id(tf.extractfile(m).read())
if tree != tipb:
    bad.append(f"TIP archive != TIP blobs: only_tar {sorted(set(tree) - set(tipb))[:3]} only_git {sorted(set(tipb) - set(tree))[:3]} "
               f"differ {[p for p in tree if p in tipb and tree[p] != tipb[p]][:3]}")
ov = {}
with tarfile.open(plan_dir / "overlay.tar") as tf:
    for m in tf.getmembers():
        if m.isfile():
            assert m.name.startswith("overlay/"), m.name
            ov[m.name[len("overlay/"):]] = blob_id(tf.extractfile(m).read())
cand_tree = dict(tree)
cand_tree.update(ov)
if cand_tree != candb:
    bad.append(f"TIP+overlay != CAND blobs: only_tree {sorted(set(cand_tree) - set(candb))[:3]} only_cand {sorted(set(candb) - set(cand_tree))[:3]} "
               f"differ {[p for p in cand_tree if p in candb and cand_tree[p] != candb[p]][:3]}")
want = sorted(p for p in candb if tipb.get(p) != candb[p])
if sorted(ov) != want:
    bad.append(f"overlay list {sorted(ov)} != TIP..C diff {want}")
if [p for p in tipb if p not in candb]:
    bad.append("C deletes a path TIP has")
plan = json.loads((plan_dir / "plan_thor.json").read_text(encoding="utf-8"))
if plan["tip"] != tip or plan["cand"] != cand:
    bad.append("plan_thor.json tip/cand differ from the arguments")
for p, md5 in plan["overlay_md5"].items():
    if hashlib.md5(git("show", f"{cand}:{p}")).hexdigest() != md5:
        bad.append(f"overlay md5 {p}")
print(f"tip files {len(tipb)} | cand files {len(candb)} | overlay {sorted(ov)} | cand-stage test files "
      f"{len(plan['stages']['CAND']['stack'])}+{len(plan['stages']['CAND']['taniteval'])} | tip-stage {len(plan['stages']['TIP']['stack'])}+{len(plan['stages']['TIP']['taniteval'])}")
for b in bad:
    print("BAD:", b)
print("CHECK_PLAN:", "FAIL" if bad else "PASS")
sys.exit(1 if bad else 0)
