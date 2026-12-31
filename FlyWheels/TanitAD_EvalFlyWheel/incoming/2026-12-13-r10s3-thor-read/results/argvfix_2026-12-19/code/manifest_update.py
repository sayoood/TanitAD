"""MM 4a3d05 2026-12-19 (D-S3-ARGVFIX-1): rewrite the MANIFEST.tsv blob of each named kit file to its git blob of the bytes on disk.
Usage: python manifest_update.py <kit dir> <rel path> [<rel path> ...]. Each path must have exactly one row; LF only."""
import hashlib, pathlib, sys

kit = pathlib.Path(sys.argv[1])
man = kit / "MANIFEST.tsv"
text = man.read_bytes().decode("utf-8")
assert "\r\n" not in text
rows = text.split("\n")
for rel in sys.argv[2:]:
    b = (kit / rel).read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
    hits = [i for i, r in enumerate(rows) if r.split("\t")[0] == rel]
    assert len(hits) == 1, (rel, hits)
    old = rows[hits[0]].split("\t")[1]
    rows[hits[0]] = rel + "\t" + blob
    print(f"MANIFEST {rel} {old} -> {blob}")
man.write_bytes("\n".join(rows).encode("utf-8"))
print("ZZMANIFEST-OK")
