"""bank_dumps_hf.py -- bank the eight LEVER3 rollout dump folders (read/out/t1, the only copy, ~231 MB) to the PRIVATE HF dataset
Sayood/tanitad-v8f-rollhist-runs as one tar, lever3/reads_20261130/t1_dumps.tar (MM 2026-11-30, the same repo and route as
bank_ckpts_hf.py). The tar is written to F: scratch, hashed, uploaded; the repo's own LFS sha256 must equal it. The repo must be private,
or nothing is sent. The token is read in place from Keys.txt and never printed. The local dumps are KEPT (the deeper-bank card reads D3K's
dumps as its control); only the scratch tar is deleted after a verified upload, by its literal path.
Record: lever3/BANK_DUMPS_HF_20261130.json (per-file sha256 of every dump file, the tar's sha256 and size, the remote check)."""
import hashlib, json, os, re, sys, tarfile, time

os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi  # noqa: E402

ROOT = "F:/TanitAD-scratch/rollhist/lever3"
SRC = ROOT + "/read/out/t1"
TAR = "F:/TanitAD-scratch/rollhist/lever3/bank_dumps_tmp/t1_dumps_20261130.tar"
REPO, RT = "Sayood/tanitad-v8f-rollhist-runs", "dataset"
DST = "lever3/reads_20261130/t1_dumps.tar"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


files = []
for root, dirs, fs in os.walk(SRC):
    dirs.sort()
    for f in sorted(fs):
        p = os.path.join(root, f).replace("\\", "/")
        files.append(p)
assert len(files) >= 8 * 141, len(files)
per_file = {p[len(SRC) + 1:]: {"sha256": sha(p), "size": os.path.getsize(p)} for p in files}
os.makedirs(os.path.dirname(TAR), exist_ok=False)
with tarfile.open(TAR, "w", format=tarfile.PAX_FORMAT) as t:
    for p in files:
        ti = t.gettarinfo(p, arcname="t1/" + p[len(SRC) + 1:])
        ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, "", ""
        with open(p, "rb") as f:
            t.addfile(ti, f)
tsha, tsize = sha(TAR), os.path.getsize(TAR)
tok = re.search(r"hf_[A-Za-z0-9]+", open("E:/Projects/TanitAD/Keys.txt", encoding="utf-8", errors="ignore").read()).group(0)
api = HfApi(token=tok)
assert api.repo_info(REPO, repo_type=RT).private is True, "repo is not private: nothing sent"
rec = {"repo": REPO, "repo_type": RT, "private": True, "start_utc": time.strftime("%FT%TZ", time.gmtime()), "src": SRC,
       "n_files": len(files), "files": per_file, "tar": {"repo_path": DST, "sha256": tsha, "size": tsize}}
api.upload_file(path_or_fileobj=TAR, path_in_repo=DST, repo_id=REPO, repo_type=RT, commit_message=f"LEVER3 T1 rollout dumps (sha256 {tsha[:16]})")
tree = {e.path: e for e in api.list_repo_tree(REPO, repo_type=RT, path_in_repo=os.path.dirname(DST), recursive=True, expand=True)}
e = tree.get(DST)
rsha = getattr(getattr(e, "lfs", None), "sha256", None) if e is not None else None
rsize = getattr(e, "size", None) if e is not None else None
ok = bool(rsha == tsha and rsize == tsize)
rec["tar"].update({"remote_lfs_sha256": rsha, "remote_size": rsize, "verified": ok})
rec["end_utc"] = time.strftime("%FT%TZ", time.gmtime())
if ok:
    os.remove(TAR)
    os.rmdir(os.path.dirname(TAR))
    rec["scratch_tar_deleted"] = TAR
json.dump(rec, open(ROOT + "/BANK_DUMPS_HF_20261130.json", "w"), indent=1)
print("files", len(files), "tar", tsize, tsha[:16], "VERIFIED" if ok else "NOT VERIFIED (scratch tar kept)")
sys.exit(0 if ok else 1)
