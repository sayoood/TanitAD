"""bank_ckpts_hf.py -- bank the four LEVER3 arm checkpoints (ckpt_last.pt, only copy on C:) to the PRIVATE HF dataset repo
Sayood/tanitad-v8f-rollhist-runs under lever3/runs_20261130/<ARM>/ckpt_last.pt (MM 2026-11-30; the lever-3 go covers banks).
Each file is re-hashed locally against ARMS_TRAINED_20261130.json first; after upload the repo's own LFS sha256 (list_repo_tree, expand)
must equal it. The repo must be private, or nothing is sent. The token is read in place from Keys.txt and never printed.
Record: lever3/BANK_CKPTS_HF_20261130.json."""
import hashlib, json, os, re, sys, time

os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi  # noqa: E402

ROOT = "F:/TanitAD-scratch/rollhist/lever3"
REPO, RT = "Sayood/tanitad-v8f-rollhist-runs", "dataset"
PREFIX = "lever3/runs_20261130"
arms = json.load(open(ROOT + "/ARMS_TRAINED_20261130.json"))["arms"]
tok = re.search(r"hf_[A-Za-z0-9]+", open("E:/Projects/TanitAD/Keys.txt", encoding="utf-8", errors="ignore").read()).group(0)
api = HfApi(token=tok)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


info = api.repo_info(REPO, repo_type=RT)
assert info.private is True, "repo is not private: nothing sent"
rec = {"repo": REPO, "repo_type": RT, "private": True, "start_utc": time.strftime("%FT%TZ", time.gmtime()), "files": {}}
for arm, v in arms.items():
    p, want = v["ckpt"], v["ckpt_sha256"]
    got = sha(p)
    assert got == want and os.path.getsize(p) == v["ckpt_size"], (arm, got, want)
    dst = f"{PREFIX}/{arm}/ckpt_last.pt"
    api.upload_file(path_or_fileobj=p, path_in_repo=dst, repo_id=REPO, repo_type=RT,
                    commit_message=f"LEVER3 {arm} ckpt_last.pt (sha256 {want[:16]})")
    rec["files"][arm] = {"local": p, "sha256": want, "size": v["ckpt_size"], "repo_path": dst}
    print(arm, "uploaded", flush=True)
tree = {e.path: e for e in api.list_repo_tree(REPO, repo_type=RT, path_in_repo=PREFIX, recursive=True, expand=True)}
ok = True
for arm, f in rec["files"].items():
    e = tree.get(f["repo_path"])
    rsha = getattr(getattr(e, "lfs", None), "sha256", None) if e is not None else None
    rsize = getattr(e, "size", None) if e is not None else None
    f["remote_lfs_sha256"], f["remote_size"] = rsha, rsize
    f["verified"] = bool(rsha == f["sha256"] and rsize == f["size"])
    ok &= f["verified"]
rec["all_verified"], rec["end_utc"] = bool(ok), time.strftime("%FT%TZ", time.gmtime())
json.dump(rec, open(ROOT + "/BANK_CKPTS_HF_20261130.json", "w"), indent=1)
print("ALL_VERIFIED", ok)
sys.exit(0 if ok else 1)
