"""MM 2026-12-10: bank Thor run files to a PRIVATE HF repo, one file at a time, and read back what HF holds.
Token: env HF_TOKEN only (never printed, never an argument). Classic LFS path (HF_HUB_DISABLE_XET=1, memory hf-upload-disable-xet).
  ensure <repo>                      create the repo PRIVATE if absent; print private=<bool>
  up <repo> <local file> <path>      upload one file
  info <repo> <path>                 print "<path>\t<size>\t<lfs sha256 or NOLFS>\t<blob_id>"
"""
import os
import sys

os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi  # noqa: E402


def main(a):
    api = HfApi(token=os.environ["HF_TOKEN"])
    mode, repo = a[0], a[1]
    if mode == "ensure":
        api.create_repo(repo, private=True, repo_type="model", exist_ok=True)
        print("private=" + str(api.repo_info(repo).private))
    elif mode == "up":
        api.upload_file(path_or_fileobj=a[2], path_in_repo=a[3], repo_id=repo, commit_message="bank " + a[3])
        print("uploaded " + a[3])
    elif mode == "info":
        for p in api.get_paths_info(repo, [a[2]], expand=True):
            lfs = getattr(p, "lfs", None)
            print("\t".join([p.path, str(p.size), (lfs.sha256 if lfs else "NOLFS"), str(getattr(p, "blob_id", ""))]))
    else:
        raise SystemExit("bad mode " + mode)


if __name__ == "__main__":
    main(sys.argv[1:])
