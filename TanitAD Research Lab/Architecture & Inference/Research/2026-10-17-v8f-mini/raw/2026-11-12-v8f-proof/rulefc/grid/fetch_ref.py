"""fetch_ref.py -- card ADD158 section 3: downloads card ADD153's K25D heads (seeds 148 and 149, 30,000 steps) from the fork's private HF dataset into
rulefc/grid/ref/ and checks each sha256 against row 219. The token is read in this process from Keys.txt and never printed.

  python -I fetch_ref.py
"""
import hashlib
import os
import re
import shutil
import sys

os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = "E:/Projects/TanitAD/Keys.txt"
REPO_NAME = "tanitad-v8proof-fork-bank"
WANT = {"K25D_s148.pt": ("leadacc/add153_K25D/head_30000.pt", "40433c9b4416dfe30cd34f3957f7ef785146f798839861c873c2ee5472910270"),
        "K25D_s149.pt": ("leadacc/add153_K25D_s149/head_30000.pt", "f5dcc2f5af44d8382ac35b8336b78964f071bfd3e0115f596d34f1bd6012ab96")}


def main():
    tok = re.findall(r"hf_[A-Za-z0-9]+", open(KEYS, encoding="utf-8", errors="ignore").read())[0]
    api = HfApi(token=tok)
    repo = "%s/%s" % (api.whoami()["name"], REPO_NAME)
    out = os.path.join(HERE, "ref")
    os.makedirs(out, exist_ok=True)
    ok = True
    for name, (path, want) in WANT.items():
        dst = os.path.join(out, name)
        if not (os.path.exists(dst) and hashlib.sha256(open(dst, "rb").read()).hexdigest() == want):
            p = hf_hub_download(repo_id=repo, repo_type="dataset", filename=path, token=tok, cache_dir=os.path.join(out, ".hfcache"))
            shutil.copyfile(p, dst)
        got = hashlib.sha256(open(dst, "rb").read()).hexdigest()
        ok &= got == want
        print(name, got[:16], got == want, flush=True)
    shutil.rmtree(os.path.join(out, ".hfcache"), ignore_errors=True)
    print("REF-OK" if ok else "REF-SHA-DIFFERS", flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
