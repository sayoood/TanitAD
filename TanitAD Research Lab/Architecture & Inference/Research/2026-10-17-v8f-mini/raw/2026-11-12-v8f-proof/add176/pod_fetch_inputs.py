"""pod_fetch_inputs.py -- ADD176 pod set-up, network only (no GPU): (1) NVIDIA PhysicalAI-AV clip_index.parquet (clip -> chunk), (2) the DINOv3-L weights the cache builder used,
into /workspace/v8proof/add176/{meta,hf}. The HF token is read in place from /root/.hf_token and never printed or passed as an argument.
Writes FETCH_INPUTS.json with the sha256 of what it fetched. DINOv3 safetensors sha256 must equal the card's dcb2e451...; otherwise rc 3."""
import hashlib, json, os, sys, time
os.environ["HF_HUB_DISABLE_XET"] = "1"
B = "/workspace/v8proof/add176"
os.environ.setdefault("HF_HOME", f"{B}/hf")
from huggingface_hub import hf_hub_download, snapshot_download

DINO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
WANT = "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    tok = open("/root/.hf_token").read().strip()
    out = {"started": time.strftime("%FT%TZ", time.gmtime())}
    os.makedirs(f"{B}/meta", exist_ok=True)
    t0 = time.time()
    p = hf_hub_download("nvidia/PhysicalAI-Autonomous-Vehicles", "clip_index.parquet", repo_type="dataset", token=tok, local_dir=f"{B}/meta")
    out["clip_index"] = {"path": p, "bytes": os.path.getsize(p), "sha256": sha(p), "s": round(time.time() - t0, 1)}
    t0 = time.time()
    d = snapshot_download(DINO, token=tok, allow_patterns=["*.json", "model.safetensors", "*.txt"])
    st = os.path.join(d, "model.safetensors")
    out["dinov3"] = {"dir": d, "bytes": os.path.getsize(st), "sha256": sha(st), "s": round(time.time() - t0, 1), "equals_card": sha(st) == WANT}
    out["finished"] = time.strftime("%FT%TZ", time.gmtime())
    json.dump(out, open(f"{B}/FETCH_INPUTS.json", "w"), indent=1)
    print(json.dumps(out))
    return 0 if out["dinov3"]["equals_card"] else 3


if __name__ == "__main__":
    sys.exit(main())
