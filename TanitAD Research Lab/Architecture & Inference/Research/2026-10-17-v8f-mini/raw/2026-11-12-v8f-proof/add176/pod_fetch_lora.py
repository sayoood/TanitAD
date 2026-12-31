"""pod_fetch_lora.py -- ADD176: E1_s0's LoRA head from the private HF bank into /workspace/v8proof/add176/enc/ and its sha256 check (card: a13d99db...). Token read in place, never printed."""
import hashlib, json, os, sys
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import HfApi, hf_hub_download
R = "Sayood/tanitad-v8proof-fork-bank"
D = "/workspace/v8proof/add176/enc"
os.makedirs(D, exist_ok=True)
t = open("/root/.hf_token").read().strip()
p = hf_hub_download(R, "encdist/E1_s0/lora_head_E1_s0.pt", token=t, local_dir=D)
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
fs = [f for f in HfApi(token=t).list_repo_files(R) if "DEP4" in f or "tokens" in f]
out = {"path": p, "bytes": os.path.getsize(p), "sha256": h, "equals_card_prefix": h.startswith("a13d99db"), "token_files_in_bank": fs[:12]}
json.dump(out, open(D + "/FETCH_LORA.json", "w"), indent=1)
print(json.dumps(out))
sys.exit(0 if out["equals_card_prefix"] else 3)
