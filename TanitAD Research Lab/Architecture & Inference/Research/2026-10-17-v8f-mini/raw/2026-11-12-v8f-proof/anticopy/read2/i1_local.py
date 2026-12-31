"""i1_local.py RUN -- dev-box re-check of ADD174 i1 on a pulled run: stripped ckpt keys == trained keys minus wm.aux_heads.*, every remaining tensor bit-identical, aux cfg fields absent.
Writes C:/Users/Admin/v8proof_reads/<RUN>/I1_LOCAL.json. Read-only on the checkpoints."""
import hashlib, json, os, sys
import torch
R = sys.argv[1]; D = f"C:/Users/Admin/v8proof_runs/{R}"
a = torch.load(f"{D}/train/ckpt_last.pt", map_location="cpu", weights_only=False)
b = torch.load(f"{D}/stripped/ckpt_stripped.pt", map_location="cpu", weights_only=False)
ma, mb = a["model"], b["model"]
drop = sorted(k for k in ma if "aux_heads" in k)
exp = sorted(k for k in ma if k not in drop)
keys_ok = sorted(mb.keys()) == exp
bad = [k for k in exp if k in mb and not torch.equal(ma[k], mb[k])]
ca, cb = dict(a["cfg"]), dict(b["cfg"])
removed = sorted(set(ca) - set(cb)); extra = sorted(set(cb) - set(ca))
changed = sorted(k for k in cb if k in ca and ca[k] != cb[k])
out = {"run": R, "n_trained": len(ma), "n_stripped": len(mb), "dropped_keys": drop, "keys_equal_expected": keys_ok, "tensors_checked": len(exp), "tensors_not_bit_equal": bad,
       "cfg_removed": removed, "cfg_added": extra, "cfg_changed": changed,
       "stripped_sha256": hashlib.sha256(open(f"{D}/stripped/ckpt_stripped.pt", "rb").read()).hexdigest(),
       "PASS": bool(keys_ok and not bad and drop and not extra and not changed and all("aux" in k for k in removed))}
os.makedirs(f"C:/Users/Admin/v8proof_reads/{R}", exist_ok=True)
json.dump(out, open(f"C:/Users/Admin/v8proof_reads/{R}/I1_LOCAL.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "dropped_keys"}))
sys.exit(0 if out["PASS"] else 1)
