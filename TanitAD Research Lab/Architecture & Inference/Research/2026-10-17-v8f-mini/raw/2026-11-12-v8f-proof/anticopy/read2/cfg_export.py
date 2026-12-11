"""cfg_export.py RUN -- flag-off runs (CTL, CTLb, RKHI, RKLO): the port trainer wrote the two B2 cfg fields (wm_aux, w_wm_aux) at their defaults into ckpt['cfg'], which the pinned model class
(rhacc10k/tree, v8f_t1_eval.py:506/511 strict load, wua_extract.load) refuses. Same export as ADD174 i1 for the aux runs: drop exactly those two cfg fields, nothing else.
Asserts wm_aux == 'off' and w_wm_aux == 0.0 and no aux_heads key; asserts every tensor bit-equal and every other cfg field equal.
Writes C:/Users/Admin/v8proof_reads/exports/<RUN>/ckpt_cfgstripped.pt and CFG_EXPORT.json (both shas)."""
import hashlib, json, os, sys
import torch
R = sys.argv[1]; src = f"C:/Users/Admin/v8proof_runs/{R}/train/ckpt_last.pt"
d = f"C:/Users/Admin/v8proof_reads/exports/{R}"; os.makedirs(d, exist_ok=True)
a = torch.load(src, map_location="cpu", weights_only=False)
cfg = dict(a["cfg"])
assert cfg.get("wm_aux") == "off" and float(cfg.get("w_wm_aux", 0.0)) == 0.0, ("not flag-off", cfg.get("wm_aux"), cfg.get("w_wm_aux"))
assert not any("aux_heads" in k for k in a["model"]), "aux head keys present"
b = dict(a); b["cfg"] = {k: v for k, v in cfg.items() if k not in ("wm_aux", "w_wm_aux")}
out = f"{d}/ckpt_cfgstripped.pt"
torch.save(b, out)
c = torch.load(out, map_location="cpu", weights_only=False)
bad = [k for k in a["model"] if not torch.equal(a["model"][k], c["model"][k])]
ok = (not bad and set(a["model"]) == set(c["model"]) and all(c["cfg"][k] == cfg[k] for k in c["cfg"]) and set(cfg) - set(c["cfg"]) == {"wm_aux", "w_wm_aux"}
      and all(k in a and k in c and (k == "cfg" or k == "model" or repr(a[k]) == repr(c[k])) for k in a if k not in ("cfg", "model")))
sh = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
json.dump({"run": R, "trained_sha256": sh(src), "export_sha256": sh(out), "dropped_cfg": ["wm_aux", "w_wm_aux"], "tensors": len(a["model"]), "not_equal": bad, "other_keys_equal": ok, "PASS": ok}, open(f"{d}/CFG_EXPORT.json", "w"), indent=1)
print(R, "PASS" if ok else "FAIL", sh(out)[:16]); sys.exit(0 if ok else 1)
