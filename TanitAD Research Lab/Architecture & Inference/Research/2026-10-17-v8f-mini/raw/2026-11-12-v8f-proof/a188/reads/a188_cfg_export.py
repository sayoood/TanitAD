"""a188_cfg_export.py RUN -- ADD188: which checkpoint is evaluated for the pulled box-2 run RUN (A188_C0R1Bb_s0, A188_C0R1Bc_s0, and the control C0R0Bc_s0 which keeps its ADD187 folder A187_C0R0Bc_s0) (pull_a188.sh). Loads the trained ckpt with the PINNED model class (rhacc10k/tree stack, V8FMiniConfig(**ckpt['cfg']) + load_state_dict strict, the loader of v8f_t1_eval.py cmd_run and wua_extract.load).
If the pinned class accepts the trained cfg unchanged: evaluated = trained (nothing dropped). Else: drop EXACTLY the cfg fields the class refuses (those not in V8FMiniConfig's fields), assert every tensor bit-equal and every other key equal, save
C:/Users/Admin/v8proof_reads_a188/exports/<RUN>/ckpt_cfgstripped.pt, re-load it with the pinned class. Writes CFG_EXPORT.json (dropped_cfg, shas, PASS). Read-only on the pulled checkpoint. CPU only."""
import dataclasses, hashlib, json, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import torch
KIT = os.environ.get("A188_KIT", "F:/TanitAD-scratch/v8proof")          # ONE variable: the kit root (a copy of the kit on C: works when F: drops out)
TREE = KIT + "/rhacc10k/tree"
sys.path.insert(0, TREE + "/stack")
from tanitad.models import v8f_mini as M
R = sys.argv[1]; LAB = "A187_" if R == "C0R0Bc_s0" else "A188_"; src = f"C:/Users/Admin/v8proof_runs/{LAB}{R}/train/ckpt_last.pt"
d = f"C:/Users/Admin/v8proof_reads_a188/exports/{R}"; os.makedirs(d, exist_ok=True)
sh = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def loads(ck):
    cfg = M.V8FMiniConfig(**ck["cfg"])
    model = M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30)))
    model.load_state_dict(ck["model"])
    return True


a = torch.load(src, map_location="cpu", weights_only=False)
fields = {f.name for f in dataclasses.fields(M.V8FMiniConfig)}
extra = sorted(set(a["cfg"]) - fields); missing_ok = sorted(fields - set(a["cfg"]))
try:
    loads(a); direct = True; err = None
except Exception as e:                                           # noqa: BLE001
    direct = False; err = "%s: %s" % (type(e).__name__, str(e)[:300])
out = {"run": R, "trained_sha256": sh(src), "direct_load_ok": direct, "direct_load_error": err, "cfg_fields_not_in_pinned_class": extra, "tensors": len(a["model"])}
if direct:
    out.update({"dropped_cfg": [], "evaluated_ckpt": src, "evaluated_sha256": out["trained_sha256"], "PASS": True})
else:
    b = dict(a); b["cfg"] = {k: v for k, v in a["cfg"].items() if k in fields}
    outp = f"{d}/ckpt_cfgstripped.pt"; torch.save(b, outp)
    c = torch.load(outp, map_location="cpu", weights_only=False)
    bad = [k for k in a["model"] if not torch.equal(a["model"][k], c["model"][k])]
    ok = (not bad and set(a["model"]) == set(c["model"]) and set(a["cfg"]) - set(c["cfg"]) == set(extra) and all(c["cfg"][k] == a["cfg"][k] for k in c["cfg"])
          and all(k in c and repr(a[k]) == repr(c[k]) for k in a if k not in ("cfg", "model")))
    try: loads(c); relo = True
    except Exception as e: relo = False; out["reload_error"] = str(e)[:300]    # noqa: BLE001
    out.update({"dropped_cfg": extra, "evaluated_ckpt": outp, "evaluated_sha256": sh(outp), "tensors_not_equal": bad, "other_keys_equal": ok, "reload_ok": relo, "PASS": bool(ok and relo)})
json.dump(out, open(f"{d}/CFG_EXPORT.json", "w"), indent=1)
print(R, "PASS" if out["PASS"] else "FAIL", "direct" if direct else "exported", "dropped", out["dropped_cfg"], out["evaluated_sha256"][:16]); sys.exit(0 if out["PASS"] else 1)
