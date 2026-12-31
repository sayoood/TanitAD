"""identity180 (card ADD180 draft): with --act-cons-level at its default the ADD180 trainer equals the ADD157 trainer 72d85ede bit for bit (synthetic world, 100 steps, CPU): W 0 in 3 shapes, and W 0.1 at level 2 (M2b). Copy of actcons_rh/checks/a1_identity.py.
python -I a1_identity.py TREE BASE_TRAINER OUTDIR"""
import hashlib, json, os, sys, types
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
tree, base_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path[:0] = [os.path.join(tree, "stack"), os.path.join(tree, "taniteval"), os.path.join(tree, "stack", "scripts")]
import torch
torch.set_num_threads(1)
trainer = os.path.join(tree, "stack", "scripts", "v8f_mini_train.py")
def load(path, name):
    m = types.ModuleType(name); m.__file__ = trainer
    exec(compile(open(path, encoding="utf-8").read(), trainer, "exec"), m.__dict__)
    return m
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
res = {"base_sha256": sha(base_path), "patched_sha256": sha(trainer), "shapes": {}}
from tanitad.models import act_cons_rh as ACR
os.makedirs(out, exist_ok=True)
PROBE = os.path.join(out, "probe_l2_test.pt")
PROBE_SHA = ACR.save_probe(PROBE, torch.randn(128, generator=torch.Generator().manual_seed(3)), 5.0, {"base_sha256": None, "note": "identity180 test probe"})
res["probe_sha256"] = PROBE_SHA
SHAPES = {"M2b": ["--arm", "M2b"], "M2b_ac2": ["--arm", "M2b", "--w-act-cons", "0.1", "--act-cons-probe", PROBE, "--act-cons-probe-sha256", PROBE_SHA], "M2b_rk": ["--arm", "M2b", "--wm-rollout-k", "10", "7", "3"], "M1": ["--arm", "M1"]}
for nm, ex in SHAPES.items():
    argv = ["--synthetic", "--batch", "16", "--d", "32", "--n-q", "2", "--kin-mode", "yaw", "--seed", "5", "--threads", "1", "--warmup", "2", "--hmax", "16", "--steps", "100", "--log-every", "50"] + ex
    sd = {}
    for tag, path in (("base", base_path), ("patched", trainer)):
        o = os.path.join(out, nm, tag)
        rc = load(path, f"t_{tag}").main(argv + ["--out", o])
        sd[tag] = torch.load(os.path.join(o, "ckpt_last.pt"), map_location="cpu", weights_only=False)["model"]
    assert sd["base"].keys() == sd["patched"].keys()
    diff = max(float((sd["base"][k].float() - sd["patched"][k].float()).abs().max()) if sd["base"][k].numel() else 0.0 for k in sd["base"])
    res["shapes"][nm] = {"n_tensors": len(sd["base"]), "max_abs_diff": diff, "pass": diff == 0.0}
res["pass"] = all(v["pass"] for v in res["shapes"].values())
print(json.dumps(res))
json.dump(res, open(os.path.join(out, "a1_identity.json"), "w"), indent=1)
