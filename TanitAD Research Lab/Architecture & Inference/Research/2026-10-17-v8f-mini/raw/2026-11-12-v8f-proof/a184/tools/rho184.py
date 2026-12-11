"""rho184.py -- ADD184 calibration C-1 (CPU only; run on the pod CPU with CUDA_VISIBLE_DEVICES=-1, nice 10): rho = RMS over predictors.1 of d(vector term)/d(theta) divided by the same for the scalar term,
both UNWEIGHTED, on RH_s0 at step 0, on 16 batches of the training loader as the trainer builds it (seed 0, offsets draw_offsets(0, step, ..) for steps 0..15).

Method: the trainer's own main() runs the ADD184 vector arm's argv (U2D30_s0's argv + --act-cons-target vector, --device cpu, --steps 16, --lr 0, so the model stays RH_s0 for all 16 steps and the
selfcheck / G-LIVE runs the REAL-DATA vector path). ACLV.apply_act_cons is wrapped: at each call the SCALAR term (ACR.act_cons_term) and the VECTOR term (ACV.act_cons_term_vec) are computed on the same
(model, adapter tokens, batch, offsets) and their gradients on predictors[1] taken with torch.autograd.grad (no .grad is touched, training is unchanged); then the original call runs. Call 0 is the G-LIVE
probe (its own batch and offsets, kept apart); calls 1..16 are loop steps 0..15.
python -I rho184.py TREE OUT_JSON WORKDIR [--lr 0] [--steps 16]"""
import hashlib, json, os, random, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
tree, out_json, work = sys.argv[1], sys.argv[2], sys.argv[3]
steps = 16
sys.path[:0] = [os.path.join(tree, "stack"), os.path.join(tree, "taniteval"), os.path.join(tree, "stack", "scripts")]
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("RHO_THREADS", "2")))
import v8f_mini_train as TR
from tanitad.models import act_cons_lvl as ACLV
from tanitad.models import act_cons_rh as ACR
from tanitad.models import act_cons_vec as ACV

argv0 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "u2d30_argv.json")))["argv"]
n = list(argv0)
def setv(flag, val):
    n[n.index(flag) + 1] = val
setv("--out", work + "/train")
setv("--device", "cpu")
setv("--steps", str(steps))
setv("--lr", "0")
n += ["--act-cons-target", "vector", "--log-every", "1", "--ckpt-every", "100000"]
records = []
real = ACLV.apply_act_cons


def grads(term, params):
    gs = torch.autograd.grad(term, params, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1).double() for g, p in zip(gs, params)])


def wrapped(T, model, out, batch, w, d, max_off, probe, level, target="scalar"):
    params = [p for p in model.wm.stack.predictors[1].parameters()]
    rs = ACR.act_cons_term(model, out["adapt"], batch, d, max_off, probe)
    gs = grads(rs["term"], params) if rs["term"].requires_grad else None
    rv = ACV.act_cons_term_vec(model, out["adapt"], batch, d, max_off, probe)
    gv = grads(rv["term"], params) if rv["term"].requires_grad else None
    rec = {"call": len(records), "n_valid": float(rv["n_valid"]), "term_scalar": float(rs["term"]), "term_vector": float(rv["term"]), "par": float(rv["par"]), "perp": float(rv["perp"])}
    if gs is not None and gv is not None:
        rms = lambda g: float(torch.sqrt((g * g).mean()))                       # noqa: E731
        rec.update({"rms_scalar": rms(gs), "rms_vector": rms(gv), "rho": rms(gv) / rms(gs), "cos_grad": float((gs @ gv) / (gs.norm() * gv.norm())), "n_params": int(gs.numel())})
    records.append(rec)
    return real(T, model, out, batch, w, d, max_off, probe, level, target)


class Proxy:
    def __getattr__(self, k):
        return getattr(ACLV, k)
    apply_act_cons = staticmethod(wrapped)


TR.ACLV = Proxy()
t0 = time.time()
rc = TR.main(n)
assert rc == 0, rc
assert len(records) == steps + 1, len(records)
glive, loop = records[0], records[1:]
rho = np.array([r["rho"] for r in loop])
rng = np.random.default_rng(0)
boots = np.array([np.median(rng.choice(rho, len(rho), replace=True)) for _ in range(2000)])
res = {"card": "ADD184", "what": "rho = RMS(d vector_term/d theta on predictors.1) / RMS(d scalar_term/d theta on predictors.1), unweighted, RH_s0 step 0, 16 training batches",
       "method": "trainer main() with the U2D30_s0 argv + --act-cons-target vector --device cpu --steps 16 --lr 0 (model stays RH_s0); ACLV.apply_act_cons wrapped to take both terms' gradients on the same batch / offsets (torch.autograd.grad); call 0 = G-LIVE probe, calls 1..16 = loop steps 0..15",
       "median_rho": float(np.median(rho)), "mean_rho": float(rho.mean()), "rho_min": float(rho.min()), "rho_max": float(rho.max()),
       "bootstrap95_median_rho": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "bootstrap": "batch bootstrap of the median, B 2000, numpy seed 0, n 16 batches",
       "mean_par_m": float(np.mean([r["par"] for r in loop])), "mean_perp_m": float(np.mean([r["perp"] for r in loop])),
       "mean_term_scalar": float(np.mean([r["term_scalar"] for r in loop])), "mean_term_vector": float(np.mean([r["term_vector"] for r in loop])),
       "mean_cos_grad_scalar_vector": float(np.mean([r["cos_grad"] for r in loop])), "gate": "rho in [0.25, 4] else back to the coordinator", "gate_pass": bool(0.25 <= float(np.median(rho)) <= 4.0),
       "W_parent_U2D30": 5.55723e-06, "W_V_proposed": float(f"{5.55723e-06 / float(np.median(rho)):.6g}"), "W_V_note": "W_V = 5.55723e-06 / median rho, 6 significant figures; the coordinator freezes it",
       "per_batch": loop, "glive_probe_call": glive, "argv": n, "tree": tree, "seconds": time.time() - t0,
       "tool_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(), "init_ckpt_sha256": json.load(open(work + "/train/selfcheck.json")).get("info", {}).get("init_ckpt", {}).get("sha256")}
json.dump(res, open(out_json, "w"), indent=1)
print("RHO184", res["median_rho"], res["bootstrap95_median_rho"], "W_V", res["W_V_proposed"])
