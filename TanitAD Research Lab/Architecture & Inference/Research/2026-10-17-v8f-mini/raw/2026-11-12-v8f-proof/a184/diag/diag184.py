"""diag184.py -- ADD184 WRONG-SIGN diagnosis (card section 5 committed consequence): build re-check on REAL data + the along-beta / orthogonal split per checkpoint. CPU only, zero GPU.

Runs the trainer's own main() (tree_a184) with V2T_s0's argv, --device cpu, --lr 0, --steps NSTEP, init RH_s0 (so every G-DVB / probe check passes unedited). ACLV.apply_act_cons is wrapped (as rho184.py):
at each LOOP call (call 0 = the G-LIVE probe, skipped) and for each checkpoint in CKPTS, the checkpoint's model weights are loaded strictly, the adapter tokens are recomputed by model.loss under those weights
(no grad, fixed generator), and on the SAME batch and offsets:
  * ACR.act_cons_term (the ADD182 scalar path) and ACV.act_cons_term_vec (the ADD184 vector path) are each run after the same torch.manual_seed, with st.rollout wrapped to capture ref / rolled;
  * per pair and read: resid (ACR formula, act_cons_rh.py:188-190) and par (ACV formula, act_cons_vec.py:92-93) from the captured tensors; rolled_s vs rolled_v bit check;
  * d(term)/d(rolled) for both, projected on beta_hat at the two reads (sign agreement, ratio);
  * d(term)/d(theta) on predictors.1 for scalar, vector, and the vector's along-beta part (grad of sum (par/per).detach() * par); RMS and projections on the scalar direction;
  * along-beta statistics: signed mean par, mean par*sign(d), the training-batch u-slope sum(w.dz * (-0.5 d T^2)) / sum((0.5 d T^2)^2), mean |par|, mean perp, the d-linear share of r_perp.
The checkpoints are loaded into a deep copy of the trainer's model (made at the first loop call); the trainer's model, graph and step are untouched (lr 0).
python -I diag184.py TREE ARGV_JSON OUT_JSON WORKDIR NSTEP name=ckpt [name=ckpt ...]"""
import copy, hashlib, json, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
tree, argv_json, out_json, work, nstep = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
CKPTS = [tuple(x.split("=", 1)) for x in sys.argv[6:]]
sys.path[:0] = [os.path.join(tree, "stack"), os.path.join(tree, "taniteval"), os.path.join(tree, "stack", "scripts")]
import numpy as np
import torch
torch.set_num_threads(int(os.environ.get("DIAG_THREADS", "3")))
import v8f_mini_train as TR
from tanitad.models import act_cons_lvl as ACLV
from tanitad.models import act_cons_rh as ACR
from tanitad.models import act_cons_vec as ACV

argv0 = json.load(open(argv_json))["argv"]
n = list(argv0)
def setv(flag, val):
    n[n.index(flag) + 1] = val
setv("--out", work + "/train")
setv("--device", "cpu")
setv("--steps", str(nstep))
setv("--lr", "0")
n += ["--log-every", "1", "--ckpt-every", "100000"]

SD = {}
for name, path in CKPTS:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    SD[name] = (ck["model"], h, ck.get("step"), ck.get("seed"))
    del ck
real = ACLV.apply_act_cons
calls = []
COPY = {}
records = []


def capture_rollout(st):
    orig = st.rollout
    caps = []
    def f(*a, **k):
        o = orig(*a, **k)
        caps.append(o)
        return o
    return orig, caps, f


def gvec(term, params, retain):
    gs = torch.autograd.grad(term, params, allow_unused=True, retain_graph=retain)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1).double() for g, p in zip(gs, params)])


def one(model, out_adapt, batch, d, max_off, probe):
    st = model.wm.stack
    w = probe["w"].float()
    wn = float(torch.sqrt(w @ w))
    beta = w / (w @ w)
    bhat = w / wn
    params = [p for p in st.predictors[1].parameters()]
    res = {}
    orig, caps, f = capture_rollout(st)
    st.rollout = f
    try:
        torch.manual_seed(1234)
        rs = ACR.act_cons_term(model, out_adapt, batch, d, max_off, probe)
        ref_s, rol_s = caps[0], caps[1]
        torch.manual_seed(1234)
        rv = ACV.act_cons_term_vec(model, out_adapt, batch, d, max_off, probe)
        ref_v, rol_v = caps[2], caps[3]
    finally:
        st.rollout = orig
    if not rs["term"].requires_grad:
        return {"n_valid": float(rs["n_valid"]), "skipped": "no valid pair"}
    starts = ACR.valid_starts(out_adapt.shape[1])
    valid = ACR.valid_mask(batch, starts, max_off)
    rows = valid.any(1)
    S, Br = len(starts), int(rows.sum())
    vr = valid[rows].T.float().reshape(S * Br)
    dr = d.float()[rows]
    dd = dr[None, :].expand(S, Br).reshape(S * Br)
    den = len(ACR.T_READS) * float(rs["n_valid"])
    res["n_valid"] = float(rs["n_valid"])
    res["rolled_s_vs_v_maxabs"] = float((rol_s - rol_v).abs().max())
    res["ref_s_vs_v_maxabs"] = float((ref_s - ref_v).abs().max())
    res["w_dot_beta"] = float(w @ beta)
    res["term_scalar_ACR"], res["term_vector_ACV"], res["par_ACV"], res["perp_ACV"] = float(rs["term"]), float(rv["term"]), float(rv["par"]), float(rv["perp"])
    # per pair / read, from the captured tensors
    P = {"resid": [], "par": [], "perp": [], "per": [], "wdz": [], "tgt": [], "d": [], "vr": [], "rperp_lin": []}
    rsum_abs = 0.0; per_sum = 0.0
    rperp_all, x_all = [], []
    for k, T in ACR.T_READS:
        g_ref = ref_s[:, k - 1] @ probe["w"] + probe["b"]
        g_off = rol_s[:, k - 1] @ probe["w"] + probe["b"]
        resid = (g_off - g_ref + 0.5 * dd * (T ** 2)).detach()                       # act_cons_rh.py:188-190
        r = ((rol_v[:, k - 1] - ref_v[:, k - 1]) + 0.5 * dd[:, None] * (T ** 2) * beta[None, :]).detach()   # act_cons_vec.py:92
        par = r @ w                                                                    # act_cons_vec.py:93
        r_perp = r - par[:, None] * beta[None, :]
        perp = torch.sqrt((w @ w) * (r_perp * r_perp).sum(-1))
        per = torch.sqrt(par * par + perp * perp + ACV.EPS_M ** 2)
        wdz = ((rol_v[:, k - 1] - ref_v[:, k - 1]).detach() @ w)
        rsum_abs += float((resid.abs() * vr).sum()); per_sum += float((per * vr).sum())
        m = vr > 0
        for key, val in (("resid", resid), ("par", par), ("perp", perp), ("per", per), ("wdz", wdz), ("tgt", -0.5 * dd * T ** 2), ("d", dd), ("vr", vr)):
            P[key].append(val[m].double())
        rperp_all.append(r_perp[m].double() * wn); x_all.append((0.5 * dd * T ** 2)[m].double())
    for key in list(P):
        if P[key]:
            P[key] = torch.cat(P[key])
    res["recompute_term_scalar"] = rsum_abs / den
    res["recompute_term_vector"] = per_sum / den
    res["resid_minus_par_maxabs"] = float((P["resid"] - P["par"]).abs().max())
    nz = P["par"].abs() > 1e-3
    res["sign_agree_resid_par"] = float((torch.sign(P["resid"][nz]) == torch.sign(P["par"][nz])).double().mean())
    res["n_pairs_reads"] = int(P["par"].numel())
    res["signed_mean_par"] = float(P["par"].mean())
    res["mean_par_signd"] = float((P["par"] * torch.sign(P["d"])).mean())
    res["mean_abs_par"] = float(P["par"].abs().mean())
    res["mean_perp"] = float(P["perp"].mean())
    res["u_slope_train"] = float((P["wdz"] * P["tgt"]).sum() / (P["tgt"] * P["tgt"]).sum())
    res["mean_par_over_per"] = float((P["par"].abs() / P["per"]).mean())
    res["frac_d_pos"] = float((P["d"] > 0).double().mean())
    R = torch.cat(rperp_all); X = torch.cat(x_all)
    v = (R * X[:, None]).sum(0) / (X * X).sum()
    res["rperp_dlinear_share"] = float(((X[:, None] * v[None, :]) ** 2).sum() / (R * R).sum())
    res["rperp_dlinear_norm_m_per_m"] = float(v.norm())
    # gradients w.r.t. the captured rolled tensors, projected on beta_hat at the reads
    g_s = torch.autograd.grad(rs["term"], rol_s, retain_graph=True)[0]
    g_v = torch.autograd.grad(rv["term"], rol_v, retain_graph=True)[0]
    ps, pv = [], []
    for k, T in ACR.T_READS:
        m = vr > 0
        ps.append((g_s[:, k - 1] @ bhat)[m].double()); pv.append((g_v[:, k - 1] @ bhat)[m].double())
    ps, pv = torch.cat(ps), torch.cat(pv)
    nzp = (ps.abs() > 0) & (P["par"].abs() > 1e-3)
    res["grad_rolled_proj_sign_agree"] = float((torch.sign(ps[nzp]) == torch.sign(pv[nzp])).double().mean())
    res["grad_rolled_proj_ratio_mean"] = float((pv[nzp] / ps[nzp]).mean())
    res["grad_rolled_scalar_proj_abs_times_den_over_wn"] = float((ps.abs() * den / wn).mean())
    res["grad_rolled_scalar_offbeta_norm"] = float(torch.sqrt(((g_s - (g_s @ bhat)[..., None] * bhat) ** 2).sum()))
    # parameter gradients on predictors.1
    gS = gvec(rs["term"], params, True)
    gV = gvec(rv["term"], params, True)
    along = rol_v.new_zeros(())
    for k, T in ACR.T_READS:
        r = (rol_v[:, k - 1] - ref_v[:, k - 1]) + 0.5 * dd[:, None] * (T ** 2) * beta[None, :]
        par = r @ w
        r_perp = r - par[:, None] * beta[None, :]
        per = torch.sqrt(par * par + (w @ w) * (r_perp * r_perp).sum(-1) + ACV.EPS_M ** 2)
        along = along + ((par.detach() / per.detach()) * par * vr).sum()
    gA = gvec(along / den, params, False)
    rms = lambda g: float(torch.sqrt((g * g).mean()))                                  # noqa: E731
    res["rms_scalar"], res["rms_vector"], res["rms_vector_along"] = rms(gS), rms(gV), rms(gA)
    res["rho"] = rms(gV) / rms(gS)
    res["cos_scalar_vector"] = float(gS @ gV / (gS.norm() * gV.norm()))
    res["cos_scalar_along"] = float(gS @ gA / (gS.norm() * gA.norm()))
    res["kappa_vector_on_scalar"] = float(gV @ gS / (gS @ gS))
    res["kappa_along_on_scalar"] = float(gA @ gS / (gS @ gS))
    res["kappa_orth_on_scalar"] = float((gV - gA) @ gS / (gS @ gS))
    return res


def wrapped(T, model, out, batch, w, d, max_off, probe, level, target="scalar"):
    i = len(calls)
    calls.append(i)
    if i > 0:
        if "m2" not in COPY:
            COPY["m2"] = copy.deepcopy(model)                                          # a separate model: the trainer's own graph and parameters are never touched
        m2 = COPY["m2"]
        m2.train(model.training)
        rec = {"call": i}
        for name, (sd, h, stp, sdd) in SD.items():
            m2.load_state_dict(sd, strict=True)
            m2.zero_grad(set_to_none=True)
            with torch.no_grad():
                ad = m2.loss(dict(batch), p_gt=0.2, gen=torch.Generator().manual_seed(11))["adapt"].detach()
            rec[name] = one(m2, ad, batch, d, max_off, probe)
        records.append(rec)
        print("DIAG184 call", i, {k: (v.get("signed_mean_par"), v.get("u_slope_train"), v.get("kappa_vector_on_scalar")) for k, v in rec.items() if isinstance(v, dict)}, flush=True)
    return real(T, model, out, batch, w, d, max_off, probe, level, target)


class Proxy:
    def __getattr__(self, k):
        return getattr(ACLV, k)
    apply_act_cons = staticmethod(wrapped)


TR.ACLV = Proxy()
t0 = time.time()
rc = TR.main(n)
assert rc == 0, rc
summ = {}
for name in SD:
    rs = [r[name] for r in records if "skipped" not in r[name]]
    keys = [k for k in rs[0] if isinstance(rs[0][k], (int, float))]
    summ[name] = {k: float(np.mean([r[k] for r in rs])) for k in keys}
    summ[name]["n_batches"] = len(rs)
    summ[name]["ckpt_sha256"], summ[name]["ckpt_step"], summ[name]["ckpt_seed"] = SD[name][1], SD[name][2], SD[name][3]
res = {"card": "ADD184 diagnosis (WRONG-SIGN committed consequence)", "argv": n, "tree": tree, "ckpts": dict(CKPTS), "seconds": time.time() - t0, "summary_mean_over_batches": summ, "per_batch": records,
       "tool_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()}
json.dump(res, open(out_json, "w"), indent=1)
print("ZZDIAG184-DONE", out_json)
