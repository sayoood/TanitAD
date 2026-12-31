"""resp188.py -- ADD188 design: what is the imagined response to an acceleration offset, in (gap, speed) coordinates, and what does the A4 gap reader read of a PHYSICAL response? CPU, T0, eval-141.
Per arm: own encoded L2 states; (1) the A4-family OOF gap / speed readers' change on real 2 s pairs regressed jointly on (dg, dv): coefficients a, b => the A4 lead_gap slope of a physical offset
(dv = d T, dg = -0.5 d T^2) is a - 2 b / T; (2) the mean imagined response vector (lonp - lonm)/2 at L2 k5 against beta_g / beta_v (train fit, BETAS188) and against betas refitted on the arm's own eval states."""
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; sys.dont_write_bytecode = True
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua"); sys.path.insert(0, "F:/TanitAD-scratch/v8proof/a185/b2port/tree_a184/stack")
import wua_a1 as A1, wua_imag as WI
from tanitad.models import v8f_mini as M
torch.set_num_threads(6)
CACHE = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval"; RUNS = "C:/Users/Admin/v8proof_runs"
PRE = {"C0R0B_s0": "A185B2", "C0R0Bb_s0": "A185B2", "V2TB_s0": "A185B2", "V2DB_s0": "A185B2", "V2F_s0": "A186", "V2E_s0": "A186", "V2Eb_s0": "A186"}
ARMS = sys.argv[1].split(","); TAG = sys.argv[2]
def load(arm):
    ck = torch.load(f"{RUNS}/{PRE[arm]}_{arm}/train/ckpt_last.pt", map_location="cpu", weights_only=False); cfg = M.V8FMiniConfig(**ck["cfg"])
    m = M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30))); m.load_state_dict(ck["model"], strict=True); return m.eval()
mods = {a: load(a) for a in ARMS}
clips = sorted(json.loads(l)["clip"] for l in open(f"{CACHE}/manifest.jsonl")); nc = len(clips); fclip = A1.fold_of(clips)
Lb = np.load(A1.LAB); gap = Lb["Y"][:, list(Lb["names"]).index("lead_gap")]
St = {a: [] for a in ARMS}; Rp = {a: [] for a in ARMS}; CI, TT, V, AC = [], [], [], []
with torch.no_grad():
    for j, c in enumerate(clips):
        d = torch.load(f"{CACHE}/clips/{c}.pt", map_location="cpu", weights_only=False, mmap=True); x = d["pool4x10"].float()[None]; T = x.shape[1]
        acc, yr = d["a"].float().clone(), d["yaw_rate"].float().clone(); V.append(d["v"].double().numpy().copy()); CI.append(np.full(T, j)); TT.append(np.arange(T))
        an = np.arange(10, T - 10, 2); w = torch.stack([torch.stack([acc, yr], -1)[t:t + 10] for t in an]); AC.append(np.full(len(an), j))
        for a, m in mods.items():
            st = m.wm.stack; z2 = st.encoders[0](m.wm.z1(m._encode({"feats": x})[0][None])[0]); St[a].append(z2.double().numpy()); r = []
            for o in (1.0, -1.0):
                q = w.clone(); q[:, :, 0] += o; e = st.act_embed(m.wm.scale_actions(q)); r.append(st.rollout(2, z2[torch.as_tensor(an)], st.macro_encoders[0](e.reshape(len(an), 5, 2, -1)), context=1)[:, 4])
            Rp[a].append(((r[0] - r[1]) / 2).double().numpy())
CI, TT, V, AC = map(np.concatenate, (CI, TT, V, AC)); H = 10; N = len(V)
pr = np.array([i for i in range(N - H) if CI[i] == CI[i + H]]); dv = V[pr + H] - V[pr]; dg = gap[pr + H] - gap[pr]; L = np.isfinite(dg); ci = CI[pr]
Wb = A1.boot_w(nc); BT = np.load(f"{HERE}/BETAS188_s0.npz"); cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
def q(b): return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
def joint(y, X, c):
    XX = np.stack([np.bincount(c, weights=X[:, i] * X[:, k], minlength=nc) for i in range(2) for k in range(2)], 1); XY = np.stack([np.bincount(c, weights=X[:, i] * y, minlength=nc) for i in range(2)], 1)
    b = np.linalg.solve(XX.sum(0).reshape(2, 2), XY.sum(0)); bb = np.linalg.solve((Wb @ XX).reshape(-1, 2, 2), (Wb @ XY)[..., None])[..., 0]; return b, bb
res = {"tier": "T0 eval-141", "T_s": 2.0, "n_pairs_lead": int(L.sum()), "n_pairs_all": len(pr), "arms": {}}
for a in ARMS:
    Z = np.concatenate(St[a]); R = np.concatenate(Rp[a]); dz = Z[pr + H] - Z[pr]; o = {}
    for var, y in (("lead_gap", gap), ("speed", V)):
        ok = np.isfinite(y); P = WI.fold_models(Z[ok], y[ok][:, None], CI[ok], fclip[CI[ok]]); rd = np.full(N, np.nan)
        for f in range(5): s = fclip[CI] == f; rd[s] = WI.apply(P, f, Z[s])[:, 0]
        ch = rd[pr + H] - rd[pr]; X = np.stack([dg[L], dv[L]], 1); b, bb = joint(ch[L], X, ci[L])
        if var == "lead_gap": phys, pb = b[0] - b[1], bb[:, 0] - bb[:, 1]      # (a(-0.5dT^2) + b dT) / (-0.5 d T^2), T = 2
        else: phys, pb = b[1] - b[0], bb[:, 1] - bb[:, 0]
        o[var] = {"reader_change_on_dg": [float(b[0])] + q(bb[:, 0]), "reader_change_on_dv": [float(b[1])] + q(bb[:, 1]), "A4_slope_of_a_physical_offset": [float(phys)] + q(pb)}
        # the reader's own response on the arm's mean response vector and on the train targets (linear readers, mean over folds)
        g = {f: P[f][2].coef_.reshape(-1) / P[f][1] for f in P}; gm = np.mean(list(g.values()), 0); e = -2.0 if var == "lead_gap" else 2.0
        o[var]["A4_slope_mean_response"] = float(gm @ R.mean(0) / e); o[var]["A4_slope_old_target"] = float(gm @ (-2 * BT["beta_old"]) / e)
        o[var]["A4_slope_joint_target"] = float(gm @ (-2 * BT["bg_joint"] + 2 * BT["bv_joint"]) / e); o[var]["A4_slope_twostage_target"] = float(gm @ (-2 * BT["bg_twostage"] + 2 * BT["bv_all"]) / e)
    X = np.stack([dg[L], dv[L]], 1); Be = np.linalg.solve(X.T @ X, X.T @ dz[L]); bva = (dz * dv[:, None]).sum(0) / (dv ** 2).sum(); rm = R.mean(0)
    for nme, Bx in (("train_betas", np.stack([BT["bg_joint"], BT["bv_joint"]])), ("own_eval_betas", Be)):
        co = np.linalg.lstsq(Bx.T, rm, rcond=None)[0]; o["response_LS_" + nme] = {"dg_hat_expected_-2": float(co[0]), "dv_hat_expected_2": float(co[1]), "resid_frac": float(np.linalg.norm(rm - Bx.T @ co) / np.linalg.norm(rm))}
    tj = -2 * BT["bg_joint"] + 2 * BT["bv_joint"]
    o["response"] = {"norm_mean": float(np.linalg.norm(rm)), "mean_norm": float(np.linalg.norm(R, axis=1).mean()), "norm_joint_target": float(np.linalg.norm(tj)), "cos_bv": cos(rm, BT["bv_joint"]), "cos_joint_target": cos(rm, tj), "cos_old_target": cos(rm, -BT["beta_old"]),
        "cos_train_eval_bv": cos(BT["bv_all"], bva), "cos_train_eval_bg": cos(BT["bg_joint"], Be[0]), "cos_eval_u_eval_bv": cos((dz[L] * dg[L][:, None]).sum(0), bva)}
    res["arms"][a] = o; print(a, json.dumps(o, indent=0).replace("\n", " "), flush=True)
json.dump(res, open(f"{HERE}/RESP188_{TAG}.json", "w"), indent=1)
