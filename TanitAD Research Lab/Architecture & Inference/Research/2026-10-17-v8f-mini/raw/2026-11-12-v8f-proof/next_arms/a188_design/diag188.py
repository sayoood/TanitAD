"""diag188.py -- ADD188 design: WHY does the 6 s (L2 k15) speed skill fall under the vector act-cons target? CPU, T0 diagnostic, eval-141, no training.
Level-2 imagined rollouts (context 1, anchors t = 10, 12, ..) of banked checkpoints under: log = logged actions; noacc = the acceleration channel set to 0 (yaw logged); lonp / lonm = +-1 m/s^2.
Same readers as A3/A4 (wua_imag fold_models on each arm's own encoded L2 states, clip folds). Control: k15/k5 speed + lead_gap skill and A4 slopes must reproduce the banked RESULT_IMAG values."""
import os, sys, json, glob, time, gc
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"; sys.dont_write_bytecode = True
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "F:/TanitAD-scratch/v8proof/wua"); sys.path.insert(0, "F:/TanitAD-scratch/v8proof/a185/b2port/tree_a184/stack")
import wua_a1 as A1, wua_imag as WI
from tanitad.models import v8f_mini as M
assert "tree_a184" in M.__file__, M.__file__
torch.set_num_threads(6)
CACHE = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval"; RUNS = "C:/Users/Admin/v8proof_runs"
BANK = {"C0R0B_s0": ("185b2", "A185B2"), "C0R0Bb_s0": ("185b2", "A185B2"), "V2TB_s0": ("185b2", "A185B2"), "V2DB_s0": ("185b2", "A185B2"), "V2DBb_s0": ("185b2", "A185B2"), "V2F_s0": ("186", "A186"), "V2Fb_s0": ("186", "A186"), "V2E_s0": ("186", "A186"), "V2Eb_s0": ("186", "A186"),
        "NEG3_s0": ("179", "A179"), "C1R0_s1": ("157", "A157"), "C1R1_s1": ("157", "A157"), "C0R0_s1": ("157", "A157")}
ARMS = sys.argv[1].split(","); TAG = sys.argv[2]
K = 15; CONDS = {"log": None, "noacc": 0.0, "lonp": 1.0, "lonm": -1.0}
def load(arm):
    p = f"{RUNS}/{BANK[arm][1]}_{arm}/train/ckpt_last.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False); cfg = M.V8FMiniConfig(**ck["cfg"])
    m = M.V8FMini(cfg, M.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * M.K30))); m.load_state_dict(ck["model"], strict=True); del ck; return m.eval()
mods = {a: load(a) for a in ARMS}
clips = sorted(json.loads(l)["clip"] for l in open(f"{CACHE}/manifest.jsonl"))
Lb = np.load(A1.LAB); Y = Lb["Y"]; names = list(Lb["names"]); gap_all = Y[:, names.index("lead_gap")]
St = {a: [] for a in ARMS}; Ro = {a: {c: [] for c in CONDS} for a in ARMS}; CI, TT, V, AC_, AT, SA = [], [], [], [], [], []; t0 = time.time()
with torch.no_grad():
    for j, c in enumerate(clips):
        d = torch.load(f"{CACHE}/clips/{c}.pt", map_location="cpu", weights_only=False, mmap=True); x = d["pool4x10"].float()[None]; T = x.shape[1]
        acc, yr = d["a"].float().clone(), d["yaw_rate"].float().clone(); V.append(d["v"].float().numpy().copy()); CI.append(np.full(T, j)); TT.append(np.arange(T))
        an = np.arange(10, T - 5, 2); an = an[an + 10 <= T - 1]
        pa = torch.cat([torch.stack([acc, yr], -1), torch.zeros(2 * K, 2)])
        win = torch.stack([pa[t:t + 2 * K] for t in an]); AC_.append(np.full(len(an), j)); AT.append(an); SA.append(win[:, :, 0].numpy().copy())
        for a, m in mods.items():
            st = m.wm.stack; z2 = st.encoders[0](m.wm.z1(m._encode({"feats": x})[0][None])[0]); St[a].append(z2.float().numpy())
            for cn, off in CONDS.items():
                w = win.clone()
                if cn == "noacc": w[:, :, 0] = 0.0
                elif cn != "log": w[:, :, 0] += off
                e = st.act_embed(m.wm.scale_actions(w)); mac = st.macro_encoders[0](e.reshape(len(an), K, 2, -1))
                Ro[a][cn].append(st.rollout(2, z2[torch.as_tensor(an)], mac, context=1)[:, [4, 14]].float().numpy())
        del d, x
        if (j + 1) % 35 == 0: print(j + 1, round(time.time() - t0), flush=True)
del mods; gc.collect()
CI, TT, V = np.concatenate(CI), np.concatenate(TT), np.concatenate(V).astype(np.float64); ac, at, sa = np.concatenate(AC_), np.concatenate(AT), np.concatenate(SA).astype(np.float64)
assert (CI == Lb["clip_idx"]).all() and (TT == Lb["t"]).all()
key = {(int(c), int(t)): i for i, (c, t) in enumerate(zip(CI, TT))}; i0 = np.array([key[(c, t)] for c, t in zip(ac, at)]); nc = len(clips); fclip = A1.fold_of(clips); Wb = A1.boot_w(nc)
def pc(b): return [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
res = {"tier": "T0 eval-141, logged frames, imagined level-2 rollouts; readers per arm (wua_imag.fold_models)", "h_s": {"k5": 2.0, "k15": 6.0}, "arms": {}}
for a in ARMS:
    Z = np.concatenate(St[a]).astype(np.float64); R = {c: np.concatenate(Ro[a][c]).astype(np.float64) for c in CONDS}; af = fclip[ac]; o = {}
    bk = json.load(open(glob.glob(f"C:/Users/Admin/v8proof_reads_a{BANK[a][0]}/anticopy/{BANK[a][1]}_{a}/imag/RESULT_IMAG_s*.json")[0]))
    for var, y in (("speed", V), ("lead_gap", gap_all)):
        ok = np.isfinite(y); P = WI.fold_models(Z[ok], y[ok][:, None], CI[ok], fclip[CI[ok]])
        def rd(X, sel):
            r = np.full(len(X), np.nan)
            for f in range(5):
                s = af[sel] == f
                if s.any(): r[s] = WI.apply(P, f, X[s])[:, 0]
            return r
        for ki, k in ((0, 5), (1, 15)):
            h = 2 * k; fut = np.array([key.get((c, t + h), -1) for c, t in zip(ac, at)]); sel = np.where(fut >= 0)[0]; sel = sel[np.isfinite(y[fut[sel]])]
            yt = y[fut[sel]]; cc = ac[sel]; n = np.bincount(cc, minlength=nc); cs = lambda v: np.bincount(cc, weights=v, minlength=nc)
            p = {c: rd(R[c][sel, ki], sel) for c in CONDS}; cp = rd(Z[i0[sel]], sel); ocl = rd(Z[fut[sel]], sel)
            T_ = h * 0.2; dvlog = sa[sel][:, :h].sum(1) * 0.2          # the action's own integral of logged acceleration
            sc = cs((yt - cp) ** 2); r = {"n": len(sel), "mse_copy": float(sc.sum() / n.sum()), "mse_oracle": float(((yt - ocl) ** 2).mean())}
            for c in ("log", "noacc"):
                s = cs((yt - p[c]) ** 2); r[f"skill_{c}"] = float(1 - s.sum() / sc.sum()); r[f"skill_{c}_ci"] = pc(1 - (Wb @ s) / (Wb @ sc))
            s1, s2 = cs((yt - p["log"]) ** 2), cs((yt - p["noacc"]) ** 2); r["action_gain_skill"] = float((s2.sum() - s1.sum()) / sc.sum()); r["action_gain_ci"] = pc((Wb @ (s2 - s1)) / (Wb @ sc))
            resp = (p["lonp"] - p["lonm"]) / 2.0; exp = T_ if var == "speed" else -0.5 * T_ * T_; r["offset_slope"] = float(resp.mean() / exp)
            b = bk["A3"][f"L2|k{k}|{var}"]; r["banked_skill"] = b["skill"]; r["reproduce_absdiff"] = abs(b["skill"] - r["skill_log"])
            if k == 5: r["banked_A4"] = bk["A4"][f"L2|k5|lon|{var}"]["slope"]
            # where the imagined change goes: free drift (noacc) and response, against the true change
            r["mean_true_change_read_by_copy"] = float((yt - cp).mean()); r["mean_imag_change"] = float((p["log"] - cp).mean()); r["rms_noacc_change"] = float(np.sqrt(((p["noacc"] - cp) ** 2).mean())); r["rms_log_change"] = float(np.sqrt(((p["log"] - cp) ** 2).mean()))
            r["corr_noacc_change_true"] = float(np.corrcoef(p["noacc"] - cp, yt - cp)[0, 1]); r["corr_log_change_true"] = float(np.corrcoef(p["log"] - cp, yt - cp)[0, 1])
            r["_p"] = {"log": p["log"], "noacc": p["noacc"], "yt": yt, "cp": cp, "cc": cc, "dv": dvlog, "sel": sel}
            o[f"{var}|k{k}"] = r
    res["arms"][a] = o
    print(a, {q: {w: (round(v, 3) if isinstance(v, float) else v) for w, v in r.items() if w in ("skill_log", "skill_noacc", "action_gain_skill", "offset_slope", "banked_skill", "banked_A4", "reproduce_absdiff")} for q, r in o.items()}, flush=True)
np.savez(f"{HERE}/DIAG188_{TAG}_preds.npz", **{f"{a}|{q}|{w}": v for a, o in res["arms"].items() for q, r in o.items() for w, v in r["_p"].items()})
for o in res["arms"].values():
    for r in o.values(): r.pop("_p")
res["seconds"] = round(time.time() - t0); json.dump(res, open(f"{HERE}/DIAG188_{TAG}.json", "w"), indent=1); print("done", res["seconds"])
