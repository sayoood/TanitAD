"""a5_near.py -- card ADD160 part B (C-NEAR): a size-matched block beside the lead, on the 323 A5 lead windows. T0, dev-box CPU, zero training.

  python -I a5_near.py selftest
  python -I a5_near.py prep               -> C:/Users/Admin/wua_work/a5t1/near/NEAR.pkl (per window and history slot: LEAD = SEL.pkl's ml, NEAR block)
  python -I a5_near.py run --seed K       -> RESULT_NEAR_s<K>.json + _arrays.npz
  python -I a5_near.py combine            -> RESULT_NEAR.json (the name)

wua_a5 (A5's tool) is imported unedited: model load, batch, mean-token fill, apply_mask, speed2s, boot_weights, boot_mean.
NEAR rule (card section B): per slot, the LEAD cells L of that slot (SEL.pkl ``ml``) shifted horizontally as one block by s in +-1..+-9; valid when every
column stays in 0..9 and it shares no cell with L nor with any other agent within 50 m; smallest |s|, then the block whose mean column is nearer 4.5,
then s > 0. The occupied cells come from the frame whose L the slot carries (its own frame when A5 found the slot's own sets, else the current frame,
which is A5's fallback), so a fallback slot takes the current frame's NEAR block. A slot with no valid s takes the current frame's NEAR block; a window
whose current frame has none is excluded and counted.
"""
import argparse, json, lzma, math, os, pickle, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True
import numpy as np

A5D = "F:/TanitAD-scratch/v8proof/wua/a5"
sys.path.insert(0, A5D)
import wua_a5 as A  # noqa: E402

OUT = "C:/Users/Admin/wua_work/a5t1/near"
SEL = "C:/Users/Admin/wua_work/a5/SEL.pkl"


def occupied(agents, R, t):
    """the A5 occupied rule (wua_a5.frame_cells): cells of every agent other than the lead with centre x > 0, range <= 50 m, all corners in front."""
    li = A.pick_lead(agents, 40.0)
    occ = set()
    for i, a in enumerate(agents):
        if i == li or a["cx"] <= 0 or math.hypot(a["cx"], a["cy"]) > 50.0:
            continue
        r2 = A.rect_of(a, R, t)
        if r2 is not None:
            occ |= A.cells_of_rect(r2)
    return occ


def near_block(L, occ):
    """-> (block set, shift s) or (None, None)."""
    cand = []
    for s in list(range(1, A.NC)) + list(range(-1, -A.NC, -1)):
        blk = {(r, c + s) for r, c in L}
        if any(c < 0 or c >= A.NC for _, c in blk) or (blk & L) or (blk & occ):
            continue
        mc = float(np.mean([c for _, c in blk]))
        cand.append((abs(s), abs(mc - 4.5), 0 if s > 0 else 1, s, blk))
    if not cand:
        return None, None
    cand.sort(key=lambda x: x[:4])
    return cand[0][4], cand[0][3]


def cells_of_mask(m):
    return {(int(i) // A.NC, int(i) % A.NC) for i in np.nonzero(m)[0]}


def cmd_selftest(a):
    L = {(1, 4), (1, 5), (2, 4), (2, 5)}
    b, s = near_block(L, set())
    assert s == 2 and b == {(1, 6), (1, 7), (2, 6), (2, 7)}, (s, b)          # +-2 tie on |s|; both mean cols equidistant from 4.5 -> s > 0
    b, s = near_block(L, {(1, 6)})
    assert s == -2 and b == {(1, 2), (1, 3), (2, 2), (2, 3)}, (s, b)         # +2 occupied -> -2
    b, s = near_block({(0, 0), (0, 1)}, set())
    assert s == 2, s                                                           # 2-wide block at the left edge: the nearest clean shift is +2
    b, s = near_block({(0, c) for c in range(10)}, set())
    assert b is None                                                           # a full-width lead has no NEAR block
    b, s = near_block({(3, 8)}, {(3, 7)})
    assert s == 1 and b == {(3, 9)}, (s, b)
    print("SELFTEST-PASS kB3: shift rule (nearest, tie to centre then +, occupied skipped, none when no room)")
    return 0


def cmd_prep(a):
    sel = pickle.load(open(SEL, "rb"))
    kept = sel["kept"]
    ext = json.load(open(A.EXTR))
    AG = {}
    with lzma.open(A.AGENTS, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            AG[(r["clip_id"], int(r["frame"]))] = r["agents"]
    out, excl, shifts, nearer = [], {}, [], []
    for k in kept:
        q = ext[k["clip"]]
        R, tc = A.rot_c2v(q), np.array([q["x"], q["y"], q["z"]])
        t = k["t"]
        own = []
        for g in range(t - A.HMAX + 1, t + 1):
            ag = AG.get((k["clip"], 2 * g)) if g >= 0 else None
            ok = ag is not None and A.frame_cells(ag, R, tc)[2] == "ok"
            own.append(ag if ok else None)
        occ_cur = occupied(AG[(k["clip"], 2 * t)], R, tc)
        Lc = cells_of_mask(k["ml"][-1])
        bc, sc = near_block(Lc, occ_cur)
        if bc is None:
            excl["no_near_block_current"] = excl.get("no_near_block_current", 0) + 1
            continue
        mn = np.zeros_like(k["ml"])
        for i in range(A.HMAX):
            L = cells_of_mask(k["ml"][i])
            occ = occupied(own[i], R, tc) if own[i] is not None else occ_cur
            b, s = near_block(L, occ) if own[i] is not None else (bc, sc)
            if b is None:
                b, s = bc, sc
            mn[i] = A.mask_of(b)
        shifts.append(abs(sc))
        ctrl_c = float(np.mean([c for _, c in cells_of_mask(k["mc"][-1])]))
        near_c = float(np.mean([c for _, c in bc]))
        nearer.append(abs(near_c - 4.5) < abs(ctrl_c - 4.5))
        out.append({**k, "mn": mn, "near_shift_current": int(sc)})
    info = {"n_a5_windows": len(kept), "n_kept": len(out), "n_clips": len({o["clip"] for o in out}), "excluded": excl,
            "mean_abs_shift_current": float(np.mean(shifts)), "share_near_closer_to_centre_than_control": float(np.mean(nearer)),
            "overlap_near_lead_slots": int(sum(int((o["mn"] & o["ml"]).any(1).sum()) for o in out)),
            "tool_sha256": A.sha(os.path.abspath(__file__)), "a5_sha256": A.sha(f"{A5D}/wua_a5.py")}
    os.makedirs(OUT, exist_ok=True)
    pickle.dump({"kept": out, "info": info}, open(f"{OUT}/NEAR.pkl", "wb"))
    json.dump(info, open(f"{OUT}/NEAR_info.json", "w"), indent=1)
    print(json.dumps(info, indent=1))


def cmd_run(a):
    import torch
    torch.set_num_threads(a.threads)
    sys.path.insert(0, A.WUA)
    import wua_extract as X
    S = pickle.load(open(f"{OUT}/NEAR.pkl", "rb"))
    kept = S["kept"]
    D, J, store, _ = A.open_data()
    model, cksha = X.load(a.seed)
    cfg = model.cfg
    assert cfg.hmax == A.HMAX
    ds = D.V8FMiniWindows(store, J, [], hist=cfg.hist, hmax=cfg.hmax, max_age_t=cfg.max_age_t, max_age_s=cfg.max_age_s, window_start=cfg.window_start)
    keys = sorted(set(A.model_keys()))
    fill_mean = torch.from_numpy(np.load(f"{A.OUT}/cellmean.npy"))
    fill_zero = torch.zeros_like(fill_mean)
    if a.limit:
        kept = kept[:a.limit]
    N = len(kept)
    var = ("base", "lead_mean", "near_mean", "lead_zero", "near_zero", "empty_mean")
    V = {k: np.zeros(N) for k in var}
    bit_equal_empty = True
    t0 = time.time()
    for b0 in range(0, N, a.batch):
        sub = kept[b0:b0 + a.batch]
        full = D.collate([ds.item(k["ci"], k["t"], 0, 0) for k in sub])
        batch = {k: full[k] for k in keys}
        ml = torch.from_numpy(np.stack([k["ml"] for k in sub])); mn = torch.from_numpy(np.stack([k["mn"] for k in sub]))
        me = torch.zeros_like(ml)
        feats = batch["feats"]
        outs = {}
        for name, (m, fill) in {"base": (None, None), "lead_mean": (ml, fill_mean), "near_mean": (mn, fill_mean), "lead_zero": (ml, fill_zero),
                                "near_zero": (mn, fill_zero), "empty_mean": (me, fill_mean)}.items():
            bb = dict(batch)
            if m is not None:
                bb["feats"] = A.apply_mask(feats, m, fill)
            with torch.no_grad():
                tr = model.forward_infer(bb)["traj30"].float().cpu()
            outs[name] = tr
            V[name][b0:b0 + len(sub)] = A.speed2s(tr)
        bit_equal_empty &= bool(torch.equal(outs["base"], outs["empty_mean"]))
        print(f"[s{a.seed}] {b0 + len(sub)}/{N} {time.time() - t0:.0f}s", flush=True)
    cid_names = sorted({k["clip"] for k in kept})
    cmap = {c: i for i, c in enumerate(cid_names)}
    cid = np.array([cmap[k["clip"]] for k in kept])
    W = A.boot_weights(len(cid_names))
    res = {"card": "ADD160", "part": "B C-NEAR", "tier": "T0", "seed": a.seed, "ckpt_sha256": cksha, "n_windows": N, "n_clips": len(cid_names),
           "selection": S["info"], "tool_sha256": A.sha(os.path.abspath(__file__)), "bootstrap": {"B": A.B_BOOT, "rng": 0, "unit": "clip (paired)"}}
    for tag, (l, c) in {"mean": ("lead_mean", "near_mean"), "zero": ("lead_zero", "near_zero")}.items():
        dl, dn = V[l] - V["base"], V[c] - V["base"]
        res[tag] = {"metric_absdv_lead_minus_near": A.boot_mean(np.abs(dl) - np.abs(dn), cid, W), "absdv_lead": A.boot_mean(np.abs(dl), cid, W),
                    "absdv_near": A.boot_mean(np.abs(dn), cid, W), "signed_dv_lead": A.boot_mean(dl, cid, W), "signed_dv_near": A.boot_mean(dn, cid, W)}
    de = V["empty_mean"] - V["base"]
    res["kB1"] = {"max_abs_dv_empty": float(np.abs(de).max()), "traj30_bit_identical": bit_equal_empty, "PASS": bool(np.abs(de).max() == 0.0 and bit_equal_empty)}
    kB2 = {"PASS": None}
    if not a.limit:
        Z = np.load(f"{A.OUT}/RESULT_A5_s{a.seed}_arrays.npz")
        zk = {(str(c), int(t)): i for i, (c, t) in enumerate(zip(Z["clip"], Z["t"]))}
        ix = np.array([zk[(k["clip"], k["t"])] for k in kept])
        dl_b = Z["v2_lead_mean"][ix] - Z["v2_base"][ix]
        mx = float(np.abs((V["lead_mean"] - V["base"]) - dl_b).max())
        kB2 = {"max_abs_diff_dv_lead_vs_A5": mx, "PASS": bool(mx <= 1e-6)}
    res["kB2"] = kB2
    res["seconds"] = round(time.time() - t0, 1)
    np.savez(f"{OUT}/RESULT_NEAR_s{a.seed}{'_lim' if a.limit else ''}_arrays.npz", clip=np.array([k["clip"] for k in kept]), t=np.array([k["t"] for k in kept]),
             cid=cid, **{f"v2_{n}": V[n] for n in var})
    json.dump(res, open(f"{OUT}/RESULT_NEAR_s{a.seed}{'_lim' if a.limit else ''}.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("mean", "kB1", "kB2")}, indent=1))


def cmd_combine(a):
    R = [json.load(open(f"{OUT}/RESULT_NEAR_s{k}.json")) for k in (0, 1, 2)]
    ctl = all(r["kB1"]["PASS"] and r["kB2"]["PASS"] for r in R)
    m = [r["mean"]["metric_absdv_lead_minus_near"] for r in R]
    name = None
    if ctl:
        name = "A5-LEAD-SPECIFIC-NEAR" if all(x["lo"] > 0 for x in m) else "A5-NEAR-NOT-EXCLUDED"
    out = {"card": "ADD160", "part": "B", "name": name if ctl else "INVALID (a control failed)", "controls_pass": ctl,
           "per_seed": [{"seed": k, "point": x["point"], "lo": x["lo"], "hi": x["hi"], "n_windows": x["n_windows"], "n_clips": x["n_clips"]} for k, x in enumerate(m)],
           "beside": {"signed_dv_near": [r["mean"]["signed_dv_near"]["point"] for r in R], "signed_dv_lead": [r["mean"]["signed_dv_lead"]["point"] for r in R],
                      "zero_metric": [r["zero"]["metric_absdv_lead_minus_near"] for r in R], "selection": R[0]["selection"]},
           "controls": {f"s{k}": {"kB1": r["kB1"], "kB2": r["kB2"]} for k, r in enumerate(R)}}
    json.dump(out, open(f"{OUT}/RESULT_NEAR.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("selftest", "prep", "run", "combine"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    return {"selftest": cmd_selftest, "prep": cmd_prep, "run": cmd_run, "combine": cmd_combine}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
