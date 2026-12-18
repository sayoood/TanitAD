"""re_roll.py -- PREREG_RIDGEHEAD_E (H-ST-RH-4, "RE"): the every-call recording on the TRAINING clips and the RE rollouts.  CPU only.
It IMPORTS ridgehead_w/rw_roll.py (never edited, sha256 pinned below) and extends it in-process; nothing in ridgehead_w/ is written.
Two jobs:
 (1) RECORDING (identity, BS_sK's own along_head drives; the new hook): forms aged_train (RR50E1P30TR; trainclip/argv/BS_sK.txt's four inputs) and fresh_train (RR50E1TR), plus the C1 identity run over the full EVAL aged grid
     (form aged, --identity).  The child is THIS file (`--child`): rw_roll.child() with five names replaced inside the child process (after_rebase, fresh_pending, patch_model, hook_load_pinned, save_first_call), so
     that EVERY SCORED CALL is recorded, not only the first.  A SCORED CALL = a forward_infer call of the MODEL planner inside the MAIN rollout of a window batch: the T1 rollout runs H // m ticks (30 // 10 = 3), every
     tick calls forward_infer once, and the first m knots of that plan are committed into the executed path (`cl`) that is scored; so all 3 ticks enter the scored plan.  NOT scored: the pre-roll segment calls of the aged
     form (they are before the final re-base; the record is armed only by the FINAL model re-base, offset_replay's hook) and the floor rollout (it never calls forward_infer).  Per call and window: h (float32 [1024]),
     clip index, window t0, tick, step j, own speed d["v"][j], logged speed (aged: lr_track[2j, 3] = what pre_offsets reads; fresh: the clip cache's logged v[j], the quantity d["v"][t0] copies at tick 0), dv = own - logged,
     and the dv_hat used.  Output <run>/re_calls.npz (all calls) and <run>/rw_first_call.npz (tick 0, rw_roll's own format).
 (2) The RE rollouts (readout mode, aged / fresh): rw_roll.run() itself with the folder kind `RGE` and the child rw_roll.py UNCHANGED (the pattern of ridgehead_c/rc_roll.py).
usage: python -I -X utf8 re_roll.py --diff | --dry [RE_sK FORM] | RE_sK FORM [--identity] [--smoke N_CLIPS] [--out-root DIR] [--readout FILE] [--rec-dir DIR]     (FORM: aged | fresh | aged_train | fresh_train)"""
import json
import os
import subprocess
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
for _p in (HERE, NR + "/ridgehead_w"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import rw_roll as RR  # noqa: E402

KIND = "RGE"
RW_KIND = "RGW"
RW_ROLL_SHA = "bfa944b8379e1e9386f90eb719a687b1616537ec7f63006ecfc57a22d911a338"
OUT = HERE + "/out"
OUT_T1, REPLAY, REC_DIR = OUT + "/t1", OUT + "/replay", OUT + "/rec"
RW_OUT_T1 = RR.OUT_T1
FORBIDDEN = (NR + "/ridgehead_w", NR + "/ridgehead", NR + "/bsr", NR + "/bhd")
TRAIN_ARGV = NR + "/trainclip/argv/BS_s{k}.txt"
RR.KIND = KIND                        # rw_roll.to_rh / run_key / out_dir_of read this module global
RR.HERE = HERE                        # its tmp folder (TMP / TEMP of the child) and its default readout path become RE's
RR.FORM["aged_train"] = "RR50E1P30TR"
FORMS = ("aged", "fresh", "aged_train", "fresh_train")
N_WIN = {"aged": 1271, "fresh": 2399, "aged_train": 1271, "fresh_train": 2399}
SEG = 30
TRAIN_FLAGS = ("--tracks", "--eval-cache", "--eval-grid", "--eval-join")

_orig = {"after_rebase": RR.after_rebase, "fresh_pending": RR.fresh_pending, "save_first_call": RR.save_first_call, "patch_model": RR.patch_model, "hook_load_pinned": RR.hook_load_pinned}


# ------------------------------------------------------------------------------------------------ argv
def bs_argv(form, k, bs_root=RR.BS_T1):
    """BS's argv of record.  aged_train: BS's AGED argv with the four training-clip inputs of trainclip/argv/BS_s{k}.txt swapped in and the tag / path tokens renamed to the RR50E1P30TR form;
    fresh_train: rw_roll's own.  aged / fresh: BS's argv on disk."""
    if form == "aged_train":
        a = RR.bs_argv("aged", k, bs_root)
        t = RR.read_argv_file(TRAIN_ARGV.format(k=k))
        for fl in TRAIN_FLAGS:
            a[a.index(fl) + 1] = t[t.index(fl) + 1]
        for fl in RR.OK_FLAGS:
            a[a.index(fl) + 1] = a[a.index(fl) + 1].replace("RR50E1P30_s", "RR50E1P30TR_s")
        return a
    return RR.bs_argv(form, k, bs_root)


def re_argv(form, k, out_root=OUT_T1, bs_root=RR.BS_T1):
    return RR.rw_argv(form, k, bs_root=bs_root, out_root=out_root, bs=bs_argv(form, k, bs_root))


def verify():
    """C5-style, before any run: RE's rendered argv vs BS's (forms aged / fresh) and vs the reference of each training form; AND the aged_train reference vs trainclip/argv/BS_s{k}.txt (only the tag / path flags may differ)"""
    res = {}
    for k in (0, 1):
        for form in FORMS:
            a, ref = re_argv(form, k), bs_argv(form, k)
            d, v = RR.diff_tokens(a, ref)
            row = {"n_tokens": len(ref), "diffs": d, "violations": v, "PASS": not v}
            if form == "aged_train":
                d2, v2 = RR.diff_tokens(ref, RR.read_argv_file(TRAIN_ARGV.format(k=k)))
                row["reference_vs_trainclip_argv"] = {"diffs": d2, "violations": v2}
                row["PASS"] = bool(row["PASS"] and not v2)
            res[f"RE_s{k}|{form}"] = row
    return res


# ------------------------------------------------------------------------------------------------ the swap + every-call record (runs in the child)
ST2 = {"states": None, "left": 0, "tick": 0, "t0": None, "aged": True, "m": 10, "n_ticks": 3, "tick0_dv_diff": 0.0}
ER = {k: [] for k in ("ci", "t0", "tick", "j", "own_v", "logged_v", "dv_hat")}
EH = []


def reset2():
    ST2.update(states=None, left=0, tick=0, t0=None, tick0_dv_diff=0.0)
    for v in ER.values():
        v.clear()
    EH.clear()


def arm(states, t0s, aged):
    ST2.update(states=list(states), left=int(ST2["n_ticks"]), tick=0, t0=[int(t) for t in t0s], aged=bool(aged), tick0_dv_diff=ST2.get("tick0_dv_diff", 0.0))


def after_rebase(states, t_news, dvs):
    """offset_replay's hook after the FINAL model re-base: rw_roll's own first-call arming, plus the every-call arming"""
    _orig["after_rebase"](states, t_news, dvs)
    arm(states, t_news, True)


def fresh_pending(states):
    p = _orig["fresh_pending"](states)
    arm(states, [int(st.t0) for st in states], False)
    return p


def logged_speed(st, j, aged):
    """aged: the logged track's speed at step j (the very row pre_offsets reads: lr_track[2j, 3]); fresh: the clip cache's logged v[j] (st.lg_v, attached by wrap_make_states)"""
    if aged:
        return float(st.lr_track[2 * j, 3])
    return float(st.lg_v[j]) if getattr(st, "lg_v", None) is not None else float("nan")


def patch_model(mod):
    cls = getattr(mod, "V8FMini", None)
    if cls is None or getattr(cls, "_re_patched", False):
        return
    import torch
    o_infer = cls.forward_infer

    def shift(self, h):
        hf = h.float()
        dv = self.along_head(hf) if RR.MODE["kind"] == "identity" else RR.readout_dv(hf, RR.MODE["R"])      # THE swap point: unchanged from rw_roll
        if ST2["left"] > 0:
            RR.ST["cap"].append((hf.detach().cpu().numpy().copy(), dv.detach().reshape(-1).cpu().numpy().astype(np.float64)))
        t60 = torch.arange(1, mod.N60 + 1, device=h.device, dtype=torch.float32) * (mod.DT / 2.0)
        x = dv * t60[None]
        return torch.stack([x, torch.zeros_like(x)], -1)

    def infer(self, batch):
        RR.ST["cap"] = []
        out = o_infer(self, batch)
        if ST2["left"] <= 0:
            return out
        S = ST2["states"]
        n = len(S)
        if len(RR.ST["cap"]) != 1 or RR.ST["cap"][0][1].size != n:
            RR.ST["bad"].append((len(RR.ST["cap"]), n))
            ST2["left"], RR.ST["pending"] = 0, None
            return out
        h, dvh = RR.ST["cap"][0]
        tick, aged, m = ST2["tick"], ST2["aged"], ST2["m"]
        j = [int(st.j) for st in S]
        own = [float(st.d["v"][jj]) for st, jj in zip(S, j)]
        lg = [logged_speed(st, jj, aged) for st, jj in zip(S, j)]
        if any(jj - t != tick * m for jj, t in zip(j, ST2["t0"])) or not all(np.isfinite(own)) or not all(np.isfinite(lg)):
            RR.ST["bad"].append(("step_or_speed", tick))
            ST2["left"], RR.ST["pending"] = 0, None
            return out
        if tick == 0:
            p, RR.ST["pending"] = RR.ST["pending"], None
            if p is None or len(p) != n:
                RR.ST["bad"].append(("pending", None if p is None else len(p)))
                ST2["left"] = 0
                return out
            for c, t, d, ov in p:
                RR.ROWS["ci"].append(c), RR.ROWS["t0"].append(t), RR.ROWS["dv"].append(d), RR.ROWS["own_v"].append(ov)
            RR.HREC["h"].append(h.astype(np.float32)), RR.HREC["dv_hat"].append(dvh)
            ST2["tick0_dv_diff"] = max(ST2["tick0_dv_diff"], max(abs(float(d) - (o - g)) for (c, t, d, ov), o, g in zip(p, own, lg)))
        for i, st in enumerate(S):
            ER["ci"].append(int(st.ci)), ER["t0"].append(ST2["t0"][i]), ER["tick"].append(tick), ER["j"].append(j[i]), ER["own_v"].append(own[i]), ER["logged_v"].append(lg[i])
        ER["dv_hat"].append(dvh)
        EH.append(h.astype(np.float32))
        ST2["tick"] += 1
        ST2["left"] -= 1
        return out
    cls._along_shift, cls.forward_infer, cls._rw_patched, cls._re_patched = shift, infer, True, True


def wrap_make_states(T):
    """the fresh form's states hold the logged ego arrays only up to t0; the logged speed at later ticks is read from the clip cache's own v (never written into the state)"""
    o = T.make_states

    def make_states(store, tracks, J, wins, nav_mode):
        out = o(store, tracks, J, wins, nav_mode)
        for st in out:
            st.lg_v = np.asarray(store.get(str(J["clip"][st.ci]))["v"], np.float64)
        return out
    T.make_states = make_states


def hook_load_pinned(M):
    W = M.W
    o = W.load_pinned

    def load_pinned(tree):
        T, path = o(tree)
        RR.wrap_rollout(T)
        wrap_make_states(T)
        return T, path
    W.load_pinned = load_pinned


def save_first_call(path):
    """rw_roll's own first-call file, and re_calls.npz (every scored call) beside it"""
    _orig["save_first_call"](path)
    if not EH:
        return
    own, lg = np.asarray(ER["own_v"], np.float64), np.asarray(ER["logged_v"], np.float64)
    fn = os.path.join(os.path.dirname(path), "re_calls.npz")
    np.savez(fn + ".tmp.npz", ci=np.asarray(ER["ci"], np.int64), t0=np.asarray(ER["t0"], np.int64), tick=np.asarray(ER["tick"], np.int64), j=np.asarray(ER["j"], np.int64), own_v=own, logged_v=lg, dv=own - lg,
             dv_hat=np.concatenate(ER["dv_hat"]), h=np.concatenate(EH), n_bad=len(RR.ST["bad"]), mode=np.asarray(RR.MODE["kind"]), m=np.int64(ST2["m"]), n_ticks=np.int64(ST2["n_ticks"]),
             tick0_max_abs_dv_diff=np.float64(ST2["tick0_dv_diff"]))
    os.replace(fn + ".tmp.npz", fn)


def child(argv_txt, out, form, mode, readout, rec, smoke):
    """runs INSIDE the env of rw_roll.env(): the five names of rw_roll replaced, then rw_roll.child() unchanged"""
    args = RR.read_argv_file(argv_txt)[2:]
    m = int(args[args.index("--replan-steps") + 1])
    assert SEG % m == 0, m
    ST2.update(m=m, n_ticks=SEG // m)
    reset2()
    RR.after_rebase, RR.fresh_pending, RR.patch_model, RR.hook_load_pinned, RR.save_first_call = after_rebase, fresh_pending, patch_model, hook_load_pinned, save_first_call
    return RR.child(argv_txt, out, "aged" if form.startswith("aged") else "fresh", mode, readout, rec, smoke)


# ------------------------------------------------------------------------------------------------ the driver
def _norm(p):
    return os.path.realpath(p).replace("\\", "/").rstrip("/").lower()


def guard(path, base=None):
    """a path RE may write: under RE/out (or `base`) and under none of the forbidden folders"""
    base = _norm(base or OUT)
    p = _norm(path)
    if any(p == _norm(f) or p.startswith(_norm(f) + "/") for f in FORBIDDEN):
        raise SystemExit(f"REFUSED: {path} is inside another stream's folder")
    if not (p == base or p.startswith(base + "/")):
        raise SystemExit(f"REFUSED: {path} is not under {base}")
    return path


def readout_file(k, out=None):
    return f"{out or OUT}/readout_s{k}.npz"


def check_code_path():
    if RR.sha256_file(RR.__file__) != RW_ROLL_SHA:
        raise SystemExit("REFUSED: ridgehead_w/rw_roll.py changed (C1): sha256 != " + RW_ROLL_SHA)
    if RR.KIND != KIND:
        raise SystemExit("REFUSED: the folder kind is not RGE")


def run(k, form, identity=False, smoke=0, out_root=None, readout=None, rec_dir=None, base=None):
    """-> readout mode on aged / fresh: rw_roll.run() (child = rw_roll.py, unchanged).  identity mode (any form): the same steps with THIS file as the child (every-call record).  T1_DONE for the recordings
    (aged_train, fresh_train), never for a smoke or the C1 identity run."""
    out_root, rec_dir = out_root or OUT_T1, rec_dir or (REC_DIR if identity else REPLAY)      # eval rollouts: rw_roll names the record REC_RW_s{k}.npz in RE/out/replay
    guard(out_root, base), guard(rec_dir, base)
    check_code_path()
    if form not in FORMS:
        raise SystemExit("REFUSED: unknown form " + form)
    train = form.endswith("_train")
    if train and not identity:
        raise SystemExit("REFUSED: the training forms are recordings of BS's own along_head: they need --identity")
    if not identity:
        return RR.run(k, form, False, smoke, out_root, readout or readout_file(k), rec_dir)
    a = re_argv(form, k, out_root)
    d, v = RR.diff_tokens(a, bs_argv(form, k))
    if v:
        raise SystemExit("REFUSED: argv violates the RE argv rule: " + "; ".join(v))
    out = RR.out_dir_of(form, k, out_root)
    if os.path.isfile(out + "/T1_DONE") and not smoke and train:
        print("skip (done)", out)
        return 0
    os.makedirs(out + "/ticks", exist_ok=True)
    os.makedirs(HERE + "/tmp", exist_ok=True)
    os.makedirs(rec_dir, exist_ok=True)
    open(out + "/argv.txt", "w", encoding="utf-8").write("\n".join(a) + "\n")
    json.dump({"mode": "identity", "readout_file": None, "readout_sha256": None, "seed": k, "age": form, "smoke_clips": smoke}, open(out + "/RW_READOUT.json", "w", encoding="utf-8"), indent=1)
    rec = f"{rec_dir}/REC_RE_{form}_s{k}.npz" if not smoke else f"{out}/REC_smoke.npz"
    cmd = [RR.PY, "-X", "utf8", os.path.abspath(__file__), "--child", out + "/argv.txt", out, form, "identity", "-", rec, str(smoke)]
    with open(out + "/t1.log", "a", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, env=RR.env(), stdout=lf, stderr=subprocess.STDOUT, encoding="utf-8", stdin=subprocess.DEVNULL, cwd=NR).returncode
    import glob
    nd = len(glob.glob(f"{out}/dump_*/ep*.npz"))
    want = smoke or RR.N_EP
    print(f"RE_s{k} {form} identity rc {rc} dump_files {nd} (want {want})")
    if rc != 0 or nd != want:
        raise SystemExit(f"ROLLOUT FAILED rc {rc} dump_files {nd} expected {want}")
    if not smoke:
        z = np.load(out + "/rw_first_call.npz")
        c = np.load(out + "/re_calls.npz")
        nt = int(c["n_ticks"])
        n = [len(z["ci"]), len(c["ci"]) // nt] + ([len(np.load(rec)["ci"])] if form.startswith("aged") else [])
        if any(x != N_WIN[form] for x in n) or len(c["ci"]) != N_WIN[form] * nt or int(c["n_bad"]) or int(z["n_bad"]):
            raise SystemExit(f"ROLLOUT FAILED: record rows {n} calls {len(c['ci'])} (want {N_WIN[form]} windows x {nt} ticks), n_bad {int(c['n_bad'])}")
    if not smoke and train:
        open(out + "/T1_DONE", "w").write("ok\n")
    return 0


def main():
    a = sys.argv[1:]
    if a[:1] == ["--child"]:
        return child(a[1], a[2], a[3], a[4], a[5], a[6], int(a[7]))
    if a[:1] == ["--diff"]:
        res = verify()
        ok = all(v["PASS"] for v in res.values())
        os.makedirs(OUT, exist_ok=True)
        json.dump({"note": "RE argv (rendered) vs BS's argv on disk / the training-form references; allowed: --tag and the four out / log path flags", "all_pass": ok, "rollouts": res}, open(HERE + "/RE_ARGV_DIFF.json", "w", encoding="utf-8"), indent=1)
        print("all_pass", ok, "n", len(res))
        return 0 if ok else 1
    if a[:1] == ["--dry"]:
        for k, f in ([(int(a[1].split("_s")[1]), a[2])] if len(a) >= 3 else [(k, g) for k in (0, 1) for g in FORMS]):
            print(f"## RE_s{k} {f}\n" + " ".join(re_argv(f, k)))
        return 0
    if len(a) >= 2 and a[0] in ("RE_s0", "RE_s1") and a[1] in FORMS:
        sm = int(a[a.index("--smoke") + 1]) if "--smoke" in a else 0
        orr = a[a.index("--out-root") + 1] if "--out-root" in a else None
        ro = a[a.index("--readout") + 1] if "--readout" in a else None
        rd = a[a.index("--rec-dir") + 1] if "--rec-dir" in a else None
        return run(int(a[0][-1]), a[1], "--identity" in a, sm, orr, ro, rd)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
