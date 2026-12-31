"""rw_roll.py -- PREREG_RIDGEHEAD_W (H-ST-RH-2): the CPU rollouts of RW (= BS_sK's checkpoint with the readout r'_K(h) in place of along_head(h) inside V8FMini._along_shift).  CPU only.
COPIED FROM ridgehead/rh_roll.py (nothing in ridgehead/ is edited) with: kind RGW, RW's own paths, a first-call record on BOTH forms (aged via offset_replay's rebase hook, fresh via a wrap of the pinned tool's
rollout()), and the form `fresh_train` = the fresh form over the 141 TRAINING clips (recording only, identity mode; the rows of FIT_ROWS.json).
RW argv = BS's argv.txt ON DISK (next_recov/bsr/out/t1/I10BS_<form>_s<k>/argv.txt) with ONLY --tag and the four out / log paths changed (C5); the readout is bound by the sidecar <out>/RW_READOUT.json (file, sha256, mode).
  aged  (RR50E1P30): offset_replay.py's own code path -> the dump AND the record REC_RW_s<k>.npz; plus <out>/rw_first_call.npz: h (float32) and the dv_hat the rollout used at the first scored call of every window (C2).
  fresh (RR50E1)   : the build's main(args) with the same swap; rw_first_call.npz at the first (tick 0) model call of every window.
  fresh_train (RR50E1TR): BS's fresh argv with exactly four values swapped (tracks, eval-cache, eval-grid, eval-join: the training clips, as trainclip/argv does for aged) + FIT_GRID_FRESH.json; identity only.
  --identity        : the swap point calls BS's own along_head (control C1); everything else is the same code path.
usage: python -I rw_roll.py --diff | --dry [RW_sK AGE] | RW_sK AGE [--identity] [--smoke N_CLIPS] [--out-root DIR] [--readout FILE]     (AGE: aged | fresh | fresh_train)
Output: <out-root>/I10RGW_<form>_s<k>/ (argv.txt, dump_<tag>/ep*.npz, ticks/, t1.log, RW_READOUT.json, rw_first_call.npz, T1_DONE); the aged record is <rec-dir>/REC_RW_s<k>.npz, default RW/out/replay/."""
import hashlib
import json
import os
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NR = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
DB = "F:/TanitAD-scratch/rollhist/deepbank"
BS_T1 = NR + "/bsr/out/t1"
OUT_T1 = HERE + "/out/t1"
REPLAY = HERE + "/out/replay"
READ_TREE = DB + "/read_tree_l2b"
INP = "F:/TanitAD-scratch/rollhist/lever3/read/inputs"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
FORM = {"aged": "RR50E1P30", "fresh": "RR50E1", "fresh_train": "RR50E1TR"}
PATH_FLAGS = ("--out-dir", "--dump-ticks", "--readout-log", "--rule-log")
OK_FLAGS = ("--tag",) + PATH_FLAGS
N_EP, N_WIN_AGED, N_WIN_FRESH = 141, 1271, 2399
GRID_FRESH_TRAIN = HERE + "/FIT_GRID_FRESH.json"
TRAIN_SWAP = {"--tracks": "C:/Users/Admin/lever3/merged/native_tracks_union.pt", "--eval-cache": "C:/Users/Admin/deepbank/trainclip_tmp/cache",
              "--eval-grid": GRID_FRESH_TRAIN, "--eval-join": "C:/Users/Admin/lever3/merged/join_union.npz"}
CHILD = "RW_ROLL_CHILD"
KIND = "RGW"      # folder kind of the RW arm (checked unused: no RGW in statepart, lever3 read, bsr, ridgehead)


def run_key(kind, age, k):
    return f"I10{kind}_{FORM[age]}_s{k}"


def read_argv_file(path):
    return [ln.rstrip("\n") for ln in open(path, encoding="utf-8") if ln.strip()]


def bs_argv(age, k, bs_root=BS_T1):
    """BS's argv of record.  fresh_train: BS's FRESH argv with the four training-clip inputs swapped and the tag / path tokens renamed to the RR50E1TR form (the reference the C5-style check of that recording uses)"""
    if age == "fresh_train":
        a = bs_argv("fresh", k, bs_root)
        for fl, v in TRAIN_SWAP.items():
            a[a.index(fl) + 1] = v
        for fl in OK_FLAGS:
            a[a.index(fl) + 1] = a[a.index(fl) + 1].replace("RR50E1_s", "RR50E1TR_s")
        return a
    return read_argv_file(f"{bs_root}/{run_key('BS', age, k)}/argv.txt")


def to_rh(tok, bs_root=BS_T1, out_root=OUT_T1):
    return tok.replace("I10BS_", f"I10{KIND}_").replace(bs_root, out_root)


def rw_argv(age, k, bs_root=BS_T1, out_root=OUT_T1, bs=None):
    """BS's argv with --tag and the four path flags moved to RW's names / folder; every other token is BS's, verbatim"""
    a = list(bs if bs is not None else bs_argv(age, k, bs_root))
    for flag in OK_FLAGS:
        i = a.index(flag)
        a[i + 1] = to_rh(a[i + 1], bs_root, out_root)
    return a


def diff_tokens(ours, ref, ok_flags=OK_FLAGS):
    """token by token; only the flags in ok_flags may differ.  -> (diffs, violations)"""
    viol, diffs = [], []
    if len(ours) != len(ref):
        viol.append(f"token count {len(ours)} != {len(ref)}")
    for i, (o, t) in enumerate(zip(ours, ref)):
        if o == t:
            continue
        flag = ours[i - 1] if i > 0 and ours[i - 1].startswith("--") else None
        ok = flag in ok_flags
        diffs.append({"pos": i, "flag": flag, "rw": o, "bs": t, "ok": bool(ok)})
        if not ok:
            viol.append(f"pos {i} flag {flag}: {o} vs {t}")
    return diffs, viol


def c5_from_disk(rh_root=OUT_T1, bs_root=BS_T1):
    """C5 from the argv.txt files on disk: RH's vs BS's (same seed and form), aged and fresh, both seeds; only --tag and the path flags may differ.  A missing file is a failure."""
    rows, ok = {}, True
    for k in (0, 1):
        for age in ("aged", "fresh"):
            try:
                r, b = read_argv_file(f"{rh_root}/{run_key(KIND, age, k)}/argv.txt"), bs_argv(age, k, bs_root)
                d, v = diff_tokens(r, b)
                rows[f"{age}_s{k}"] = {"diffs": d, "violations": v, "PASS": not v}
            except Exception as e:  # noqa: BLE001
                rows[f"{age}_s{k}"] = {"PASS": False, "violations": [repr(e)[:300]]}
            ok &= rows[f"{age}_s{k}"]["PASS"]
    return {"pass": bool(ok), "rollouts": rows}


def verify():
    """the argv rule on the rendered argvs (before any run): RH argv vs BS's on disk"""
    res = {}
    for k in (0, 1):
        for age in ("aged", "fresh", "fresh_train"):
            d, v = diff_tokens(rw_argv(age, k), bs_argv(age, k))
            res[f"RW_s{k}|{age}"] = {"n_tokens": len(bs_argv(age, k)), "diffs": d, "violations": v, "PASS": not v}
    return res


def env():
    """the environment of lever 3's rollouts (l3_roll.env()): CPU, 2 threads, the tree on PYTHONPATH"""
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
             DISTRULE_DIR=INP + "/build", TMP=HERE + "/tmp", TEMP=HERE + "/tmp")
    e["PYTHONPATH"] = ";".join(os.path.normpath(p) for p in (READ_TREE + "/stack", READ_TREE + "/taniteval", INP + "/build"))
    e[CHILD] = "1"
    return e


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ the swap (runs in the child)
MODE = {"kind": "readout", "R": None}                       # kind: readout | identity
ST = {"pending": None, "cap": [], "bad": []}
ROWS = {k: [] for k in ("ci", "t0", "dv", "own_v")}
HREC = {"h": [], "dv_hat": []}


def readout_dv(h, R):
    """r(h) = ((h - mu) / sd) . w + b in float64, -> float32 [B, 1] (the shape and dtype of along_head's output)"""
    import torch
    mu, sd, w = (torch.as_tensor(R[k], dtype=torch.float64) for k in ("mu", "sd", "w"))
    return (((h.double() - mu) / sd) @ w + float(R["b"])).float().reshape(-1, 1)


def after_rebase(states, t_news, dvs):
    ST["pending"] = [(int(st.ci), int(t), float(dv), float(st.d["v"][int(t)])) for st, t, dv in zip(states, t_news, dvs)]


def patch_model(mod):
    cls = getattr(mod, "V8FMini", None)
    if cls is None or getattr(cls, "_rw_patched", False):
        return
    import torch
    o_infer = cls.forward_infer

    def shift(self, h):
        hf = h.float()
        dv = self.along_head(hf) if MODE["kind"] == "identity" else readout_dv(hf, MODE["R"])      # THE swap point: [B, 1]
        if ST["pending"] is not None:
            ST["cap"].append((hf.detach().cpu().numpy().copy(), dv.detach().reshape(-1).cpu().numpy().astype(np.float64)))
        t60 = torch.arange(1, mod.N60 + 1, device=h.device, dtype=torch.float32) * (mod.DT / 2.0)
        x = dv * t60[None]
        return torch.stack([x, torch.zeros_like(x)], -1)

    def infer(self, batch):
        ST["cap"] = []
        out = o_infer(self, batch)
        if ST["pending"] is None:
            return out
        p, ST["pending"] = ST["pending"], None
        n = len(p)
        if len(ST["cap"]) != 1 or ST["cap"][0][1].size != n:
            ST["bad"].append((len(ST["cap"]), n))
            return out
        h, dvh = ST["cap"][0]
        for i, (c, t, d, ov) in enumerate(p):
            ROWS["ci"].append(c), ROWS["t0"].append(t), ROWS["dv"].append(d), ROWS["own_v"].append(ov)
        HREC["h"].append(h.astype(np.float32)), HREC["dv_hat"].append(dvh)
        return out
    cls._along_shift, cls.forward_infer, cls._rw_patched = shift, infer, True


def install(patch_):
    import importlib.abc

    class F(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if not name.endswith("v8f_mini"):
                return None
            for f in sys.meta_path:
                if f is self or not hasattr(f, "find_spec"):
                    continue
                spec = f.find_spec(name, path, target)
                if spec is not None and spec.loader is not None:
                    o = spec.loader.exec_module
                    spec.loader.exec_module = lambda m, _o=o: (_o(m), patch_(m))[0]
                    return spec
            return None
    sys.meta_path.insert(0, F())


def patch(mod):
    if getattr(mod, "__name__", "").endswith("v8f_mini"):
        patch_model(mod)


def fresh_pending(states):
    """the rows of the first model call of a fresh rollout: (clip index, t0, dv = own_v - logged_v, own_v).  At tick 0 the executed state IS the logged state (WindowState copies the logged rows <= t0), so
    own_v == logged_v and dv == 0.0 exactly; both are read from the state's own arrays and written as recorded (the prereg: not assumed zero)."""
    return [(int(st.ci), int(st.t0), float(st.d["v"][int(st.j)]) - float(st.d["v"][int(st.t0)]), float(st.d["v"][int(st.j)])) for st in states]


def wrap_rollout(T):
    """T = the pinned tool module.  Every call of T.rollout arms the record (ST['pending']); the very next forward_infer call consumes it.  The floor rollout calls model.prior, never forward_infer, so its arming is never consumed
    (and is overwritten by the next rollout's)."""
    o = T.rollout

    def rollout(planner, states, *a, **k):
        ST["pending"] = fresh_pending(states)
        return o(planner, states, *a, **k)
    T.rollout = rollout


def hook_load_pinned(M):
    """M = the build module: after W.load_pinned(tree) returns the tool, wrap its rollout"""
    W = M.W
    o = W.load_pinned

    def load_pinned(tree):
        T, path = o(tree)
        wrap_rollout(T)
        return T, path
    W.load_pinned = load_pinned


def save_first_call(path):
    if HREC["h"]:
        np.savez(path + ".tmp.npz", ci=np.asarray(ROWS["ci"], np.int64), t0=np.asarray(ROWS["t0"], np.int64), dv=np.asarray(ROWS["dv"], np.float64), own_v=np.asarray(ROWS["own_v"], np.float64),
                 h=np.concatenate(HREC["h"]), dv_hat=np.concatenate(HREC["dv_hat"]), n_bad=len(ST["bad"]), mode=np.asarray(MODE["kind"]))
        os.replace(path + ".tmp.npz", path)


def child(argv_txt, out, age, mode, readout, rec, smoke):
    """runs INSIDE the env of env(): the swap installed, then the aged replay code path (dump + record) or the plain main (fresh)"""
    global np
    import numpy as np
    MODE["kind"] = mode
    if mode == "readout":
        z = np.load(readout)
        MODE["R"] = {k: np.asarray(z[k], np.float64) for k in ("mu", "sd", "w")} | {"b": float(z["b"])}
    fc = out + "/rw_first_call.npz"
    if age == "aged":
        src = open(NR + "/offset_replay.py", encoding="utf-8").read()
        tail = "M.PrerollRun.rebase = rebase\n"
        hook = "    save()\n    print(f\"OFFSET-REPLAY recorded"
        assert src.count(tail) == 1 and src.count(hook) == 1
        src = src.replace(hook, "    _after_rebase(states, t_news, REC['dv'][-len(states):])\n" + hook)
        src = src.replace(tail, tail + "for _n, _m in list(sys.modules.items()):\n    _patch(_m)\n_install(_patch)\n")
        sys.argv = ["offset_replay.py", argv_txt, out, rec] + (["--max-windows", str(smoke)] if smoke else [])
        rc = 1
        try:
            exec(compile(src, NR + "/offset_replay.py", "exec"), {"__name__": "__main__", "__file__": NR + "/offset_replay.py", "_after_rebase": after_rebase, "_patch": patch, "_install": install})
        except SystemExit as e:
            rc = int(e.code or 0)
        save_first_call(fc)
        print("RW-ROLL aged rc", rc, "first-call rows", len(ROWS["ci"]), "bad", ST["bad"][:3], flush=True)
        return rc or (1 if ST["bad"] or not ROWS["ci"] else 0)
    import importlib.util
    lines = read_argv_file(argv_txt)
    build, args = lines[1], lines[2:]
    if smoke:                                                  # a grid of the first `smoke` clips, written into the run folder
        gi = args.index("--eval-grid") + 1
        g = json.load(open(args[gi], encoding="utf-8"))
        keep = g["order"][:smoke]
        small = dict(g, order=keep, windows={c: g["windows"][c] for c in keep})
        small["n_windows"] = sum(len(v) for v in small["windows"].values())
        args[gi] = out + "/grid_smoke.json"
        json.dump(small, open(args[gi], "w", encoding="utf-8"))
    install(patch)
    spec = importlib.util.spec_from_file_location("rzg_build", build)
    M = importlib.util.module_from_spec(spec)
    sys.modules["rzg_build"] = M
    spec.loader.exec_module(M)
    hook_load_pinned(M)
    for _n, _m in list(sys.modules.items()):
        patch(_m)
    rc = M.main(args)
    save_first_call(fc)
    print("RW-ROLL fresh rc", rc, "first-call rows", len(ROWS["ci"]), "bad", ST["bad"][:3], flush=True)
    return int(rc or 0) or (1 if ST["bad"] or not ROWS["ci"] else 0)


# ------------------------------------------------------------------------------------------------ the driver
def out_dir_of(age, k, out_root):
    return f"{out_root}/{run_key(KIND, age, k)}"


def run(k, age, identity=False, smoke=0, out_root=OUT_T1, readout=None, rec_dir=REPLAY):
    """render, check, write argv.txt and the sidecar, spawn the child, check the dump (and the record), write T1_DONE (never for a smoke or an identity run)"""
    recording = age == "fresh_train"                      # the fit rows: BS's own head, recording only; T1_DONE is written (skip-done)
    if recording and not identity:
        raise SystemExit("REFUSED: the fresh_train form is a recording of BS's own along_head: it needs --identity")
    readout = readout or f"{HERE}/out/readout_s{k}.npz"
    if not identity and not os.path.isfile(readout):
        raise SystemExit(f"REFUSED: the readout file is missing {readout}")
    a = rw_argv(age, k, out_root=out_root)
    d, v = diff_tokens(a, bs_argv(age, k))
    if v:
        raise SystemExit("REFUSED: argv violates the RH argv rule: " + "; ".join(v))
    out = out_dir_of(age, k, out_root)
    if os.path.isfile(out + "/T1_DONE") and not smoke and (recording or not identity):
        print("skip (done)", out)
        return 0
    os.makedirs(out + "/ticks", exist_ok=True)
    os.makedirs(HERE + "/tmp", exist_ok=True)
    os.makedirs(rec_dir, exist_ok=True)
    open(out + "/argv.txt", "w", encoding="utf-8").write("\n".join(a) + "\n")
    mode = "identity" if identity else "readout"
    json.dump({"mode": mode, "readout_file": None if identity else readout, "readout_sha256": None if identity else sha256_file(readout), "seed": k, "age": age, "smoke_clips": smoke},
              open(out + "/RW_READOUT.json", "w", encoding="utf-8"), indent=1)
    rec = f"{rec_dir}/REC_RW_s{k}.npz" if not (smoke or identity) else f"{out}/REC_smoke.npz"
    cmd = [PY, "-X", "utf8", os.path.abspath(__file__), "--child", out + "/argv.txt", out, age, mode, readout or "-", rec, str(smoke)]
    with open(out + "/t1.log", "a", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, env=env(), stdout=lf, stderr=subprocess.STDOUT, encoding="utf-8", stdin=subprocess.DEVNULL, cwd=NR).returncode
    import glob
    nd = len(glob.glob(f"{out}/dump_*/ep*.npz"))
    want = smoke or N_EP
    print(f"RW_s{k} {age} {mode} rc {rc} dump_files {nd} (want {want})")
    if rc != 0 or nd != want:
        raise SystemExit(f"ROLLOUT FAILED rc {rc} dump_files {nd} expected {want}")
    if not smoke:
        import numpy as np
        want_rows = N_WIN_AGED if age == "aged" else N_WIN_FRESH
        n = [len(np.load(out + "/rw_first_call.npz")["ci"])] + ([len(np.load(rec)["ci"])] if age == "aged" else [])
        assert age != "fresh_train" or want_rows == json.load(open(GRID_FRESH_TRAIN, encoding="utf-8"))["n_windows"]
        if any(x != want_rows for x in n):
            raise SystemExit(f"ROLLOUT FAILED: record rows {n} (want {want_rows} each)")
    if not smoke and (recording or not identity):
        open(out + "/T1_DONE", "w").write("ok\n")
    return 0


def main():
    a = sys.argv[1:]
    if a[:1] == ["--child"]:
        return child(a[1], a[2], a[3], a[4], a[5], a[6], int(a[7]))
    if a[:1] == ["--diff"]:
        res = verify()
        ok = all(v["PASS"] for v in res.values())
        json.dump({"note": "RH argv (rendered) vs BS's argv.txt on disk; allowed: --tag and the four out / log path flags", "all_pass": ok, "rollouts": res}, open(HERE + "/RW_ARGV_DIFF.json", "w", encoding="utf-8"), indent=1)
        print("all_pass", ok, "n", len(res))
        return 0 if ok else 1
    if a[:1] == ["--dry"]:
        for k, age in ([(int(a[1].split("_s")[1]), a[2])] if len(a) >= 3 else [(k, g) for k in (0, 1) for g in ("aged", "fresh")]):
            print(f"## RW_s{k} {age}\n" + " ".join(rw_argv(age, k)))
        return 0
    if len(a) >= 2 and a[0] in ("RW_s0", "RW_s1") and a[1] in FORM:
        sm = int(a[a.index("--smoke") + 1]) if "--smoke" in a else 0
        orr = a[a.index("--out-root") + 1] if "--out-root" in a else OUT_T1
        ro = a[a.index("--readout") + 1] if "--readout" in a else None
        return run(int(a[0][-1]), a[1], "--identity" in a, sm, orr, ro)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
