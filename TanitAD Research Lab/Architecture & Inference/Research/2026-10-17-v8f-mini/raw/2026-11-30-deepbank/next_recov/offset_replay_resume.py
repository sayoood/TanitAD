"""offset_replay_resume.py ARGV_TXT OUT_DIR RECORD_NPZ [--max-windows N] [--stop-after-batches K] [--key] -- offset_replay.py (unchanged, run from its own source) that KEEPS the batches a stopped run finished.

Why: 2026-12-13, six replays in a row were stopped by the memory guard while other sessions' jobs took 3 GB for seconds; each stop threw away every finished batch.
What it adds, and nothing else:
  1. the rows already in RECORD_NPZ are loaded (whole batches of 32 windows only; the same argv file and checkpoint, else REFUSED);
  2. the runner's window list starts after them. The runner forms batches as wins[b0:b0+32] and builds a fresh planner and fresh window states per batch (v8f_t1_eval.py cmd_run),
     so every remaining batch holds the same 32 windows as in an uninterrupted run. The dropped windows must equal the loaded rows (clip index, step), in order, else REFUSED.
  3. --key: through dvkey.py's source (PREREG_DVKEY), whose keyed rows are kept in RECORD_NPZ_part_key.npz after every batch.
--stop-after-batches K ends the process (rc 75) after K new batches: the test's stand-in for a guard kill. The OUT_DIR dump holds only the windows of the last run and is never read (deleted by the driver)."""
import json
import os
import sys

import numpy as np

HERE = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
BATCH = 32
REC_KEYS = ("ci", "t0", "own", "logged", "gt", "dpos", "dpsi_deg", "dv")


def pop_flag(name, value=False):
    if name not in sys.argv:
        return None if value else False
    i = sys.argv.index(name)
    v = sys.argv[i + 1] if value else True
    del sys.argv[i:i + (2 if value else 1)]
    return v


def load_rows(record, argv_txt, key_part=None):
    """-> (rows {key: list}, key rows or None, n): the finished whole batches of an earlier run of the SAME argv and checkpoint; n = 0 when there is none."""
    if not os.path.isfile(record):
        return None, None, 0
    ck = [ln.strip() for ln in open(argv_txt, encoding="utf-8") if ln.strip()]
    ck = ck[ck.index("--ckpt") + 1]
    with np.load(record, allow_pickle=False) as z:
        if str(z["argv_txt"]) != argv_txt or str(z["ckpt"]) != ck:
            raise SystemExit(f"REFUSED: {record} was written from {z['argv_txt']} / {z['ckpt']}, not from {argv_txt} / {ck}")
        rows = {k: list(z[k]) for k in REC_KEYS}
    n = len(rows["ci"])
    if any(len(v) != n for v in rows.values()):
        raise SystemExit(f"REFUSED: {record} has columns of different length")
    kr = None
    if key_part is not None:
        if not os.path.isfile(key_part):
            return None, None, 0
        with np.load(key_part, allow_pickle=False) as z:
            kr = {k: (list(z[k]) if z[k].ndim else z[k].item()) for k in z.files}
        n = min(n, len(kr["k_ci"]))
    n -= n % BATCH
    rows = {k: v[:n] for k, v in rows.items()}
    if kr is not None:
        nb = n // BATCH
        if n and (kr["n_bad"] or len(kr["calls_after_batch"]) < nb):
            raise SystemExit(f"REFUSED: {key_part} holds bad or uncounted batches")
        kr = {k: (v[:n] if k.startswith("k_") else v) for k, v in kr.items()}
        kr["calls_after_batch"] = kr["calls_after_batch"][:nb]
    return (rows, kr, n) if n else (None, None, 0)


def skip_windows(D, rows, n, say=print):
    """wrap D.eval_grid_windows: the list without its first n windows, which must be exactly the loaded rows"""
    orig = D.eval_grid_windows

    def wrapped(grid_json, J):
        wins = orig(grid_json, J)
        done = [(int(c), int(t)) for c, t in zip(rows["ci"], rows["t0"])] if n else []
        if [(int(w[0]), int(w[1])) for w in wins[:n]] != done:
            raise SystemExit("REFUSED: the windows of the record are not the first windows of the grid")
        if n >= len(wins):
            raise SystemExit("REFUSED: nothing left to replay (the record is complete)")
        say(f"OFFSET-REPLAY-RESUME keeps {n} windows, runs {len(wins) - n} of {len(wins)}", flush=True)
        return wins[n:]
    D.eval_grid_windows = wrapped


def on_import(suffix, fn):
    """call fn(module) for the loaded modules whose name ends with suffix and for any imported later"""
    import importlib.abc
    for name, mod in list(sys.modules.items()):
        if name.endswith(suffix):
            fn(mod)

    class F(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if not name.endswith(suffix):
                return None
            for f in sys.meta_path:
                if f is self or not hasattr(f, "find_spec"):
                    continue
                spec = f.find_spec(name, path, target)
                if spec is not None and spec.loader is not None:
                    o = spec.loader.exec_module
                    spec.loader.exec_module = lambda m, _o=o: (_o(m), fn(m))[0]
                    return spec
            return None
    sys.meta_path.insert(0, F())


def once(src, old, new):
    if src.count(old) != 1:
        raise SystemExit(f"REFUSED: {src.count(old)} places for {old[:50]!r} in the replay source, expected 1")
    return src.replace(old, new)


def main():
    stop = int(pop_flag("--stop-after-batches", True) or 0)
    key = pop_flag("--key")
    argv_txt, _out, record = sys.argv[1:4]
    lines = [ln.strip() for ln in open(argv_txt, encoding="utf-8") if ln.strip()]
    if "--batch" in lines:
        raise SystemExit("REFUSED: the argv sets --batch; this tool assumes the runner's default of 32")
    part = record.replace(".npz", "_part_key.npz") if key else None
    rows, kr, n = load_rows(record, argv_txt, part)
    ses = {"new": 0}

    def after_save():                                   # the record on disk holds this batch
        ses["new"] += 1
        if stop and ses["new"] >= stop and not key:
            print("OFFSET-REPLAY-RESUME stop requested", flush=True)
            os._exit(75)

    def install():
        seen = set()

        def fn(mod):
            if id(mod) not in seen and hasattr(mod, "eval_grid_windows"):
                seen.add(id(mod))
                skip_windows(mod, rows, n)
        on_import("v8f_mini_data", fn)
    REPLAY = HERE + "/offset_replay.py"
    rsrc = open(REPLAY, encoding="utf-8").read()
    rsrc = once(rsrc, "orig_rebase = M.PrerollRun.rebase\n", "orig_rebase = M.PrerollRun.rebase\n_seed(REC)\n_install_skip()\n")
    rsrc = once(rsrc, "    save()\n    print(f\"OFFSET-REPLAY recorded {len(REC['ci'])} windows\", flush=True)\n", "    save()\n    print(f\"OFFSET-REPLAY recorded {len(REC['ci'])} windows\", flush=True)\n    _after_save()\n")

    def seed(REC):
        for k in REC:
            if n:
                REC[k].extend(rows[k])
    g = {"__name__": "__main__", "_seed": seed, "_install_skip": install, "_after_save": after_save}
    if not key:
        g["__file__"] = REPLAY
        exec(compile(rsrc, REPLAY, "exec"), g)
        return
    # ---- the keyed replay: dvkey.py's own source, reading the edited replay source above
    KEYED = HERE + "/dvkey/dvkey.py"
    ksrc = open(KEYED, encoding="utf-8").read()
    ksrc = once(ksrc, 'src = open(HERE + "/offset_replay.py", encoding="utf-8").read()\n', "src = _replay_source\n")
    ksrc = once(ksrc, 'ST = {"pending": None, "calls": 0, "keyed_calls": 0, "bad": []}\n', 'ST = {"pending": None, "calls": 0, "keyed_calls": 0, "bad": []}\n_seed_key(KEY, ST)\n')
    ksrc = once(ksrc, '                ST["keyed_calls"] += 1\n', '                ST["keyed_calls"] += 1\n                _after_key(KEY, ST)\n')
    ksrc = once(ksrc, '"_install": install}', '"_install": install, "_seed": _seed, "_install_skip": _install_skip, "_after_save": _after_save}')
    cab = []

    def seed_key(KEY, ST):
        if n:
            for k in KEY:
                KEY[k].extend(kr[k])
            cab.extend(int(c) for c in kr["calls_after_batch"])
            ST["keyed_calls"] = n // BATCH

    def after_key(KEY, ST):                             # the rows of this batch's key call, kept at once (the key call follows the record's save)
        cab.append(int(ST["calls"]))
        tmp = part + ".tmp.npz"
        np.savez(tmp, n_bad=len(ST["bad"]), calls_after_batch=np.asarray(cab, np.int64), **{k: np.asarray(v, np.float64) for k, v in KEY.items()})
        os.replace(tmp, part)
        if stop and ses["new"] >= stop:
            print("OFFSET-REPLAY-RESUME stop requested", flush=True)
            os._exit(75)
    g.update({"__file__": KEYED, "_replay_source": rsrc, "_seed_key": seed_key, "_after_key": after_key})
    exec(compile(ksrc, KEYED, "exec"), g)


if __name__ == "__main__":
    main()
