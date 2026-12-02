"""db_kreach.py - DEEPBANK k-reach control (PREREG_V8F_DEEPBANK section 4). Runs the trainer's own ``--selfcheck-only`` IN-PROCESS on an arm argv.json, with a recorder around
``DG.DaggerSwap.apply`` that counts, per bank tick, the records drawn into swapped batches.

usage: db_kreach.py <argv.json> <out_dir> <result.json> --mode count|only3|drop3 [--max-clips N]
  count : bank unchanged.   PASS = selfcheck passed AND drawn tick-3 > 0.
  only3 : every non-tick-3 record marked not-OK in THIS PROCESS (the bank files are never written). PASS = selfcheck passed AND drawn > 0 AND every drawn row is tick 3.
  drop3 : tick-3 records marked not-OK (control and red arm). PASS = drawn tick-3 == 0 AND kreach_verdict(counts) == FAIL.
Env DB_KREACH_TREE = the code tree (default C:/Users/Admin/lever3/tree_cdb). The trainer's selfcheck.json lands in <out_dir>; <result.json> is the driver's record."""
import json
import os
import sys
import traceback

CUT_CODE = 3          # v8f_dagger.END_EDGE: a cut code that is not OK (0)
TICK_K = 3


def count_ticks(record_idx, ticks):
    """{tick: n drawn}. record_idx = indices into the bank records (-1 = no record, skipped); ticks = the bank's tick array. Pure."""
    out = {}
    for i in record_idx:
        i = int(i)
        if i < 0:
            continue
        t = int(ticks[i])
        out[t] = out.get(t, 0) + 1
    return out


def mask_reason(reason, tick, mode):
    """A COPY of the reason array with records cut per mode (count = unchanged copy, only3 = tick != 3 cut, drop3 = tick == 3 cut). Never mutates the input."""
    import numpy as np
    r = np.array(reason, copy=True)
    t = np.asarray(tick)
    if mode == "only3":
        r[t != TICK_K] = CUT_CODE
    elif mode == "drop3":
        r[t == TICK_K] = CUT_CODE
    elif mode != "count":
        raise ValueError("unknown mode %r" % (mode,))
    return r


def kreach_verdict(counts):
    """The ONE verdict function: PASS iff tick-3 rows were drawn."""
    return "PASS" if counts.get(TICK_K, 0) > 0 else "FAIL"


def mode_pass(mode, counts, selfcheck_ok):
    v = kreach_verdict(counts)
    n3 = counts.get(TICK_K, 0)
    if mode == "count":
        return bool(selfcheck_ok and v == "PASS")
    if mode == "only3":
        return bool(selfcheck_ok and v == "PASS" and sum(counts.values()) == n3 and n3 > 0)
    if mode == "drop3":
        return bool(n3 == 0 and v == "FAIL")
    raise ValueError(mode)


def _setf(t, f, vals):
    t = list(t)
    if f not in t:
        return t + [f] + list(vals)
    i = t.index(f)
    j = i + 1
    while j < len(t) and not (t[j].startswith("--") and len(t[j]) > 2):
        j += 1
    return t[:i + 1] + list(vals) + t[j:]


def main():
    TREE = os.environ.get("DB_KREACH_TREE", "C:/Users/Admin/lever3/tree_cdb")
    for p in (TREE + "/stack", TREE + "/stack/scripts", TREE):
        if p not in sys.path:
            sys.path.insert(0, p)
    argv_p, out_dir, res_p = sys.argv[1], sys.argv[2], sys.argv[3]
    mode = sys.argv[sys.argv.index("--mode") + 1]
    if mode not in ("count", "only3", "drop3"):
        raise SystemExit("bad --mode %r" % (mode,))
    mc = int(sys.argv[sys.argv.index("--max-clips") + 1]) if "--max-clips" in sys.argv else 0
    argv = [str(t) for t in json.load(open(argv_p))["argv"] if t != "--fit-join"]
    argv = _setf(argv, "--out", [out_dir])
    if mc:
        argv = _setf(argv, "--max-clips", [str(mc)])
    argv += ["--selfcheck-only"]
    os.makedirs(out_dir, exist_ok=True)
    import v8f_mini_train as T
    from tanitad.data import v8f_dagger as DG

    rec = {"counts": {}, "n_apply": 0, "n_apply_with_draw": 0, "seen_bank_ticks": {}}
    _orig_apply, _orig_init = DG.DaggerSwap.apply, DG.DaggerBank.__init__

    def _rec_apply(self, batch, step, *, p=None):
        out = _orig_apply(self, batch, step, p=p)
        rec["n_apply"] += 1
        idx = (self.last or {}).get("record_idx")
        if idx is not None:
            rec["n_apply_with_draw"] += 1
            for k, v in count_ticks(idx, self.bank.a["tick"]).items():
                rec["counts"][k] = rec["counts"].get(k, 0) + v
        return out

    def _masked_init(self, arrays, header, **kw):
        import numpy as np
        a = dict(arrays)                                   # shallow: only 'reason' is replaced, by a copy; nothing is written anywhere
        tk = np.asarray(a["tick"])
        for t in np.unique(tk).tolist():
            rec["seen_bank_ticks"][int(t)] = int((tk == t).sum())
        a["reason"] = mask_reason(a["reason"], tk, mode)
        _orig_init(self, a, header, **kw)
    DG.DaggerSwap.apply = _rec_apply
    if mode != "count":
        DG.DaggerBank.__init__ = _masked_init
    res = {"mode": mode, "argv": argv_p, "out": out_dir}
    try:
        rc = T.main(argv)
        res["rc"] = 0 if rc in (None, 0) else int(rc)
        res["refused"] = False
    except SystemExit as e:
        res["rc"] = e.code if isinstance(e.code, int) else 1
        res["refused"] = res["rc"] != 0
        res["message"] = str(e.code)[:600]
    except BaseException as e:  # noqa: BLE001
        res["rc"] = 1
        res["refused"] = True
        res["message"] = (type(e).__name__ + ": " + str(e))[:600]
        res["traceback_tail"] = traceback.format_exc()[-600:]
    finally:
        DG.DaggerSwap.apply, DG.DaggerBank.__init__ = _orig_apply, _orig_init
    sc = os.path.join(out_dir, "selfcheck.json")
    res["selfcheck"] = sc if os.path.isfile(sc) else None
    sc_ok = False
    if res["selfcheck"]:
        s = json.load(open(sc))
        res["dagger_probe_pass"] = (s.get("dagger_probe") or {}).get("pass")
        sc_ok = res["rc"] == 0 and not res["refused"] and bool(res["dagger_probe_pass"])
    res["selfcheck_ok"] = sc_ok
    res["counts_by_tick"] = {str(k): v for k, v in sorted(rec["counts"].items())}
    res["bank_ticks_seen"] = rec["seen_bank_ticks"]
    res["n_apply_calls"] = rec["n_apply"]
    res["n_apply_with_draw"] = rec["n_apply_with_draw"]
    res["verdict"] = kreach_verdict(rec["counts"])
    res["mode_pass"] = mode_pass(mode, rec["counts"], sc_ok)
    json.dump(res, open(res_p, "w"), indent=1)
    print("DB-KREACH", json.dumps({k: v for k, v in res.items() if k != "traceback_tail"})[:700])
    return 0 if res["mode_pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
