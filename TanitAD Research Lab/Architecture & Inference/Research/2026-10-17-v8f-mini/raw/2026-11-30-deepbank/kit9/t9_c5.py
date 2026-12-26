"""t9_c5.py -- the C5 reachability control of the T9 arms, per bank tick (PREREG_DOSE, Controls C5, as PREREG_SPEEDDB: "speed_v1 labels replaced > 0 rows at each of ticks 1, 2 and 3").
Pattern of kit3/db_kreach.py: the trainer's own ``--selfcheck-only`` runs IN-PROCESS on the arm's argv.json with a recorder around ``DG.DaggerSwap.apply`` that reads each call's picked bank records
(``self.last['record_idx']``), their tick (``bank.a['tick']``) and whether the record carries a speed_v1 label (``bank.rl['slot'] >= 0``: exactly the rows ``swap_rows`` installs as ``gt`` / ``s_h``).
Two buckets: ``selfcheck`` = the applies the trainer's own selfcheck makes; ``probe`` = PROBE_STEPS further applies at p = 1.0 on the last batch the selfcheck passed (same real code path, distinct
step seeds), so each tick is drawn thousands of times, not a few dozen. Consistency: the per-tick replaced counts add up to the swap's own ``n_label_replaced`` counter, call by call (summed).
Writes <out_dir>/c5_t9.json next to the trainer's selfcheck.json; dscale10k_check_t9.py (C-T9-PINS) recomputes the verdict from the counts and binds the record to the selfcheck by sha256.
usage: t9_c5.py <argv.json> <out_dir> <result.json> --arm T9_sK [--probe-steps N] [--max-clips N]       env RH_TREE = the code tree (default C:/Users/Admin/deepbank/tree_recov)
Pure functions (replaced_by_tick, merge_counts, verdict) are unit-tested in test_t9_gate.py; the real run happens under the GPU lock after the PI go (t9_gpu_smoke.py wraps this file)."""
import hashlib
import json
import os
import sys
import traceback

TICKS = (1, 2, 3)
PROBE_STEPS = 200
PROBE_STEP0 = 1_000_000      # step seeds far from any training step


def replaced_by_tick(record_idx, ticks, slot):
    """(draws, replaced): {tick: n} over the picked records. ``record_idx`` = indices into the bank records (-1 = no record, skipped), ``ticks`` = the bank's tick array, ``slot`` = ``bank.rl['slot']``
    (>= 0 = the record carries a speed_v1 label). Pure."""
    draws, rep = {}, {}
    for i in record_idx:
        i = int(i)
        if i < 0:
            continue
        t = int(ticks[i])
        draws[t] = draws.get(t, 0) + 1
        if int(slot[i]) >= 0:
            rep[t] = rep.get(t, 0) + 1
    return draws, rep


def merge_counts(*ds):
    out = {}
    for d in ds:
        for k, v in d.items():
            out[int(k)] = out.get(int(k), 0) + int(v)
    return out


def verdict(replaced, sum_n_label_replaced, selfcheck_ok, probe_steps):
    """The C5 verdict (the checker recomputes the same rule): replaced > 0 at each of ticks 1, 2, 3 in the probe; the per-tick sums equal the swap's own counter; the selfcheck passed."""
    per_tick = all(int(replaced.get(t, 0)) > 0 for t in TICKS)
    return bool(per_tick and selfcheck_ok and probe_steps > 0 and sum(int(v) for v in replaced.values()) > 0)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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
    TREE = os.environ.get("RH_TREE", "C:/Users/Admin/deepbank/tree_recov")
    for p in (TREE + "/stack", TREE + "/stack/scripts", TREE):
        if p not in sys.path:
            sys.path.insert(0, p)
    argv_p, out_dir, res_p = sys.argv[1], sys.argv[2], sys.argv[3]
    arm = sys.argv[sys.argv.index("--arm") + 1]
    steps = int(sys.argv[sys.argv.index("--probe-steps") + 1]) if "--probe-steps" in sys.argv else PROBE_STEPS
    mc = int(sys.argv[sys.argv.index("--max-clips") + 1]) if "--max-clips" in sys.argv else 0
    argv = [str(t) for t in json.load(open(argv_p))["argv"] if t != "--fit-join"]
    argv = _setf(argv, "--out", [out_dir])
    if mc:
        argv = _setf(argv, "--max-clips", [str(mc)])
    argv += ["--selfcheck-only"]
    os.makedirs(out_dir, exist_ok=True)
    import v8f_mini_train as T
    from tanitad.data import v8f_dagger as DG

    st = {"bucket": "selfcheck", "swap": None, "batch": None, "step": None,
          "draws": {"selfcheck": {}, "probe": {}}, "replaced": {"selfcheck": {}, "probe": {}}, "n_label_replaced": {"selfcheck": 0, "probe": 0}, "n_apply": {"selfcheck": 0, "probe": 0}}
    _orig_apply = DG.DaggerSwap.apply

    def _rec_apply(self, batch, step, *, p=None):
        out = _orig_apply(self, batch, step, p=p)
        b = st["bucket"]
        st["n_apply"][b] += 1
        last = self.last or {}
        idx = last.get("record_idx")
        if idx is not None and getattr(self.bank, "rl", None) is not None:
            d, r = replaced_by_tick(idx, self.bank.a["tick"], self.bank.rl["slot"])
            st["draws"][b] = merge_counts(st["draws"][b], d)
            st["replaced"][b] = merge_counts(st["replaced"][b], r)
        st["n_label_replaced"][b] += int(last.get("n_label_replaced", 0))
        if b == "selfcheck" and int(last.get("n_selected", 0)) > 0:                       # the last batch the selfcheck swapped rows of: the probe's input
            st["swap"], st["batch"], st["step"] = self, batch, step
        return out
    DG.DaggerSwap.apply = _rec_apply
    res = {"schema": "t9-c5-v1", "arm": arm, "argv": argv_p, "argv_sha256": _sha(argv_p), "out": out_dir, "tree": TREE, "mode": "real"}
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
    sc = os.path.join(out_dir, "selfcheck.json")
    sc_ok = False
    res["selfcheck_sha256"] = None
    if os.path.isfile(sc):
        s = json.load(open(sc))
        res["selfcheck_sha256"] = _sha(sc)
        sc_ok = res["rc"] == 0 and not res["refused"] and bool((s.get("dagger_probe") or {}).get("pass"))
    res["selfcheck_ok"] = sc_ok
    # the probe: more applies at p = 1.0 on the batch the selfcheck passed, same real code path
    probe = {"steps": 0, "p": 1.0, "error": None}
    swap = st["swap"]
    if swap is not None and st["batch"] is not None and sc_ok:
        st["bucket"] = "probe"
        try:
            for i in range(steps):
                swap.apply(st["batch"], PROBE_STEP0 + i, p=1.0)
                probe["steps"] += 1
        except BaseException as e:  # noqa: BLE001
            probe["error"] = (type(e).__name__ + ": " + str(e))[:300]
        finally:
            st["bucket"] = "selfcheck"
        bank = swap.bank
        res["label"] = bank.label_kind
        tk, slot, okx = bank.a["tick"], bank.rl["slot"], bank._ok_idx
        res["bank_by_tick"] = {str(t): {"ok_records": int((tk[okx] == t).sum()), "ok_labelled": int((slot[okx][tk[okx] == t] >= 0).sum())} for t in TICKS}
    else:
        res["label"] = None
    DG.DaggerSwap.apply = _orig_apply
    probe["draws_by_tick"] = {str(k): v for k, v in sorted(st["draws"]["probe"].items())}
    probe["replaced_by_tick"] = {str(k): v for k, v in sorted(st["replaced"]["probe"].items())}
    probe["n_apply"] = st["n_apply"]["probe"]
    res["probe"] = probe
    res["selfcheck_applies"] = {"n_apply": st["n_apply"]["selfcheck"], "draws_by_tick": {str(k): v for k, v in sorted(st["draws"]["selfcheck"].items())},
                                "replaced_by_tick": {str(k): v for k, v in sorted(st["replaced"]["selfcheck"].items())}}
    tot_rep = merge_counts(st["replaced"]["selfcheck"], st["replaced"]["probe"])
    res["consistency"] = {"sum_replaced_by_tick": sum(tot_rep.values()), "sum_n_label_replaced": st["n_label_replaced"]["selfcheck"] + st["n_label_replaced"]["probe"]}
    res["pass"] = bool(verdict(st["replaced"]["probe"], res["consistency"]["sum_n_label_replaced"], sc_ok, probe["steps"])
                       and res["consistency"]["sum_replaced_by_tick"] == res["consistency"]["sum_n_label_replaced"] and probe["error"] is None)
    json.dump(res, open(os.path.join(out_dir, "c5_t9.json"), "w"), indent=1)
    json.dump(res, open(res_p, "w"), indent=1)
    print("T9-C5", json.dumps({k: v for k, v in res.items() if k in ("arm", "label", "rc", "selfcheck_ok", "pass", "consistency")}), "probe replaced", probe["replaced_by_tick"])
    return 0 if res["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
