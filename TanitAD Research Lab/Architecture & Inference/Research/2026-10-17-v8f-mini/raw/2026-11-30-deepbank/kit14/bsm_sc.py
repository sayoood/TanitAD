"""bsm_sc.py <argv.json> <out_dir> <result.json> --arm BSM_sK [--probe-steps N] [--max-clips N] -- the trainer's own `--selfcheck-only` IN-PROCESS on the arm's argv.json (tree RH_TREE, default tree_bsm), writing
<out_dir>/selfcheck.json (PREREG_L2_BSM R7 / C2) AND the per-tick label-reach record <out_dir>/c5_bsm.json (the kit9/t9_c5.py recorder around DG.DaggerSwap.apply: per bank tick, how many picked records carry a speed_v1
label; the selfcheck's own applies + PROBE_STEPS further applies at p = 1.0 on the last batch the selfcheck swapped). PASS = rc 0, not refused, the checker's bsm_selfcheck_problems (declared_vs_built PASS, along_head on /
along_zero_init, the along_head_probe numbers recomputed, G-HYG params, T9's label build) == [] AND the C5 verdict (replaced > 0 at each of ticks 1, 2, 3; per-tick sums == the swap's own n_label_replaced) AND the along_sup_probe (kit14/bsm_asup.py -> <out_dir>/asup_bsm.json: the term on the real argv's model, probe batch and swap, the head gradient from the term alone, the unreachable-parameter controls, the real-bank label check).
Writes <result.json> {rc, refused, message, selfcheck_ok, problems, pass, selfcheck_sha256, along_head_probe, c5_pass}. Run on the GPU under the shared lock by bsm_gpu_smoke.py (never here)."""
import hashlib, importlib.util, json, os, sys, traceback

KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, KIT14)                      # `python -I` drops the script folder: the sibling import below needs it
import bsm_asup as ASUP  # noqa: E402
TICKS = (1, 2, 3)
PROBE_STEPS = 200
PROBE_STEP0 = 1_000_000      # step seeds far from any training step


def replaced_by_tick(record_idx, ticks, slot):
    """(draws, replaced): {tick: n} over the picked records (-1 = no record, skipped); ``slot`` >= 0 = the record carries a speed_v1 label. Pure."""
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


def verdict(replaced, selfcheck_ok, probe_steps):
    """replaced > 0 at each of ticks 1, 2, 3 in the probe, the selfcheck passed, the probe ran (the checker recomputes the same rule from the counts)"""
    return bool(all(int(replaced.get(t, 0)) > 0 for t in TICKS) and selfcheck_ok and probe_steps > 0 and sum(int(v) for v in replaced.values()) > 0)


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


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
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    TREE = os.environ.get("RH_TREE", "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm")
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
    spec = importlib.util.spec_from_file_location("chk_bsm_sc", KIT14 + "/dscale10k_check_bsm.py")
    ck = importlib.util.module_from_spec(spec)
    sys.argv_saved, sys.argv = sys.argv, ["x"]
    sys.path.insert(0, "F:/TanitAD-scratch/rollhist/lever3/kit")
    spec.loader.exec_module(ck)
    import v8f_mini_train as T
    from tanitad.data import v8f_dagger as DG
    cap = {}
    _orig_ahp, _orig_dp = T.along_head_probe, T.dagger_probe

    def _cap_ahp(model, batch, cfg, *a_, **k_):          # the trainer's own probe call hands over the BUILT model and the real probe batch
        cap["model"], cap["batch"] = model, batch
        return _orig_ahp(model, batch, cfg, *a_, **k_)

    def _cap_dp(model, batch, cfg, dag, *a_, **k_):
        cap["dag"] = dag
        return _orig_dp(model, batch, cfg, dag, *a_, **k_)
    T.along_head_probe, T.dagger_probe = _cap_ahp, _cap_dp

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
    res = {"schema": "bsm-sc-v1", "arm": arm, "argv": argv_p, "argv_sha256": _sha(argv_p), "out": out_dir, "tree": TREE}
    c5 = {"schema": ck.BSM_C5_SCHEMA, "arm": arm, "argv": argv_p, "argv_sha256": res["argv_sha256"], "out": out_dir, "tree": TREE, "mode": "real"}
    try:
        rc = T.main(argv)
        res["rc"], res["refused"] = (0 if rc in (None, 0) else int(rc)), False
    except SystemExit as e:
        res["rc"] = e.code if isinstance(e.code, int) else 1
        res["refused"] = res["rc"] != 0
        res["message"] = str(e.code)[:600]
    except BaseException as e:  # noqa: BLE001
        res["rc"], res["refused"] = 1, True
        res["message"] = (type(e).__name__ + ": " + str(e))[:600]
        res["traceback_tail"] = traceback.format_exc()[-600:]
    scp = os.path.join(out_dir, "selfcheck.json")
    sc = json.load(open(scp)) if os.path.isfile(scp) else None
    res["selfcheck_sha256"] = _sha(scp) if sc else None
    res["problems"] = ck.bsm_selfcheck_problems(sc) if sc else ["no selfcheck.json written"]
    res["selfcheck_ok"] = res["rc"] == 0 and not res["refused"] and not res["problems"]
    res["along_head_probe"] = (sc or {}).get("along_head_probe")
    c5.update(rc=res["rc"], refused=res["refused"], selfcheck_sha256=res["selfcheck_sha256"], selfcheck_ok=res["selfcheck_ok"])
    probe = {"steps": 0, "p": 1.0, "error": None}
    swap = st["swap"]
    if swap is not None and st["batch"] is not None and res["selfcheck_ok"]:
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
        c5["label"] = bank.label_kind
        tk, slot, okx = bank.a["tick"], bank.rl["slot"], bank._ok_idx
        c5["bank_by_tick"] = {str(t): {"ok_records": int((tk[okx] == t).sum()), "ok_labelled": int((slot[okx][tk[okx] == t] >= 0).sum())} for t in TICKS}
    else:
        c5["label"] = None
    DG.DaggerSwap.apply = _orig_apply
    T.along_head_probe, T.dagger_probe = _orig_ahp, _orig_dp
    probe["draws_by_tick"] = {str(k): v for k, v in sorted(st["draws"]["probe"].items())}
    probe["replaced_by_tick"] = {str(k): v for k, v in sorted(st["replaced"]["probe"].items())}
    probe["n_apply"] = st["n_apply"]["probe"]
    c5["probe"] = probe
    c5["selfcheck_applies"] = {"n_apply": st["n_apply"]["selfcheck"], "draws_by_tick": {str(k): v for k, v in sorted(st["draws"]["selfcheck"].items())},
                               "replaced_by_tick": {str(k): v for k, v in sorted(st["replaced"]["selfcheck"].items())}}
    tot_rep = merge_counts(st["replaced"]["selfcheck"], st["replaced"]["probe"])
    c5["consistency"] = {"sum_replaced_by_tick": sum(tot_rep.values()), "sum_n_label_replaced": st["n_label_replaced"]["selfcheck"] + st["n_label_replaced"]["probe"]}
    c5["pass"] = bool(verdict(st["replaced"]["probe"], res["selfcheck_ok"], probe["steps"]) and c5["consistency"]["sum_replaced_by_tick"] == c5["consistency"]["sum_n_label_replaced"] and probe["error"] is None)
    json.dump(c5, open(os.path.join(out_dir, ck.BSM_C5_FILE), "w"), indent=1)
    asup_rec = {"schema": ck.BSM_ASUP_SCHEMA, "arm": arm, "argv": argv_p, "argv_sha256": res["argv_sha256"], "out": out_dir, "tree": TREE, "mode": "real", "selfcheck_sha256": res["selfcheck_sha256"]}
    try:
        aw, ak = float(argv[argv.index("--w-along-sup") + 1]), argv[argv.index("--along-sup-windows") + 1]
        asup_rec.update(w=aw, windows=ak)
        if not (res["selfcheck_ok"] and all(k in cap for k in ("model", "batch", "dag"))):
            raise RuntimeError(f"the probe inputs were not captured (selfcheck_ok {res['selfcheck_ok']}, captured {sorted(cap)})")
        pr_, lc_ = ASUP.along_sup_probe(T, __import__("torch"), cap["model"], cap["batch"], cap["dag"], aw, ak, steps=20)
        asup_rec["probe"], asup_rec["label_check"] = pr_, lc_
    except BaseException as e:  # noqa: BLE001
        asup_rec["error"] = (type(e).__name__ + ": " + str(e))[:400]
        asup_rec["traceback_tail"] = traceback.format_exc()[-500:]
    asup_p = os.path.join(out_dir, ck.BSM_ASUP_FILE)
    json.dump(asup_rec, open(asup_p, "w"), indent=1)
    res["asup_problems"] = ck.bsm_asup_problems(asup_rec, arm, res["selfcheck_sha256"]) + ([asup_rec["error"]] if "error" in asup_rec else [])
    res["asup_pass"] = not res["asup_problems"]
    res["asup_label_check"] = asup_rec.get("label_check")
    res["c5_pass"] = c5["pass"]
    res["c5_replaced_by_tick"] = probe["replaced_by_tick"]
    res["pass"] = bool(res["selfcheck_ok"] and c5["pass"] and res["asup_pass"])
    json.dump(res, open(res_p, "w"), indent=1)
    print("BSM-SC", json.dumps({k: res.get(k) for k in ("arm", "rc", "selfcheck_ok", "c5_pass", "asup_pass", "pass")}), "problems", res["problems"][:3], "asup", res["asup_problems"][:3], "probe replaced", probe["replaced_by_tick"])
    return 0 if res["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
