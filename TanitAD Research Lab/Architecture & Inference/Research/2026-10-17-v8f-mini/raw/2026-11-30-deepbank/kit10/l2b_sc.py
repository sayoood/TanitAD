"""l2b_sc.py <argv.json> <out_dir> <result.json> --arm L2B_sK [--max-clips N] -- the trainer's own `--selfcheck-only` IN-PROCESS on the arm's argv.json (tree RH_TREE, default tree_l2b), writing <out_dir>/selfcheck.json
(PREREG_L2_B C2). PASS = rc 0, not refused, and the checker's l2b_selfcheck_problems (declared_vs_built PASS, levers.along_head on / along_zero_init, the along_head_probe numbers recomputed) == []. No C5 record.
Writes <result.json> {rc, refused, message, selfcheck_ok, problems, pass, selfcheck_sha256}. Run on the GPU under the shared lock by l2b_gpu_smoke.py (never here)."""
import hashlib, importlib.util, json, os, sys, traceback

KIT10 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")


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
    TREE = os.environ.get("RH_TREE", "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b")
    for p in (TREE + "/stack", TREE + "/stack/scripts", TREE):
        if p not in sys.path:
            sys.path.insert(0, p)
    argv_p, out_dir, res_p = sys.argv[1], sys.argv[2], sys.argv[3]
    arm = sys.argv[sys.argv.index("--arm") + 1]
    mc = int(sys.argv[sys.argv.index("--max-clips") + 1]) if "--max-clips" in sys.argv else 0
    argv = [str(t) for t in json.load(open(argv_p))["argv"] if t != "--fit-join"]
    argv = _setf(argv, "--out", [out_dir])
    if mc:
        argv = _setf(argv, "--max-clips", [str(mc)])
    argv += ["--selfcheck-only"]
    os.makedirs(out_dir, exist_ok=True)
    spec = importlib.util.spec_from_file_location("chk_l2b_sc", KIT10 + "/dscale10k_check_l2b.py")
    ck = importlib.util.module_from_spec(spec)
    sys.argv_saved, sys.argv = sys.argv, ["x"]
    sys.path.insert(0, "F:/TanitAD-scratch/rollhist/lever3/kit")
    spec.loader.exec_module(ck)
    import v8f_mini_train as T
    res = {"schema": "l2b-sc-v1", "arm": arm, "argv": argv_p, "argv_sha256": _sha(argv_p), "out": out_dir, "tree": TREE}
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
    res["problems"] = ck.l2b_selfcheck_problems(sc)
    res["selfcheck_ok"] = res["rc"] == 0 and not res["refused"] and not res["problems"]
    res["pass"] = res["selfcheck_ok"]
    res["along_head_probe"] = (sc or {}).get("along_head_probe")
    json.dump(res, open(res_p, "w"), indent=1)
    print("L2B-SC", json.dumps({k: res.get(k) for k in ("arm", "rc", "selfcheck_ok", "pass")}), "problems", res["problems"][:3])
    return 0 if res["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
