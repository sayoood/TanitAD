#!/usr/bin/env python3
"""bsm_records.py (PORT of kit10/l2b_records.py for tree_bsm and the BSM argv: along head on + --w-along-sup / --along-sup-windows; the trainer changed, so kit10's G-EVAL / G-CKPT records do not carry over. Run on tree_bsm, CPU, no GPU lock. The text below is the T7 original; the text below is the T7 original, tree_recov / T7_s0 read as tree_bsm / BSM_s0). t7_records.py -- G-EVAL and G-CKPT of tree_recov, produced HERE on the dev box (CPU, no GPU lock); never reused from the pod's 97fe0a56 / UE records, never written by hand.
Ports of the pod's gate_items.py `eval` and `ckptproc` and resume_smoke.py (datascale gate10k, banked in the repo at 4c8f95d4: kit7/ref/), with the pilot checkpoints replaced by the real T6 checkpoints
(C:/Users/Admin/lever3/runs/T6_s0|s1/train/ckpt_last.pt, 7,214,495 params, same architecture T7 trains) and the tree by tree_recov.
  eval      : strict load into the T1 eval's own construction (v8f_t1_eval.py:510-511), cfg equal to the BUILT cfg of the T7_s0 argv (tree_recov's make_config), n_params, 0 state mismatch, the eval grid
              (2,399 windows / 141 episodes; its sha256 == the bank's recorded grid sha256). Deliberate regressions: cfg differs, a dropped window, a state dict with a missing key.
  ckptproc  : save/load round trip of the same checkpoints (CPU). Deliberate regressions: one element changed, cfg changed.
  resume    : the trainer's V8F_TRAIN_CRASH_AT hook: a smoke on T7_s0's argv without the DAgger flags (a bank needs the full clip set), --max-clips 200 --steps 40 --ckpt-every 20, crash at step 30, the same
              argv again (resume), against an uninterrupted run; --device cpu. Deliberate regressions as the pod's.
Each writes kit7/records/<name>.json = {"item", "pass", "problems", "record", "regression": [...], "tree_manifest_sha256", ...}; `assemble` writes records/geval_bsm.json and gckpt_bsm.json (what t7_evidence.py reads).
usage: bsm_records.py eval | ckptproc | resume | assemble"""
import copy, hashlib, json, os, shutil, subprocess, sys, time

sys.dont_write_bytecode = True
KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
REC = KIT14 + "/records"
KIT9 = "F:/TanitAD-scratch/rollhist/deepbank/kit9"      # (unused: the manifest function is kit14's own checker)
TREE = "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm"
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
L3 = "C:/Users/Admin/lever3"
WORK = "F:/TanitAD-scratch/rollhist/deepbank/kit14/tmp/bsm_records_work"
T6_CKPTS = {"T6_s0": f"{L3}/runs/T6_s0/train/ckpt_last.pt", "T6_s1": f"{L3}/runs/T6_s1/train/ckpt_last.pt"}
CKPTS = {"BSM_s0": f"{WORK}/BSM_s0_init.pt", "BSM_s1": f"{WORK}/BSM_s1_init.pt"}       # T6's trained weights + the FRESH along head, in the trainer's own construction (make_bsm_ckpts)
T6_PARAMS = 7_214_495
BASE_PARAMS = None                                                                       # = T6's + the along head's, set by make_bsm_ckpts from the BUILT model
ARGV_BS = {"BSM_s0": KIT14 + "/records/arms/argv_BSM_s0.json", "BSM_s1": KIT14 + "/records/arms/argv_BSM_s1.json"}
os.makedirs(REC, exist_ok=True)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for p in (TREE + "/stack", TREE + "/stack/scripts", TREE):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit2")
sys.path.insert(0, "F:/TanitAD-scratch/rollhist/deepbank/kit14")


def sha256f(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def manifest_sha():
    import importlib.util
    spec = importlib.util.spec_from_file_location("chk_bsm_records", KIT14 + "/dscale10k_check_bsm.py")
    m = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    sys.path.insert(0, "F:/TanitAD-scratch/rollhist/lever3/kit")
    spec.loader.exec_module(m)
    return m.tree_manifest_sha(TREE)


def save(item, rec, problems, regression):
    out = {"item": item, "pass": not problems and bool(regression) and all(r["red"] for r in regression), "problems": problems, "record": rec, "regression": regression,
           "tree": TREE, "tree_manifest_sha256": manifest_sha(), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(out, open(f"{REC}/{item}.json", "w", encoding="utf-8"), indent=1, default=str)
    print(item, "PASS" if out["pass"] else "FAIL", problems[:3], "regression red", [r["red"] for r in regression], flush=True)
    return out


def reg(arm, problems):
    return {"arm": arm, "red": bool(problems), "problems": list(problems)[:3]}


def assert_tree(mod):
    assert os.path.realpath(mod.__file__).replace("\\", "/").startswith(os.path.realpath(TREE).replace("\\", "/") + "/stack/"), mod.__file__


# ------------------------------------------------------------------------------------------------ G-EVAL
def eval_problems(rec):
    bad = []
    if not rec.get("strict_load_ok"):
        bad.append(f"strict load_state_dict failed: {rec.get('strict_load_error')}")
    if not rec.get("cfg_equal_built"):
        bad.append("the eval loader's cfg differs from the trainer's built cfg")
    if rec.get("n_params") != rec.get("expected_n_params") or rec.get("expected_n_params") is None:
        bad.append(f"eval model has {rec.get('n_params')} parameters, expected {rec.get('expected_n_params')}")
    if rec.get("n_along_head_keys", 0) < 1 or rec.get("n_params") != T6_PARAMS + rec.get("n_along_head_params", -1):
        bad.append("the eval model does not carry the along head on top of T6's 7,214,495 parameters")
    if rec.get("n_state_mismatch_after_load") != 0:
        bad.append(f"{rec.get('n_state_mismatch_after_load')} tensors differ after load")
    if rec.get("n_windows") != 2399 or rec.get("n_episodes") != 141:
        bad.append(f"eval grid reads {rec.get('n_windows')} windows / {rec.get('n_episodes')} episodes, expected 2399 / 141")
    if rec.get("grid_sha256") != rec.get("bank_recorded_grid_sha256"):
        bad.append("the eval grid bytes differ from the grid recorded in the bank of record")
    return bad


def built_cfg():
    import dataclasses
    import v8f_mini_train as T
    assert_tree(T)
    argv = [str(t) for t in json.load(open(ARGV_BS["BSM_s0"]))["argv"] if t != "--fit-join"]
    assert argv[-8:-6] == ["--along-head", "on"] and argv[-6] == "--w-along-sup" and argv[-4] == "--along-sup-windows" and argv[-2:] == ["--along-sup-code", "own"], argv[-8:]
    a = T.build_parser().parse_args(argv)
    cfg = T.make_config(a)
    return json.loads(json.dumps(dataclasses.asdict(cfg), default=str))


def make_bsm_ckpts():
    """T6's trained checkpoint loaded into the model the BSM argv BUILDS (the trainer's make_config on tree_bsm): only along_head.* may be fresh; saved in the trainer's checkpoint layout {cfg, model}."""
    global BASE_PARAMS
    import dataclasses, torch
    from tanitad.models import v8f_mini as MM
    assert_tree(MM)
    os.makedirs(WORK, exist_ok=True)
    bcfg_obj = None
    import v8f_mini_train as T
    argv = [str(t) for t in json.load(open(ARGV_BS["BSM_s0"]))["argv"] if t != "--fit-join"]
    cfg = T.make_config(T.build_parser().parse_args(argv))
    assert cfg.along_head == "on", cfg.along_head
    info = {}
    for tag, cp in CKPTS.items():
        ck = torch.load(T6_CKPTS["T6_" + tag.split("_")[1]], map_location="cpu", weights_only=False)
        model = MM.V8FMini(cfg, MM.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * MM.K30)))
        r = model.load_state_dict(ck["model"], strict=False)
        fresh = sorted(r.missing_keys)
        assert fresh and all(k.startswith("along_head.") for k in fresh) and not r.unexpected_keys, (fresh[:5], r.unexpected_keys[:5])
        n_head = int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("along_head.")))
        n_all = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        assert n_all == T6_PARAMS + n_head, (n_all, T6_PARAMS, n_head)
        out = {k: v for k, v in ck.items() if k not in ("model", "cfg")}
        out["cfg"] = dataclasses.asdict(cfg)
        out["model"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        torch.save(out, cp)
        info[tag] = {"n_params": n_all, "n_head_params": n_head, "fresh_keys": fresh, "t6_ckpt": T6_CKPTS["T6_" + tag.split("_")[1]], "t6_ckpt_sha256": sha256f(T6_CKPTS["T6_" + tag.split("_")[1]])}
        BASE_PARAMS = n_all
    return info


def item_eval():
    make_info = make_bsm_ckpts()
    import torch
    from tanitad.models import v8f_mini as MM
    assert_tree(MM)
    grid_p = TREE + "/TanitAD Research Lab/Architecture & Inference/Research/2026-10-17-v8f-mini/raw/eval_grid_windows.json"
    gsha = sha256f(grid_p)
    grid = json.load(open(grid_p, encoding="utf-8"))
    bank = json.load(open("C:/Users/Admin/deepbank/bank/s0/bank.json"))["common"]["inputs_sha256"]["eval_grid"]
    bcfg = built_cfg()
    out, probs, regs = {}, [], []
    for tag, cp in CKPTS.items():
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        cfg = MM.V8FMiniConfig(**ck["cfg"])
        model = MM.V8FMini(cfg, MM.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * MM.K30)))       # the T1 eval's own construction (v8f_t1_eval.py:510)
        rec = {"ckpt": cp, "ckpt_sha256": sha256f(cp), "built_from": make_info[tag]}
        try:
            model.load_state_dict(ck["model"])                                                             # strict (default), v8f_t1_eval.py:511
            rec["strict_load_ok"] = True
        except Exception as e:  # noqa: BLE001
            rec["strict_load_ok"], rec["strict_load_error"] = False, str(e)[:200]
        import dataclasses
        rec["cfg_equal_built"] = json.loads(json.dumps(dataclasses.asdict(cfg), default=str)) == bcfg
        rec["n_params"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        rec["expected_n_params"] = make_info[tag]["n_params"]
        rec["n_along_head_keys"] = sum(1 for k in ck["model"] if k.startswith("along_head."))
        rec["n_along_head_params"] = make_info[tag]["n_head_params"]
        rec["along_head_in_ckpt_cfg"] = ck["cfg"].get("along_head")
        sd = model.state_dict()
        rec["n_state_mismatch_after_load"] = int(sum(1 for k, v in ck["model"].items() if k not in sd or not bool((sd[k] == v).all())))
        rec.update({"n_windows": int(grid["n_windows"]), "n_episodes": len(grid["order"]), "grid_sha256": gsha, "bank_recorded_grid_sha256": bank})
        out[tag] = rec
        probs += [f"{tag}: {x}" for x in eval_problems(rec)]
        if tag == "BSM_s0":
            bad = copy.deepcopy(rec); bad["cfg_equal_built"] = False
            regs.append(reg("eval_cfg_differs", eval_problems(bad)))
            bad = copy.deepcopy(rec); bad["n_windows"] = 2398; bad["grid_sha256"] = "0" * 64
            regs.append(reg("eval_grid_one_window_dropped", eval_problems(bad)))
            ck2 = dict(ck)
            ck2["model"] = {k: v for i, (k, v) in enumerate(ck["model"].items()) if i != 3}
            m2 = MM.V8FMini(MM.V8FMiniConfig(**ck["cfg"]), MM.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * MM.K30)))
            try:
                m2.load_state_dict(ck2["model"])
                ok = True
            except Exception:  # noqa: BLE001
                ok = False
            regs.append(reg("state_dict_missing_one_key", [] if ok else ["strict load refused a state dict with a missing key"]))
            ck3 = {k: v for k, v in ck["model"].items() if not k.startswith("along_head.")}
            m3 = MM.V8FMini(MM.V8FMiniConfig(**ck["cfg"]), MM.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * MM.K30)))
            try:
                m3.load_state_dict(ck3)
                ok3 = True
            except Exception:  # noqa: BLE001
                ok3 = False
            regs.append(reg("state_dict_without_along_head_refused", [] if ok3 else ["strict load refused a state dict without the along head"]))
            bad = copy.deepcopy(rec); bad["n_along_head_keys"] = 0; bad["n_params"] = T6_PARAMS
            regs.append(reg("eval_model_without_along_head", eval_problems(bad)))
    return save("eval", out, probs, regs)


# ------------------------------------------------------------------------------------------------ G-CKPT, in-process half
def state_problems(a, b, cfg_a, cfg_b):
    bad = []
    if set(a) != set(b):
        bad.append("state dict key sets differ")
    for k in a:
        if k in b and not (a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and bool((a[k] == b[k]).all())):
            bad.append(f"tensor {k} differs after save/load")
    if cfg_a != cfg_b:
        bad.append("cfg differs after save/load")
    return bad


def item_ckptproc():
    import torch
    if not all(os.path.isfile(p) for p in CKPTS.values()):
        make_bsm_ckpts()
    out, probs, regs = {}, [], []
    os.makedirs(WORK, exist_ok=True)
    for tag, p in CKPTS.items():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        tmp = f"{WORK}/ckpt_roundtrip_{tag}.pt"
        torch.save(ck, tmp)
        ck2 = torch.load(tmp, map_location="cpu", weights_only=False)
        pr = state_problems(ck["model"], ck2["model"], ck["cfg"], ck2["cfg"])
        out[tag] = {"ckpt": p, "ckpt_sha256": sha256f(p), "n_tensors": len(ck["model"]), "step": ck.get("step"), "keys": sorted(k for k in ck if k != "model")[:12], "problems": pr}
        probs += [f"{tag}: {x}" for x in pr]
        out[tag]["n_along_head_keys"] = sum(1 for k in ck["model"] if k.startswith("along_head."))
        if out[tag]["n_along_head_keys"] < 1:
            probs.append(f"{tag}: the checkpoint carries no along_head keys")
        if tag == "BSM_s0":
            sd = {k: v.clone() for k, v in ck2["model"].items()}
            k0 = next(k for k, v in sd.items() if v.dtype.is_floating_point and v.numel() > 1)
            kh = next(k for k, v in sd.items() if k.startswith("along_head.") and v.dtype.is_floating_point and v.numel() > 1)
            sdh = {k: v.clone() for k, v in sd.items()}
            sdh[kh].view(-1)[-1] += 1e-6
            regs.append(reg("one_along_head_element_changed_after_load", state_problems(ck["model"], sdh, ck["cfg"], ck2["cfg"])))
            sd[k0].view(-1)[0] += 1e-6
            regs.append(reg("one_element_changed_after_load", state_problems(ck["model"], sd, ck["cfg"], ck2["cfg"])))
            cf = dict(ck2["cfg"]); cf["d"] = int(cf["d"]) + 1
            regs.append(reg("cfg_changed_after_load", state_problems(ck["model"], ck2["model"], ck["cfg"], cf)))
        os.remove(tmp)                                                                                         # own temporary data
        with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {tmp} ~87 MB (bsm_records ckptproc round-trip copy)\n")
    return save("ckptproc", out, probs, regs)


# ------------------------------------------------------------------------------------------------ G-CKPT, resume half
def setf(t, f, vals):
    t = list(t)
    if f not in t:
        return t + [f] + list(vals)
    i = t.index(f)
    j = i + 1
    while j < len(t) and not (t[j].startswith("--") and len(t[j]) > 2):
        j += 1
    return t[:i + 1] + list(vals) + t[j:]


def delf(t, f):
    t = list(t)
    if f not in t:
        return t
    i = t.index(f)
    j = i + 1
    while j < len(t) and not (t[j].startswith("--") and len(t[j]) > 2):
        j += 1
    return t[:i] + t[j:]


def resume_problems(rec):
    bad = []
    if rec.get("crash_rc") in (0, None) or not rec.get("crash_hook_in_log"):
        bad.append("the crash run did not die at the V8F_TRAIN_CRASH_AT hook")
    if rec.get("ckpt_step_at_crash") != 20:
        bad.append(f"the checkpoint left at the crash is at step {rec.get('ckpt_step_at_crash')}, expected 20")
    if rec.get("resume_rc") != 0:
        bad.append(f"the resumed run exited {rec.get('resume_rc')}")
    if rec.get("resume_final_step") != 40:
        bad.append(f"the resumed run's final checkpoint is at step {rec.get('resume_final_step')}, expected 40")
    if not rec.get("resume_logged"):
        bad.append("the resumed run's log does not show a resume")
    if not rec.get("ckpt_has_along_head_after_resume"):
        bad.append("the resumed run's checkpoint carries no along_head keys")
    if rec.get("resumed_equals_straight_bitwise") is not True:
        bad.append("the resumed run is not bit-identical to the uninterrupted run")
    return bad


def compare(a, b):
    n = 0
    for k in a:
        if k not in b or a[k].shape != b[k].shape or not bool((a[k] == b[k]).all()):
            n += 1
    return n + len(set(b) - set(a))


def item_resume():
    import torch
    O = f"{WORK}/resume_smoke"
    env = dict(os.environ, PYTHONPATH=";".join([TREE + "/stack", TREE + "/stack/scripts", TREE]), HF_HUB_DISABLE_XET="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", CUDA_VISIBLE_DEVICES="-1")

    def run(argv, log, extra=None, timeout=6 * 3600):
        e = dict(env); e.update(extra or {})
        with open(log, "w") as f:
            return subprocess.run([PY, TREE + "/stack/scripts/v8f_mini_train.py"] + argv, stdout=f, stderr=subprocess.STDOUT, env=e, cwd=TREE, timeout=timeout, stdin=subprocess.DEVNULL).returncode

    def ck_step(path):
        if not os.path.isfile(path):
            return None
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return ck.get("step"), ck["model"]
    if os.path.isdir(O):
        shutil.rmtree(O)
    os.makedirs(O)
    base = json.load(open(ARGV_BS["BSM_s0"]))["argv"]
    assert base[-8:-6] == ["--along-head", "on"] and base[-6] == "--w-along-sup" and base[-4] == "--along-sup-windows" and base[-2:] == ["--along-sup-code", "own"], base[-8:]
    t = base
    for f in ("--dagger-p", "--dagger-bank", "--dagger-bank-sha256", "--dagger-seed", "--dagger-bank-readout", "--dagger-bank-kappa", "--dagger-label", "--dagger-label-cache", "--fit-join", "--steps-mult", "--w-along-sup", "--along-sup-windows", "--along-sup-code"):
        t = delf(t, f)
    t = [x for x in t if x != "--detach-upper"] if False else t
    for f, v in (("--steps", ["40"]), ("--ckpt-every", ["20"]), ("--log-every", ["10"]), ("--max-clips", ["200"]), ("--device", ["cpu"]), ("--warmup", ["5"])):
        t = setf(t, f, v)
    rec = {"smoke": "BSM_s0 argv (--along-head on) without the DAgger flags (a bank needs the full clip set), --max-clips 200 --steps 40 --ckpt-every 20 --device cpu, crash at step 30"}
    t0 = time.time()
    rec["crash_rc"] = run(setf(t, "--out", [O + "/crash"]), O + "/crash.log", {"V8F_TRAIN_CRASH_AT": "30"})
    rec["crash_hook_in_log"] = "V8F_TRAIN_CRASH_AT" in open(O + "/crash.log", errors="replace").read()
    s = ck_step(O + "/crash/ckpt_last.pt")
    rec["ckpt_step_at_crash"] = s[0] if s else None
    rec["resume_rc"] = run(setf(t, "--out", [O + "/crash"]), O + "/resume.log")
    s2 = ck_step(O + "/crash/ckpt_last.pt")
    rec["resume_final_step"] = s2[0] if s2 else None
    rec["resume_logged"] = "[resume] step" in open(O + "/resume.log", errors="replace").read().lower()
    rec["ckpt_has_along_head_after_resume"] = bool(s2) and any(k.startswith("along_head.") for k in s2[1])
    rec["straight_rc"] = run(setf(t, "--out", [O + "/straight"]), O + "/straight.log")
    s3 = ck_step(O + "/straight/ckpt_last.pt")
    rec["straight_final_step"] = s3[0] if s3 else None
    if s2 and s3:
        rec["n_tensors_differ_resumed_vs_straight"] = compare(s2[1], s3[1])
        rec["resumed_equals_straight_bitwise"] = rec["n_tensors_differ_resumed_vs_straight"] == 0
        sd = {k: v.clone() for k, v in s2[1].items()}
        k0 = next(k for k, v in sd.items() if v.dtype.is_floating_point and v.numel() > 1)
        sd[k0].view(-1)[0] += 1e-6
        rec["regression_compare_one_element_changed_n_differ"] = compare(sd, s3[1])
    rec["wall_s"] = round(time.time() - t0, 1)
    probs = resume_problems(rec)
    regs = []
    for nm, m in (("not_bitwise_equal", {"resumed_equals_straight_bitwise": False}), ("no_along_head_in_ckpt", {"ckpt_has_along_head_after_resume": False}), ("no_resume_final_step_20", {"resume_final_step": 20}), ("no_checkpoint_at_crash", {"ckpt_step_at_crash": None}), ("no_hook_in_log", {"crash_hook_in_log": False})):
        r2 = dict(rec); r2.update(m)
        regs.append(reg(nm, resume_problems(r2)))
    regs.append({"arm": "one_element_changed_in_compared_state", "red": rec.get("regression_compare_one_element_changed_n_differ", 0) > rec.get("n_tensors_differ_resumed_vs_straight", 0), "problems": []})
    out = save("resume", rec, probs, regs)
    sz = sum(os.path.getsize(os.path.join(dp, f)) for dp, dn, fn in os.walk(O) for f in fn)
    shutil.rmtree(O, ignore_errors=True)                                                                       # own scratch dir
    with open("F:/TanitAD-scratch/rollhist/deepbank/DELETIONS.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {O} {sz} B (bsm_records resume smoke scratch; its summary is in kit14/records/resume.json)\n")
    return out


def assemble():
    ev, ck, rs = (json.load(open(f"{REC}/{n}.json", encoding="utf-8")) for n in ("eval", "ckptproc", "resume"))
    msha = manifest_sha()
    for n, d in (("eval", ev), ("ckptproc", ck), ("resume", rs)):
        if not d.get("pass") or d.get("tree_manifest_sha256") != msha:
            print(f"ASSEMBLE-REFUSED: {n}: pass {d.get('pass')}, tree manifest {str(d.get('tree_manifest_sha256'))[:12]} vs now {msha[:12]}")
            return 1
    sh = lambda n: sha256f(f"{REC}/{n}.json")
    geval = {"pass": True, "eval_sha256": sh("eval"), "tree_manifest_sha256": msha, "B": {k: ev["record"]["BSM_s0"][k] for k in ("strict_load_ok", "cfg_equal_built", "n_params", "n_windows", "n_episodes", "grid_sha256")}, "origin": "bsm_records.py eval on tree_bsm (BSM argv built cfg, along head on)"}
    gckpt = {"pass": True, "ckptproc_sha256": sh("ckptproc"), "resume_sha256": sh("resume"), "tree_manifest_sha256": msha, "resumed_equals_straight_bitwise": rs["record"].get("resumed_equals_straight_bitwise"),
             "n_tensors_differ_resumed_vs_straight": rs["record"].get("n_tensors_differ_resumed_vs_straight"), "origin": "bsm_records.py ckptproc + resume on tree_bsm (BSM argv, along head on)"}
    json.dump(geval, open(f"{REC}/geval_bsm.json", "w"), indent=1, sort_keys=True)
    json.dump(gckpt, open(f"{REC}/gckpt_bsm.json", "w"), indent=1, sort_keys=True)
    print("ZZ BSM RECORDS ASSEMBLED")
    return 0


if __name__ == "__main__":
    c = sys.argv[1]
    sys.exit({"eval": lambda: item_eval()["pass"] is not True, "ckptproc": lambda: item_ckptproc()["pass"] is not True, "resume": lambda: item_resume()["pass"] is not True, "assemble": assemble}[c]())
