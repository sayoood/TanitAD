#!/usr/bin/env python3
"""l2b_arm_run.py TAG -- train ONE along-head arm (L2B_s0 | L2B_s1) on the dev-box GPU, only through a PASS gate token. Port of kit9/t9_arm_run.py.
Refuses (rc 2, nothing started, no lock taken) unless: (1) runs/TAG/argv.json passes l2b_argv.verify_one (T6_sK's argv of record + exactly --out and the appended --along-head on); (2) runs/TAG/gate/gate_gatetok.json exists
(never hand-written; minted by `l2b_chk.py mint TAG`); (3) the checker's `run` (via l2b_chk.py run) verifies that token against this exact argv, commit string, data, tree, trainer, checker, template and pair, and only then
starts the trainer. Waits for the shared dev-box GPU lock, runs under it, releases ONLY if the lock still names this job and pid.
After rc 0 it checks the RUN RECORD and FAILS (rc 4, no ARM_DONE) unless: summary.json done, steps 3000, along_head == "on" (PREREG C3) AND the checkpoint (train/ckpt_last.pt): `along_head.2.weight` is NOT all zero and EVERY
`along_head.*` parameter has optimiser state (Adam allocates state lazily: no entry = the parameter never received a gradient). A miss is a FAIL, never a pass. Then writes runs/TAG/ARM_DONE.
The T9 share rule (dagger_label_replaced / dagger_rows) does not exist here: this arm has no label."""
import json, os, subprocess, sys, time
sys.dont_write_bytecode = True
KIT10 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, KIT10)
import l2b_argv as A
import l3_gpulock as L          # lever 3's kit (on sys.path through db_argv, imported by l2b_argv)
ROOT = os.environ.get("L3_ROOT", "C:/Users/Admin/lever3")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
CHECKER = KIT10 + "/dscale10k_check_l2b.py"
TREE = os.environ.get("L2B_TREE", "F:/TanitAD-scratch/rollhist/deepbank/tree_l2b")
WAIT_S = int(os.environ.get("L3_LOCK_WAIT_S", "86400"))
HEAD_PREFIX = "along_head."
HEAD_LAST_WEIGHT = "along_head.2.weight"


def refuse(msg):
    print("ZZ ARM REFUSED ZZ", msg)
    sys.exit(2)


def c3_problems_from(model_sd, opt_sd, names):
    """PREREG C3, pure. ``model_sd`` = the checkpoint's state dict ({name: tensor}), ``opt_sd`` = its optimiser state dict ({"state": {id: {...}}, "param_groups": [{"params": [id, ...]}, ...]}),
    ``names`` = the parameter names in the optimiser's id order (rebuilt by c3_param_names). [] = pass."""
    bad = []
    w = model_sd.get(HEAD_LAST_WEIGHT)
    if w is None:
        bad.append(f"the checkpoint has no {HEAD_LAST_WEIGHT}")
    else:
        try:
            nz = bool((w != 0).any())
        except Exception as e:  # noqa: BLE001
            nz = False
            bad.append(f"{HEAD_LAST_WEIGHT} unreadable: {e}")
        if not nz:
            bad.append(f"{HEAD_LAST_WEIGHT} is all zero after training: the head never moved (zero-init + zero gradient)")
    ids = [i for g in opt_sd.get("param_groups", []) for i in g.get("params", [])]
    if len(ids) != len(names):
        return bad + [f"optimiser has {len(ids)} parameters, the rebuilt model {len(names)}: cannot map names to optimiser state"]
    st = opt_sd.get("state", {})
    head = [(n, i) for n, i in zip(names, ids) if n.startswith(HEAD_PREFIX)]
    if not head:
        bad.append("no along_head.* parameter in the optimiser's parameters")
    for n, i in head:
        if i not in st and str(i) not in st:
            bad.append(f"{n} has no optimiser state: it never received a gradient")
    return bad


def c3_param_names(ck):
    """names in the optimiser's id order, the trainer's own grouping (v8f_mini_train.py: decay = requires_grad and ndim >= 2, then nodecay), from the model rebuilt on tree_l2b with the checkpoint's cfg"""
    for p in (TREE + "/stack", TREE + "/stack/scripts", TREE):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    from tanitad.models import v8f_mini as MM
    model = MM.V8FMini(MM.V8FMiniConfig(**ck["cfg"]), MM.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * MM.K30)))
    return [n for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2] + [n for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]


def run_record_problems(tag, root=ROOT, ck_loader=None):
    """the post-train check of the run record; [] = pass"""
    bad = []
    sp = f"{root}/runs/{tag}/train/summary.json"
    if not os.path.isfile(sp):
        return [f"no run record {sp}"]
    s = json.load(open(sp, encoding="utf-8"))
    if s.get("done") is not True or s.get("steps") != 3000:
        bad.append(f"summary: done {s.get('done')!r}, steps {s.get('steps')!r}, expected True / 3000")
    if s.get("along_head") != "on":
        bad.append(f"summary.along_head reads {s.get('along_head')!r}, expected 'on'")
    cp = f"{root}/runs/{tag}/train/ckpt_last.pt"
    if not os.path.isfile(cp):
        return bad + [f"no checkpoint {cp}"]
    try:
        if ck_loader is None:
            import torch
            ck = torch.load(cp, map_location="cpu", weights_only=False)
        else:
            ck = ck_loader(cp)
        names = c3_param_names(ck) if ck_loader is None else ck["names"]
        bad += c3_problems_from(ck["model"], ck["opt"], names)
    except Exception as e:  # noqa: BLE001
        bad.append(f"C3 check could not run: {type(e).__name__}: {str(e)[:200]}")
    return bad


def main():
    tag = sys.argv[1]
    if tag not in A.ARMS:
        refuse(f"unknown tag {tag}")
    D = f"{ROOT}/runs/{tag}"
    p = f"{D}/argv.json"
    if not os.path.isfile(p):
        refuse(f"no {p} (l2b_argv.py render first)")
    bad = A.verify_one(tag, json.load(open(p))["argv"], ROOT)
    if bad:
        refuse(f"control b4: {bad}")
    tok = f"{D}/gate/gate_gatetok.json"
    if not os.path.isfile(tok):
        refuse(f"no gate token {tok} (mint: l2b_chk.py mint {tag}; never by hand)")
    if not os.path.isfile(CHECKER):
        refuse(f"gate checker {CHECKER} is missing")
    if os.path.isfile(f"{D}/ARM_DONE"):
        print("ARM_DONE exists; skipped")
        return 0
    job = f"l2b_{tag}"
    if not L.take(job, WAIT_S):
        refuse(f"GPU lock not obtained within {WAIT_S} s: {L.holder()}")
    rc = 1
    try:
        os.makedirs(f"{D}/train", exist_ok=True)
        e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_XET="1")
        e.pop("CUDA_VISIBLE_DEVICES", None)
        with open(f"{D}/train.log", "a", encoding="utf-8") as fh:
            rc = subprocess.run([PY, KIT10 + "/l2b_chk.py", "run", tag, "--root", ROOT], env=e, stdout=fh, stderr=subprocess.STDOUT).returncode
    finally:
        L.release(job)
    if rc != 0:
        print(f"ZZ ARM {tag} FAIL ZZ rc={rc}" + (" (token refused)" if rc == 2 else ""))
        return rc
    bad = run_record_problems(tag)
    if bad:
        print(f"ZZ ARM {tag} FAIL ZZ run record: {bad}")
        open(f"{D}/RUN_RECORD_FAIL.txt", "w").write("\n".join(bad) + "\n")
        return 4
    open(f"{D}/ARM_DONE", "w").write(time.strftime("%FT%TZ", time.gmtime()) + "\n")
    print(f"ZZ ARM {tag} DONE ZZ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
