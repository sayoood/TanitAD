#!/usr/bin/env python3
"""bsm_arm_run.py TAG -- train ONE B-s arm (BSM_s0 | BSM_s1) on the dev-box GPU, only through a PASS gate token. Port of kit11/bhd_arm_run.py (the head's C3 + the label's share rule) + the along_sup run-record rule (levers.along_sup, a finite logged term).
Refuses (rc 2, nothing started, no lock taken) unless: (1) runs/TAG/argv.json passes bsm_argv.verify_one (BS_sK's argv of record + exactly --out and the appended `--along-sup-code own`); (2) runs/TAG/gate/gate_gatetok.json exists
(never hand-written; minted by `bsm_chk.py mint TAG`); (3) the checker's `run` (via bsm_chk.py run) verifies that token against this exact argv, commit string, data, tree, trainer, checker, template and pair, and only then
starts the trainer. Waits for the shared dev-box GPU lock, runs under it, releases ONLY if the lock still names this job and pid.
After rc 0 it checks the RUN RECORD and FAILS (rc 4, no ARM_DONE) unless (PREREG_L2_BSM C3): summary.json done, steps 3000, along_head == "on"; the checkpoint (train/ckpt_last.pt): `along_head.2.weight` is NOT all zero,
EVERY `along_head.*` parameter has optimiser state (Adam allocates state lazily: no entry = the parameter never received a gradient), and the checkpoint loads STRICTLY (load_state_dict(strict=True)) into the model built
from its own cfg on read_tree_l2b (same v8f_mini.py sha256 as tree_l2b); plus kit9's label rules, kept: dagger_label_replaced > 0, dagger_n > 0, share dagger_label_replaced / dagger_rows >= 0.30, eligibility unchanged,
label speed_v1, no cache; and the term's own rule (PREREG_L2_BSM C3): summary levers.along_sup == {the argv's W, K, code own}, train_log.jsonl (60 lines) carries `along_sup` finite on every line that has it, on at least one line with `along_sup_n` > 0, and `along_sup_tf` > 0 on at least 50 lines. A miss is a FAIL, never a pass. Then writes runs/TAG/ARM_DONE."""
import json, os, subprocess, sys, time
sys.dont_write_bytecode = True
KIT14 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, KIT14)
import bsm_argv as A
import l3_gpulock as L          # lever 3's kit (on sys.path through db_argv, imported by bsm_argv)
ROOT = os.environ.get("L3_ROOT", "C:/Users/Admin/lever3")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
CHECKER = KIT14 + "/dscale10k_check_bsm.py"
TREE = os.environ.get("BSM_TREE", "F:/TanitAD-scratch/rollhist/deepbank/tree_bsm")
READ_TREE = os.environ.get("BSM_READ_TREE", "F:/TanitAD-scratch/rollhist/deepbank/read_tree_l2b")
WAIT_S = int(os.environ.get("L3_LOCK_WAIT_S", "86400"))
HEAD_PREFIX = "along_head."
HEAD_LAST_WEIGHT = "along_head.2.weight"
SHARE_MIN = 0.30      # kit9's C5 post-training share: dagger_label_replaced / dagger_rows


def refuse(msg):
    print("ZZ ARM REFUSED ZZ", msg)
    sys.exit(2)


def share_problems(s):
    r, n = s.get("dagger_label_replaced"), s.get("dagger_rows")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (r, n)) or n <= 0:
        return [f"dagger_label_replaced {r!r} / dagger_rows {n!r}: no C5 share can be computed"]
    if r / n < SHARE_MIN:
        return [f"C5 share dagger_label_replaced / dagger_rows = {r}/{n} = {r / n:.4f} < {SHARE_MIN}: the label did not reach the batches"]
    return []


def c3_problems_from(model_sd, opt_sd, names):
    """PREREG C3 (non-zero last weight, optimiser state of every head parameter), pure. ``model_sd`` = the checkpoint's state dict ({name: tensor}), ``opt_sd`` = its optimiser state dict
    ({"state": {id: {...}}, "param_groups": [{"params": [id, ...]}, ...]}), ``names`` = the parameter names in the optimiser's id order (rebuilt by c3_build). [] = pass."""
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


def c3_build(ck):
    """(names, strict-load problems): the model rebuilt from the checkpoint's own cfg on read_tree_l2b, names in the optimiser's id order (the trainer's own grouping: decay = requires_grad and ndim >= 2, then no-decay),
    and the checkpoint's model state dict loaded with strict=True (a missing or unexpected key is a problem)"""
    for p in (READ_TREE + "/stack", READ_TREE + "/stack/scripts", READ_TREE):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    from tanitad.models import v8f_mini as MM
    model = MM.V8FMini(MM.V8FMiniConfig(**ck["cfg"]), MM.P10Prior(torch.zeros(8), torch.ones(8), torch.zeros(2 * MM.K30)))
    names = [n for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2] + [n for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    bad = []
    try:
        model.load_state_dict(ck["model"], strict=True)
    except Exception as e:  # noqa: BLE001
        bad.append(f"the checkpoint does not load strictly into read_tree_l2b's model: {type(e).__name__}: {str(e)[:300]}")
    return names, bad


LOG_LINES, TF_MIN_LINES = 60, 50      # PREREG_L2_BSM C3: 3,000 steps at the default log interval 50 = 60 log lines; along_sup_tf > 0 in at least 50 of them


def along_sup_problems(summary, log_path, w, k, code="own"):
    """the term's run-record rule (PREREG_L2_BSM C3), pure: the BUILT stage's lever in summary.json equals {w_along_sup: w, along_sup_windows: k, along_sup_code: "own"}; the training log carries `along_sup` (finite, >= 0) on its lines and
    `along_sup_n` > 0 on at least one; no line with a non-finite term; exactly 60 log lines, and `along_sup_tf` (the teacher-forced rows that carried the term) is a number > 0 in at least 50 of them (a mask that never saw a teacher-forced row
    is a switch, not a mask). [] = pass. ``w`` is a float, ``k`` / ``code`` str (from the arm's argv)."""
    import math
    bad = []
    if code != "own":
        bad.append(f"the argv's --along-sup-code reads {code!r}, expected 'own'")
    asl = ((summary or {}).get("levers") or {}).get("along_sup")
    if asl != {"w_along_sup": float(w), "along_sup_windows": k, "along_sup_code": "own"}:
        bad.append(f"summary levers.along_sup reads {asl!r}, expected {{'w_along_sup': {float(w)}, 'along_sup_windows': {k!r}, 'along_sup_code': 'own'}}")
    if not os.path.isfile(log_path):
        return bad + [f"no training log {log_path}"]
    n_terms, n_rows, n_lines, n_tf_key, n_tf_pos = 0, 0, 0, 0, 0
    for ln in open(log_path, encoding="utf-8", errors="replace"):
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if "step" in r:
            n_lines += 1
        if "along_sup_tf" in r:
            n_tf_key += 1
            v = r["along_sup_tf"]
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0:
                n_tf_pos += 1
        if "along_sup" in r:
            v = r["along_sup"]
            if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0.0):
                bad.append(f"train_log: along_sup reads {v!r} at step {r.get('step')!r} (finite and >= 0 required)")
                break
            n_terms += 1
            n_rows += int(r.get("along_sup_n") or 0) > 0
    if n_terms == 0:
        bad.append("train_log carries no `along_sup` value: the term never reached the loss")
    elif n_rows == 0:
        bad.append("train_log: `along_sup_n` is 0 on every line: the term never saw a row")
    if n_lines != LOG_LINES:
        bad.append(f"train_log has {n_lines} step lines, expected {LOG_LINES}")
    if n_tf_key != n_lines or n_tf_pos < TF_MIN_LINES:
        bad.append(f"train_log: `along_sup_tf` is on {n_tf_key} of {n_lines} lines and > 0 on {n_tf_pos} (>= {TF_MIN_LINES} of {LOG_LINES} required): the mask never saw a teacher-forced row")
    return bad


def run_record_problems(tag, root=ROOT, ck_loader=None):
    """the post-train check of the run record; [] = pass. ``ck_loader`` (tests only) returns a dict {model, opt, names[, strict_problems]} in place of torch.load + the rebuild."""
    bad = []
    sp = f"{root}/runs/{tag}/train/summary.json"
    if not os.path.isfile(sp):
        return [f"no run record {sp}"]
    s = json.load(open(sp, encoding="utf-8"))
    if s.get("done") is not True or s.get("steps") != 3000:
        bad.append(f"summary: done {s.get('done')!r}, steps {s.get('steps')!r}, expected True / 3000")
    if s.get("along_head") != "on":
        bad.append(f"summary.along_head reads {s.get('along_head')!r}, expected 'on'")
    if not (isinstance(s.get("dagger_label_replaced"), (int, float)) and s["dagger_label_replaced"] > 0):
        bad.append(f"dagger_label_replaced reads {s.get('dagger_label_replaced')!r}: the speed_v1 label never replaced a label (expected > 0)")
    if not (isinstance(s.get("dagger_n"), (int, float)) and s["dagger_n"] > 0):
        bad.append(f"dagger_n reads {s.get('dagger_n')!r}: no swap happened")
    bad += share_problems(s)
    try:
        _t = [str(x) for x in json.load(open(f"{root}/runs/{tag}/argv.json", encoding="utf-8"))["argv"]]
        _w, _k, _c = float(_t[_t.index("--w-along-sup") + 1]), _t[_t.index("--along-sup-windows") + 1], _t[_t.index("--along-sup-code") + 1]
        bad += along_sup_problems(s, f"{root}/runs/{tag}/train/train_log.jsonl", _w, _k, _c)
    except (OSError, ValueError, KeyError) as e:
        bad.append(f"the along_sup run-record rule could not read the arm's argv: {type(e).__name__}: {e}")
    sc = s.get("selfcheck") if isinstance(s.get("selfcheck"), dict) else None
    if sc is None and os.path.isfile(f"{root}/runs/{tag}/train/selfcheck.json"):
        sc = json.load(open(f"{root}/runs/{tag}/train/selfcheck.json", encoding="utf-8"))
    sl = (((sc or {}).get("info") or {}).get("dagger") or {}).get("speed_label") or {}
    ne, na = sl.get("n_eligible"), sl.get("n_eligible_after")
    if not (isinstance(ne, int) and isinstance(na, int) and ne > 0 and na == ne):
        bad.append(f"eligibility not unchanged in the record: n_eligible {ne!r}, n_eligible_after {na!r}")
    if sl.get("label") != "speed_v1":
        bad.append(f"the record's label reads {sl.get('label')!r}, expected 'speed_v1'")
    if "label_cache" in sl:
        bad.append("the record carries a label_cache block: BSM builds with no cache")
    cp = f"{root}/runs/{tag}/train/ckpt_last.pt"
    if not os.path.isfile(cp):
        return bad + [f"no checkpoint {cp}"]
    try:
        if ck_loader is None:
            import torch
            ck = torch.load(cp, map_location="cpu", weights_only=False)
            names, strict_bad = c3_build(ck)
        else:
            ck = ck_loader(cp)
            names, strict_bad = ck["names"], ck.get("strict_problems", [])
        bad += strict_bad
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
        refuse(f"no {p} (bsm_argv.py render first)")
    bad = A.verify_one(tag, json.load(open(p))["argv"], ROOT)
    if bad:
        refuse(f"control b4: {bad}")
    tok = f"{D}/gate/gate_gatetok.json"
    if not os.path.isfile(tok):
        refuse(f"no gate token {tok} (mint: bsm_chk.py mint {tag}; never by hand)")
    if not os.path.isfile(CHECKER):
        refuse(f"gate checker {CHECKER} is missing")
    if os.path.isfile(f"{D}/ARM_DONE"):
        print("ARM_DONE exists; skipped")
        return 0
    job = f"bs_{tag}"
    if not L.take(job, WAIT_S):
        refuse(f"GPU lock not obtained within {WAIT_S} s: {L.holder()}")
    rc = 1
    try:
        os.makedirs(f"{D}/train", exist_ok=True)
        e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_XET="1")
        e.pop("CUDA_VISIBLE_DEVICES", None)
        with open(f"{D}/train.log", "a", encoding="utf-8") as fh:
            rc = subprocess.run([PY, KIT14 + "/bsm_chk.py", "run", tag, "--root", ROOT], env=e, stdout=fh, stderr=subprocess.STDOUT).returncode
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
