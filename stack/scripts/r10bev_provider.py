"""r10bev_provider.py -- the trainer-bound PROVIDER of `r10bev_calibrate.py` (PREREG_R10BEV sec. 8 S2.2 / S2.3).

    python stack/scripts/r10bev_calibrate.py --provider r10bev_provider:provide --ckpt <A1 ckpt.pt> --argv-json <minted argv json> --out <record.json>

BUILD PARITY, NOT RE-IMPLEMENTATION (the r9_l2sp_grad_provider.py pattern): the REAL ``refc_v3_train.main`` runs on the minted R10-BEV argv, so the model, the
warm restart (``refcv10_bev_resume.warm_resume``), the data (V3Dataset + the R10-BEV label join + the resumable sampler), the per-step model attributes and the
loss (``compute_losses_v3``) are the trainer's OWN code, hop for hop -- there is no copy that could drift. ``compute_losses_v3`` is wrapped (a module attribute);
on the FIRST training-mode call made from ``train()`` itself the wrapper takes the model, the batch and the call kwargs, pulls N-1 further batches with the trainer's own
``next_train_batch`` from the loop's own iterator, and ends ``train()`` with a private exception: NO optimiser step is ever taken, so all N batches are read at the
checkpoint's theta (what the calibration asks for).

ARGV DEPARTURES (and only these; all stamped into the provenance): ``--w-r10-bev-sem`` PENDING-CALIBRATION -> 1.0 (S2.2: the fixed reading weight); the four dose-controller
flags (``--r10-bev-share-target/-every/-group``, ``--r10-bev-w-bounds``) REMOVED (controller OFF; the driver asserts the model carries none); ``--out`` -> a scratch dir that
holds a COPY of the A1 checkpoint as ``ckpt.pt`` (the trainer's own resume then restores step, RNG, data position and warm-restarts the new head); the label store
``@@FILL:r10_bev_labels@@`` / ``..._md5@@`` from the env ``R10BEV_LABELS`` / ``R10BEV_LABELS_MD5`` when the argv still carries the fill markers. Any OTHER ``@@FILL`` or
``PENDING`` token is refused.

REFUSES: an argv that is not an R10-BEV argv; a built model whose checkpoint tensors differ from the checkpoint (the warm restart did not load); new keys other than the head's;
a trainer step other than the checkpoint's; a model carrying a dose controller; fewer batches than asked.
Env: ``R10BEV_CAL_WORKDIR`` (scratch parent; default ``<out>.work``), ``R10BEV_CAL_KEEP=1`` (keep the scratch dir; default: DELETED at the end), ``R10BEV_COMMIT``.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from r10bev_calibrate import GROUP, N_READINGS, PENDING, Provider, W_FIXED  # noqa: E402

TAG = "[r10bev-provider]"
FLAG_ON, FLAG_W, FLAG_OUT = "--r10-bev-sem", "--w-r10-bev-sem", "--out"
FLAG_LABELS, FLAG_MD5 = "--r10-bev-labels", "--r10-bev-labels-md5"
CTL_FLAGS = ("--r10-bev-share-target", "--r10-bev-share-every", "--r10-bev-share-group", "--r10-bev-w-bounds")
NEW_PREFIX = "_perception.r10_bev_sem."          # the ONLY keys the warm restart may add (refcv10_bevsem.KEY_PREFIX)
MUTATE = os.environ.get("R10BEV_PROV_MUTATE", "")   # test-only: "no_resume" | "drop_weight" | "keep_ctl"
REQUIRE_LEVER = True     # False ONLY in tests/test_r10bev_provider.py: the dev box has no R10-BEV caches, so the capture machinery is run on a lever-less smoke argv


class _Done(Exception):
    """Ends ``train()`` once the batches are captured (never escapes ``capture``)."""


def _die(msg: str):
    raise SystemExit(f"{TAG} {msg}")


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------------- argv
def _head(tok: str) -> str:
    return tok.split("=", 1)[0] if tok.startswith("--") else ""


def _find(argv: list, flag: str) -> int:
    for i, t in enumerate(argv):
        if _head(t) == flag:
            return i
    return -1


def _is_flag(tok: str) -> bool:
    return tok.startswith("--") and len(tok) > 2 and not tok[2:3].isdigit()


def set_flag(argv: list, flag: str, value) -> list:
    """Return a copy with ``flag`` set to the single ``value`` (appended if absent) or REMOVED (``value`` None). Handles ``--f v`` and ``--f=v``."""
    out, i, done = [], 0, False
    while i < len(argv):
        t = argv[i]
        if _head(t) == flag:
            j = i + 1
            if "=" not in t:
                while j < len(argv) and not _is_flag(argv[j]):
                    j += 1
            if value is not None and not done:
                out += [flag, str(value)]
            done = True
            i = j
            continue
        out.append(t)
        i += 1
    if value is not None and not done:
        out += [flag, str(value)]
    return out


def flag_value(argv: list, flag: str):
    i = _find(argv, flag)
    if i < 0:
        return None
    t = argv[i]
    if "=" in t:
        return t.split("=", 1)[1]
    return argv[i + 1] if i + 1 < len(argv) and not _is_flag(argv[i + 1]) else ""


def trainer_argv(doc_argv: list, *, out_dir: str, env: dict | None = None) -> tuple:
    """-> (argv, departures): the minted argv with ONLY the departures in the module docstring."""
    env = os.environ if env is None else env
    argv, dep = list(doc_argv), {}
    if not REQUIRE_LEVER:
        stray = [t for t in argv if "@@FILL" in t or PENDING in t]
        if stray:
            _die(f"unresolved placeholder token(s) left in the argv: {stray[:4]}")
        dep[FLAG_OUT] = f"{flag_value(doc_argv, FLAG_OUT)} -> {out_dir} (TEST seam: no R10-BEV lever required)"
        return set_flag(argv, FLAG_OUT, str(out_dir)), dep
    if _find(argv, FLAG_ON) < 0:
        _die(f"the argv carries no {FLAG_ON}: not an R10-BEV argv")
    for flag, key in ((FLAG_LABELS, "R10BEV_LABELS"), (FLAG_MD5, "R10BEV_LABELS_MD5")):
        v = flag_value(argv, flag)
        if v is None:
            _die(f"the argv carries no {flag}")
        if v.startswith("@@FILL"):
            if not env.get(key):
                _die(f"{flag} is still {v!r}: set the environment variable {key} (the label store path / md5 built for this run)")
            argv = set_flag(argv, flag, env[key])
            dep[flag] = f"{v} -> ${key}"
    was = flag_value(argv, FLAG_W)
    if was is None:
        _die(f"the argv carries no {FLAG_W}")
    if MUTATE != "drop_weight":
        argv = set_flag(argv, FLAG_W, repr(W_FIXED))
        dep[FLAG_W] = f"{was} -> {W_FIXED!r} (S2.2: the fixed reading weight)"
    if MUTATE != "keep_ctl":
        for f in CTL_FLAGS:
            if _find(argv, f) >= 0:
                argv = set_flag(argv, f, None)
        dep["controller flags"] = "REMOVED: " + ", ".join(CTL_FLAGS) + " (controller OFF)"
    stray = [t for t in argv if "@@FILL" in t or PENDING in t]
    if stray and MUTATE != "keep_ctl":
        _die(f"unresolved placeholder token(s) left in the argv: {stray[:4]}")
    dep[FLAG_OUT] = f"{flag_value(doc_argv, FLAG_OUT)} -> {out_dir} (scratch holding a COPY of the checkpoint as ckpt.pt)"
    return set_flag(argv, FLAG_OUT, str(out_dir)), dep


# -------------------------------------------------------------------------------------------------------------------------- capture
def _model_vs_ckpt(model, ckpt_path) -> dict:
    """Every ckpt ``model`` tensor must equal the built model's, bit for bit; the built model may add ONLY the head's keys. -> census."""
    import torch
    src = torch.load(str(ckpt_path), map_location="cpu", weights_only=False, mmap=True)["model"]
    sd = model.state_dict()
    missing = sorted(set(src) - set(sd))
    added = sorted(set(sd) - set(src))
    bad = [k for k in src if k in sd and (sd[k].shape != src[k].shape or not torch.equal(sd[k].detach().cpu(), src[k]))]
    return {"n_ckpt": len(src), "n_built": len(sd), "missing_in_built": missing, "added": added, "differing": bad,
            "added_only_head": all(k.startswith(NEW_PREFIX) for k in added)}


def capture(T, argv: list, ckpt_path, *, n_batches: int, expect_step) -> dict:
    """Run the REAL ``T.main(argv)`` and end it at its first training-mode ``compute_losses_v3`` call from ``train()``; see the module docstring."""
    import torch
    cap: dict = {}
    orig = T.compute_losses_v3

    def wrapped(model, batch, device, *a, **kw):
        fr = sys._getframe(1)
        if not model.training or "model" in cap or fr.f_code.co_name != "train":
            return orig(model, batch, device, *a, **kw)
        loc = fr.f_locals
        need = ("it", "dl", "_train_sampler", "_dpos", "step")
        miss = [k for k in need if k not in loc]
        if miss:
            _die(f"train() no longer has the local(s) {miss} at its loss call (refc_v3_train.py:{fr.f_lineno}): the batch pull must be re-pointed")
        step = int(loc["step"])
        if expect_step is not None and step != int(expect_step):
            _die(f"the trainer's step is {step}, the checkpoint's is {expect_step}: the resume did not restore the step")
        if getattr(model, T._bdc.MODEL_ATTR, None) is not None:
            _die("the built model carries a dose controller: the calibration reads with the controller OFF")
        info = _model_vs_ckpt(model, ckpt_path)
        if info["missing_in_built"] or info["differing"] or not info["added_only_head"]:
            _die(f"the built model is NOT the checkpoint's state + the head: missing {info['missing_in_built'][:3]}, differing {info['differing'][:3]}, "
                 f"added {info['added'][:3]}: the warm restart did not load the checkpoint")
        batches, it = [batch], loc["it"]
        for _ in range(int(n_batches) - 1):
            it, b = T.next_train_batch(it, loc["dl"], loc["_train_sampler"], loc["_dpos"])
            batches.append(b)
        kw2 = dict(kw)
        kw2["log_metrics"] = False                           # the trainer's own replay closures call it this way
        cap.update(model=model, batches=batches, call_kwargs=kw2, device=str(device), step=step, census=info, caller_line=int(fr.f_lineno),
                   w_in_force=float(getattr(model, T._bdc.WEIGHT_ATTR, float("nan"))), orig=orig)
        raise _Done()

    orig_compile = torch.compile
    T.compute_losses_v3 = wrapped
    if not torch.cuda.is_available():                         # a CPU host cannot build the `--trunk-compile` backbone: an identity (no module / state_dict effect)
        torch.compile = lambda fn=None, *a, **k: fn if fn is not None else (lambda g: g)
    try:
        try:
            T.main(list(argv))
        except _Done:
            pass
    finally:
        T.compute_losses_v3 = orig
        torch.compile = orig_compile
    if "model" not in cap:
        _die("train() ended without a training-mode compute_losses_v3 call from train() itself")
    return cap


def _batch_summary(batch) -> dict:
    import torch
    out = {}
    if isinstance(batch, dict):
        for k, v in batch.items():
            if torch.is_tensor(v) and ("id" in str(k).lower() or "clip" in str(k).lower() or "episode" in str(k).lower()) and v.numel() <= 64:
                out[str(k)] = v.detach().cpu().flatten().tolist()
    return out


def _commit() -> str:
    c = os.environ.get("R10BEV_COMMIT")
    if c:
        return c
    try:
        import subprocess
        return subprocess.run(["git", "-C", str(_HERE), "rev-parse", "HEAD"], capture_output=True, text=True, encoding="utf-8", timeout=20).stdout.strip() or "unknown"
    except Exception:                                          # noqa: BLE001
        return "unknown"


def provide(args) -> Provider:
    """``--provider r10bev_provider:provide``: -> the driver's ``Provider`` (args = the driver's parsed namespace: ckpt, argv_json, out, n_readings)."""
    import torch
    t0 = time.time()
    n = int(getattr(args, "n_readings", N_READINGS) or N_READINGS)
    ck, ajson = Path(args.ckpt), Path(args.argv_json)
    if not ck.is_file():
        _die(f"--ckpt {ck} is not a file")
    raw = ajson.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc.get("argv"), list) or not all(isinstance(t, str) for t in doc["argv"]):
        _die(f"{ajson}: no argv list")
    st = torch.load(str(ck), map_location="cpu", weights_only=False, mmap=True)
    ck_step = st.get("step") if isinstance(st, dict) else None
    if not isinstance(st, dict) or not isinstance(st.get("model"), dict):
        _die(f"{ck}: no {{'model': state_dict}}")
    if ck_step is None:
        _die(f"{ck} stores no 'step': cannot prove it is the resume point")
    del st
    wd = Path(os.environ.get("R10BEV_CAL_WORKDIR") or (str(args.out) + ".work"))
    run_dir = wd / ("run_" + time.strftime("%Y%m%dT%H%M%S", time.gmtime()))
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        if MUTATE != "no_resume":
            shutil.copyfile(ck, run_dir / "ckpt.pt")           # the trainer's own resume reads <out>/ckpt.pt
        argv, dep = trainer_argv(doc["argv"], out_dir=str(run_dir))
        import refc_v3_train as T
        cap = capture(T, argv, ck, n_batches=n, expect_step=int(ck_step))
    finally:
        if os.environ.get("R10BEV_CAL_KEEP") != "1":
            shutil.rmtree(str(run_dir), ignore_errors=True)    # own scratch (the ckpt copy): re-creatable from --ckpt
    model, orig, kw, device = cap["model"], cap["orig"], cap["call_kwargs"], cap["device"]
    groups = T._gshare.param_groups(model, {GROUP: T._gshare.GROUP_PREFIXES[GROUP]})
    if not groups.get(GROUP):
        _die(f"the built model has no trainable parameter in the {GROUP!r} group")

    def _mk(b):
        return lambda: orig(model, b, device, **kw)

    meta = {"provider": "r10bev_provider/1", "ckpt_sha256": sha256_file(ck), "ckpt_step": int(ck_step), "trainer_step": cap["step"],
            "argv_json_sha256": hashlib.sha256(raw).hexdigest(), "commit": _commit(), "departures": dep, "trainer_argv": argv,
            "w_in_force": cap["w_in_force"], "model_vs_ckpt": {k: (v if not isinstance(v, list) else v[:8]) for k, v in cap["census"].items()},
            "device": device, "n_batches": len(cap["batches"]), "batch_ids": [_batch_summary(b) for b in cap["batches"]], "caller_line_in_train": cap["caller_line"],
            "group": GROUP, "n_group_params": len(groups[GROUP]), "elapsed_build_s": round(time.time() - t0, 1)}
    return Provider(model=model, groups=groups, traj_weight=float(T.TRAJ_WEIGHT), run_losses=[_mk(b) for b in cap["batches"]], meta=meta)
