"""r9_l2sp_grad_provider.py -- FAM-1 FL2: the REAL-model provider of ``r9_l2sp_calibrate.py --grads FILE`` (MM 4a3d05, 2026-11-30; hold_r9_l2sp_provider, BRANCH-MODE revision).

WHAT IT PRODUCES: ``{param_name: grad}`` for exactly the trainable ``core.encoder.*`` parameters (``r9_l2sp_calibrate.encoder_grads``): the gradient of EVERY NON-ANCHOR loss term of the
branch's FIRST training batch, at the branch's own step-0 state (E3's step-60,500 ``ckpt.pt``), with the L2-SP term ABSENT. ``r9_l2sp_calibrate.py --grads <this file>`` then solves lambda.

HOW (nothing is re-implemented): the REAL ``refc_v3_train.main`` runs in BRANCH MODE on the FL2 argv exactly as launched -- ``--wsd-branch-from`` (re-pointed at ``--model-ckpt``, an exempt key),
``--wsd-branch-decay`` and ``--steps`` untouched -- with ONLY the two FL2 flags removed. The trainer's own resume then restores the model, the optimiser, the step, the RNG streams, the data
position AND the map-dose controller's in-force weight (``map_dose_ctl.resume_guard``). (The first revision ran a PLAIN gate-smoke and loaded only the model state_dict: the controller, the step
and the data position were at their step-0 values, so the map term ran at the argv's INITIAL w = 25 instead of the in-force ~1.8, inflating g_o ~10x. REFUSED by construction now.)
``compute_losses_v3`` is wrapped (a module attribute, as the gate's capture does). On the FIRST training-mode call made from ``train()`` itself:
  (a) every tensor of the built model must EQUAL the source ckpt's ``model`` entry, bit for bit;   (b) the trainer's current ``step`` must equal the source step;
  then the call runs, NO L2-SP contribution may exist (no anchor, no weight, no ``trunk_l2sp*`` key), ``encoder_grads`` of ``losses["loss"]`` is taken, and ``train()`` is ended with a private
  exception: no optimiser step is ever taken. The in-force ``w_map_hires`` (the model attribute and the controller's ``w_eff``), the step and the lr are logged in the sidecar.

``lr_schedule.branch_preflight`` (lr_schedule.py:256, called at refc_v3_train.py:9955) compares EVERY parsed key except ``out, steps, wsd_branch_from, wsd_branch_decay, save_at`` (BRANCH_EXEMPT,
lr_schedule.py:47) against the source run's ``config.json`` beside the ckpt. So the provider changes no flag: no ``--device`` (auto -> cpu under CUDA_VISIBLE_DEVICES=-1; asserted at the call),
no ``--workers``, no data-path remap, no ``--trunk-compile`` removal (``torch.compile`` is made an identity for the capture instead: it wraps the backbone CALL and touches neither the module
tree nor the state_dict). Run it WHERE E3's data and the captured ckpt (with its ``config.json``) live: the argv's own paths must resolve.

REFUSES: an argv that is not an FL2 argv; a ckpt whose step is not the branch source step (``--expect-step`` overrides it for a labelled stand-in; a ckpt with no stored step is refused);
a built model that differs from the ckpt, or a trainer step that differs from the ckpt step; a built ``core.encoder`` trainable set that differs from ``fam1_levers.trainable_encoder_params``;
any device but cpu; ``--batch-index`` != 0 (a later batch follows optimiser steps).

usage (PYTHONPATH containing stack and stack/scripts; CUDA_VISIBLE_DEVICES=-1; cwd = the launch tree):
  python r9_l2sp_grad_provider.py --argv-json stack/ops/runs.d/r9e3_K2DC02_fl2.argv.json --model-ckpt <e3_s60500/ckpt.pt> --out grads.pt
  python r9_l2sp_calibrate.py --model-ckpt <e3_s60500/ckpt.pt> --ref-ckpt <ckpt_ema_48852.pt> --grads grads.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SCHEMA = "r9-l2sp-grad-provider-v2-branch"
ARGV_SCHEMA, FL2_PROFILE = "r9fam1-argv-v1", "refcv9-full-fl2"
FLAG_L2SP, FLAG_REF, FLAG_BRANCH, FLAG_BRANCH_DECAY = "--w-trunk-l2sp", "--r9-trunk-l2sp-ref", "--wsd-branch-from", "--wsd-branch-decay"
DUMMY_LAMBDA = "1.0"                                    # only the MUTATION arm (keep_anchor) uses it
_TAG = "[r9-l2sp-provider]"


class _Done(Exception):
    """Ends ``train()`` right after the gradient was taken (never escapes ``capture_first_step``)."""


def _die(msg: str):
    raise SystemExit("%s %s" % (_TAG, msg))


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------------------- the doc
def load_fl2_doc(path) -> tuple:
    """-> (doc, sha256 of the file's bytes). REFUSES anything that is not the FL2 branch argv doc."""
    raw = Path(path).read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("schema") != ARGV_SCHEMA or doc.get("profile") != FL2_PROFILE:
        _die("%s is not an FL2 argv doc (schema %r, profile %r; want %r / %r)" % (path, doc.get("schema"), doc.get("profile"), ARGV_SCHEMA, FL2_PROFILE))
    argv = doc.get("argv")
    if not isinstance(argv, list) or not all(isinstance(t, str) for t in argv):
        _die("%s: no argv list" % path)
    import launch_gate as LG
    for f in (FLAG_L2SP, FLAG_REF, FLAG_BRANCH):
        if not LG.has_flag(argv, f):
            _die("%s: the argv carries no %s: not an FL2 branch argv" % (path, f))
    return doc, hashlib.sha256(raw).hexdigest()


def trainer_argv(doc_argv: list, *, out_dir: str, model_ckpt: str, keep_anchor: bool = False, _mutation_drop_branch: bool = False) -> tuple:
    """-> (argv, departures): the FL2 launch argv with ONLY the two FL2 flags removed, ``--out`` re-pointed at a scratch dir and ``--wsd-branch-from`` re-pointed at ``model_ckpt`` (both exempt
    keys of ``lr_schedule.BRANCH_EXEMPT``). ``keep_anchor`` / ``_mutation_drop_branch`` are the MUTATION arms of the tests (anchor left attached / the branch flags dropped = the old plain smoke)."""
    import launch_gate as LG
    dep: dict = {}
    base = list(doc_argv)
    if keep_anchor:
        base = LG.set_flag(base, FLAG_L2SP, [DUMMY_LAMBDA])
        dep["MUTATION keep_anchor"] = "the FL2 flags stay: the anchor IS attached"
    else:
        base = LG.set_flag(LG.set_flag(base, FLAG_L2SP, None), FLAG_REF, None)
        dep["FL2 flags"] = "%s / %s REMOVED: the anchor is never attached (the lambda is irrelevant)" % (FLAG_L2SP, FLAG_REF)
    if _mutation_drop_branch:
        base = LG.set_flag(LG.set_flag(base, FLAG_BRANCH, None), FLAG_BRANCH_DECAY, None)
        dep["MUTATION drop_branch"] = "the branch flags are dropped: a PLAIN run (the first revision's design)"
    else:
        was = LG.flag_values(base, FLAG_BRANCH)
        if was != [str(model_ckpt)]:
            dep[FLAG_BRANCH] = "%s -> %s (exempt key; the ckpt copy this host holds, with its config.json beside it)" % ((was or ["<none>"])[0], model_ckpt)
        base = LG.set_flag(base, FLAG_BRANCH, [str(model_ckpt)])
    was_out = LG.flag_values(base, "--out")
    dep["--out"] = "%s -> %s (exempt key; scratch)" % ((was_out or ["<none>"])[0], out_dir)
    return LG.set_flag(base, "--out", [str(out_dir)]), dep


# ---------------------------------------------------------------------------------------------------------------------------- the capture
def _scalar_terms(losses: dict) -> dict:
    import torch
    out = {}
    for k, v in losses.items():
        if torch.is_tensor(v) and v.numel() == 1:
            out[str(k)] = float(v.detach().float().cpu())
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[str(k)] = float(v)
    return out


def _batch_summary(batch) -> dict:
    import torch
    keys, ids = [], {}
    if isinstance(batch, dict):
        for k, v in batch.items():
            keys.append("%s:%s" % (k, ("tensor%s/%s" % (list(v.shape), str(v.dtype).replace("torch.", ""))) if torch.is_tensor(v) else type(v).__name__))
            if "id" in str(k).lower() or "clip" in str(k).lower() or "episode" in str(k).lower():
                if torch.is_tensor(v) and v.numel() <= 256:
                    ids[str(k)] = v.detach().cpu().flatten().tolist()
                elif isinstance(v, (list, tuple)) and len(v) <= 256:
                    ids[str(k)] = [x if isinstance(x, (int, str)) else str(x) for x in v]
    return {"keys": sorted(keys), "ids": ids}


def _num(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def capture_first_step(T, argv: list, source_path, *, expect_step: int, enforce_anchor_absent: bool = True, enforce_state: bool = True) -> dict:
    """Run the REAL ``T.main(argv)`` (branch mode) and end it at the first training-mode ``compute_losses_v3`` call made from ``train()``: check (a) model == the source ckpt's ``model`` bit for
    bit and (b) the trainer's ``step`` == ``expect_step``, then take the gradient of the loss on the core.encoder. ``enforce_*=False`` are the MUTATION arms only."""
    import torch
    import r9_l2sp_calibrate as CAL
    from tanitad.train import fam1_levers as F
    cap: dict = {}
    orig = T.compute_losses_v3

    def wrapped(model, batch, device, *a, **kw):
        fr = sys._getframe(1)
        if not model.training or "grads" in cap or fr.f_code.co_name != "train":
            return orig(model, batch, device, *a, **kw)
        cap["caller_line"] = int(fr.f_lineno)
        if str(device) != "cpu":
            _die("the training call runs on device %r: the provider is CPU only (CUDA_VISIBLE_DEVICES=-1, no --device in the argv)" % (device,))
        loc = fr.f_locals
        step, dose, opt = loc.get("step"), loc.get("_dose"), loc.get("opt")
        cap["in_force"] = {"step": None if step is None else int(step), "w_map_hires": _num(getattr(model, "_w_map_hires", None)), "dose_w_eff": _num(getattr(dose, "w_eff", None)),
                           "lr": None if opt is None else [float(g["lr"]) for g in opt.param_groups][:3]}
        src = torch.load(str(source_path), map_location="cpu", weights_only=False, mmap=True)["model"]
        bad = []
        sd = model.state_dict()
        if set(sd) != set(src):
            bad.append("key sets differ (%d vs %d)" % (len(sd), len(src)))
        else:
            bad += [k for k, v in sd.items() if v.shape != src[k].shape or not torch.equal(v.detach().cpu(), src[k])]
        cap["model_equals_source"] = not bad
        cap["step_equals_source"] = step is not None and int(step) == int(expect_step)
        if enforce_state:
            if bad:
                _die("the built model is NOT the source ckpt's state (%d differing tensors, e.g. %s): the branch did not resume it" % (len(bad), bad[:3]))
            if not cap["step_equals_source"]:
                _die("the trainer's step is %r, the source step is %d: the branch did not resume at the source step" % (step, expect_step))
        want = set(F.trainable_encoder_params(model))
        if not want:
            _die("the built model has no trainable core.encoder parameter: nothing to take a gradient on")
        if enforce_anchor_absent:
            for attr in (F.MODEL_ATTR_ANCHOR, F.MODEL_ATTR_W, F.MODEL_ATTR_REF):
                if getattr(model, attr, None) is not None:
                    _die("model.%s is set before the forward: the L2-SP term is NOT absent" % attr)
        cap["rng_before"] = T.rng_state_capture(model)
        cap["buffers_before"] = {n: b.detach().clone() for n, b in model.named_buffers()}      # a forward mutates buffers (BN stats, ...): a replay must start from these too
        losses = orig(model, batch, device, *a, **kw)
        if enforce_anchor_absent:
            bad_k = sorted(k for k in losses if str(k).startswith(F.LOSS_KEY))
            if bad_k:
                _die("the loss dict carries L2-SP contribution key(s) %s: the term must be ABSENT" % bad_k)
        grads = CAL.encoder_grads(model, losses["loss"])
        if set(grads) != want:
            _die("the gradient names differ from fam1_levers.trainable_encoder_params: %d vs %d tensors" % (len(grads), len(want)))
        cap.update(model=model, batch=batch, call_kwargs=dict(kw), device=str(device), losses=_scalar_terms(losses), grads=grads, loss=float(losses["loss"].detach().float()),
                   n_encoder_trainable=len(want))
        raise _Done()

    # `--trunk-compile` wraps the backbone CALL (no module / state_dict effect) and needs a C++ toolchain on a CPU host: an identity for the capture, since the argv may not change
    orig_compile = torch.compile

    def _identity_compile(fn=None, *a, **k):
        return fn if fn is not None else (lambda g: g)
    T.compute_losses_v3 = wrapped
    torch.compile = _identity_compile
    try:
        try:
            T.main(list(argv))
        except _Done:
            pass
    finally:
        T.compute_losses_v3 = orig
        torch.compile = orig_compile
    if "grads" not in cap:
        _die("train() ended without a training-mode compute_losses_v3 call from train() itself")
    return cap


def restore_forward_state(T, cap: dict) -> None:
    """Put the captured model back to what the provider's forward started from (every RNG stream, every buffer) so a replay of the same call reproduces it. Used by the tests."""
    import torch
    T.rng_state_restore(cap["rng_before"], cap["model"])
    with torch.no_grad():
        for n, b in cap["model"].named_buffers():
            b.copy_(cap["buffers_before"][n])


# ---------------------------------------------------------------------------------------------------------------------------------- the run
def _peak_rss_mb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(float(getattr(mi, "peak_wset", mi.rss)) / 1e6, 1)
    except Exception:                                                      # noqa: BLE001
        return None


def provide(doc_path, model_ckpt, *, work_dir, expect_step=None, ckpt_sha256=None, batch_index: int = 0, device: str = "cpu", allow_unstamped_step: bool = False,
            _mutation_keep_anchor: bool = False, _mutation_drop_branch: bool = False) -> dict:
    """The whole provider. Returns the capture dict plus ``sidecar``. The ``_mutation_*`` switches are the mutation arms of the tests (absence / state checks off)."""
    import torch
    if device != "cpu":
        _die("--device %r: the provider is CPU only" % device)
    if int(batch_index) != 0:
        _die("--batch-index %r: only 0 is supported (a later batch would follow optimiser steps, i.e. a different theta)" % (batch_index,))
    if torch.cuda.is_available():
        _die("CUDA is visible: set CUDA_VISIBLE_DEVICES=-1 (on Windows an EMPTY value deletes the variable)")
    doc, doc_sha = load_fl2_doc(doc_path)
    import launch_gate as LG
    import r9_fam1_make_argv as MK
    want_step = MK.SRC_STEP if expect_step is None else int(expect_step)
    src_flag = LG.flag_values(doc["argv"], FLAG_BRANCH)
    t0 = time.time()
    if not (Path(model_ckpt).parent / "config.json").is_file():
        _die("%s has no config.json beside it: lr_schedule.branch_preflight checks the branch argv against the source run's config" % model_ckpt)
    st = torch.load(str(model_ckpt), map_location="cpu", weights_only=False, mmap=True)
    got_step = st.get("step") if isinstance(st, dict) else None
    if not isinstance(st, dict) or not isinstance(st.get("model"), dict) or not st["model"]:
        _die("%s: no {'model': state_dict}" % model_ckpt)
    del st
    if got_step is None and not allow_unstamped_step:
        _die("%s stores no 'step': cannot prove it is the branch source (step %d); pass --allow-unstamped-step to accept it" % (model_ckpt, want_step))
    if got_step is not None and int(got_step) != want_step:
        _die("%s is at step %s, the argv's branch source (%s) is step %d (--expect-step overrides it for a labelled stand-in)" % (model_ckpt, got_step, src_flag, want_step))
    ck_sha = sha256_file(model_ckpt)
    if ckpt_sha256 and ck_sha != ckpt_sha256:
        _die("%s sha256 %s != the expected %s" % (model_ckpt, ck_sha, ckpt_sha256))
    wd = Path(work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    run_dir = wd / ("run_" + time.strftime("%Y%m%dT%H%M%S", time.gmtime()))
    argv, dep = trainer_argv(doc["argv"], out_dir=str(run_dir), model_ckpt=str(model_ckpt), keep_anchor=_mutation_keep_anchor, _mutation_drop_branch=_mutation_drop_branch)
    import refc_v3_train as T
    cap = capture_first_step(T, argv, model_ckpt, expect_step=want_step, enforce_anchor_absent=not _mutation_keep_anchor, enforce_state=not _mutation_drop_branch)
    cap["sidecar"] = {
        "schema": SCHEMA, "mode": "branch", "SMOKE_LABEL": "provider output; a smoke number is never a result",
        "argv_json": str(doc_path), "argv_sha256": doc_sha, "arm": doc.get("arm"), "branch_source_flag": src_flag,
        "model_ckpt": str(model_ckpt), "ckpt_sha256": ck_sha, "ckpt_step": None if got_step is None else int(got_step), "expected_step": want_step,
        "in_force": cap["in_force"], "model_equals_source": cap["model_equals_source"], "step_equals_source": cap["step_equals_source"],
        "batch_index": 0, "batch": _batch_summary(cap["batch"]), "device": cap["device"], "dtype": sorted({str(g.dtype) for g in cap["grads"].values()}),
        "loss": cap["loss"], "terms": cap["losses"], "n_tensors": len(cap["grads"]), "n_elements": int(sum(g.numel() for g in cap["grads"].values())),
        "anchor_absent": not _mutation_keep_anchor, "caller_line_in_train": cap["caller_line"], "trainer_argv": argv, "departures": dep,
        "elapsed_s": round(time.time() - t0, 1), "peak_rss_mb": _peak_rss_mb(), "run_dir": str(run_dir)}
    return cap


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FAM-1 FL2: the non-anchor core.encoder gradient of the branch's first batch at the branch source state (the input of r9_l2sp_calibrate.py --grads).")
    ap.add_argument("--argv-json", required=True, help="the FL2 runs.d doc (stack/ops/runs.d/r9e3_K2DC02_fl2.argv.json)")
    ap.add_argument("--model-ckpt", required=True, help="the branch source ckpt.pt (full state, with the source run's config.json beside it)")
    ap.add_argument("--out", required=True, help="the torch file {param_name: grad}; a JSON sidecar is written beside it (<out>.json)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-index", type=int, default=0)
    ap.add_argument("--expect-step", type=int, default=None, help="the source step the ckpt must carry (default: r9_fam1_make_argv.SRC_STEP); override ONLY for a labelled stand-in")
    ap.add_argument("--ckpt-sha256", default=None, help="the ckpt's expected sha256 (the capture's SHA256 file)")
    ap.add_argument("--allow-unstamped-step", action="store_true")
    ap.add_argument("--work-dir", default=None, help="the trainer's scratch --out parent (it stages a COPY of the ckpt there: needs ckpt-size room; delete it afterwards)")
    a = ap.parse_args(argv)
    import torch
    cap = provide(a.argv_json, a.model_ckpt, work_dir=a.work_dir or (str(a.out) + ".work"), expect_step=a.expect_step, ckpt_sha256=a.ckpt_sha256, batch_index=a.batch_index,
                  device=a.device, allow_unstamped_step=a.allow_unstamped_step)
    torch.save({k: v.detach().cpu() for k, v in cap["grads"].items()}, a.out)
    side = dict(cap["sidecar"])
    side["grads_file"] = str(a.out)
    side["grads_sha256"] = sha256_file(a.out)
    with open(str(a.out) + ".json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(side, f, indent=1)
    print(json.dumps({k: side[k] for k in ("argv_sha256", "ckpt_sha256", "ckpt_step", "in_force", "loss", "n_tensors", "n_elements", "elapsed_s", "peak_rss_mb", "anchor_absent")}, indent=1))
    print("WROTE %s (+ .json)" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
