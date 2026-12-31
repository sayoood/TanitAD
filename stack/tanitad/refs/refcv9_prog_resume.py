"""refcv9 PR (``--r9-prog-joint``) -- the WSD-branch warm restart that ADMITS the new ``r9_prog.*`` head (BUILD_SPEC B2c).

The branch source (E3's ``ckpt.pt``) has no ``r9_prog.*`` model, optimiser or EMA entries, so the strict resume would REFUSE.
Same shape and the same narrow exemption as ``refcv10_wpi_resume``:

* model: ``strict=False``, but the missing keys must be EXACTLY the head's ``r9_prog.*`` keys and there must be no unexpected key;
* optimiser: the source's groups are loaded group-for-group (the head lives in its OWN LAST group, ``r9_prog``, built by
  ``refcv9_progress.split_head_group``, so every other group holds exactly the source's tensors); the head group keeps the
  CURRENT (fresh) hyper-parameters and gets no state (Adam allocates it lazily);
* EMA: the shadow gains the head's tensors from the LIVE (fresh) values, every other tensor is the checkpoint's.

If the checkpoint ALREADY carries ``r9_prog.*`` (the arm's own later resume) the exemption is not used: strict path.
"""
from __future__ import annotations

from tanitad.refs.refcv9_progress import JOINT_GROUP_NAME, is_refcv9_key


def state_has_new_keys(state: dict) -> bool:
    return any(is_refcv9_key(k) for k in state["model"])


def load_model(model, state_model: dict) -> dict:
    res = model.load_state_dict(state_model, strict=False)
    missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
    # BatchNorm back-fills a missing `num_batches_tracked` itself, so torch does not report it missing
    want = sorted(k for k in model.state_dict() if is_refcv9_key(k) and not k.endswith(".num_batches_tracked"))
    if unexpected or sorted(missing) != want or not want:
        raise SystemExit(f"[r9-prog] warm restart REFUSED: unexpected keys {unexpected[:3]}; missing {sorted(missing)[:3]} "
                         f"(+{max(len(missing) - 3, 0)}) must equal exactly the head's {len(want)} reportable `r9_prog.*` keys")
    return {"new_keys": missing}


def remap_optimizer_state(opt, saved: dict) -> dict:
    """A state dict loadable into `opt` from a checkpoint optimiser saved WITHOUT the head group."""
    sg = saved["param_groups"]
    cur = opt.param_groups
    if not cur or cur[-1].get("name") != JOINT_GROUP_NAME:
        raise SystemExit(f"[r9-prog] optimiser: the built optimiser has no trailing `{JOINT_GROUP_NAME}` group")
    if len(sg) != len(cur) - 1:
        raise SystemExit(f"[r9-prog] optimiser groups: checkpoint {len(sg)} != built {len(cur) - 1} (+ the head group)")
    cur_sd = opt.state_dict()
    new_groups = []
    for gi, (g_old, g_cur) in enumerate(zip(sg, cur[:-1])):
        if len(g_old["params"]) != len(g_cur["params"]):
            raise SystemExit(f"[r9-prog] optimiser group {gi}: the checkpoint has {len(g_old['params'])} tensors, the built "
                             f"group has {len(g_cur['params'])} -- refusing to re-key by position")
        ng = {k: v for k, v in g_old.items() if k != "params"}
        ng["params"] = list(cur_sd["param_groups"][gi]["params"])
        new_groups.append(ng)
    hg = {k: v for k, v in cur_sd["param_groups"][-1].items() if k != "params"}
    hg["params"] = list(cur_sd["param_groups"][-1]["params"])
    new_groups.append(hg)
    # per-tensor state keys: the source numbers its parameters 0..N-1 over its groups; the built optimiser's non-head
    # groups hold the same tensors in the same order, so the indices coincide
    return {"state": dict(saved["state"]), "param_groups": new_groups}


def extend_ema_state(ema_sd: dict, ema, model) -> dict:
    live = ema._live_checked(model)
    sh = dict(ema_sd["shadow"])
    added = []
    for n in live:
        if is_refcv9_key(n) and n not in sh:
            sh[n] = ema.shadow[n].detach().clone()
            added.append(n)
    if not added:
        raise SystemExit("[r9-prog] EMA: the model has no r9_prog tensors missing from the checkpoint's shadow")
    out = dict(ema_sd)
    out["shadow"] = sh
    out["r9_prog_added"] = added
    return out


def warm_resume(model, opt, state: dict) -> dict:
    info = load_model(model, state["model"])
    opt.load_state_dict(remap_optimizer_state(opt, state["opt"]))
    return {"schema": "tanitad.refcv9_prog_resume/1", "new_keys": info["new_keys"], "n_new_keys": len(info["new_keys"]),
            "optimizer": "source groups loaded; the r9_prog group fresh (lazy Adam state)", "ema": "new tensors from live init"}
