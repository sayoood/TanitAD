"""refcv10 R10-BEV -- the warm restart that ADMITS one declared new module (`_perception.r10_bev_sem.*`).

A1X-C resumes A1's `ckpt.pt` STRICTLY (`model.load_state_dict(state["model"])`, `opt.load_state_dict(state["opt"])`, EMA
shadow set-equality). R10-BEV is "A1X-C + exactly one lever" from the SAME `ckpt.pt`, which has no BEV semantic head, so each of the
three loads would refuse. This module is the narrow exemption, and nothing more:

* model: `strict=False`, but the missing keys must be EXACTLY the keys under `NEW_PREFIX` and there must be no unexpected key;
* optimiser: the old state is re-keyed BY POSITION (the old parameters are the current ones minus the new module's, in the
  same order inside each group); the new parameters get no state (Adam allocates lazily); the group hyper-parameters are the
  checkpoint's. A group whose old length does not match is REFUSED;
* EMA: the shadow gains the new tensors initialised from the LIVE (fresh) values, every other tensor is the checkpoint's.

If the checkpoint ALREADY carries the new keys (R10-BEV's own later resume) the exemption is not used: the caller takes the
strict path of A1X-C.
"""
from __future__ import annotations

NEW_PREFIX = "_perception.r10_bev_sem."


def state_has_new_keys(state: dict) -> bool:
    return any(k.startswith(NEW_PREFIX) for k in state["model"])


def load_model(model, state_model: dict) -> dict:
    """strict=False with the two exact-set conditions. Returns {"new_keys": [...]}."""
    res = model.load_state_dict(state_model, strict=False)
    missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
    bad_missing = [k for k in missing if not k.startswith(NEW_PREFIX)]
    if unexpected or bad_missing:
        raise SystemExit(f"[r10-bev] warm restart REFUSED: unexpected keys {unexpected[:3]}, missing non-r10-bev keys {bad_missing[:3]} "
                         f"(only `{NEW_PREFIX}*` may be absent from A1's ckpt.pt)")
    if not missing:
        raise SystemExit("[r10-bev] warm restart: the model has no `r10_bev_sem` keys missing from the checkpoint -- use the strict resume")
    return {"new_keys": missing}


def remap_optimizer_state(opt, saved: dict, model) -> dict:
    """Build a state dict loadable into `opt` from a checkpoint optimiser saved WITHOUT the new head's parameters."""
    new_ids = {id(p) for n, p in model.named_parameters() if n.startswith(NEW_PREFIX)}
    sg = saved["param_groups"]
    if len(sg) != len(opt.param_groups):
        raise SystemExit(f"[r10-bev] optimiser groups: checkpoint {len(sg)} != built {len(opt.param_groups)}")
    cur_sd = opt.state_dict()
    new_state, new_groups, cur_index = {}, [], 0
    for gi, (g_old, g_cur) in enumerate(zip(sg, opt.param_groups)):
        old_in_cur = [p for p in g_cur["params"] if id(p) not in new_ids]
        if len(old_in_cur) != len(g_old["params"]):
            raise SystemExit(f"[r10-bev] optimiser group {gi}: the checkpoint has {len(g_old['params'])} tensors, the built group has "
                             f"{len(old_in_cur)} non-r10-bev tensors -- refusing to re-key by position")
        cur_ids = cur_sd["param_groups"][gi]["params"]
        pos = {id(p): cur_ids[k] for k, p in enumerate(g_cur["params"])}
        for p_old_idx, p in zip(g_old["params"], old_in_cur):
            if p_old_idx in saved["state"]:
                new_state[pos[id(p)]] = saved["state"][p_old_idx]
        ng = {k: v for k, v in g_old.items() if k != "params"}
        ng["params"] = list(cur_ids)
        new_groups.append(ng)
    return {"state": new_state, "param_groups": new_groups}


def extend_ema_state(ema_sd: dict, ema, model) -> dict:
    """Return a copy of the checkpoint's EMA state whose shadow also holds the new tensors (from the live fresh values)."""
    live = ema._live_checked(model)
    sh = dict(ema_sd["shadow"])
    added = []
    for n, t in live.items():
        if n.startswith(NEW_PREFIX) and n not in sh:
            sh[n] = ema.shadow[n].detach().clone()
            added.append(n)
    if not added:
        raise SystemExit("[r10-bev] EMA: the model has no r10-bev tensors missing from the checkpoint's shadow")
    out = dict(ema_sd)
    out["shadow"] = sh
    out["r10_bev_added"] = added
    return out


def warm_resume(model, opt, state: dict) -> dict:
    """The model + optimiser half of the exempt resume (the EMA half runs where the EMA exists). Returns a record for config.json."""
    info = load_model(model, state["model"])
    opt.load_state_dict(remap_optimizer_state(opt, state["opt"], model))
    return {"schema": "tanitad.refcv10_bev_resume/1", "new_keys": info["new_keys"], "n_new_keys": len(info["new_keys"]),
            "optimizer": "re-keyed by position; new params fresh (lazy Adam state)", "ema": "new tensors from live init"}
