"""refcv10 P3 (WP-B ``--wp-index on``) -- the warm restart that ADMITS the declared new modules (``*.wp_index.*``).

A1X-C resumes A1's ``ckpt.pt`` STRICTLY (``model.load_state_dict(state["model"])``, ``opt.load_state_dict(state["opt"])``, EMA
shadow set-equality). The P3 arm is "A1X-C + exactly one lever" from the SAME ``ckpt.pt``, which has no waypoint-index bias head, so
each of the three loads would REFUSE (``--wp-index on`` builds 4 ``WaypointIndexBias`` heads of 552 params each at the default width,
one per decoder layer, and the strict load reports them as missing). Without this module the P3 arm cannot start from A1's
checkpoint at all -- the "built, never run" state of ``--wp-index`` was partly this: the flag was reachable in the trainer and
unreachable from the warm-restart resume. Same shape as ``refcv10_wps_resume`` (R10-WPS), and the same narrow exemption:

* model: ``strict=False``, but the missing keys must be EXACTLY keys containing ``MARK`` and there must be no unexpected key;
* optimiser: the old state is re-keyed BY POSITION (old parameters = current ones minus the new heads, same order inside each
  group); the new parameters get no state (Adam allocates lazily); a group whose old length does not match is REFUSED;
* EMA: the shadow gains the new tensors initialised from the LIVE (fresh) values, every other tensor is the checkpoint's.

If the checkpoint ALREADY carries the new keys (the P3 arm's own later resume) the exemption is not used: strict path.
"""
from __future__ import annotations

MARK = ".wp_index."


def _is_new(name: str) -> bool:
    return MARK in name


def state_has_new_keys(state: dict) -> bool:
    return any(_is_new(k) for k in state["model"])


def load_model(model, state_model: dict) -> dict:
    """strict=False with the two exact-set conditions. Returns {"new_keys": [...]}."""
    res = model.load_state_dict(state_model, strict=False)
    missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
    bad_missing = [k for k in missing if not _is_new(k)]
    if unexpected or bad_missing:
        raise SystemExit(f"[p3-wpi] warm restart REFUSED: unexpected keys {unexpected[:3]}, missing non-wp_index keys {bad_missing[:3]} "
                         f"(only `*{MARK}*` may be absent from A1's ckpt.pt)")
    if not missing:
        raise SystemExit("[p3-wpi] warm restart: the model has no `wp_index` keys missing from the checkpoint -- use the strict resume")
    return {"new_keys": missing}


def remap_optimizer_state(opt, saved: dict, model) -> dict:
    """Build a state dict loadable into `opt` from a checkpoint optimiser saved WITHOUT the new heads' parameters."""
    new_ids = {id(p) for n, p in model.named_parameters() if _is_new(n)}
    sg = saved["param_groups"]
    if len(sg) != len(opt.param_groups):
        raise SystemExit(f"[p3-wpi] optimiser groups: checkpoint {len(sg)} != built {len(opt.param_groups)}")
    cur_sd = opt.state_dict()
    new_state, new_groups = {}, []
    for gi, (g_old, g_cur) in enumerate(zip(sg, opt.param_groups)):
        old_in_cur = [p for p in g_cur["params"] if id(p) not in new_ids]
        if len(old_in_cur) != len(g_old["params"]):
            raise SystemExit(f"[p3-wpi] optimiser group {gi}: the checkpoint has {len(g_old['params'])} tensors, the built group has "
                             f"{len(old_in_cur)} non-wp_index tensors -- refusing to re-key by position")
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
        if _is_new(n) and n not in sh:
            sh[n] = ema.shadow[n].detach().clone()
            added.append(n)
    if not added:
        raise SystemExit("[p3-wpi] EMA: the model has no wp_index tensors missing from the checkpoint's shadow")
    out = dict(ema_sd)
    out["shadow"] = sh
    out["p3_wpi_added"] = added
    return out


def warm_resume(model, opt, state: dict) -> dict:
    """The model + optimiser half of the exempt resume (the EMA half runs where the EMA exists). Returns a record for config.json."""
    info = load_model(model, state["model"])
    opt.load_state_dict(remap_optimizer_state(opt, state["opt"], model))
    return {"schema": "tanitad.refcv10_wpi_resume/1", "new_keys": info["new_keys"], "n_new_keys": len(info["new_keys"]),
            "optimizer": "re-keyed by position; new params fresh (lazy Adam state)", "ema": "new tensors from live init"}
