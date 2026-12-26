"""refcv10 S3 (WP5) -- the UNION warm restart: one exemption for SEVERAL admitted levers at once.

Today every warm restart admits ONE head set. The trainer refuses more than one at
``stack/scripts/refc_v3_train.py:11483-11488`` and picks the exemption through an exclusive ``if/elif`` chain
(``:11492-11519``), one module per lever (``refcv10_resume`` / ``refcv10_bev_resume`` / ``refcv10_wps_resume`` /
``refcv10_wpi_resume``). S3 composes the admitted S2 levers plus L8-A's modules on A1's step-12,478 checkpoint
(SPEC_REFCV10_S3.md sec. 1.2 item 3, sec. 2.6). This module is the replacement, and it is as narrow as the four it replaces:

* model: ``strict=False``; the missing keys must be EXACTLY the union of the DECLARED groups of the admitted levers
  (every admitted lever contributes at least one missing key, no missing key lies outside the union) and there must be
  no unexpected key. Anything else REFUSES, naming the key;
* optimiser: the old state is re-keyed BY POSITION (old parameters = the built ones minus the union's, in the same order
  inside each group); the new parameters get no state (Adam allocates lazily); the group hyper-parameters are the
  checkpoint's; a group whose old length does not match REFUSES;
* EMA: the shadow gains the new tensors from the LIVE fresh values, every other tensor is the checkpoint's;
* a checkpoint that carries SOME but not ALL of the declared groups REFUSES (a half-warm state has no defined meaning); one
  that carries ALL of them is the arm's own later resume and takes the strict path (``needs_warm_restart`` is False);
* the dose-controller resume guards keep their exemption through ``needs_warm_restart`` (``:11489-11491``); the refcv9
  branch (``:11512-11516``) and the strict path (``:11517-11519``) are untouched by this module.

Not wired here (WP8 owns ``refc_v3_train.py``). The per-lever modules stay as they are; ``test_r10_s3_resume.py`` pins that
the prefixes below are the ones they define and that a single-lever union equals the per-lever module bit for bit.

MM questions (not decided here)
-------------------------------
MM answer (2026-12-10): Q-A DONE -- `_TGP_PREFIXES` now imports `refcv10_tgp.KEY_PREFIXES` (WP2, landed 043f2b0b); the spec text and WP2 agreed exactly.
Q-A. L8-A's declared groups are taken from SPEC sec. 2.1 line 292 (``r10_tgp.*``, ``core.decoder.r10_goal_mod.*``,
     ``core.decoder.r10_goal_sel.*``). WP2's ``refcv10_tgp.py`` does not exist at this tip: when it lands, replace
     ``_TGP_PREFIXES`` by its constants (the test pins the spec's names until then). Which of L8-C's keys (``str_goal_head``,
     ``gstr_film``) are new is answered by the spec: NONE (A1's checkpoint already holds them, sec. 2.3), so they are not
     declared here and an unexpected change to them REFUSES.
Q-B. The ``r10_scr`` prefix ``core.decoder.r10_scr.``, the BEV prefix ``_perception.r10_bev_sem.`` and the WPS prefix
     ``_perception.r10_wps.`` are imported from the per-lever modules, so they cannot drift.
"""
from __future__ import annotations

from dataclasses import dataclass

from tanitad.refs import refcv10_bev_resume as _bev
from tanitad.refs import refcv10_resume as _scr
from tanitad.refs import refcv10_wpi_resume as _wpi
from tanitad.refs import refcv10_wps_resume as _wps

SCHEMA = "tanitad.refcv10_s3_resume/1"
_TAG = "[r10-s3]"

#: SPEC_REFCV10_S3.md sec. 2.1 (line 292): the new keys of L8-A. UNVERIFIED against WP2's module (not yet written), see Q-A.
from tanitad.refs import refcv10_tgp as _tgp  # noqa: E402  (MM 2026-12-10, Q-A: WP2 landed at 043f2b0b; its own constant, so it cannot drift)
_TGP_PREFIXES = tuple(_tgp.KEY_PREFIXES)

#: MM 4a3d05 2026-12-11 (MEASURED by the warm-restart rehearsal on A1's REAL ckpt.pt, md5 ab27768c): A1 trained under `--no-strategic`, so
#: the six modules `--r10-strategic-tac` re-opens are IN A1's state_dict (init values: `gstr_film` / `nav_to_str` exactly 0) but in
#: NEITHER its optimiser (822 params) NOR its EMA shadow (1,035 tensors). They are not NEW keys (the strict load takes them, bit-exact),
#: so the union cannot hold them; they are a separate DECLARED set: excluded from the by-position re-key (fresh Adam state, as a frozen
#: parameter never had any), and their EMA shadow starts from the loaded values. The set is WP8's own constant (the bypass exemption,
#: SPEC 8.1 Q11), so the two cannot drift. Empty unless the lever is on (`reopened_for`).
from tanitad.train.declared_vs_built import R10_STR_TAC_REOPENED as _STR_REOPENED  # noqa: E402


def reopened_for(args) -> tuple:
    """The re-opened module paths of this launch: the six strategic modules when `--r10-strategic-tac` is on, else ()."""
    return tuple(_STR_REOPENED) if bool(getattr(args, "r10_strategic_tac", False)) else ()


def _in_reopened(name: str, reopened) -> bool:
    return any(name == p or name.startswith(p + ".") for p in reopened)


@dataclass(frozen=True)
class Lever:
    """One lever's DECLARED new-key group: a key is new iff it starts with a prefix or contains a mark."""
    name: str
    prefixes: tuple = ()
    marks: tuple = ()

    def matches(self, key: str) -> bool:
        return any(key.startswith(p) for p in self.prefixes) or any(m in key for m in self.marks)


LEVERS = {
    "r10_scr": Lever("r10_scr", prefixes=(_scr.NEW_PREFIX,)),
    "r10_bev": Lever("r10_bev", prefixes=(_bev.NEW_PREFIX,)),
    "r10_wps": Lever("r10_wps", prefixes=(_wps.NEW_PREFIX,)),
    "p3_wpi": Lever("p3_wpi", marks=(_wpi.MARK,)),
    "r10_tgp": Lever("r10_tgp", prefixes=_TGP_PREFIXES),
}


def declared(admitted) -> tuple:
    """The admitted ``Lever`` objects, in a fixed order. REFUSES an empty or unknown set (an undeclared lever has no prefix)."""
    names = list(admitted)
    if not names:
        raise SystemExit(f"{_TAG} union warm restart: no admitted lever -- use the strict resume")
    unknown = [n for n in names if n not in LEVERS]
    if unknown or len(set(names)) != len(names):
        raise SystemExit(f"{_TAG} union warm restart REFUSED: unknown or duplicate lever(s) {unknown or names} (declared: {sorted(LEVERS)})")
    return tuple(LEVERS[n] for n in sorted(names))


def is_declared(key: str, admitted) -> bool:
    return any(lv.matches(key) for lv in declared(admitted))


def carried_groups(state: dict, admitted) -> dict:
    """``{lever: True/False}``: does the checkpoint already hold any key of the lever's group."""
    return {lv.name: any(lv.matches(k) for k in state["model"]) for lv in declared(admitted)}


def needs_warm_restart(state: dict, admitted) -> bool:
    """True: no declared group is in the checkpoint (A1's) -> the union exemption. False: ALL are (the arm's own resume) -> strict.
    A mixture REFUSES."""
    carried = carried_groups(state, admitted)
    have = sorted(n for n, v in carried.items() if v)
    if not have:
        return True
    if len(have) == len(carried):
        return False
    lack = sorted(n for n, v in carried.items() if not v)
    raise SystemExit(f"{_TAG} warm restart REFUSED: the checkpoint carries the groups of {have} but not of {lack} -- a half-warm "
                     "state has no defined meaning (resume strictly with all declared levers, or start from a checkpoint with none)")


def load_model(model, state_model: dict, admitted) -> dict:
    """strict=False with the exact-set conditions. Returns ``{"new_keys": [...], "by_lever": {...}}``."""
    levers = declared(admitted)
    res = model.load_state_dict(state_model, strict=False)
    missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
    outside = [k for k in missing if not any(lv.matches(k) for lv in levers)]
    if unexpected or outside:
        raise SystemExit(f"{_TAG} warm restart REFUSED: unexpected keys {unexpected[:3]}, missing keys outside the declared union "
                         f"{outside[:3]} (only the groups of {[lv.name for lv in levers]} may be absent from A1's ckpt.pt)")
    by_lever = {lv.name: [k for k in missing if lv.matches(k)] for lv in levers}
    empty = sorted(n for n, ks in by_lever.items() if not ks)
    if empty:
        raise SystemExit(f"{_TAG} warm restart REFUSED: declared lever(s) {empty} have no key missing from the checkpoint -- the "
                         "model did not build them (a declared lever that is not built is a launch blocker)")
    return {"new_keys": missing, "by_lever": by_lever}


def remap_optimizer_state(opt, saved: dict, model, admitted, reopened=()) -> dict:
    """A state dict loadable into ``opt`` from a checkpoint optimiser saved WITHOUT the union's parameters (re-keyed by position).
    ``reopened``: module paths FROZEN in the source run (in its state_dict, not in its optimiser): excluded from the re-key like the
    union's, so they start with fresh Adam state. A source that DID train them has them in its groups, and the count then REFUSES."""
    levers = declared(admitted)
    new_ids = {id(p) for n, p in model.named_parameters() if any(lv.matches(n) for lv in levers) or _in_reopened(n, reopened)}
    sg = saved["param_groups"]
    if len(sg) != len(opt.param_groups):
        raise SystemExit(f"{_TAG} optimiser groups: checkpoint {len(sg)} != built {len(opt.param_groups)}")
    cur_sd = opt.state_dict()
    new_state, new_groups = {}, []
    for gi, (g_old, g_cur) in enumerate(zip(sg, opt.param_groups)):
        old_in_cur = [p for p in g_cur["params"] if id(p) not in new_ids]
        if len(old_in_cur) != len(g_old["params"]):
            raise SystemExit(f"{_TAG} optimiser group {gi}: the checkpoint has {len(g_old['params'])} tensors, the built group has "
                             f"{len(old_in_cur)} non-union tensors (re-opened excluded: {list(reopened)}) -- refusing to re-key by position")
        cur_ids = cur_sd["param_groups"][gi]["params"]
        pos = {id(p): cur_ids[k] for k, p in enumerate(g_cur["params"])}
        for p_old_idx, p in zip(g_old["params"], old_in_cur):
            if p_old_idx in saved["state"]:
                new_state[pos[id(p)]] = saved["state"][p_old_idx]
        ng = {k: v for k, v in g_old.items() if k != "params"}
        ng["params"] = list(cur_ids)
        new_groups.append(ng)
    return {"state": new_state, "param_groups": new_groups}


def extend_ema_state(ema_sd: dict, ema, model, admitted, reopened=()) -> dict:
    """A copy of the checkpoint's EMA state whose shadow also holds the union's new tensors (from the live fresh values) and the
    re-opened modules' tensors (from the live values = the checkpoint's state_dict, which the strict load put there)."""
    levers = declared(admitted)
    live = ema._live_checked(model)
    sh = dict(ema_sd["shadow"])
    added, added_reopened = [], []
    for n in live:
        if any(lv.matches(n) for lv in levers) and n not in sh:
            sh[n] = ema.shadow[n].detach().clone()
            added.append(n)
        elif _in_reopened(n, reopened) and n not in sh:
            sh[n] = ema.shadow[n].detach().clone()
            added_reopened.append(n)
    if not added:
        raise SystemExit(f"{_TAG} EMA: the model has no union tensors missing from the checkpoint's shadow")
    stray = [n for n in live if n not in sh]
    if stray:
        raise SystemExit(f"{_TAG} EMA REFUSED: live tensors outside the union are absent from the checkpoint's shadow, e.g. {stray[:3]}")
    out = dict(ema_sd)
    out["shadow"] = sh
    out["r10_s3_added"] = added
    out["r10_s3_added_reopened"] = added_reopened
    return out


def _check_reopened(model, opt, state_model: dict, reopened) -> dict:
    """Each declared re-opened module must be BUILT, TRAINABLE (in the optimiser) and IN the checkpoint's state_dict."""
    if not reopened:
        return {"prefixes": [], "n_tensors": 0, "n_params": 0}
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    named = dict(model.named_parameters())
    bad = []
    for pre in reopened:
        ps = [n for n in named if _in_reopened(n, (pre,))]
        if not ps:
            bad.append(f"{pre}: not built")
        elif not all(id(named[n]) in in_opt for n in ps):
            bad.append(f"{pre}: built but not in the optimiser (still frozen)")
        elif not all(n in state_model for n in ps):
            bad.append(f"{pre}: absent from the checkpoint (a re-opened module is loaded, never initialised fresh)")
    if bad:
        raise SystemExit(f"{_TAG} warm restart REFUSED: declared re-opened module(s) {bad}")
    ns = sorted(n for n in named if _in_reopened(n, reopened))
    return {"prefixes": list(reopened), "n_tensors": len(ns), "n_params": int(sum(named[n].numel() for n in ns)), "tensors": ns}


def warm_resume(model, opt, state: dict, admitted, reopened=()) -> dict:
    """The model + optimiser half of the exempt resume (the EMA half runs where the EMA exists). Returns the record for config.json."""
    if not needs_warm_restart(state, admitted):
        raise SystemExit(f"{_TAG} warm restart: the checkpoint already carries every declared group -- use the strict resume")
    info = load_model(model, state["model"], admitted)
    reo = _check_reopened(model, opt, state["model"], reopened)
    opt.load_state_dict(remap_optimizer_state(opt, state["opt"], model, admitted, reopened))
    return {"schema": SCHEMA, "admitted": sorted(admitted), "new_keys": info["new_keys"], "n_new_keys": len(info["new_keys"]),
            "n_new_keys_by_lever": {k: len(v) for k, v in info["by_lever"].items()},
            "reopened": {k: v for k, v in reo.items() if k != "tensors"},
            "optimizer": "re-keyed by position; new + re-opened params fresh (lazy Adam state)",
            "ema": "new tensors from live init; re-opened tensors from the loaded checkpoint values"}
