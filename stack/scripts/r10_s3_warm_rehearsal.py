"""refcv10 S3 -- the union WARM-RESTART rehearsal on A1's checkpoint (MM 4a3d05, 2026-12-11).

The launch gate's G-LIVE smoke is FRESH (`launch_gate.job_smoke`: no staged ckpt.pt), so the union warm restart
(`tanitad.refs.refcv10_s3_resume`, called by `refc_v3_train.train()` at the resume block and the EMA block) and
`--r10-reseed` (`tanitad.train.r10_s3_run`) would first run at the real Thor fire. This script runs that exact path through the
TRAINER'S OWN code, on the dev-box CPU:

  build   `launch_gate.run_trainer_until(T, argv, "model")` runs the REAL `train()` up to its first data-source call (the G-EVAL
          capture), so `RefCV3Model`, the perception / map-hires / agent branches and `model.r10_attach(args)` are the trainer's;
          then `T.build_optimizer`, `T.assert_optimizer_matches_recipe` and `T._wema.WeightEMA` exactly as `train()` calls them.
  resume  `T._resume_ema_guard`, `T._resume_p10_guard`, `T._r10_s3_admitted`, `needs_warm_restart`, `warm_resume`,
          `extend_ema_state`, `_r10run.check_context`, `reseed_data_position`, `seed_global_streams` / `reseed_rng_state`.
  step    ONE `T.compute_losses_v3` forward + backward on a synthetic batch of the trainer's own `V3Dataset`.

Only the DATA inputs the model build reads are synthetic (anchor artifact, per-clip extrinsics, 10 cm class weights, the R10-F const
table: --r10-hier-const is stamped synthetic); every other Thor path is a sentinel the build never opens. Nothing is committed, pushed or
written outside --out and --workdir.

Step 5 runs at the smallest declared canonical frame (128 x 576) and the smallest legal map extent (60 m x +-16 m): the full-size forward +
backward did not finish in 25 min on the shared dev box. That build is loaded from the warm-restarted FULL-SIZE state_dict; only the two
positional tables that depend on the image size (mem_pos of the agent head and of the box decoder) are kept from the small build, any other
difference fails the rehearsal.

MEASURED DEFECT (not edited here, see the MM report): refcv10_s3_resume.remap_optimizer_state and extend_ema_state refuse A1's real
checkpoint, because the six strategic modules that --r10-strategic-tac re-opens are in A1's state_dict but were frozen under A1 (no optimiser
entry, no EMA shadow). --assume-opt-fix runs the rest of the path with an in-memory variant of both functions (recorded in the JSON as
NOT the trainer's code); without it the rehearsal FAILS at the first of them, and says so.

    python -I stack/scripts/r10_s3_warm_rehearsal.py --ckpt <A1 ckpt.pt> --arm h|f [--reseed N] --out <json>
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

SCHEMA = "tanitad.r10_s3_warm_rehearsal/1"
A1_ARGV = STACK / "ops" / "runs.d" / "nt-a1x-cont-s0.argv.json"
A1_MD5_PREFIX = "ab27768c"
TAU_RECORD = STACK / "tanitad" / "configs" / "refcv8_nav_compliance_tau_train4572.json"
DEFECTS = STACK / "tanitad" / "configs" / "refcv8_join_label_defects_train4572.json"
STRATEGIC_PREFIXES = ("core.strategic.", "str_goal_head.", "gstr_embed.", "gstr_film.", "nav_to_str.")
CLIPS = ("r7ldr-rig-clip-a", "r7ldr-rig-clip-b")
THOR_LAUNCH_TREE = "/home/nvidia/r8ns/nt/launch_tree/"


LAST_REC: dict = {}


class RehearsalFail(AssertionError):
    pass


def check(cond, msg: str) -> None:
    if not cond:
        raise RehearsalFail(msg)


# --------------------------------------------------------------------------------------------------------------------------- loading
def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_trainer(name: str = "refc_v3_train_s3_warm_rehearsal"):
    return load_module(name, STACK / "scripts" / "refc_v3_train.py")


# --------------------------------------------------------------------------------------------------------------------------- inputs
def write_inputs(d: Path, *, x_max_m: float, y_half_m: float, clips=CLIPS) -> dict:
    """The data inputs the MODEL BUILD opens, synthesised (same recipe as tests/test_refcv7_eval_loader.py::_synth_inputs, at the
    declared extent). The values are overwritten by A1's own tensors at the load (anchors) or are build-time constants (weights)."""
    from tanitad.data.semantic_map_gt_fine import FINE_CLASSES
    from tanitad.models import map_head_hires as H
    from tanitad.refs import anchor_meta
    from tanitad.refs import refcv10_hier as RH
    from tanitad.refs.refc_v3 import V3_HORIZONS
    d.mkdir(parents=True, exist_ok=True)
    acc, lat = torch.linspace(-4.0, 4.0, 9), torch.linspace(-3.0, 3.0, 13)
    ctrl = torch.stack(torch.meshgrid(acc, lat, indexing="ij"), -1).reshape(-1, 2)
    t = torch.tensor([h * 0.1 for h in V3_HORIZONS])
    x = 10.0 * t[None, :] + 0.5 * ctrl[:, :1] * t[None, :] ** 2
    y = 0.5 * ctrl[:, 1:2] * t[None, :] ** 2
    torch.save(anchor_meta.build_anchor_artifact(torch.stack([x, y], -1), ctrl, control_units="alat", horizons=V3_HORIZONS, dt=0.1,
                                                 ref_speed_ms=10.0, kappa_cap=0.3, alat_v_floor=2.0, builder=None), d / "anchors.pt")
    extr = {c: {"qx": -0.5, "qy": 0.5, "qz": -0.5 + 0.004 * i, "qw": 0.5, "x": 2.1 + 0.05 * i, "y": 0.0, "z": 1.45 + 0.1 * i}
            for i, c in enumerate(clips)}
    (d / "extr.json").write_text(json.dumps(extr), encoding="utf-8")
    (d / "cw.json").write_text(json.dumps({"schema": H.CLASS_WEIGHT_SCHEMA, "classes": list(FINE_CLASSES),
                                           "weights": [1.0, 1.5, 3.0, 2.0, 4.0, 1.2, 2.5, 1.1], "dry_run": False,
                                           "extent": {"x_max_m": float(x_max_m), "y_half_m": float(y_half_m)}}), encoding="utf-8")
    lat8 = np.log(np.array([0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]))
    arr = {"tac8_lat_logp": lat8, "tac8_lon_logp": lat8[::-1].copy(), "behaviour_valid": np.linspace(0.05, 0.9, RH.N_BEHAV),
           "logp_lat3": np.log(np.array([0.2, 0.6, 0.2])), "logp_lon6": np.log(np.array([0.1, 0.3, 0.2, 0.2, 0.1, 0.1])),
           "cons_lat8": np.full((8, 2), 0.1), "cons_lon8": np.full((8, 2), -0.2), "goal2s_xy": np.array([11.0, 0.4])}
    raw = RH.table_bytes(arr, {"schema": RH.SCHEMA, "source": "r10_s3_warm_rehearsal SYNTHETIC (WP10 builds the real table)"})
    (d / "r10_hier_const.json").write_bytes(raw)
    return {"anchors": str(d / "anchors.pt"), "extr": str(d / "extr.json"), "cw": str(d / "cw.json"),
            "const": str(d / "r10_hier_const.json"), "const_md5": hashlib.md5(raw).hexdigest(), "dir": str(d)}


# --------------------------------------------------------------------------------------------------------------------------- argv
def s3_argv(arm: str, paths: dict, *, base_argv=None, small: bool = False) -> tuple[list[str], dict]:
    """R10-H / R10-F's argv: A1X-C's committed argv + the L8 block (`launch_gate.R10S3_L8_VALUES` / `R10S3_L8_FLAGS`, the way
    tests/test_r10_s3_gate.py builds it), with every Thor data path the build does not open replaced by a sentinel.
    -> (argv, the departures record)."""
    import launch_gate as LG
    argv = list(json.loads(Path(A1_ARGV).read_text(encoding="utf-8"))["argv"] if base_argv is None else base_argv)
    argv = LG.set_flag(argv, "--out", [f"/home/nvidia/r8ns/nt/runs/nt-r10s3{arm}-s0"])
    terms, at = LG.r10s3_instrument(LG.r10s3_validate_admitted(()))
    argv = LG.set_flag(argv, "--grad-share-terms", [terms])
    argv = LG.set_flag(argv, "--grad-share-at", [at])
    val = LG.R10S3_L8_VALUES
    block = ["--r10-tgp", "--w-r10-tgp", val["--w-r10-tgp"], "--r10-tgp-t", val["--r10-tgp-t"], "--r10-tgp-tf", val["--r10-tgp-tf"],
             "--r10-tgp-drop", val["--r10-tgp-drop"], "--r10-man-tf", val["--r10-man-tf"], "--r10-strategic-tac", "--w-r10-str", val["--w-r10-str"],
             "--r10-str-labels", "/home/nvidia/r8ns/nt/labels/r10_str/r10_str_navtrain.zip", "--r10-str-labels-md5", "1" * 32,
             "--r10-hier-feed", LG.R10S3_ARMS[arm], "--uplink-grad", val["--uplink-grad"], "--stop-at-step", val["--stop-at-step"]]
    if arm == "f":
        block += ["--r10-hier-const", "/home/nvidia/r8ns/nt/labels/r10_hier/r10_hier_const.json", "--r10-hier-const-md5", paths["const_md5"]]
    argv = argv + block
    dep = {"synthetic": ["--anchors", "--agent-rig-extrinsics", "--map-hires-class-weights"] + (["--r10-hier-const"] if arm == "f" else []),
           "sentinel_unread": [], "to_repo": [], "dropped": [], "added": ["--device cpu", "--no-trunk-pretrained"]}
    out, i = [], 0
    to_repo = {"--nav-compliance-tau-file": str(TAU_RECORD), "--join-defect-masks": str(DEFECTS)}
    synth = {"--anchors": paths["anchors"], "--agent-rig-extrinsics": paths["extr"], "--map-hires-class-weights": paths["cw"],
             "--r10-hier-const": paths["const"]}
    sentinel_dir = Path(paths["dir"]) / "__unread__"
    cur = None
    while i < len(argv):
        a = argv[i]
        if a.startswith("--"):
            cur = a
            out.append(a)
        elif cur in synth:
            out.append(synth[cur])
        elif cur in to_repo:
            out.append(to_repo[cur])
            dep["to_repo"].append(cur)
        elif isinstance(a, str) and a.startswith(THOR_LAUNCH_TREE):
            out.append(str(STACK.parent / a[len(THOR_LAUNCH_TREE):]))
            dep["to_repo"].append(cur)
        elif isinstance(a, str) and a.startswith("/home/nvidia/") and cur != "--out":
            out.append(str(sentinel_dir / Path(a).name))
            dep["sentinel_unread"].append(cur)
        elif cur == "--out":
            out.append(str(Path(paths["dir"]) / "out" / Path(a).name))
        else:
            out.append(a)
        i += 1
    out = LG.set_flag(out, "--trunk-compile", None)           # no Triton on Windows; wraps the backbone CALL only
    dep["dropped"].append("--trunk-compile")
    out += ["--device", "cpu", "--no-trunk-pretrained"]       # offline: the ImageNet init is overwritten by A1's weights
    if small:
        raise NotImplementedError
    return out, dep


# --------------------------------------------------------------------------------------------------------------------------- build
def build_trainer_objects(T, argv: list[str]) -> dict:
    """The model the trainer builds (real `train()` up to its first data-source call), then the optimiser and EMA through the
    trainer's own functions, in `train()`'s order."""
    import launch_gate as LG
    t0 = time.time()
    cap = LG.run_trainer_until(T, argv, "model")
    model, args, cfg = cap["model"], cap["args"], cap["cfg"]
    t_model = time.time() - t0
    opt = T.build_optimizer(model, args)
    T.assert_optimizer_matches_recipe(opt, args, model=model)
    r10_cfg = T._r10s.config_from_args(args)
    admitted = T._r10_s3_admitted(args, r10_cfg) if T._r10tgp.is_on(args) else None
    return {"model": model, "args": args, "cfg": cfg, "opt": opt, "admitted": admitted, "r10_cfg": r10_cfg,
            "build_s": round(t_model, 1)}


# --------------------------------------------------------------------------------------------------------------------------- helpers
def _is_param_key(model, k: str) -> bool:
    return k in dict(model.named_parameters())


def sd_equal_report(model, a1_model: dict) -> dict:
    """(a): every A1 tensor against the model's value after the load. count + max abs diff + bitwise-equal count."""
    sd = model.state_dict()
    n = bit = 0
    worst = 0.0
    bad = []
    for k, v in a1_model.items():
        n += 1
        w = sd[k].detach().cpu()
        v = v.detach().cpu()
        if v.shape != w.shape or v.dtype != w.dtype:
            bad.append(k)
            continue
        if torch.equal(v, w):
            bit += 1
        else:
            bad.append(k)
        if v.numel() and v.is_floating_point():
            worst = max(worst, float((v.double() - w.double()).abs().max()))
    return {"n_a1_tensors": n, "n_bit_equal": bit, "max_abs_diff": worst, "mismatch": bad[:5]}


def opt_carry_report(model, opt, state: dict) -> dict:
    """(d): A1's Adam state sits on the BUILT parameter of the same NAME (A1's `param_names` order); new parameters have none."""
    names = state["param_names"]
    saved = state["opt"]
    ids = [i for g in saved["param_groups"] for i in g["params"]]
    check(len(ids) == len(names), f"A1 param_names {len(names)} != optimiser params {len(ids)}")
    by_name = dict(model.named_parameters())
    n_state = n_ea = n_eas = n_step = 0
    for i, nm in zip(ids, names):
        p = by_name[nm]                      # KeyError = an A1 parameter the model lacks
        if i not in saved["state"]:
            check(p not in opt.state, f"{nm}: no saved state but the built optimiser has one")
            continue
        s_old, s_new = saved["state"][i], opt.state.get(p)
        check(s_new is not None, f"{nm}: A1 has Adam state, the built optimiser has none")
        n_state += 1
        n_ea += int(torch.equal(s_old["exp_avg"], s_new["exp_avg"]))
        n_eas += int(torch.equal(s_old["exp_avg_sq"], s_new["exp_avg_sq"]))
        n_step += int(float(s_old["step"]) == float(s_new["step"]))
    old_names = set(names)
    new_params = [n for n, _ in model.named_parameters() if n not in old_names]
    with_state = [n for n in new_params if by_name[n] in opt.state and len(opt.state[by_name[n]])]
    groups_ok = all({k: v for k, v in go.items() if k != "params"} == {k: v for k, v in gc.items() if k != "params"}
                    for go, gc in zip(saved["param_groups"], opt.param_groups))
    steps = sorted({int(float(s["step"])) for s in saved["state"].values()})
    return {"n_a1_params": len(names), "n_a1_with_state": n_state, "exp_avg_equal": n_ea, "exp_avg_sq_equal": n_eas, "step_equal": n_step,
            "a1_steps": steps, "n_new_params": len(new_params), "new_params_with_state": with_state, "group_hyperparams_equal_a1": bool(groups_ok),
            "n_opt_state_total": len(opt.state)}


def ema_report(T, ema, model, a1_ema: dict, ext: dict, new_keys: list) -> dict:
    """(e): the extended EMA state holds exactly the new tensors (from the live fresh values) + A1's shadow bit for bit; loads."""
    added = list(ext["r10_s3_added"]) + list(ext.get("r10_s3_added_reopened", []))      # MM 2026-12-11: the fix records the two sets apart
    live_names = ema._live_checked(model)
    live_new = sorted(k for k in live_names if k not in a1_ema["shadow"])           # every live EMA tensor A1's shadow lacks
    reopened = sorted(k for k in added if k.startswith(STRATEGIC_PREFIXES))
    ema.load_state_dict(ext, model)
    sh_old_equal = sum(int(torch.equal(a1_ema["shadow"][k], ema.shadow[k])) for k in a1_ema["shadow"])
    live = model.state_dict()
    new_from_live = sum(int(torch.equal(ema.shadow[k].to(live[k].dtype), live[k])) for k in added)
    return {"n_a1_shadow": len(a1_ema["shadow"]), "n_a1_shadow_bit_equal_after_load": sh_old_equal, "added": added, "n_added": len(added), "n_added_declared_new_keys": sum(int(k in set(new_keys)) for k in added),
            "n_added_reopened_strategic": len(reopened), "added_equals_every_live_tensor_missing_from_a1_shadow": sorted(added) == live_new, "n_added_equal_live_fresh": new_from_live,
            "num_updates": int(ema.num_updates), "a1_num_updates": int(a1_ema["num_updates"]), "n_shadow_after": len(ema.shadow)}


def expect_refusal(fn, *needles: str) -> dict:
    """A RED arm: `fn` must raise SystemExit whose text names every needle. Returns the record; a pass (no raise) FAILS the rehearsal."""
    try:
        fn()
    except (SystemExit, RuntimeError) as e:
        msg = str(e)
        miss = [n for n in needles if n not in msg]
        return {"refused": True, "by": type(e).__name__, "names_the_cause": not miss, "missing_needles": miss, "message": msg[:260]}
    return {"refused": False, "names_the_cause": False, "missing_needles": list(needles), "message": ""}


def clone_state(state: dict) -> dict:
    """A shallow copy that can lose / gain model keys without touching A1's dict (tensors are shared, read-only)."""
    s = dict(state)
    s["model"] = dict(state["model"])
    return s


# --------------------------------------------------------------------------------------------------------------------------- the rehearsal
def remap_optimizer_state_reopened(opt, saved: dict, model, admitted) -> dict:
    """PROPOSED FIX, NOT THE TRAINER'S CODE (only under `--assume-opt-fix`): `refcv10_s3_resume.remap_optimizer_state` with the six
    L8-C re-opened strategic modules counted as NEW FOR THE OPTIMISER (they are in A1's state_dict but were frozen under A1's
    `--no-strategic`, so A1's optimiser holds no entry for them). Identical to the original in every other line."""
    from tanitad.refs import refcv10_s3_resume as U
    levers = U.declared(admitted)
    new_ids = {id(p) for n, p in model.named_parameters() if any(lv.matches(n) for lv in levers) or n.startswith(STRATEGIC_PREFIXES)}
    sg = saved["param_groups"]
    if len(sg) != len(opt.param_groups):
        raise SystemExit(f"[r10-s3] optimiser groups: checkpoint {len(sg)} != built {len(opt.param_groups)}")
    cur_sd = opt.state_dict()
    new_state, new_groups = {}, []
    for gi, (g_old, g_cur) in enumerate(zip(sg, opt.param_groups)):
        old_in_cur = [p for p in g_cur["params"] if id(p) not in new_ids]
        if len(old_in_cur) != len(g_old["params"]):
            raise SystemExit(f"[r10-s3] optimiser group {gi}: the checkpoint has {len(g_old['params'])} tensors, the built group has "
                             f"{len(old_in_cur)} non-union tensors -- refusing to re-key by position")
        cur_ids = cur_sd["param_groups"][gi]["params"]
        pos = {id(p): cur_ids[k] for k, p in enumerate(g_cur["params"])}
        for p_old_idx, p in zip(g_old["params"], old_in_cur):
            if p_old_idx in saved["state"]:
                new_state[pos[id(p)]] = saved["state"][p_old_idx]
        ng = {k: v for k, v in g_old.items() if k != "params"}
        ng["params"] = list(cur_ids)
        new_groups.append(ng)
    return {"state": new_state, "param_groups": new_groups}


def extend_ema_state_reopened(ema_sd: dict, ema, model, admitted) -> dict:
    """PROPOSED FIX, NOT THE TRAINER'S CODE (only under `--assume-opt-fix`): `refcv10_s3_resume.extend_ema_state` where the re-opened
    strategic tensors (frozen in A1 -> absent from A1's EMA shadow, present in its state_dict) are also taken from the live values."""
    from tanitad.refs import refcv10_s3_resume as U
    levers = U.declared(admitted)
    live = ema._live_checked(model)
    sh = dict(ema_sd["shadow"])
    added = []
    for n in live:
        if (any(lv.matches(n) for lv in levers) or n.startswith(STRATEGIC_PREFIXES)) and n not in sh:
            sh[n] = ema.shadow[n].detach().clone()
            added.append(n)
    if not added:
        raise SystemExit("[r10-s3] EMA: the model has no union tensors missing from the checkpoint's shadow")
    stray = [n for n in live if n not in sh]
    if stray:
        raise SystemExit(f"[r10-s3] EMA REFUSED: live tensors outside the union are absent from the checkpoint's shadow, e.g. {stray[:3]}")
    out = dict(ema_sd)
    out["shadow"] = sh
    out["r10_s3_added"] = added
    return out


def run_warm_restart(T, objs: dict, state: dict, *, reseed=None, synthetic_const: bool = False, assume_opt_fix: bool = False) -> dict:
    """Steps 2-4 and 6 on `objs` (built by `build_trainer_objects`) and A1-like `state` (a loaded ckpt.pt dict)."""
    from tanitad.refs import refcv10_s3_resume as U
    from tanitad.train import r10_s3_run as R
    model, args, opt, adm = objs["model"], objs["args"], objs["opt"], objs["admitted"]
    rec: dict = LAST_REC
    rec["admitted"] = list(adm)
    state_keys_before = set(model.state_dict())

    # ---- the resume block's preamble, in train()'s order (refc_v3_train.py resume block) ----------------------------------- #
    ema_resume, b1_resume = T._resume_ema_guard(state, args)
    T._resume_p10_guard(state, model)
    dose = T._mdc.controller_for(args)
    T._mdc.resume_guard(state, dose)
    rec["preamble"] = {"ema_resume": ema_resume is not None, "map_dose_ctl": dose is not None}

    # ---- step 2: the union warm restart ------------------------------------------------------------------------------------ #
    rec["needs_warm_restart"] = bool(U.needs_warm_restart(state, adm))
    check(rec["needs_warm_restart"], "A1's checkpoint must need the union warm restart")
    rec["carried_groups_before"] = U.carried_groups(state, adm)
    t0 = time.time()
    # MM 4a3d05 2026-12-11: the fix is now the TRAINER'S code (`reopened=` from `reopened_for(args)`, the trainer's own call), so
    # `--assume-opt-fix` is SUPERSEDED: accepted, recorded, and the path is identical either way.
    rec["proposed_fix_applied"] = "superseded: the MM fix is in refcv10_s3_resume (reopened=)" if assume_opt_fix else False
    rec["reopened_declared"] = list(U.reopened_for(args))
    warm = U.warm_resume(model, opt, state, adm, reopened=U.reopened_for(args))
    rec["warm_resume_s"] = round(time.time() - t0, 2)
    rec["warm_record"] = {k: warm[k] for k in ("schema", "admitted", "n_new_keys", "n_new_keys_by_lever", "optimizer", "ema")}

    # ---- (a) every A1 tensor bit-exact -------------------------------------------------------------------------------------- #
    rec["a_bit_exact"] = sd_equal_report(model, state["model"])
    check(rec["a_bit_exact"]["n_bit_equal"] == rec["a_bit_exact"]["n_a1_tensors"] and rec["a_bit_exact"]["max_abs_diff"] == 0.0,
          f"(a) A1 tensors not bit-exact: {rec['a_bit_exact']}")

    # ---- (b) the missing keys are EXACTLY the declared union --------------------------------------------------------------- #
    new_keys = sorted(set(model.state_dict()) - set(state["model"]))
    check(sorted(warm["new_keys"]) == new_keys, "(b) warm_resume's new keys != built keys minus A1's keys")
    check(not (set(state["model"]) - set(model.state_dict())), "(b) A1 has keys the built model lacks")
    declared = {lv.name: lv for lv in U.declared(adm)}
    prefixes = {n: list(lv.prefixes) + [f"*{m}*" for m in lv.marks] for n, lv in declared.items()}
    outside = [k for k in new_keys if not any(lv.matches(k) for lv in declared.values())]
    check(not outside, f"(b) new keys outside the declared union: {outside[:3]}")
    sd = model.state_dict()
    params = dict(model.named_parameters())
    per_prefix = {}
    for pre in sorted({p for lv in declared.values() for p in lv.prefixes}):
        ks = [k for k in new_keys if k.startswith(pre)]
        per_prefix[pre] = {"n_keys": len(ks), "n_params": int(sum(params[k].numel() for k in ks if k in params))}
    n_new_param = int(sum(params[k].numel() for k in new_keys if k in params))
    n_new_buf = int(sum(sd[k].numel() for k in new_keys if k not in params))
    rec["b_missing_keys"] = {"n_new_keys": len(new_keys), "declared_prefixes": prefixes, "per_prefix": per_prefix, "n_new_param_numel": n_new_param,
                             "n_new_buffer_numel": n_new_buf, "all_inside_declared_union": True,
                             "keys_sample": new_keys[:6]}

    # ---- (c) the strategic modules are strict-loaded from A1 --------------------------------------------------------------- #
    strat_model = sorted(k for k in sd if k.startswith(STRATEGIC_PREFIXES))
    strat_a1 = sorted(k for k in state["model"] if k.startswith(STRATEGIC_PREFIXES))
    check(strat_model == strat_a1 and strat_model, "(c) the strategic keys of the model and of A1 differ")
    check(not any(k in new_keys for k in strat_model), "(c) a strategic key was admitted as NEW")
    rec["c_strategic"] = {"n_keys": len(strat_model), "per_prefix": {p: sum(k.startswith(p) for k in strat_model) for p in STRATEGIC_PREFIXES},
                          "n_in_new_keys": 0, "n_bit_equal_to_a1": sum(int(torch.equal(sd[k].cpu(), state["model"][k].cpu())) for k in strat_model)}
    check(rec["c_strategic"]["n_bit_equal_to_a1"] == len(strat_model), "(c) a strategic tensor is not A1's")
    rec["c_strategic"]["trainable_params"] = int(sum(params[k].numel() for k in strat_model if k in params and params[k].requires_grad))
    a1_opt_names = set(state["param_names"])
    rec["c_strategic"]["n_param_tensors_in_a1_optimizer"] = sum(int(k in a1_opt_names) for k in strat_model if k in params)
    rec["c_strategic"]["n_param_tensors_built"] = sum(int(k in params) for k in strat_model)

    # ---- (d) Adam state --------------------------------------------------------------------------------------------------- #
    rec["d_optimizer"] = opt_carry_report(model, opt, state)
    od = rec["d_optimizer"]
    check(od["exp_avg_equal"] == od["n_a1_with_state"] == od["exp_avg_sq_equal"] == od["step_equal"], f"(d) Adam state not carried: {od}")
    check(not od["new_params_with_state"] and od["n_opt_state_total"] == od["n_a1_with_state"], f"(d) the new params have Adam state: {od}")
    check(od["group_hyperparams_equal_a1"], "(d) the group hyper-parameters are not A1's")

    # ---- (e) the EMA ------------------------------------------------------------------------------------------------------ #
    # the trainer builds the EMA AFTER the resume (refc_v3_train.py: `_ema = _wema.WeightEMA(model, ...)` follows the warm start), so a
    # fresh shadow starts from the weights step 1 will train; the extension then adds the new tensors from those live values
    check(float(getattr(args, "ema_decay", 0.0) or 0.0) > 0.0 and ema_resume is not None, "(e) no EMA in the argv / the checkpoint carries none")
    ema = T._wema.WeightEMA(model, float(args.ema_decay), exclude=None)
    ext = U.extend_ema_state(ema_resume, ema, model, adm, reopened=U.reopened_for(args))     # the trainer's call (MM 2026-12-11)
    rec["e_ema"] = ema_report(T, ema, model, ema_resume, ext, new_keys)
    er = rec["e_ema"]
    check(er["n_a1_shadow_bit_equal_after_load"] == er["n_a1_shadow"] and er["added_equals_every_live_tensor_missing_from_a1_shadow"] and er["n_added"] > 0
          and er["n_added_equal_live_fresh"] == er["n_added"], f"(e) EMA extension wrong: {er}")
    check(not (set(state["model"]) - state_keys_before), "state keys moved")

    # ---- step 4: --r10-reseed ----------------------------------------------------------------------------------------------- #
    rec["reseed"] = reseed_record(T, args, state, reseed, model) if reseed is not None else None

    # ---- step 6: the RED arms (the warm path above is the GREEN control of each) --------------------------------------------- #
    rec["red_arms"] = red_arms(T, objs, state, new_keys)
    return rec


def reseed_record(T, args, state: dict, reseed: int, model) -> dict:
    from tanitad.train import r10_s3_run as R
    dp = state["data_pos"]
    n, b, seed0 = int(dp["n"]), int(dp["batch_size"]), int(args.seed)
    s_base = T.ResumableEpochSampler(n, seed0, b)
    base_head = s_base.permutation(int(dp["epoch"]))[:64].tolist()
    s1 = T.ResumableEpochSampler(n, seed0, b)
    a1 = copy.copy(args)
    a1.r10_reseed = int(reseed)
    R.check_args(a1)
    R.check_context(a1, warm_restart=True, state=state)                  # the trainer's call, with the warm-restart verdict True
    stamp = R.reseed_data_position(state, s1, n, b, reseed)
    head1 = s1.permutation(int(s1.epoch))[:64].tolist()
    s2 = T.ResumableEpochSampler(n, seed0, b)
    stamp2 = R.reseed_data_position(state, s2, n, b, reseed)
    head2 = s2.permutation(int(s2.epoch))[:64].tolist()
    check(head1 != base_head, "reseed: the permutation did not change")
    check(head1 == head2 and stamp == stamp2, "reseed: a second call is not deterministic")
    check(s1.epoch == int(dp["epoch"]) and s1.skip_batches == 0 and s1.seed == int(reseed), "reseed: epoch/skip/seed wrong")
    check(int(args.seed) == seed0, "reseed: --seed changed")
    # the step is the checkpoint's: the reseed only touches the sampler (the trainer sets step = int(state['step']) independently)
    refusals = {
        "equal_seed": expect_refusal(lambda: R.reseed_data_position(state, T.ResumableEpochSampler(n, seed0, b), n, b, seed0), "equals the checkpoint's seed"),
        "plain_resume": expect_refusal(lambda: R.check_context(a1, warm_restart=False, state=state), "plain resume"),
        "fresh_start": expect_refusal(lambda: R.check_context(a1, warm_restart=False, state=None), "no checkpoint"),
        "already_reseeded": expect_refusal(lambda: R.check_context(a1, warm_restart=True, state={**state, "data_pos": {**dp, "r10_reseed": 1}}), "already records"),
    }
    # the RNG streams: A1's checkpoint has the key `rng`?
    rng_in_ckpt = state.get(T.RNG_CKPT_KEY) is not None
    out = {"reseed": int(reseed), "step_unchanged": int(state["step"]), "seed_unchanged": int(args.seed), "perm_head_baseline_sha": stamp["perm_head_sha256_16"]["checkpoint"],
           "perm_head_reseeded_sha": stamp["perm_head_sha256_16"]["reseeded"], "perm_differs": True, "second_call_deterministic": True,
           "stamp": stamp, "sampler_after": {"seed": int(s1.seed), "epoch": int(s1.epoch), "skip_batches": int(s1.skip_batches)},
           "a1_ckpt_has_rng_state": rng_in_ckpt, "refusals": refusals}
    check(all(v["refused"] and v["names_the_cause"] for v in refusals.values()), f"reseed refusals: {refusals}")
    # RNG: what the trainer does with this checkpoint (rng absent -> seed_global_streams(N), and the dedicated generators are NOT touched)
    gen = model.core.decoder.r8_gen
    r8_before = gen.get("cpu").get_state().clone()
    r8_build_seed = int(gen.seed)
    r8_build_draw = float(torch.rand(1, generator=torch.Generator().manual_seed(r8_build_seed)))
    draws = []
    for n_ in (reseed, reseed, reseed + 1):
        if rng_in_ckpt:
            st = R.reseed_rng_state(state[T.RNG_CKPT_KEY], n_)
            T.rng_state_restore(st, model)
        else:
            R.seed_global_streams(n_)
            R.reseed_dedicated_owners(T._dedicated_generator_owners(model), n_)     # the trainer's no-rng path (MM 2026-12-11 fix)
        draws.append([float(torch.rand(1)), float(np.random.rand()), float(__import__("random").random()), float(gen.rand((1,), "cpu"))])
    check(draws[0] == draws[1] and draws[0] != draws[2], "reseed: the global + r8_gen streams are not a function of N alone")
    check(draws[0][3] != r8_build_draw, "reseed: r8_gen still replays its BUILD seed's stream (the seed-0 draws)")
    out["r8_gen"] = {"build_seed": r8_build_seed, "reseeded_seed": int(gen.seed), "first_draw_at_N": draws[0][3],
                     "first_draw_at_build_seed": r8_build_draw, "differs_from_build_seed": draws[0][3] != r8_build_draw}
    out["global_streams"] = {"deterministic_in_N": True, "differs_for_other_N": True, "path": "reseed_rng_state + rng_state_restore" if rng_in_ckpt else "seed_global_streams (ckpt has no rng)"}
    r8_after = gen.get("cpu").get_state()
    out["dedicated_r8_gen_touched_by_reseed"] = (not torch.equal(r8_before, r8_after))
    return out


def red_arms(T, objs: dict, state: dict, new_keys: list) -> dict:
    """The three arms of the brief. Each runs `warm_resume` (the trainer's call) on a doctored copy of A1's state and must REFUSE naming the cause."""
    from tanitad.refs import refcv10_s3_resume as U
    model, opt, adm = objs["model"], objs["opt"], objs["admitted"]
    arms = {}
    a1_key = next(k for k in sorted(state["model"]) if k.startswith("core.decoder.") and "anchor" not in k)
    s = clone_state(state)
    del s["model"][a1_key]
    arms["delete_one_a1_key"] = {"key": a1_key, **expect_refusal(lambda: U.warm_resume(model, opt, s, adm), "missing keys outside the declared union", a1_key)}
    s = clone_state(state)
    s["model"]["core.decoder.undeclared_probe.weight"] = torch.zeros(2, 2)
    arms["add_one_undeclared_key"] = {"key": "core.decoder.undeclared_probe.weight", **expect_refusal(lambda: U.warm_resume(model, opt, s, adm), "unexpected keys", "undeclared_probe")}
    s = clone_state(state)
    tgp_key = next(k for k in new_keys if any(k.startswith(p) for p in U._TGP_PREFIXES))
    s["model"][tgp_key] = model.state_dict()[tgp_key].detach().clone()
    def _half_warm():
        # the trainer's own branch: if needs_warm_restart -> union warm_resume, else the STRICT model.load_state_dict(state["model"]).
        # ONE TGP key present = lever r10_tgp carries a group (the union has ONE lever) -> not a warm restart -> the strict path, which must refuse.
        if U.needs_warm_restart(s, adm):
            U.warm_resume(model, opt, s, adm)
        else:
            model.load_state_dict(s["model"])
    arms["half_warm_one_tgp_key"] = {"key": tgp_key, "needs_warm_restart": bool(U.needs_warm_restart(s, adm)), **expect_refusal(_half_warm, "Missing key", "r10_tgp")}
    # the control of all three: the untouched state is accepted (needs_warm_restart True, not raising)
    arms["control_untouched_state"] = {"needs_warm_restart": bool(U.needs_warm_restart(state, adm))}
    for k in ("delete_one_a1_key", "add_one_undeclared_key", "half_warm_one_tgp_key"):
        check(arms[k]["refused"] and arms[k]["names_the_cause"], f"RED arm {k} did not refuse naming its cause: {arms[k]}")
    check(arms["control_untouched_state"]["needs_warm_restart"], "RED arms' control failed")
    return arms


# --------------------------------------------------------------------------------------------------------------------------- step 5
def synthetic_batch(T, cfg, args, *, u8: bool = True, v7: bool = True) -> dict:
    """ONE window (batch 1) of the trainer's own `V3Dataset` over `_synth_episodes` stamped with the rig clip ids (so the lift bank
    resolves them), plus the keys an A1X-C-shaped loss reads. The L8 labels (strategic bearing / distance + masks) are synthetic."""
    eps = T._synth_episodes(2, cfg.core, seed=0, clip_ids=list(CLIPS), min_frames=400)
    ds = T.V3Dataset(eps, window=cfg.core.window, max_horizon=60, channels=cfg.core.encoder.in_channels)
    ds.u8_frames = u8
    ds.ego_history = True
    b = torch.utils.data.default_collate([ds[5]])
    e_i, _t = ds.index[5]
    b["map_ep"] = torch.tensor([int(eps[e_i].episode_id)], dtype=torch.long)
    b["v_max_ms"] = torch.tensor([13.8889])
    b["v_max_valid"] = torch.tensor([True])
    B, n_ag = 1, 8                           # the agent head's GT (an A1X-C build trains it: --agents head --w-agent 1): the _p3_rig recipe
    g = torch.Generator().manual_seed(7)
    b["agent_box"] = torch.rand(B, n_ag, 4, generator=g) * 20 + 1
    b["agent_yaw"] = torch.rand(B, n_ag, generator=g) * 2 - 1
    b["agent_cls"] = torch.randint(0, 3, (B, n_ag), generator=g)
    b["agent_valid"] = torch.ones(B, n_ag, dtype=torch.bool)
    b["agent_occ"] = torch.zeros(B, n_ag)
    b["agent_rates"] = torch.zeros(B, n_ag, 3)
    b["agent_rates_mask"] = torch.zeros(B, n_ag, dtype=torch.bool)
    b["agent_label"] = torch.ones(B, dtype=torch.bool)
    b["agent_vis_full"] = torch.full((B, n_ag), 400, dtype=torch.int32)        # VIS-1 (--slot-vis1): full / visible pixel counts, known
    b["agent_vis_px"] = torch.full((B, n_ag), 300, dtype=torch.int32)
    b["agent_vis_known"] = torch.ones(B, n_ag, dtype=torch.bool)
    b["r8_v9_lat_c"] = torch.full((B, 12), 0.1)                                # --w-r8-v9-cons: the v9 constraint targets (NaN = undefined, masked)
    b["r8_v9_lon_c"] = torch.full((B, 10), 0.1)
    b["r8_v9_speed"] = torch.full((B, 4), 0.1)
    b["agent_ep"] = b["map_ep"].clone()                                            # the per-clip rig camera bank's key
    b["nav_cmd"] = torch.ones(B, dtype=torch.long)
    b["nav_valid"] = torch.ones(B, dtype=torch.bool)
    ext = T._mhr.declared_extent(args)                                    # --map-hires on: the 10 cm GT codes (255 = unseen), the upper half labelled
    fm = torch.full((B,) + tuple(ext.fine_shape), 255, dtype=torch.uint8)
    fm[:, : fm.shape[1] // 2] = torch.randint(0, 8, (B, fm.shape[1] // 2, fm.shape[2]), generator=g, dtype=torch.uint8)
    b["map_fine"], b["map_fine_label"] = fm, torch.ones(B, dtype=torch.bool)
    if v7:                                   # the v7.2 z_tac labels the A1 build trains against (8 x 8 vocabulary): one valid class each
        b["lat_v7"] = torch.tensor([1], dtype=torch.long)
        b["lon_v7"] = torch.tensor([1], dtype=torch.long)
        from tanitad.models import vocab_v7
        n_tok = len(vocab_v7.TACTICAL_GOAL_TOKENS_V7)                    # --w-tac-v6: the 22-token goal-set BCE (target, weight)
        b["tac_goal_y"] = torch.zeros(1, n_tok)
        b["tac_goal_y"][0, 0] = 1.0
        b["tac_goal_w"] = torch.ones(1, n_tok)
    return b


def _abs_sum(params) -> float:
    return float(sum(float(p.grad.abs().sum()) for p in params if p.grad is not None))


def pre_forward_attributes(T, model, args, step: int) -> None:
    """The per-step attributes train()'s loop sets on the model BEFORE compute_losses_v3 (refc_v3_train.py, the block after apply_lr_schedule):
    the L8 schedule step and the refcv8 teacher-forcing / dropout / emit settings. Same calls, same arguments."""
    if getattr(model, "_r10_steps", None) is not None:
        model._r10_step = int(step)
    if bool(getattr(model, "r8_enabled", False)):
        r8c = model.cfg.refcv8
        model._r8_tf_ratio = T.r8train.tf_ratio(step, args.steps, r8c.tf_start, r8c.tf_end)
        T._r9af.apply_step(model, step)
        model._r8_rc_dropout = float(args.r8_rc_dropout)
        model._r8_nav_args_dropout = float(args.r8_nav_args_dropout)
        model._r8_rc_noise = (float(args.r8_rc_noise_along_m), float(args.r8_rc_noise_lat_m))
        model._r8_no_rc = bool(getattr(args, "r8_no_rc", False))
        model._r8_derange_train = bool(getattr(args, "r8_derange_feed", False))
        model._r8_rc_roll_train = bool(getattr(args, "r8_rc_roll", False))
        model._r8_roll_targets = getattr(args, "r8_roll_targets", None)
        T.r8train.apply_emit_schedule(model, step)
    if getattr(args, "r8_speed_input", None):
        model._r8_speed_unknown_p = float(T.r8train.R8_SPEED_UNKNOWN_P if getattr(args, "r8_speed_unknown_p", None) is None else args.r8_speed_unknown_p)
        model._r8_roll_speed_train = bool(getattr(args, "r8_roll_speed_input", False))


def step_forward_backward(T, objs: dict, arm: str, *, batch=None, step: int = 12478) -> dict:
    """Step 5: ONE `compute_losses_v3` forward + backward on a synthetic batch (batch 1), the trainer's own call (`train()` sets
    `model._r10_step`, then calls it, then `loss.backward()`). Records every loss term's finiteness, the per-group gradient sums and
    the controls: R10-F's goal path and planner-to-`phi_tac` path read EXACTLY 0.0 (WP9's rules), and in BOTH arms the L8 loss terms
    reach NO `core.encoder.*` tensor (both heads read DETACHED features: exact 0.0), against the planner loss which does."""
    import launch_gate as LG
    from tanitad.refs import refcv10_tgp as G
    model, args, cfg = objs["model"], objs["args"], objs["cfg"]
    batch = synthetic_batch(T, cfg, args) if batch is None else batch
    b = batch["frames"].shape[0]
    g = torch.Generator().manual_seed(7)
    batch["r10_str_tgt"] = torch.tensor([[0.8, 0.6, 0.3]]).repeat(b, 1)
    batch["r10_str_bvalid"] = torch.ones(b, dtype=torch.bool)
    batch["r10_str_dvalid"] = torch.ones(b, dtype=torch.bool)
    batch["r10_str_label"] = torch.ones(b, dtype=torch.bool)
    model.train()
    pre_forward_attributes(T, model, args, step)
    for p in model.parameters():
        p.grad = None
    hold: list = []
    hook = model.phi_tac.register_forward_hook(lambda m_, i_, o_: hold.append(o_))
    t0 = time.time()
    try:
        torch.manual_seed(1)
        losses = T.compute_losses_v3(model, batch, "cpu", mode="diffusion")
    finally:
        hook.remove()
    t_fwd = time.time() - t0
    terms = {k: float(v.detach()) for k, v in losses.items() if torch.is_tensor(v) and v.numel() == 1}
    nonfinite = sorted(k for k, v in terms.items() if not math.isfinite(v))
    l8_keys = ["r10_tgp", "r10_str", "r10_tgp_valid_frac", "r10_tgp_tf_frac", "r10_man_tf_frac", "r10_str_n_windows", "r10_str_n_labelled"]
    missing_l8 = [k for k in l8_keys if k not in losses]
    check(not nonfinite, f"step 5: non-finite loss terms {nonfinite}")
    check(not missing_l8, f"step 5: the L8 telemetry/terms {missing_l8} are absent from the loss dict")
    probe = LG.r10s3_uplink_probe(model, losses, hold, arm)
    # the L8-only objective (what the TGP NLL and the strategic term add) against the encoder: the control that must read EXACTLY 0.0 in both arms
    w_tgp, w_str = float(getattr(model, G.WEIGHT_ATTR)), float(getattr(model, "_w_r10_str"))
    l8 = w_tgp * losses["r10_tgp"] + w_str * losses["r10_str"]
    enc = [p for n, p in model.named_parameters() if n.startswith("core.encoder.") and p.requires_grad]
    g_l8 = torch.autograd.grad(l8, enc, retain_graph=True, allow_unused=True)
    l8_to_enc = float(sum(float(x.abs().sum()) for x in g_l8 if x is not None))
    t1 = time.time()
    losses["loss"].backward()
    t_bwd = time.time() - t1
    P = dict(model.named_parameters())

    def grp(prefixes):
        ps = [p for n, p in P.items() if n.startswith(tuple(prefixes))]
        return {"n_tensors": len(ps), "n_params": int(sum(p.numel() for p in ps)), "grad_abs_sum": _abs_sum(ps),
                "n_tensors_with_grad": int(sum(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in ps)),
                "zero_grad_tensors": sorted(n for n, p in P.items() if n.startswith(tuple(prefixes)) and (p.grad is None or float(p.grad.abs().sum()) == 0.0))[:12]}
    groups = {"tgp_head": grp(("r10_tgp.",)), "goal_mod": grp(("core.decoder.r10_goal_mod.",)), "goal_sel": grp(("core.decoder.r10_goal_sel.",)),
              "strategic_reopened": grp(STRATEGIC_PREFIXES), "phi_tac": grp(("phi_tac.",)), "encoder": grp(("core.encoder.",))}
    traj_to_enc = groups["encoder"]["grad_abs_sum"]          # the control: the TOTAL objective's backward (the one train() runs) does reach the trunk
    rec = {"batch_size": int(b), "image_hw": list(batch["frames"].shape[-2:]), "forward_s": round(t_fwd, 1), "backward_s": round(t_bwd, 1),
           "loss": float(losses["loss"].detach()), "terms": terms, "n_terms": len(terms), "nonfinite_terms": nonfinite, "groups": groups,
           "uplink_probe": probe, "l8_terms_to_encoder_abs": l8_to_enc, "total_loss_to_encoder_abs": traj_to_enc}
    check(probe.get("error") is None and float(probe.get("control_abs", 0.0)) > 0.0, f"step 5: the planner-to-phi_tac probe's control is dead: {probe}")
    check(l8_to_enc == 0.0 and traj_to_enc > 0.0, f"step 5: the L8 terms reach the trunk (or the control is dead): l8 {l8_to_enc}, traj {traj_to_enc}")
    for k in ("tgp_head", "strategic_reopened"):
        check(groups[k]["grad_abs_sum"] > 0.0, f"step 5: no gradient on {k}: {groups[k]}")
    if arm == "h":
        check(float(probe["planner_abs"]) > 0.0 and groups["phi_tac"]["grad_abs_sum"] > 0.0, f"step 5 (R10-H): phi_tac gets no gradient: {probe}")
        check(groups["goal_mod"]["grad_abs_sum"] > 0.0 and groups["goal_sel"]["grad_abs_sum"] > 0.0, "step 5 (R10-H): the goal path is dead")
        rec["control_exact_zero_in_h"] = {"name": "L8 loss terms (TGP NLL + strategic) -> core.encoder.* gradient (detached features)", "value": l8_to_enc}
    else:
        check(float(probe["planner_abs"]) == 0.0, f"step 5 (R10-F): planner -> phi_tac reads {probe['planner_abs']!r}, not exactly 0.0")
        check(groups["goal_mod"]["grad_abs_sum"] == 0.0 and groups["goal_sel"]["grad_abs_sum"] == 0.0, f"step 5 (R10-F): the goal path is live: {groups}")
        rec["control_exact_zero_in_f"] = {"planner_to_phi_tac": float(probe["planner_abs"]), "goal_mod_grad": groups["goal_mod"]["grad_abs_sum"],
                                          "goal_sel_grad": groups["goal_sel"]["grad_abs_sum"], "l8_to_encoder": l8_to_enc}
    return rec


SMALL_HW = (128, 576)                 # the smallest declared canonical frame (--agent-rig-camera extrinsics refuses any other geometry)
SMALL_EXTENT = (60.0, 16.0)           # the smallest declared map extent the planner's BEV crop (60 m x +-16 m) allows


def small_step(T, objs_full: dict, arm: str, work: Path) -> dict:
    """Step 5 on the dev-box CPU: the same argv at a small image size and the smallest legal 10 cm map extent (the full-size forward + backward
    did not finish in 25 min on the shared box), built by the same trainer path, then loaded STRICTLY from the warm-restarted full-size model's
    state_dict -- any key or shape that depends on the image size or the extent fails right there -- and stepped once."""
    import launch_gate as LG
    paths_s = write_inputs(Path(work) / "small", x_max_m=SMALL_EXTENT[0], y_half_m=SMALL_EXTENT[1])
    argv_s, _dep = s3_argv(arm, paths_s)
    h, w = SMALL_HW
    argv_s = LG.set_flag(argv_s, "--image-hw", [str(h), str(w)])
    argv_s = LG.set_flag(argv_s, "--map-hires-x-max-m", [str(int(SMALL_EXTENT[0]))])
    argv_s = LG.set_flag(argv_s, "--map-hires-y-half-m", [str(int(SMALL_EXTENT[1]))])
    argv_s = LG.set_flag(argv_s, "--equalize-bottom-rows", [str(max(1, round(43 * h / 416)))])
    small = build_trainer_objects(T, argv_s)
    full_sd, small_sd = objs_full["model"].state_dict(), small["model"].state_dict()
    check(set(full_sd) == set(small_sd), "small build: the key sets differ")
    size_dep = sorted(k for k in full_sd if full_sd[k].shape != small_sd[k].shape)
    check(all(k.endswith(".mem_pos") for k in size_dep), f"small build: tensors other than the memory position tables depend on the size: {size_dep}")
    res = small["model"].load_state_dict({k: v for k, v in full_sd.items() if k not in size_dep}, strict=False)
    check(sorted(res.missing_keys) == size_dep and not res.unexpected_keys, f"small build: {res}")
    rec = step_forward_backward(T, small, arm)
    rec["small_build"] = {"image_hw": [h, w], "map_hires_extent_m": list(SMALL_EXTENT), "loaded_from_full_size_state": True, "size_dependent_tensors_kept_from_the_small_build": size_dep,
                           "n_state_tensors": len(small["model"].state_dict()), "full_size_image_hw": [416, 1024], "full_size_map_extent_m": [100, 30]}
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm", choices=("h", "f"), required=True)
    ap.add_argument("--reseed", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workdir", default=None, help="scratch for the synthetic build inputs (default: next to --out)")
    ap.add_argument("--assume-opt-fix", action="store_true", help="PROPOSED FIX ONLY: count the six re-opened strategic modules as new for the optimiser re-key (recorded; not the trainer code)")
    ap.add_argument("--skip-step", action="store_true", help="skip the forward/backward (step 5)")
    ns = ap.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4))))
    T = load_trainer()
    work = Path(ns.workdir) if ns.workdir else Path(ns.out).resolve().parent / f"_rehearsal_inputs_{ns.arm}"
    paths = write_inputs(work, x_max_m=100.0, y_half_m=30.0)
    argv_s3, dep = s3_argv(ns.arm, paths)
    t0 = time.time()
    objs = build_trainer_objects(T, argv_s3)
    print(f"[rehearsal] built in {objs['build_s']} s; admitted {objs['admitted']}", flush=True)
    ck_path = Path(ns.ckpt)
    md5 = hashlib.md5(ck_path.read_bytes()).hexdigest() if ck_path.stat().st_size < 4 * 2 ** 30 else "n/a"
    check(md5.startswith(A1_MD5_PREFIX), f"ckpt md5 {md5} does not start with {A1_MD5_PREFIX}")
    state = torch.load(ck_path, map_location="cpu", weights_only=False)
    rec = {"schema": SCHEMA, "arm": ns.arm, "ckpt": str(ck_path), "ckpt_md5": md5, "a1_step": int(state["step"]), "argv_departures": dep,
           "synthetic": {"r10_hier_const": ns.arm == "f", "anchors": True, "extrinsics": True, "class_weights": True, "batch": True},
           "dirs": {"workdir": str(work)}, "build_s": objs["build_s"]}
    rec["n_params_built"] = int(sum(p.numel() for p in objs["model"].parameters()))
    rc = 0
    try:
        rec["warm"] = run_warm_restart(T, objs, state, reseed=ns.reseed, assume_opt_fix=ns.assume_opt_fix)
        if not ns.skip_step:
            rec["step"] = small_step(T, objs, ns.arm, work)
        rec["verdict"] = "PASS" + (" (WITH THE PROPOSED optimiser re-key FIX, NOT THE TRAINER'S CODE)" if ns.assume_opt_fix else "")
    except (SystemExit, RehearsalFail) as e:
        rec["verdict"] = "FAIL"
        rec["failure"] = {"type": type(e).__name__, "message": str(e)[:600]}
        rec["warm_partial"] = LAST_REC
        rc = 1
    rec["total_s"] = round(time.time() - t0, 1)
    Path(ns.out).parent.mkdir(parents=True, exist_ok=True)
    Path(ns.out).write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    print(f"[rehearsal] {rec['verdict']} -> {ns.out}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
