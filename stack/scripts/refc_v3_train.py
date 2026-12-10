"""REF-C v3 trainer — the goal-mediated hierarchy on the supervised arm.

Design: ``TanitAD Research Lab/Architecture & Inference/Research/
2026-08-18-refc-v3-design/REFC_V3_DESIGN.md`` (edge list E1..E12).
Experiment: ``PREREG_REFC_V3.md`` (E-V3DOM-1 — arms v3-H / v3-F, 3 seeds,
both outcomes committed). ⛔ Registered BEFORE any training step; do not launch
while Thor trains.

WHAT THIS SCRIPT IS AND IS NOT
============================================================================
A THIN COMPOSITION over ``refc_train.py``'s measured machinery — the same
fail-loud dataset stack (``RouteV21Dataset``: v2.1 labels, the measured label
choice), the same optimizer convention (Adam lr 1e-4 / warmup / cosine — the
arm's point), the same loss weights for every SHARED surface (imported, not
copied, so the two trainers cannot drift apart silently). What is NEW here and
only here:

  * ``V3Dataset`` — the PARITY-PRESERVING 6 s horizon. ``max_horizon`` stays 20
    for window ENUMERATION (``_contract.py:120`` re-selects windows otherwise —
    the canonical 406,099 must stay bit-identical), and steps 21..60 arrive by
    CLAMP + per-step validity mask. Tactical goal labels via
    ``refb_labels.goal_tac_targets`` (E4.1 layout, clamp+valid by contract).
  * ``compute_losses_v3`` — masked trajectory/assignment losses over the 8-slot
    horizon (exact-zero gradient at invalid slots, pinned by
    ``tests/test_refc_v3.py``), the factored tactical CE on BOTH decision
    surfaces (core aux — identical in both arms — and the z_tac heads on the H
    arm), the masked goal losses, and the survivor-set selection CE.
  * ``--arm hier|flat`` — the dominance pair. The config delta between the two
    is DERIVED and REFUSED if it is not exactly the registered lever set
    (C122's rule, enforced at build, not documented).
  * ``--preflight`` — builds everything, pins the delta, runs the C115
    freeze-history gate and the E11 mini intervention audit, runs one synthetic
    forward+loss, and EXITS. The launch line runs this first; a flag that
    parses and then dies mid-run is the class that cost ~3.1 GPU-days.
  * ``--synth-episodes N`` — CI-only synthetic corpus so the smoke test runs
    end-to-end with zero data. REFUSED together with ``--data-root``.
  * ``--u8-batches`` (2026-09-02, next-relaunch arm; default OFF) — the
    DataLoader ships ``frames``/``future_frames`` as uint8 and
    :func:`frames_to_device` applies the contract's ``/255`` on the device.
    In-flight batches — the ``/dev/shm`` cost that pinned refcv3's 50 GB
    cgroup at its cap: 6 workers x 3.30 GB fp32 = 19.8 GB, MEASURED — drop
    4x; the loss is bit-identical (``tests/test_refc_v3_u8_batches.py``).

Done-marker discipline: on completion this trainer writes ``summary.json`` with
``{"done": true}`` IN THE SAME RUN — the v5f supervisor resurrection (a
finished run relaunched for 2 days) is the reason.
"""

from __future__ import annotations

import argparse
import dataclasses as _dc
import inspect as _inspect
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

# The preflight's own banners carry ⛔/✅. On a cp1252 console (the Windows dev
# box, where a preflight is MEANT to be run before spending a GPU day) printing
# them raises UnicodeEncodeError — MEASURED: the run below died on the "✅ PASS"
# line AFTER every check had passed, so a PASSING preflight exited non-zero with
# a traceback. A gate whose success path crashes is a false negative.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):        # already utf-8, or not a TTY
        pass

import refb_labels  # noqa: E402
from refc_train import (  # noqa: E402  — SHARED surfaces, imported not copied
    ANCHOR_CLS_WEIGHT, LAT_WEIGHT, LAW_AHEAD, LAW_WEIGHT, LON_WEIGHT,
    ROUTE_WEIGHT, TRAJ_WEIGHT, RouteV21Dataset, lan_dataset_class,
)
from refb_train import load_cached_episodes  # noqa: E402

from tanitad.data.lan import LanConfig as DataLanConfig  # noqa: E402

from tanitad.refs import refc  # noqa: E402
from tanitad.refs import refc_tactical as tac  # noqa: E402
from tanitad.data import v7_labels as v7l
from tanitad.refs import refc_v3 as v3  # noqa: E402
from tanitad.refs import goal_point as gpm  # noqa: E402  — E15 (GP-2)
from tanitad.refs import max_speed_input as msi  # noqa: E402  — E16
from tanitad import effective_weights as _ew  # noqa: E402
from tanitad.refs import tac_goal_head as _tac_goal_head  # noqa: E402
# refcv6 §4/§5 — the behaviour decoder and the 4-way set-speed. ⛔ Imported at
# module scope, beside the other seam modules, so a missing module fails at
# IMPORT rather than after a rollout has already been paid for (the
# `t1_eval.py` trap: both arms, 40 episodes, 6,844 windows each, then a dead
# `from taniteval import selgap` in `analyze()`).
from tanitad.refs import refcv6_tactical as v6tac  # noqa: E402
from tanitad.refs import refcv8_conditioning as r8c  # noqa: E402  refcv8 WP-B
from tanitad.train import refcv8_train as r8train  # noqa: E402  refcv8 WP-B (trainer side)
from tanitad.refs import refcv10_scorer as _r10s  # noqa: E402  refcv10 R10-SCR (the online per-term PDM scorer)
from tanitad.refs import refcv10_resume as _r10res  # noqa: E402  refcv10 R10-SCR (the warm restart admitting the new heads)
from tanitad.train import grad_share as _gshare  # noqa: E402  refcv8 X4: the in-run P-GRAD statistic
from tanitad.train import map_dose_ctl as _mdc  # noqa: E402  K2DC: the map-dose share controller (--map-hires-share-*; OFF = target None: nothing built)
from tanitad.train import map_trunk_gs as _mgs  # noqa: E402  K2DC next lever: --map-hires-trunk-grad-scale (1.0 = OFF: no op inserted)
from tanitad.train.ckpt_io import atomic_torch_save as _atomic_save  # noqa: E402  every checkpoint write: temp + fsync + os.replace (a SIGKILL never leaves a truncated ckpt.pt)
from tanitad.train import fam1_levers as _fam1  # noqa: E402  FAM-1 FL1 --r9-map-hires-detach-trunk / FL2 --w-trunk-l2sp + --r9-trunk-l2sp-ref (OFF: nothing)
from tanitad.train import weight_ema as _wema  # noqa: E402  refcv8 R8-WARMUP: weight EMA + the B1 guard
from tanitad.train import map_only_ft as _mof  # noqa: E402  PI D-R9-MAPHEAD-PRECISION: --r8-train-only-map
from tanitad.refs import refcv9_prog_resume as _r9pres  # noqa: E402  refcv9 PR (--r9-prog-joint): the branch warm restart admitting the `r9_prog.*` head (OFF: nothing)
from tanitad.refs import refcv9_progress as _r9p  # noqa: E402  refcv9 R9-PF: --r9-progress-head (OFF: nothing)
from tanitad.train import refcv9_alloc_force as _r9af  # noqa: E402  refcv9: --r9-alloc-force-schedule (OFF: nothing)
from tanitad.train import map_precision as _mfp  # noqa: E402  refcv9 warm start: --w-map-fp (OFF: nothing)
from tanitad.train import map_banded_flag as _mbf  # noqa: E402  refcv9 C1: --r9-map-banded (OFF: nothing)
from tanitad.train import box_b3_flag as _bbf  # noqa: E402  refcv9 B3: --r9-box-quality / -dn / -class-sqrt / -inloss-nms (OFF: nothing)
from tanitad.train import map_own_enc_flag as _moe  # noqa: E402  refcv9 C2: --r9-map-own-enc (OFF: nothing)
from tanitad.train import map_own_enc_lift64_flag as _moe64  # noqa: E402  refcv9 E1-M3N20L64: --r9-map-own-enc-lift64 (OFF: nothing)
from tanitad.train import map_f1_flag as _f1  # noqa: E402  refcv9 F1: --r9-map-fpn / --r9-map-pv-aux / --w-map-pv-aux (OFF: nothing)
from tanitad.train import plan_wires_flag as _pwf  # noqa: E402  refcv9 C8: --r9-plan-map-channels / --r9-plan-box-tokens (OFF: nothing)
from tanitad.train import box_depth_aux_flag as _bda  # noqa: E402  refcv9 C3: --r9-box-depth-aux / --w-box-depth (OFF: nothing)
from tanitad.refs import refcv10_redhold as _r10rh  # noqa: E402  refcv10 P7(b)+(c) R10-REDHOLD (censored HOLD at a red standstill, PhysicalAI line): --r10-redhold-labels / -md5 / --r10-redhold-oversample (OFF: nothing)
from tanitad.refs import refcv10_light as _r10l  # noqa: E402  refcv10 P7(d) R10-LIGHT (red-light LABELS for the TL_RED goal head on NAVSIM): --r10-light-labels / --r10-light-labels-md5 (OFF: nothing)
from tanitad.refs import refcv10_bevsem as _r10b  # noqa: E402  refcv10 R10-BEV (the BEV semantic head on the planner BEV, NAVSIM labels): --r10-bev-sem / --w-r10-bev-sem / --r10-bev-labels(-md5) (OFF: nothing)
from tanitad.refs import refcv10_bev_resume as _r10bres  # noqa: E402  refcv10 R10-BEV (the warm restart admitting the new head)
from tanitad.refs import refcv10_wps as _r10w  # noqa: E402  refcv10 P1 R10-WPS (waypoint scene supervision on the `bev_wp` samples, NAVSIM labels): --r10-wps / --w-r10-wps / --r10-wps-labels(-md5) (OFF: nothing)
from tanitad.refs import refcv10_wps_resume as _r10wres  # noqa: E402  refcv10 P1 R10-WPS (the warm restart admitting the new heads)
from tanitad.refs import refcv10_wpi_resume as _wpires  # noqa: E402  refcv10 P3 `--wp-index on` (the warm restart admitting the four `wp_index` bias heads; OFF: nothing)
from tanitad.train import bev_dose_ctl as _bdc  # noqa: E402  refcv10 R10-BEV dose: the K2DC share controller attached to the r10_bev_sem term (--r10-bev-share-*; OFF = target None: nothing built)
from tanitad.train import r10_dose_wire as _r10d  # noqa: E402  refcv10 P4 dose: the GENERAL share-dose controller over N named loss terms (--r10-dose-*; OFF = terms None: nothing built)
from tanitad.train import persp3d_aux_flag as _p3f  # noqa: E402  refcv9 C4: --r9-box-persp-aux / --w-box-persp (B2) and --r9-box-bev2-aux / --w-box-bev2 (B2c) (OFF: nothing)
from tanitad.train import bev_warp_flag as _bw  # noqa: E402  refcv9 T1: --r9-bev-warp / --r9-bev-warp-lags / --r9-bev-warp-shuffle (OFF: nothing)
from tanitad.train import box_c5_flag as _bc5  # noqa: E402  refcv9 C5-REST (arm B4): --r9-box-layers (OFF: nothing)
from tanitad.train import r9_photometric as _r9ph  # noqa: E402  refcv9 C10: --r9-photometric, the training-only per-sample photometric jitter (OFF: nothing)
from tanitad.models import map_banded as _mband  # noqa: E402  refcv9 C1: banded targets / losses (OFF: never called)
# ⛔⛔ refcv7's two modules are NOT ON THIS BRANCH (MEASURED 2026-09-23 on a clean
# `git archive` of the tip: `refcv7_heads.py` / `refcv7_oracle.py` / `refcv7_toad.py`
# absent). Its trainer integration arrived in d014414, swept in from a worktree that
# held the unlanded refcv7 stream, and from then on this file could not be IMPORTED
# from a clean checkout -- every refcv6 run and 16 test modules died at this line,
# while every suite run on that worktree stayed green. ⇒ ONLY the modules' own
# absence is tolerated here (any other ImportError still raises), and `--refcv7`
# REFUSES while they are missing (`_pin_refcv7`), so refcv7 is dormant, not deleted.
try:
    from tanitad.refs import refcv7_heads as r7h  # noqa: E402
    from tanitad.refs import refcv7_oracle as r7o  # noqa: E402
except ImportError as _e_r7:                      # pragma: no cover - tree-dependent
    if "refcv7_" not in str(_e_r7):
        raise
    r7h = r7o = None
from tanitad.refs import refcv6_max_speed as v6ms  # noqa: E402
from dataclasses import replace as _dc_replace  # noqa: E402
from tanitad.models import vocab_v7  # noqa: E402
from tanitad.refs import refb  # noqa: E402
from tanitad.refs import refc_agents as _refc_agents  # noqa: E402
from tanitad.refs import refc_bev_aux as _refc_bev_aux  # noqa: E402  (WP-D)
from tanitad.data import bev_aux as _bev_aux  # noqa: E402  (WP-D target)
from tanitad.refs import refc_wp_index as _refc_wp_index  # noqa: E402  (WP-B)
from tanitad.models import kinematic as kin  # noqa: E402
from tanitad.models import refcv6_diffusion as _rv6  # noqa: E402  (refcv6 §3)
from tanitad.models import kinematic_prior as _kp  # noqa: E402  (refcv7 NEW-1)
from tanitad.train import grad_conflict as _gcf  # noqa: E402  (refcv6 §6)
# ⛔⛔ SPEC_REFCV7 §2 launch gate, 2026-09-26: G-HYG (config dataclasses refuse undeclared
# attributes) and G-DVB (every argv lever equals the BUILT model's value).
from tanitad.train import config_hygiene as _hyg  # noqa: E402
from tanitad.train import declared_vs_built as _dvb  # noqa: E402
from tanitad.models import agent_slots as _agent_slots  # noqa: E402
from tanitad.models import slot_presence as _slot_presence  # noqa: E402  (refcv7 A9)
from tanitad.data import vis1 as _vis1  # noqa: E402  (refcv7 A9 R3)
from tanitad.eval import detection_metrics as _det_metrics  # noqa: E402  (refcv7 A9 P0)
from tanitad.eval import detection_nms as _det_nms  # noqa: E402  (refcv8 WP-C I1/F4b; scripts/ ONLY, never planner-side)
from tanitad.eval import detection_zh as _det_zh  # noqa: E402  (refcv8 WP-C I2/fix 5)
from tanitad.data import join_label_hygiene as _jlh  # noqa: E402  (refcv8 WP-C I3/fixes 3+4)
from tanitad.train import nt_guard as _nt_guard  # noqa: E402  (H-NT-DECIDE-1 K3, the NavSim held-out guard)
from tanitad.train import lr_schedule as _lrs  # noqa: E402  refcv9 C6: --lr-schedule / --wsd-* / --save-at (default cosine: nothing changes)
_lrs.register_dvb_levers(_dvb.register)       # refcv9 C6: the five schedule flags are G-DVB levers (`elsewhere` x4 + `runtime`)
# --- refcv6 §2/§6: the perception branch (map + 3-D boxes) ------------------ #
# ⛔ IMPORTED UNCONDITIONALLY, USED ONLY BEHIND A POSITIVE WEIGHT. An
# analysis-time import that fails AFTER the rollout destroys a run whose
# compute is already paid for (`t1_eval.py`, 2026-08-11: both arms, 40
# episodes, ~11 min/arm, then `ImportError` in `analyze()`); at module scope it
# fails in 2 seconds instead.
from tanitad.data import perception_targets as _perception_targets  # noqa: E402
from tanitad.data import semantic_map_gt as _sem_map  # noqa: E402
from tanitad.data import agent_cuboid_gt as _agent_cuboid  # noqa: E402
from tanitad.models import box3d_head as _box3d_head  # noqa: E402
from tanitad.models import refcv6_perception_branch as _perc  # noqa: E402
from tanitad.models import refc_bev_coupling as _bevc  # noqa: E402
# --- refcv7 NEW-2 (SPEC_REFCV7 §6.2): the map at 10 cm, same import rule ---- #
from tanitad.data import semantic_map_gt_fine as _sem_fine  # noqa: E402
from tanitad.models import map_head_hires as _mhr  # noqa: E402
# ⛔ G-DVB: NEW-2's five levers enter the registry HERE, where the parser that owns them
# lives (the registry is pinned two-way against `build_parser`). Never at the module's
# import: a tree without the flags must not carry their entries.
_mhr.register_dvb_levers(_dvb.register)
# PI D-R9-MAPHEAD-PRECISION (2026-10-26): --r8-train-only-map is a `built` lever (the trainable set read off the model);
# refcv9 warm start (PI 2026-10-27): --r9-train-only too (the trainable sets read off the model)
_mof.register_dvb_levers(_dvb.register)
from tanitad.refs import refcv9_perc_rig as _r9rig_mod  # noqa: E402  refcv9 C7: --r9-perc-rig (OFF: nothing)
_r9rig_mod.register_dvb_levers(_dvb.register)
# refcv9 warm start: --w-map-fp is a `loss` lever (the weight the 10 cm map term reads, model._w_map_fp)
_mfp.register_dvb_levers(_dvb.register)
# refcv9 C1: --r9-map-banded is a `built` lever (the banded head and the absent 8-way readout, read off the built branch)
_mbf.register_dvb_levers(_dvb.register)
# refcv9 B3: the four --r9-box-* flags are `built` levers (the lever the LOSS / decoder reads, off the built model)
_bbf.register_dvb_levers(_dvb.register)
# refcv9 C2: --r9-map-own-enc is a `built` lever (the 128-channel own encoder and the widened lift, read off the built branch)
_moe.register_dvb_levers(_dvb.register)
# refcv9 E1-M3N20L64: --r9-map-own-enc-lift64 is a `built` lever (the 64-channel own encoder on the unwidened lift, read off the built branch)
_moe64.register_dvb_levers(_dvb.register)
# refcv9 F1: --r9-map-fpn / --r9-map-pv-aux are `built` levers (the FPN tap / the aux head, read off the built branch); --w-map-pv-aux is a `loss` lever (model._w_map_pv_aux)
_f1.register_dvb_levers(_dvb.register)
# refcv9 C8: the two planner-wire flags are `built` levers (the zero-init projection / the box tokens and their gates, read off the built model)
_pwf.register_dvb_levers(_dvb.register)
# refcv9 C3: --r9-box-depth-aux is a `built` lever (the head on the perception branch), --w-box-depth a `loss` lever (model._w_box_depth)
_bda.register_dvb_levers(_dvb.register)
# refcv10 R10-BEV: --r10-bev-sem is a `built` lever (the head on the perception branch), --w-r10-bev-sem a `loss` lever (model._w_r10_bev_sem), the label path / md5 `elsewhere`
_r10b.register_dvb_levers(_dvb.register)
# refcv10 P1 R10-WPS: --r10-wps is a `built` lever (one head per sampler layer, the tap on each sampler), --w-r10-wps a `loss` lever, the label store path / md5 `elsewhere` (registered by refcv10_wps.register_dvb_levers)
_r10w.register_dvb_levers(_dvb.register)
# refcv10 P7(d) R10-LIGHT: --r10-light-labels is a `built` lever (model._r10_light: the TL_RED class TRAINABLE on the built model), the md5 `elsewhere`
_r10l.register_dvb_levers(_dvb.register)
# refcv10 P7(b)+(c) R10-REDHOLD: --r10-redhold-labels is a `built` lever (model._r10_redhold), --r10-redhold-oversample a `built` lever (its K), the md5 `elsewhere`
_r10rh.register_dvb_levers(_dvb.register)
# refcv10 R10-BEV dose: --r10-bev-share-target / -every / -group / --r10-bev-w-bounds are `built` levers (the controller object model._r10_bev_dose_ctl)
_bdc.register_dvb_levers(_dvb.register)
# refcv10 P4 dose: --r10-dose-terms / -band / -every / -w-hi / -damping are `built` levers (the controller object model._r10_dose_ctl)
_r10d.register_dvb_levers(_dvb.register)
# refcv9 C4: --r9-box-persp-aux / --r9-box-bev2-aux are `built` levers (the head on the perception branch), --w-box-persp / --w-box-bev2 `loss` levers
_p3f.register_dvb_levers(_dvb.register)
# refcv9 T1v: --r9-hist-supervise-geom (the geometry-only supervision mask, `built` lever: bev_warp_flag.dvb_check_hist_geom)
# refcv9 T1: --r9-bev-warp / --r9-bev-warp-lags / --r9-bev-warp-shuffle / --r9-bev-warp-supervise-hist (T1h) / --r9-bev-warp-fuse-init (T1h-INIT) / --r9-bev-warp-fill-only (T1h-FILL) are `built` levers (the fuse on the 10 cm branch, its lags, the dataset source's shuffle, the loss-mask OR, the fuse init, where the history term applies)
_bw.register_dvb_levers(_dvb.register)
# refcv9 C5-REST: --r9-box-layers is a `built` lever (the box3d decoder's depth, read off the built decoder)
_bc5.register_dvb_levers(_dvb.register)
# refcv9 C10: --r9-photometric is a `built` lever (model._r9_photometric, attached by train() AND the eval loader; only the training forward augments)
_r9ph.register_dvb_levers(_dvb.register)
# refcv9 R9-PF (REFCV9_INMODEL_DESIGN.md): the progress head is a `built` lever, its weights `loss` levers
_r9p.register_dvb_levers(_dvb.register)
# refcv9 GT-in-pool schedule (H-R9-ALLOC-ORACLE-1): the attached schedule's spec / seed, read off the built model
_r9af.register_dvb_levers(_dvb.register)
# K2DC (PREREG_K2DC): --map-hires-share-target / -every / -group / --map-hires-w-bounds are `built` levers (the controller object model._map_dose_ctl)
_mdc.register_dvb_levers(_dvb.register)
# --map-hires-trunk-grad-scale is a `built` lever (the scale the banded head's forward reads: model._map_hires.trunk_grad_scale)
_mgs.register_dvb_levers(_dvb.register)
# FAM-1: --r9-map-hires-detach-trunk (`built`: the stop-gradient the banded head reads), --w-trunk-l2sp (`loss`: model._w_trunk_l2sp), --r9-trunk-l2sp-ref (`built`: model._trunk_l2sp_ref_path)
_fam1.register_dvb_levers(_dvb.register)
import numpy as _np  # noqa: E402

# --- v3-only loss weights (everything shared is imported above) --------------
#: tactical goal regression (E8) — sized with the route/maneuver aux family;
#: the goal is a 12-number readout, not a second trajectory head.
GOAL_TAC_WEIGHT = 0.5
#: strategic goal (E3) — the ROUTE aux family's weight, deliberately: it is the
#: same kind of signal (leak-guarded LAN label) on a different head.
GOAL_STR_WEIGHT = ROUTE_WEIGHT
#: survivor-set selection CE (E9) — parallel to ANCHOR_CLS_WEIGHT: it is the
#: same "which candidate" question asked of the blended score.
SEL_V3_WEIGHT = 1.0

# ---- refcv5 weights (all default 0.0 -> the loss is bit-unchanged) --------
# ⛔ EVERY ONE OF THESE IS A DECLARED DECISION, NOT A DEFAULT, and every one
# defaults to 0.0 so that ADDING the seams to the code cannot change a run that
# does not ask for them. `--w-agent` / `--w-u0` are the switches.
#
# ⚠️ The units differ per term BY CONSTRUCTION (metres, nats, m/s^2), which is
# why they are named and stamped rather than folded into one number -- the same
# rule `SLOT_LOSS_W` and `V6LossWeights.w_select` carry.
AGENT_WEIGHT_DEFAULT = 0.0        # WP-6: the GT-supervised detection set loss
U0_WEIGHT_DEFAULT = 0.0           # WP-4: the x0 loss, in CONTROL space

# ---- ⭐⭐ E15 (GP-2, 2026-09-06): the METRIC GOAL POINT ---------------------
#: Smooth-L1 on the NORMALISED goal point (`goal_point.goal_point_loss`).
#: 1.0 is the PRE-REGISTERED launch value (`…/2026-09-06-goal-point/PREREG.md`
#: §9, `--goal-point-w 1.0`). The default here is **0.0** for the same reason
#: every refcv5 weight is: ADDING the seam to the code must not change a run
#: that does not ask for it, and the live 40 k refcv5 resumes through this file.
#: ⛔ `--goal-point-inject` with `--goal-point-w 0` is REFUSED (see
#: `_check_goal_point_args`): it builds a head, stamps the edge, and trains it
#: on nothing — the `--w-agent 0` failure, which manufactures "the goal point
#: does not help" out of a missing loss rather than out of evidence.
GOAL_POINT_WEIGHT_DEFAULT = 0.0

# ---- ⭐ M17 (2026-09-05): the detection query budget ----------------------
#: Detection queries. **100**, ruled by the Master Mind (`Decisions/
#: 2026-09-05-mm-decisions.md` §M17) after the train-corpus density was
#: MEASURED. The previous 32 was set from **val40** (max 24) and is REFUTED on
#: train: over 433,040 frames / 12,122,129 boxes / 2,308 clips the in-field ∩
#: decode-box count has mean **4.39**, p99 **30**, **max 94**, so N = 32 drops
#: **41,362 boxes (2.18 %) on 3,250 frames (0.75 %)** and the **nearest
#: sacrificed target sits at 13.1 m**.
#:
#: ⛔ ``match_slots`` keeps the **NEAREST** N, so a drop is by construction the
#: CLOSEST thing the head failed to see — not a long tail of distant clutter.
#: 13.1 m is inside the braking envelope at any urban speed, and N = 64 does
#: not fix it either (nearest sacrifice 33.9 m, still inside ≈ 43 m of
#: comfortable braking at 15 m/s). 94 is a MAX OVER A SAMPLE, not a bound, so
#: the setting carries headroom over it; 100 is also DETR's ordinary budget
#: (~100 queries against ~7 objects/image) against our mean of 4.39, i.e. 32
#: was the anomaly and surplus "no object" queries are the design working.
#:
#: MEASURED by two independent implementations (``measure_train_agent_density
#: .py`` and a numpy-free ``indep_max.py``), agreeing box for box:
#: `…/Data Engineering/Research/2026-09-05-agent-join-into-batch/RESULT.md` §P3.
#: ⭐⭐ RE-RULED 2026-09-27 (SPEC_REFCV7 §14 A9, R4): the ONE spelling is
#: `agent_slots.N_QUERIES_DEFAULT` (300 = 2.5 x the 120-target max on the refcv6 corpus line;
#: DETR finds every instance only up to ~N/2). This name stays for its readers. A run
#: recorded before the ruling (its argv has no --agent-queries) is rebuilt at its STAMPED
#: count by `agent_queries_as_trained`, never at this default.
from tanitad.models.agent_slots import N_QUERIES_DEFAULT as AGENT_QUERIES_DEFAULT  # noqa: E402
#: the registered dominance lever set — build REFUSES any other delta (C122).
REGISTERED_DELTA_KEYS = {"hier", "core.graft_target_latent"}
#: ⭐ v4 adds its own lever set on top of the hier/flat pair. Both arms of a
#: v4 run carry the SAME ego pins, so the hier-vs-flat delta is UNCHANGED - the
#: v4 levers are checked against refcv3 separately (`REGISTERED_DELTA_KEYS_V4`,
#: `tests/test_refc_v4.py::test_registered_delta_is_pinned`), which keeps the
#: two questions ("what does the hierarchy cost?" and "what does v4 change?")
#: from being answered by one confounded diff.

MILESTONES = (5000, 15000, 20000, 30000)
MAX_H_EXT = max(v3.V3_HORIZONS)            # 60 — fetched by clamp, never enum

# --- --nav-from-v7: the nav SOURCE switch (E-ARCH-NAVSRC-1, 2026-09-02) ------
#: v7.2 nav token -> legacy ``refb.NAV_COMMANDS`` name, POSITION-pinned: the
#: model's nav one-hot / embedding rows are ordered by ``NAV_COMMANDS``
#: (refc.py:2024, refc_v3.py:164) while the v7.2 ids enumerate
#: ``vocab_v7.NAV_COMMAND_TOKENS``. This is the SAME mapping
#: ``refav1_loader._NAV_TOKEN_TO_LEGACY`` pins (equality asserted by
#: tests/test_refc_v3_nav_from_v7.py). It is a local copy ON PURPOSE: the
#: trainer must not acquire an import-time dependency on a loader that is
#: shipped to pods separately; :func:`assert_nav_token_alignment` re-checks
#: the position pin at dataset init and in the preflight, so drift is loud.
NAV_TOKEN_TO_LEGACY = {"NAV_FOLLOW_ROAD": "follow", "NAV_TURN_L": "left",
                       "NAV_TURN_R": "right"}
#: the config.json stamps — an arm must be identifiable from its own artifacts
NAV_FROM_V7_DERIVATION = ("v7.2 nav_command token (oracle, provenance "
                          "ego-future; allow_oracle_nav=True)")
NAV_V1_DERIVATION = "refb_labels.nav_command (v1, unchanged)"

#: ⭐⭐ E16 — THE MAX-SPEED CHANNEL'S PROVENANCE STAMP, and the PI's binding
#: condition on using it (2026-09-10): *"stick to the labels we created in the
#: data set with the logic of minimal speed etc..."*
#:
#: ⛔ THE REQUIREMENT IS DECLARATION, NOT REFUSAL. This channel's value IS
#: `g_tac.goals.SPEED_BAND.v_hi_ms` = the max of the ego's OWN realised speed
#: over [t0+2 s, +6 s] — confirmed at three independent source sites
#: (`v7_labels.py:325-330`, this file's `--max-speed-input` help,
#: `max_speed_input.py:367`) — and quantization does not launder it (bin + `v0`
#: recovers R^2 0.9702 of the raw ego future). The PI has decided to use it
#: anyway, and that decision is CONSISTENT with the programme's existing
#: position rather than a new exception: `NAV_FROM_V7_DERIVATION` above is the
#: same class of signal, an INPUT simulating the vehicle's nav system. Max
#: speed stands in for a speed-limit service the same way.
#:
#: ⇒ So the arm must be identifiable from its own artifacts, and
#: :func:`_assert_speed_max_stamp` REFUSES TO START a run whose config would not
#: carry this string. ⛔ NO CAPABILITY CLAIM MAY BE CREDITED TO THIS CHANNEL
#: WITHOUT THE STAMP BESIDE IT.
SPEED_MAX_DERIVATION = (
    "v7.2 g_tac.goals.SPEED_BAND.v_hi_ms (oracle, provenance ego-future: max "
    "of the ego's OWN REALISED speed over [t0+2 s, +6 s]; floor from "
    ".v_lo_ms; allow_oracle_nav=True). INPUT standing in for a speed-limit "
    "service, never a training signal.")

#: ⛔ The tokens :func:`_assert_speed_max_stamp` requires to be PRESENT in the
#: stamp. Written as LITERALS, never as an expression over the constant above —
#: a check derived from the value it checks is green forever, which is exactly
#: how a label builder verified its buckets against its own rounded ladder and
#: passed while 57.5 % of the corpus was wrong.
SPEED_MAX_STAMP_REQUIRED = ("oracle", "ego-future", "SPEED_BAND.v_hi_ms",
                            "[t0+2 s, +6 s]")


def _assert_speed_max_stamp(cfg_dict: dict, args) -> None:
    """⛔ REFUSE A ``--max-speed-input`` RUN WHOSE CONFIG DOES NOT DECLARE THE
    CHANNEL'S PROVENANCE. Called before ``config.json`` is written.

    ⭐ WHY A REFUSAL AND NOT A DEFAULT. The PI authorised an **ego-future**
    input on the axis owning 88.7 % of the oracle gap. That is defensible
    exactly as long as every artifact says so — the moment a run's record omits
    it, a later reader has an arm that looks like a clean capability result and
    no way to see what fed it. A stamp that can be silently dropped is not a
    stamp.

    ⛔ It asserts on the CONTENT of the string, not on the presence of a key: a
    stamp that said "max speed: on" would satisfy a presence check and tell a
    reader nothing. The four required tokens are written as literals in
    :data:`SPEED_MAX_STAMP_REQUIRED`.

    ⚠️ Off is off: a run without the flag must NOT carry the stamp, or every
    banked arm would read as max-speed-conditioned.
    """
    on = bool(getattr(args, "max_speed_input", False))
    stamp = cfg_dict.get("speed_max_derivation")
    if not on:
        if stamp is not None:
            raise SystemExit(
                "[v3] ⛔ config carries `speed_max_derivation` but "
                "--max-speed-input is OFF. A run that did not feed the "
                "ceiling must not be stamped as one — that is the mirror of "
                "the missing-stamp failure and it manufactures a "
                "max-speed-conditioned arm out of a control.")
        return
    if not isinstance(stamp, str) or not stamp.strip():
        raise SystemExit(
            "[v3] ⛔ --max-speed-input is ON but this run's config.json would "
            "carry no `speed_max_derivation`. The channel's value is the "
            "ego's OWN FUTURE speed over the horizon being scored; the PI "
            "authorised it as a declared oracle INPUT, and the declaration is "
            "the condition. Refusing to start rather than banking an arm "
            "whose record cannot say what fed it.")
    missing = [t for t in SPEED_MAX_STAMP_REQUIRED if t not in stamp]
    if missing:
        raise SystemExit(
            f"[v3] ⛔ --max-speed-input: `speed_max_derivation` is present but "
            f"does not declare {missing}. The stamp exists so a reader who "
            f"opens config.json in ISOLATION learns the source field, the "
            f"window and the word `oracle` without going to find the code. A "
            f"stamp missing any of those is a key, not a declaration. Got: "
            f"{stamp!r}")


#: ⛔ G3 (SPEC_REFCV7 FIX-2): the largest admissible |t_trainer - t_true| of a label read, s.
LABEL_CLOCK_TOL_S: float = 0.05
#: ⛔ G3: the largest fraction of a split's clips that may lack a MEASURED clock (they are
#: counted and stamped). 0.01 admits refcv6's train split (22 of 4,369 = 0.50 % uncovered,
#: MEASURED `config.json.label_clock`); set 0.0 to require full sidecar coverage.
LABEL_CLOCK_MAX_UNVERIFIED_FRAC: float = 0.01


def trunk_equalize_rows_as_trained(config: dict) -> tuple[int, str]:
    """``(rows, why)`` -- the C26 rows a RECORDED run's trunk ACTUALLY zeroed.

    ⛔⛔ FOR EVERY REBUILD OF A PRE-FIX CHECKPOINT. Before 2026-09-26 (FIX-3) the value was an
    undeclared attribute: with ``--image-hw`` the rebuild dropped it and the trunk trained with
    0 rows (refcv6-r101-s0: argv 43, trunk 0); without ``--image-hw`` it survived. A tree with
    the fix rebuilds EVERY such argv with the rows argv names -- a model the weights never
    were. An eval loader rebuilding a recorded run must override the trunk (not the lift) to
    this value when ``config.json`` predates the stamp.

    * ``seams.trunk_equalize_bottom_rows`` present -> that (a post-fix record states it);
    * else argv ``--equalize-bottom-rows N > 0`` with ``--image-hw`` -> ``0`` (DROPPED);
    * else argv ``N`` (no rebuild ran, the attribute reached the trunk) or ``0``.
    """
    seams = config.get("seams") if isinstance(config, dict) else None
    if isinstance(seams, dict) and "trunk_equalize_bottom_rows" in seams:
        return int(seams["trunk_equalize_bottom_rows"]), "stamped (post-fix record)"
    argv = list(config.get("argv") or []) if isinstance(config, dict) else []
    n = 0
    if "--equalize-bottom-rows" in argv:
        n = int(argv[argv.index("--equalize-bottom-rows") + 1])
    if n > 0 and "--image-hw" in argv:
        return 0, (f"DROPPED: pre-fix record, argv --equalize-bottom-rows {n} with --image-hw "
                   f"(D-REFCV6-EQUALIZE-DROPPED) -- the trunk trained with 0 rows")
    return n, ("no --equalize-bottom-rows in argv" if n == 0 else
               "pre-fix record without --image-hw: the attribute reached the trunk")


def _pin_trainer_cfg(cfg: v3.RefCV3Config, args) -> v3.RefCV3Config:
    """The trainer's OWN pins on a freshly built config (both arms, all paths).

    * ``tac_vocab_version = "kin3"`` — THE documented contract this trainer
      never wired (found 2026-09-01): ``RefCV3Config``'s field comment says
      *"the kinematic trainer passes 'kin3' explicitly because its labels are
      the 3x3 kinematic classes"*, and the E6 comment says *"The trainer PINS
      its version"* — but nothing pinned it, so the v7.0 default (PI mandate
      2026-08-27) built 8-wide z_tac heads that ``compute_losses_v3``
      supervised with 3-class kinematic labels. That is EXACTLY the *"train
      silently WRONG classes"* case the width refusal names, invisible to it
      because the refusal checked only the CORE's head — and
      ``derive_man5_logprobs`` (a [B,3]x[B,3] contract) then read v7.0's
      LANE_CHANGE_L/R slots as turn_left/right into the H19 prior, an improper
      AND mis-labelled 5-way. MEASURED before the pin: preflight PASSED with
      ``tac_heads 14,364`` and ``lat_tac``/``lon_tac`` init-CE at ln(8).
      The v7.0 head is the go-forward space and NEEDS v7 labels
      (``SPEC_V7_LABEL_TRAINER_WIRING.md`` — label artifacts not yet
      deliverable), so a flag would be a dead switch today; pin, don't offer.
    * ``--image-hw`` — build the encoder at the CORPUS's geometry (e.g.
      256 640 for the B1 ``*.v2ep.pt`` cache). Param count is UNCHANGED (the
      trunk is fully convolutional; feat_dim = base_width*8 regardless), so
      the registered capacity ledger still holds; only compute changes.
      The delta gate is unaffected: both arms are pinned identically, and
      ``config_delta`` is derived from configs built through this same helper.
    """
    # ⭐ The vocabulary follows THE LABELS, not a hardcode. With --v7-labels
    # the released v7.2 tactical vocabulary (8x8) supervises the heads (PI
    # 2026-09-02, MANDATORY); otherwise the kinematic 3x3 derivation does, and
    # pinning it here is what stopped an 8-wide build training on 3 classes.
    cfg.tac_vocab_version = ("v7.0" if getattr(args, "v7_labels", None)
                             else "kin3")
    # ⭐ refcv6 §2 — the TRUNK pin goes FIRST, because the `--image-hw`
    # rebuild below reconstructs `CNNEncoderConfig` field by field and would
    # otherwise silently drop it (the same class of loss as the `rebuild_config`
    # stamp that lived only on the Namespace).
    _trunk = str(getattr(args, "trunk", "refc"))
    cfg.core.encoder.trunk = _trunk
    cfg.core.encoder.trunk_name = str(getattr(args, "trunk_name",
                                              "resnet34.a1_in1k"))
    cfg.core.encoder.trunk_mode = str(getattr(args, "trunk_mode", "shared"))
    # ⛔ MEMORY LEVERS. `resnet101` at 416x1024 does not fit on an 8 GB card without
    # them (MEASURED 2026-09-18: 22.34 GB OOM -> 2.887 GB, 4.2-4.9 s/step, all 22 heads
    # live). They travel on the CONFIG, not on a wrapper, so `config.json` records them.
    cfg.core.encoder.trunk_chunk_ckpt = int(getattr(args, "trunk_chunk_ckpt", 0) or 0)
    cfg.core.encoder.trunk_frozen_bn = bool(getattr(args, "trunk_frozen_bn", False))
    # ⭐ SPEED LEVERS (2026-09-23): the backbone in bf16 and/or NHWC. timm trunk only --
    # the in-repo `refc` trunk has neither, so the flag would be stamped and do nothing.
    cfg.core.encoder.trunk_bf16 = bool(getattr(args, "trunk_bf16", False))
    cfg.core.encoder.trunk_channels_last = bool(getattr(args, "trunk_channels_last", False))
    cfg.core.encoder.trunk_fold_bn = bool(getattr(args, "trunk_fold_bn", False))
    cfg.core.encoder.trunk_dedup_frames = bool(getattr(args, "trunk_dedup_frames", False))
    cfg.core.encoder.trunk_compile = bool(getattr(args, "trunk_compile", False))
    if cfg.core.encoder.trunk_dedup_frames and not cfg.core.encoder.trunk_frozen_bn:
        raise SystemExit(
            "[v3] ⛔ --trunk-dedup-frames without --trunk-frozen-bn: a BatchNorm training on "
            "the batch makes each frame's features depend on which frames share its batch, "
            "so computing a shared frame once would change the function.")
    if cfg.core.encoder.trunk_fold_bn and not cfg.core.encoder.trunk_frozen_bn:
        raise SystemExit(
            "[v3] ⛔ --trunk-fold-bn without --trunk-frozen-bn: only a FROZEN BatchNorm is a "
            "fixed affine that can be folded into its conv; a BN training on the batch is "
            "not, and folding it would change the function.")
    if (cfg.core.encoder.trunk_bf16 or cfg.core.encoder.trunk_channels_last
            or cfg.core.encoder.trunk_fold_bn
            or cfg.core.encoder.trunk_dedup_frames
            or cfg.core.encoder.trunk_compile) and _trunk != "timm":
        raise SystemExit(
            "[v3] ⛔ --trunk-bf16 / --trunk-channels-last / --trunk-fold-bn / "
            "--trunk-dedup-frames / --trunk-compile need --trunk timm; "
            "the in-repo `refc` trunk implements none of them, so the flag would be "
            "stamped into config.json and change nothing. Got --trunk %s." % _trunk)
    # ⛔ C26: equalize the rig-correlated black strip (see `--equalize-bottom-rows`).
    # ⛔⛔ FIX-3 (D-REFCV6-EQUALIZE-DROPPED, 2026-09-26): this line set an UNDECLARED attribute
    # and the `--image-hw` `dataclasses.replace` below dropped it, so refcv6-r101-s0 trained
    # with `--equalize-bottom-rows 43` in argv and an un-equalised trunk. It is now a DECLARED
    # field (`CNNEncoderConfig.trunk_equalize_bottom_rows`) that the rebuild carries, the
    # config class REFUSES any undeclared attribute (G-HYG), and G-DVB reads the BUILT trunk.
    _eq_rows = int(getattr(args, "equalize_bottom_rows", 0) or 0)
    if _eq_rows < 0:
        raise SystemExit("[v3] ⛔ --equalize-bottom-rows %d: a row COUNT cannot be negative."
                         % _eq_rows)
    if _eq_rows > 0 and _trunk != "timm":
        raise SystemExit(
            "[v3] ⛔ --equalize-bottom-rows %d with --trunk %s: the in-repo `refc` trunk "
            "implements no equalisation (only `TimmResNetTrunk.normalise` zeroes rows) and the "
            "BEV lift that shares the mask needs --trunk timm, so the flag would be stamped and "
            "reach nothing. Pass --trunk timm, or drop the flag." % (_eq_rows, _trunk))
    cfg.core.encoder.trunk_equalize_bottom_rows = _eq_rows
    # ⛔ A7 (2026-09-19): recalibration is only meaningful when the statistics are
    # then FROZEN -- an unfrozen BN trains on batch statistics and its running stats
    # are overwritten by momentum within steps, so a stamp saying "recalibrated"
    # would describe a run that did not use it. Refused here, before any model is
    # built or any data loaded, so the refusal costs seconds, not a launch.
    if int(getattr(args, "trunk_bn_recalib", 0) or 0) > 0:
        if not cfg.core.encoder.trunk_frozen_bn:
            raise SystemExit(
                "[v3] ⛔ --trunk-bn-recalib without --trunk-frozen-bn: the "
                "recalibrated statistics would be overwritten by BN's own momentum "
                "during training. Pass --trunk-frozen-bn, or do not recalibrate.")
        if _trunk != "timm":
            raise SystemExit(
                "[v3] ⛔ --trunk-bn-recalib needs --trunk timm (the in-repo "
                "`refc` trunk has no recalibration); got --trunk %s" % _trunk)
    cfg.core.encoder.trunk_fuse = str(getattr(args, "trunk_fuse", "concat1x1"))
    cfg.core.encoder.trunk_fuse_identity = not bool(
        getattr(args, "trunk_fuse_plain_init", False))
    # ⛔ `--no-trunk-pretrained` -- THE KNOCKOUT ARM'S ONLY ROUTE FROM ARGV.
    # `None` (the flag's default) leaves the dataclass field ALONE, so every
    # banked arm and every caller that builds a config without this Namespace
    # is bit-identical; only an explicit flag writes it. It is pinned onto the
    # CONFIG for the same reason the four lines above are: `rebuild_config`
    # reconstructs `CNNEncoderConfig` field by field.
    _tpre = getattr(args, "trunk_pretrained", None)
    if _tpre is not None:
        cfg.core.encoder.trunk_pretrained = bool(_tpre)
    _tic = int(getattr(args, "trunk_in_channels", 0) or 0)
    if _tic:
        cfg.core.encoder.in_channels = _tic
    # ---- refcv6 §2b: the ego-history encoder onto the CORE config -------- #
    # ⛔ Pinned onto the CONFIG, never only onto `args` — `rebuild_config`
    # rebuilds through this helper, so a block on the Namespace would be lost
    # on every roll.
    if bool(getattr(args, "ego_history", False)):
        from tanitad.models.ego_history import EgoHistoryConfig
        cfg.core.ego_history = EgoHistoryConfig(
            enable=True, steps=int(cfg.core.window),
            hidden=int(getattr(args, "ego_history_hidden", 64)),
            out_dim=int(getattr(args, "ego_history_out", 32)),
            kind=str(getattr(args, "ego_history_kind", "gru")))
    # ---- refcv7 NEW-1: the residual prior onto the DECODER config -------- #
    # Pinned onto the CONFIG (a declared `DecoderConfig` field), never only
    # onto `args`: `rebuild_config` rebuilds through this helper, so the eval
    # loaders replay it from argv and build the identical decoder.
    _rp_mode = str(getattr(args, "residual_prior", _kp.RESIDUAL_PRIOR_OFF)
                   or _kp.RESIDUAL_PRIOR_OFF)
    cfg.core.decoder.residual_prior = _kp.check_mode(_rp_mode)
    if _rp_mode != _kp.RESIDUAL_PRIOR_OFF and not bool(
            getattr(args, "ego_history", False)):
        raise SystemExit(
            "[v3] --residual-prior %s needs --ego-history: the prior reads "
            "the observed pose window, which reaches the model only through "
            "that channel." % _rp_mode)
    # ---- v8F alpha-1: the frozen P10 (--residual-prior p10) -------------------------------------------------- #
    # Pinned onto the CONFIG like the mode, so `rebuild_config` (the eval loaders replay argv through this helper)
    # builds the SAME P10. The identity is IN THE ARGV: the path AND its sha256. `FrozenP10` is loaded and the file
    # hashed at model build (`AnchoredDiffusionDecoder.__init__`), so train, resume and eval all enforce one rule.
    _p10_path = str(getattr(args, "p10_prior", None) or "")
    _p10_sha = str(getattr(args, "p10_prior_sha256", None) or "")
    if _rp_mode in _kp.P10_MODES:
        if not _p10_path or not _p10_sha:
            raise SystemExit(
                "[v3] --residual-prior %s needs BOTH --p10-prior <file> and --p10-prior-sha256 <hex>: a P10 whose "
                "bytes are not pinned is not an identity (the record could not say which P10 trained)." % _rp_mode)
    elif _p10_path or _p10_sha:
        raise SystemExit(
            "[v3] --p10-prior / --p10-prior-sha256 were passed with --residual-prior %s, which does not read a P10: "
            "the record would name a prior that never ran." % _rp_mode)
    cfg.core.decoder.p10_prior_path = _p10_path
    cfg.core.decoder.p10_prior_sha256 = _p10_sha.lower()
    # ---- refcv6 §3: the F1..F9 block onto the CORE config ----------------- #
    # ⛔ Pinned onto the CONFIG, never only onto `args`: `rebuild_config`
    # rebuilds through this same helper, so a block living on the Namespace
    # would be LOST on every roll — the identical failure the max-speed mode
    # and `u0_absent_under_ddim` are pinned here to avoid.
    _rv6_flags = refcv6_flags_from_args(args)
    cfg.core.decoder.refcv6 = _rv6_flags
    if _rv6_flags is not None and _rv6_flags.f6_w_u0_zero:
        # F6 IS `--w-u0 0`, and it carries its own acknowledgement so the
        # record reads "refcv6 F6" rather than "someone bypassed a guard".
        args.w_u0 = 0.0
        args.ack_ddim_no_u0 = True
    if args.image_hw:
        h, w = (int(args.image_hw[0]), int(args.image_hw[1]))
        enc = cfg.core.encoder
        # ⛔⛔ D-REFCV6-IMAGEHW-DROPS-TRUNK-FIELDS (MEASURED 2026-09-17).
        # This rebuild listed `trunk`, `trunk_pretrained` and
        # `trunk_imagenet_norm` and SILENTLY DROPPED FOUR MORE, so with
        # `--image-hw` every one of them reverted to the dataclass default:
        #   --trunk-name resnet34.a1_in1k  -> built resnet101.a1_in1k
        #   --trunk-mode inflate           -> built shared
        #   --trunk-fuse last              -> built concat1x1
        #   --trunk-fuse-plain-init        -> built the IDENTITY init
        # ⚠️ The last two are CONTROL ARMS -- `last` is the single-frame
        # control and the plain init is the deliberate regression -- so a run
        # that asked for either got the primary arm while `config.json`'s
        # `seams` block recorded the control. And `--image-hw 256 1024` is the
        # PI's own 2026-09-16 geometry, so EVERY refcv6 run on the 1024 cache
        # took this path. MEASURED on the first live perception run: argv said
        # resnet34, `fmap_s16_channels` read 1024 = resnet101.
        # ⭐ The comment 30 lines up already names the mechanism -- *"the
        # --image-hw rebuild reconstructs CNNEncoderConfig field by field and
        # would otherwise silently drop it"* -- and the fix had been applied to
        # ONE field. ⇒ Replaced by `dataclasses.replace`, which carries EVERY
        # field by construction and cannot fall behind a new one.
        cfg.core.encoder = _dc.replace(
            enc, image_size=h, image_width=None if w == h else w)
    # ---- ⭐⭐ REF-C v4 pins (E11' + E14 + X15) ------------------------
    # Applied to BOTH arms identically, exactly like every other pin here, so
    # `config_delta` stays the derived instrument it is: the v4 lever set is
    # registered in REGISTERED_DELTA_KEYS_V4 and checked against the SAME
    # helper's output, never against a hand-written list of intentions.
    # ⭐⭐ STRATEGIC BYPASS. Pinned onto the CORE config so `refc.py` and
    # `refc_v3.py` read ONE field, and applied to BOTH arms identically so
    # `config_delta` (hier vs flat) stays the derived instrument it is -- the
    # flag is equal on both sides and therefore never enters the delta.
    cfg.core.no_strategic = bool(getattr(args, "no_strategic", False))
    if getattr(args, "ego_state_inject", False):
        cfg.ego_state_inject = True
        cfg.core.ego_valid_channel = True     # precondition, not an option
    if getattr(args, "echo_base", False):
        cfg.echo_base = True
    if getattr(args, "ego_valid_channel", False):
        cfg.core.ego_valid_channel = True
    if getattr(args, "ego_dropout", None) is not None:
        cfg.core.ego_dropout = float(args.ego_dropout)
    # ---- ⭐⭐ E15 (GP-2): THE PREDICTED METRIC GOAL POINT ------------------
    # Applied to BOTH arms identically, exactly like every other pin here, so
    # `config_delta` (hier vs flat) stays the derived instrument it is.
    #
    # ⛔⛔ `--goal-point-inject` TURNS `nav_inject` OFF. That is the
    # PRE-REGISTRATION, not a side effect: PREREG §2 defines `gp_cond` as
    # "vs `base`: the TYPE of the route conditioning signal — E13's
    # `Embedding(4)->Linear->add` REPLACED by `GoalPointConditioning`
    # (`nav_inject=False`)". Running both would make the arm a two-variable
    # experiment whose result is non-attributable — the `--v2` conflation
    # failure (ten levers on two axes, result non-attributable). The swap is
    # stamped in `config.json` under `goal_point.replaces_nav_inject`, so a
    # reader never has to know this line exists.
    if getattr(args, "goal_point_inject", False):
        cfg.goal_point_inject = True
        # frozen dataclass -> `replace`, never mutation: the config object is
        # also the thing `goal_point_provenance()` is derived from, and a
        # provenance derived from a half-mutated config is worse than none.
        cfg.goal_point_cfg = _dc_replace(
            cfg.goal_point_cfg, t_goal_s=float(getattr(args, "goal_point_t",
                                                       4.0)))
        cfg.nav_inject = False
        # DERIVED HERE, at CONFIG time, not as a constructor side effect.
        # `RefCV3Model.__init__` derives the same two values from the same two
        # inputs (idempotent), but the RECORD is written from the CONFIG, and a
        # record field that only exists once a model has been built stamps
        # `gp_slot: -1` for any consumer that stamps first -- a run whose
        # artifact says it compared the goal against slot -1 while the weights
        # used slot 5. MEASURED by tests/test_goal_point_trainer_flags.py.
        cfg.core.gp_slot = gpm.goal_slot_index(
            cfg.goal_point_cfg.t_goal_s, cfg.core.trajectory.horizons)
        cfg.core.gp_scale_m = float(cfg.goal_point_cfg.range_norm_m)
        if getattr(args, "goal_point_geo_prior", False):
            cfg.core.graft_gp_point = True
    # ---- ⛔ S2 REACH CLAMP, RE-DERIVED FOR THE HORIZON ACTUALLY PLANNED OVER
    # `refc.py:652` DERIVES `horizon_s` from `max(trajectory.horizons)`, so at
    # V3_HORIZONS the band is a*6.0, not a*2.0. The inherited `sel_accel_max =
    # 2.5` therefore opens it to +-15.0 m/s on a corpus whose v0 mean is
    # 5.24 m/s -- near-vacuous. MEASURED 2026-09-04 on the refcv4 anchor
    # vocabulary over 19,602 held-out eval / 635,331 train windows
    # (`refc_anchors_6s_b1train_128.pt.json`, `clamp6s.json`):
    #     a=2.5 kills 18.02 %   a=2.0 kills 26.23 %   a=1.5 kills 38.18 %
    # and the GT-deletion rate -- the criterion that actually binds, because a
    # band that removes the trajectory the ego FLEW is wrong, not conservative
    # -- is eval 0.000 % at a>=1.5 and train 0.007 % at a=2.0 vs 0.048 % at
    # a=1.5. dADE on the survivors is +0.00000 m at every a>=1.25, so the
    # "inert on ADE" property the 2 s statistic claimed does still hold here.
    # ⚠️ The 72.08 %/77.28 % figures in `refc_v3.py` are 2 s statistics and are
    # NOT reproduced at 6 s -- they must never be quoted for this band.
    # Applied to BOTH arms, so `config_delta` (hier vs flat) is unchanged.
    if getattr(args, "sel_accel_max", None) is not None:
        cfg.core.sel_accel_max = float(args.sel_accel_max)
    # ---- refcv5 P14: THE SAMPLER MUST RANK THE FAN IT EMITTED ------------ #
    # ⛔ REFUSE THE HARMFUL HALF ON ITS OWN, BEFORE THE COMPUTE. `--sel-refined`
    # without `--sel-score-emitted` ranks by a score one denoising pass STALE,
    # and it is MEASURED 0.0259 m separated WORSE while flipping 29.82 % of
    # picks. `refc_train.py` already refuses the mirror-image split; this is the
    # same guard in the trainer that actually launches refcv5.
    _sel_ref = bool(getattr(args, "sel_refined", False))
    _sel_emit = bool(getattr(args, "sel_score_emitted", False))
    if _sel_ref and not _sel_emit:
        raise SystemExit(
            "[v3] ⛔ --sel-refined WITHOUT --sel-score-emitted ranks the fan by "
            "a score one pass STALE. MEASURED: 0.0259 m separated WORSE, "
            "29.82 % of picks flipped, BOTH minority recalls lowered. Pass "
            "--sel-score-emitted too, or neither.")
    if _sel_emit and not _sel_ref:
        raise SystemExit(
            "[v3] ⛔ --sel-score-emitted WITHOUT --sel-refined is INERT: the "
            "ranked score is `refined if sel.refined else conf`, so the "
            "emitted-fan pass would be computed and then DISCARDED -- a run "
            "that costs an extra decoder pass per step and changes nothing, "
            "while `sampler_ranks_the_fan` still stamps False. Pass both.")
    cfg.core.sel_refined = _sel_ref
    cfg.core.sel_score_emitted = _sel_emit
    cfg.core.sel_score_emitted_t = int(getattr(args, "sel_score_emitted_t", -1))
    # ⚠️ ON A SAMPLER ARM THE DEFAULT t IS THE WRONG ONE, AND IT IS SILENT.
    # `-1` means "continue the refinement loop's schedule", which is an
    # `nn.Embedding` index. The sampler conditions through the CONTINUOUS
    # `time_mlp` and its emitted fan is the FULLY DENOISED state, so the pass
    # that scores it must name t = 0. Corrected here rather than refused,
    # because the operator asking for both flags on a `ddim` arm can only mean
    # this -- and the correction is STAMPED so the record says who chose it.
    if (_sel_emit and str(getattr(args, "sampler", "none")) == "ddim"
            and int(getattr(args, "sel_score_emitted_t", -1)) < 0):
        cfg.core.sel_score_emitted_t = 0
        args.sel_score_emitted_t = 0
        args.sel_score_emitted_t_source = "auto-zero-on-ddim"
        print("[v3] --sel-score-emitted on a ddim arm: sel_score_emitted_t "
              "-1 -> 0 (the emitted fan IS the denoised state; -1 would index "
              "the refinement loop's embedding table instead)")
    # ⭐ refcv4-b — the v0-CONDITIONED vocabulary. Applied to BOTH arms, so
    # `config_delta` (hier vs flat) is unchanged and C122 still passes.
    if getattr(args, "n_anchors", None):
        # ⚠️ The vocabulary SIZE is a property of the built vocabulary, not of
        # the model family: a v0-conditioned (accel, curvature) product grid is
        # odd x odd, so it can never be exactly 128. Applied to BOTH arms.
        cfg.core.anchors.n_anchors = int(args.n_anchors)
    if getattr(args, "anchor_v0_conditioned", False):
        cfg.core.anchors.v0_conditioned = True
        cfg.core.anchors.ref_speed_ms = float(
            getattr(args, "anchor_ref_speed", 10.0))
        # ⛔ `--anchor-control-units` now DEFAULTS TO None: the artifact is the
        # authority on what its own `controls` column MEANS, and the flag is
        # an explicit OVERRIDE for a legacy file that declares nothing.
        # `_read_anchor_artifact` resolves the two BEFORE this pin runs and
        # writes the resolved value back into `args`; a None here means no
        # artifact was read (a fixed-path build), where the value is inert.
        # MEASURED 2026-09-04: the live refcv4b anchors.pt declares nothing,
        # and the same bytes read as curvature give 396 g at 36 m/s (104/117
        # over mu = 0.7) against the true 0.31 g (0/117) -- tanitad.refs.
        # anchor_meta carries the incident and the rule.
        cfg.core.anchors.control_units = str(
            getattr(args, "anchor_control_units", None) or "kappa")
        # The artifact's own derivation constants travel with it: a file
        # rolled under one kappa cap / speed floor must be re-rolled under the
        # SAME ones by the decoder, or the checkpoint-visible `anchors` buffer
        # and the per-window bank are two different vocabularies under one
        # name. Adopted here (both arms, so the hier/flat delta is unchanged)
        # and stamped into config.json by `_anchor_stamp`.
        _am = getattr(args, "_anchor_artifact_meta", None) or {}
        if _am.get("kappa_cap") is not None:
            cfg.core.anchors.kappa_cap = float(_am["kappa_cap"])
        if _am.get("alat_v_floor") is not None:
            cfg.core.anchors.alat_v_floor_ms = float(_am["alat_v_floor"])
    _pin_refcv5_seams(cfg, args)
    # ---- ⭐ E13b (D-GSTR-1 P3): the nav command's range and time -----------
    # ⛔ REFUSED WITHOUT ITS SUPPLIER AND WITHOUT ITS SEAM. `--nav-args`
    # without `--nav-from-v7` has no args to read (the values live on the
    # v7.2 record); with `--goal-point-inject` the nav path is switched OFF
    # entirely by the pre-registration above, so feeding args into it would
    # silently do nothing. Both are refused here, at config time, rather than
    # discovered as a flat result.
    if getattr(args, "nav_args", False):
        if not getattr(args, "nav_from_v7", False):
            raise SystemExit(
                "[v3] ⛔ --nav-args requires --nav-from-v7: `distance_m` / "
                "`time_s` live on the v7.2 nav_command record and there is "
                "no other supplier. Refusing rather than feeding zeros.")
        if not cfg.nav_inject:
            raise SystemExit(
                "[v3] ⛔ --nav-args with the nav path OFF (nav_inject=False, "
                "e.g. under --goal-point-inject) would be a silently inert "
                "flag. Refusing.")
        cfg.nav_args_inject = True
    # ---- ⭐⭐ E16: THE MAX-SPEED (map/nav posted-limit) INPUT ---------- #
    # PI 2026-09-01, reaffirmed 2026-09-06. OPT-IN, RECORDED IN ARGV.
    # ⛔ THE MODE IS PINNED ONTO THE CONFIG, NOT ONLY ONTO `args`, because
    # `refcv3_arm.rebuild_config` rebuilds through THIS helper: a mode that
    # lived only on the Namespace would be lost on every roll.
    # ⛔ A DEAD KNOB IS REFUSED, NOT IGNORED -- the class this trainer
    # already refuses four times (`--w-agent` under `--agents off`,
    # `--nav-args` without `--nav-from-v7`, both halves of the P14
    # selection split, `--tac-goal-tok-head` under kin3).
    _msi_on = bool(getattr(args, "max_speed_input", False))
    _msi_mode = str(getattr(args, "max_speed_mode", msi.DEFAULT_MODE))
    if not _msi_on and _msi_mode != msi.DEFAULT_MODE:
        raise SystemExit(
            f"[v3] ⛔ --max-speed-mode {_msi_mode!r} WITHOUT "
            f"--max-speed-input is INERT: no ceiling is fed, so the mode "
            f"selects the encoding of a channel that does not exist, and "
            f"config.json would stamp a mode the run never used. Pass "
            f"--max-speed-input too, or drop the mode.")
    if _msi_on:
        if args.arm != "hier":
            raise SystemExit(
                "[v3] ⛔ --max-speed-input on a FLAT arm: the ceiling's two "
                "injection sites (z_tac, ctx) exist only in the hierarchy, "
                "so the conditioner would be built and never read. Pass "
                "--arm hier, or drop --max-speed-input.")
        cfg.max_speed_input = True
        cfg.max_speed_cfg = msi.MaxSpeedConfig(enabled=True, mode=_msi_mode)
    # ---- ⛔ D-TACGOAL-1 / D-ROLL-1h: the tactical-goal SET head ----- #
    # OPT-IN, RECORDED IN ARGV. Building this head on the vocabulary alone
    # made refcv4b, three refcv3 checkpoints and the LIVE refcv5 run
    # unrollable, because its 11,286 params are absent from every recorded
    # `param_breakdown` and `cross_check_config` correctly refuses.
    # ⚠ The vocabulary REMAINS NECESSARY (refc_v3.py gates on
    # `_vv != "kin3" AND cfg.tac_goal_tok_head`); this only moves the
    # DECISION to an explicit lever. Asking for the head without the
    # vocabulary that has one is REFUSED here rather than silently
    # ignored -- the dead-flag class this trainer already refuses four
    # times (`--w-agent` under `--agents off`, `--nav-args` without
    # `--nav-from-v7`, and both halves of the P14 selection split).
    if getattr(args, "tac_goal_tok_head", False):
        if str(getattr(cfg, "tac_vocab_version", "")) == "kin3":
            raise SystemExit(
                "[v3] REFUSED: --tac-goal-tok-head with the kin3 "
                "vocabulary. kin3 is the 3x3 KINEMATIC derivation and "
                "has no tactical-goal token set, so refc_v3.py would "
                "build nothing and the flag would be silently inert. "
                "Pass --v7-labels (which pins tac_vocab_version=v7.0), "
                "or drop --tac-goal-tok-head.")
        cfg.tac_goal_tok_head = True
    _pin_refcv6_tactical(cfg, args)
    _pin_refcv7(cfg, args)
    _pin_refcv8(cfg, args)
    # refcv9 R9-PF: argv -> cfg.refcv9 (OFF: the default R9Config, which builds nothing)
    _r9p.pin_args(args)
    if _r9p.is_on(args):
        cfg.refcv9 = _r9p.config_from_args(args)
    # refcv9 --r9-alloc-force-schedule: a malformed spec / a dead combination is refused at argv time (OFF: nothing)
    _r9af.pin_args(args)
    # ⛔⛔ G-HYG: the strict config classes refuse an undeclared attribute AT ASSIGNMENT; this
    # walk catches the two routes that bypass `__setattr__` (a `__dict__` write, and a config
    # class of another module that is not decorated) before any model is built from it.
    _hyg.assert_config_hygiene(cfg, where="_pin_trainer_cfg")
    return cfg


def _pin_ema_guard(args) -> None:
    """refcv8 R8-WARMUP: ``--ema-decay`` / ``--b1-guard-ref-ap2m`` / ``--b1-guard-step`` refusals, before config.json
    and before a batch (M18: a flag that is stamped and reaches nothing is refused, never discovered from a flat run).

    ``--ema-decay 0`` (the default) is the tip: nothing below applies and nothing is built. The B1 guard needs
    everything it READS to exist: the EMA (it reads ``ema_eval_box3d_ap2m``), an in-run eval, the box3d detection
    metrics (``--slot-vis1`` + ``--w-box3d > 0``: the AP exists only with VIS-1 targets), and the ``--opt dd`` encoder /
    head pair it cuts (with ``--encoder-lr-mult < 1``, else the 'cut' could not lower anything)."""
    _d = getattr(args, "ema_decay", 0.0)
    _d = 0.0 if _d is None else float(_d)
    if not (_d == 0.0 or 0.0 < _d < 1.0):
        raise SystemExit(f"[refcv8] --ema-decay {_d!r} must be 0 (off) or in (0, 1)")
    _ref = getattr(args, "b1_guard_ref_ap2m", None)
    _gs = getattr(args, "b1_guard_step", None)
    if _ref is None:
        if _gs is not None:
            raise SystemExit("[refcv8] --b1-guard-step without --b1-guard-ref-ap2m: the guard is not armed, so the flag "
                             "would be recorded in config.json and do nothing")
        return
    _gs = _wema.B1_DEFAULT_STEP if _gs is None else int(_gs)
    try:
        _wema.b1_guard_state(float(_ref), _gs)
    except _wema.B1GuardError as e:
        raise SystemExit(f"[refcv8] --b1-guard-*: {e}")
    _bad = []
    if not _d > 0.0:
        _bad.append("--ema-decay 0: the guard reads the EMA's box3d AP@2 m, which does not exist")
    if not (getattr(args, "eval_cache", None) and int(getattr(args, "eval_every", 0) or 0) > 0):
        _bad.append("no in-run eval (--eval-cache and --eval-every > 0): the guard has no row to read")
    if not bool(getattr(args, "slot_vis1", False)):
        _bad.append("--slot-vis1 is off: the box3d detection metrics (eval_box3d_ap2m) exist only with VIS-1 targets")
    if not float(getattr(args, "w_box3d", 0.0) or 0.0) > 0.0:
        _bad.append("--w-box3d is 0: there is no box3d head, so no box3d AP@2 m")
    if str(getattr(args, "opt", "adam")) != "dd":
        _bad.append("--opt is not dd: the cut needs the 'encoder' (trunk) and 'head' parameter groups")
    elif not float(getattr(args, "encoder_lr_mult", 0.5)) < 1.0:
        _bad.append("--encoder-lr-mult >= 1: the trunk peak is not below the head peak, so the 'cut' could not cut")
    if _gs > int(getattr(args, "steps", 0) or 0):
        _bad.append(f"--b1-guard-step {_gs} > --steps {getattr(args, 'steps', 0)}: the guard could never fire")
    if _bad:
        raise SystemExit("[refcv8] ⛔ the B1 guard is armed (--b1-guard-ref-ap2m) but cannot work:\n  - "
                         + "\n  - ".join(_bad))


def _pin_r8_label_source(args) -> None:
    """PI 2026-10-11 (Sayed): *"yes use the quantified label as input, it is not a training signal, it is the maximal
    wished speed ... It is important to assure the road type quantization and avoid the exact value of the future
    speed as target speed."*  ``--r8-speed-input label`` = the 4-way set-speed channel's SOURCE is refcv7's road-type
    sidecar ({30, 50, 100, 120} km/h): it NEEDS the sidecar (train, and the eval one beside an in-run eval), unlike
    n2 / n3 where the sidecar is refused. The quantization itself is enforced at LOAD (``r8train.read_road_type_sidecar``)."""
    if not getattr(args, "speed_max_sidecar_v6", None):
        raise SystemExit("[refcv8] ⛔ --r8-speed-input label without --speed-max-sidecar-v6: the label source IS "
                         "refcv7's road-type set-speed sidecar (PI 2026-10-11) -- pass it")
    if getattr(args, "eval_cache", None) and not getattr(args, "speed_max_sidecar_v6_eval", None):
        raise SystemExit("[refcv8] ⛔ --r8-speed-input label with an --eval-cache but no --speed-max-sidecar-v6-eval: "
                         "the eval split would be fed another split's road types (or none)")


def _pin_refcv8(cfg, args) -> None:
    """refcv8 WP-B (DESIGN.md sec. 3) -- argv -> cfg.refcv8, with refusals that fire before config.json."""
    _pin_ema_guard(args)
    _mof.pin_args(args)          # PI D-R9-MAPHEAD-PRECISION: --r8-train-only-map's refusals (a no-op when off)
    #                              refcv9 warm start: --r9-train-only's refusals (the same machinery; a no-op when off)
    _mfp.pin_args(args)          # refcv9 warm start: --w-map-fp's refusals (a no-op at the default 0)
    _mbf.pin_args(args)          # refcv9 C1: --r9-map-banded's refusals (incl. --w-map-fp, retired under it; a no-op when off)
    _bbf.pin_args(args)          # refcv9 B3: --r9-box-*'s refusals (a no-op when every flag is off)
    _moe.pin_args(args)          # refcv9 C2: --r9-map-own-enc's refusals (needs --r9-map-banded; a no-op when off)
    _f1.pin_args(args)           # refcv9 F1: --r9-map-fpn / --r9-map-pv-aux / --w-map-pv-aux's refusals (pv-aux needs fpn and a weight > 0; a no-op when all are off)
    _moe64.pin_args(args)        # refcv9 E1-M3N20L64: --r9-map-own-enc-lift64's refusals (needs --r9-map-banded, exclusive with --r9-map-own-enc; a no-op when off)
    _pwf.pin_args(args)          # refcv9 C8: the planner wires' refusals (a no-op when both flags are off)
    _bda.pin_args(args)          # refcv9 C3: --r9-box-depth-aux's refusals (needs the rig, --map-hires on, the join3d cuboids; a no-op when off)
    _r10rh.pin_args(args)        # refcv10 P7(b)+(c) R10-REDHOLD: --r10-redhold-labels / -md5 / --r10-redhold-oversample refusals (mutually required; needs --tac-decoder-v6, --w-tac-v6 > 0, the v9 release; a no-op when all are unset)
    _r10l.pin_args(args)         # refcv10 P7(d) R10-LIGHT: --r10-light-labels / -md5 refusals (mutually required; needs --tac-decoder-v6, --w-tac-v6 > 0, the v9 release; a no-op when both are unset)
    _r10b.pin_args(args)         # refcv10 R10-BEV: --r10-bev-sem's refusals, BOTH directions (switch <-> weight <-> labels <-> md5 <-> map-hires-pool; a no-op when all four are off)
    _r10w.pin_args(args)         # refcv10 P1 R10-WPS: --r10-wps's refusals, BOTH directions (switch <-> weight <-> labels <-> md5 <-> --bev-coupling; a separate arm from R10-BEV / R10-SCR; a no-op when all four are off)
    _p3f.pin_args(args)          # refcv9 C4: --r9-box-persp-aux / --r9-box-bev2-aux refusals (mutually exclusive; need the rig, --w-box3d > 0, the join3d cuboids; a no-op when off)
    _bc5.pin_args(args)          # refcv9 C5-REST: --r9-box-layers's refusals (needs --w-box3d > 0, no freeze; a no-op when unnamed)
    _bw.pin_args(args)           # refcv9 T1: --r9-bev-warp's refusals (--map-hires on, the timm shared trunk, no freeze / --ablate-frames; dead lags / shuffle refused; the rig OR the full model; a no-op when off)
    _gse = int(getattr(args, "grad_share_every", 0) or 0)
    if _gse < 0 or (_gse > 0 and _gse % max(1, int(getattr(args, "log_every", 50) or 50)) != 0):
        raise SystemExit(f"[refcv8] --grad-share-every {_gse} must be 0 or a positive multiple of --log-every "
                         f"{getattr(args, 'log_every', 50)}: a reading taken on a step that is not logged is "
                         f"computed and thrown away")
    try:
        _gs_keep_pin = _gshare.parse_keep(getattr(args, "grad_share_terms", None))
    except ValueError as e:
        raise SystemExit(f"[refcv8] --grad-share-terms: {e}")
    if _gs_keep_pin is not None and _gse == 0:
        raise SystemExit("[refcv8] --grad-share-terms names terms but --grad-share-every is 0: the instrument is off, "
                         "so the flag would be recorded in config.json and do nothing")
    try:
        _gshare.parse_at(getattr(args, "grad_share_at", None), _gse, int(getattr(args, "steps", 0) or 0))
    except ValueError as e:
        raise SystemExit(f"[refcv8] --grad-share-at: {e}")
    _mdc.pin_args(args)          # K2DC: --map-hires-share-*'s refusals (a no-op while --map-hires-share-target is unset)
    _bdc.pin_args(args)          # refcv10 R10-BEV dose: --r10-bev-share-*'s refusals (target needs --r10-bev-sem and an initial weight inside the bounds; a no-op while --r10-bev-share-target is unset)
    _r10d.pin_args(args, TRAJ_WEIGHT)   # refcv10 P4 dose: --r10-dose-*'s refusals (stray flag without terms; traj needs a named cap; one term never gets two controllers; initial weights inside [0.01, cap]; a no-op while --r10-dose-terms is unset)
    _mgs.pin_args(args)          # --map-hires-trunk-grad-scale's refusals (outside [0, 1]; < 1 needs the banded head; a no-op at 1.0)
    _fam1.pin_args(args)         # FAM-1: FL1's detach (refused with --map-hires-share-target) and FL2's weight / ref pair; an unfilled @@FILL placeholder in a path flag (a no-op when all are off)
    if bool(getattr(args, "smoke_seed_ego_frames", False)) and int(getattr(args, "steps", 0) or 0) > 100:
        raise SystemExit("[v3] --smoke-seed-ego-frames is a SMOKE flag (it adds an extra, hand-picked batch): "
                         "refused above --steps 100")
    if not bool(getattr(args, "refcv8", False)):
        # SPEC_WPB_LADDER sec. 1 (registered): EVERY arm, V0 included, feeds the past-only N2 with the trained unknown
        # row. Without --refcv8 that is a SPEED-ONLY mode: the v9 release is joined for its input column alone (the
        # arm's own labels stay its targets); every other refcv8 flag stays a dead flag.
        _so = getattr(args, "r8_speed_input", None)
        _spd_ok = (("r8_speed_input", "r8_speed_unknown_p", "r8_roll_speed_input", "r8_v9_labels",
                    "r8_v9_labels_eval") if _so else ())
        for k in ("r8_n_alloc", "w_r8_listwise", "w_r8_sat", "w_r8_subscore", "w_r8_cons", "w_r8_alloc_l1",
                  "r8_prior_free_group",
                  "r8_lat_prior_dropout", "r8_v9_labels", "r8_v9_labels_eval", "r8_nav_from_v9",
                  "r8_no_rc", "r8_derange_feed", "r8_rc_roll", "r8_roll_targets",
                  "r8_speed_input", "r8_speed_unknown_p", "r8_roll_speed_input", "w_r8_v9_cons",
                  "r8_alloc_emit_start", "r8_speed_enc8", "r8_critic_drivable", "w_r8_drivable"):
            if k in _spd_ok:
                continue
            v = getattr(args, k, None)
            if v not in (None, False, 0, 0.0):
                raise SystemExit(f"[refcv8] --{k.replace('_', '-')} without --refcv8: a dead flag (refused)")
        if _so:
            _side = [f for f in ("speed_max_sidecar_v6", "speed_max_sidecar_v6_eval") if getattr(args, f, None)]
            _label = str(_so) == r8train.R8_SPEED_LABEL
            if _side and not _label:       # PI 2026-10-11: the `label` source IS the sidecar; n2 / n3 still refuse it
                raise SystemExit("[refcv8] ⛔ X3: --r8-speed-input with the v8 FUTURE-MAX sidecar (--%s): one channel, "
                                 "one source, and the sidecar is the oracle (D4 LEAK 0.238)"
                                 % " / --".join(f.replace("_", "-") for f in _side))
            if not bool(getattr(args, "max_speed_input_v6", False)):
                raise SystemExit("[refcv8] --r8-speed-input names the SOURCE of the 4-way set-speed channel; the "
                                 "channel itself is --max-speed-input-v6 (pass both)")
            if _label:
                _pin_r8_label_source(args)
            else:
                if not getattr(args, "r8_v9_labels", None):
                    raise SystemExit("[refcv8] --r8-speed-input reads the v9 release's past-only column: pass "
                                     "--r8-v9-labels")
                if getattr(args, "eval_cache", None) and not getattr(args, "r8_v9_labels_eval", None):
                    raise SystemExit("[refcv8] --r8-speed-input with an --eval-cache but no --r8-v9-labels-eval: the "
                                     "eval split would have no past-only speed source")
            _sp = getattr(args, "r8_speed_unknown_p", None)
            if _sp is not None and not 0.0 < float(_sp) < 1.0:
                raise SystemExit(f"[refcv8] --r8-speed-unknown-p {_sp} must be in (0, 1): the unknown row is a "
                                 f"TRAINED input (X3) and a known row must exist")
            if bool(getattr(args, "r8_roll_speed_input", False)) and int(getattr(args, "batch", 0) or 0) < 2:
                raise SystemExit("[refcv8] --r8-roll-speed-input needs --batch >= 2 (a roll over one row is the "
                                 "identity)")
            cfg.refcv8.speed_input = str(_so)
        return
    if args.arm != "hier" or not bool(getattr(args, "tac_decoder_v6", False)):
        raise SystemExit("[refcv8] --refcv8 needs --arm hier and --tac-decoder-v6 (the conditioning reads the "
                         "behaviour decoder)")
    if str(getattr(args, "sampler", "none")) != "ddim":
        raise SystemExit("[refcv8] --refcv8 conditions the DDIM sampler; pass --sampler ddim")
    if bool(getattr(args, "refcv7", False)):
        raise SystemExit("[refcv8] --refcv8 with --refcv7 (WTA + scorer): two re-rankers, not attributable")
    if float(args.r8_rc_dropout) < r8train.RC_DROPOUT_MIN:
        raise SystemExit(f"[refcv8] --r8-rc-dropout {args.r8_rc_dropout} < {r8train.RC_DROPOUT_MIN} "
                         f"(MM binding 2026-10-04)")
    if not (0.0 < float(args.r8_nav_args_dropout) < 1.0):
        raise SystemExit("[refcv8] --r8-nav-args-dropout must be in (0, 1): NavSim-legal agents get the bare "
                         "command only, so the model must train with 'unknown distance/time' rows")
    # ---- the v9 release (WP-A INTEGRATION.md; MM binding 2026-10-04 items 1-6) ----------------------------- #
    if getattr(args, "r8_v9_labels", None) or getattr(args, "r8_v9_labels_eval", None):
        r8train._v9()                     # the reader must be in this tree (SystemExit names it otherwise)
    if getattr(args, "r8_v9_labels_eval", None) and not getattr(args, "r8_v9_labels", None):
        raise SystemExit("[refcv8] ⛔ --r8-v9-labels-eval without --r8-v9-labels: the eval would score v9 "
                         "targets the model was never trained on")
    if (getattr(args, "r8_v9_labels", None) and getattr(args, "eval_cache", None)
            and not getattr(args, "r8_v9_labels_eval", None)):
        raise SystemExit("[refcv8] ⛔ --r8-v9-labels with an --eval-cache but no --r8-v9-labels-eval: train and "
                         "eval would be supervised by two different label releases (v9 vs v7.2)")
    # ---- the deliberate-regression arms' flags (SPEC_WPB_LADDER sec. 2): training-only, roll-by-one, no RNG ---- #
    _regr = [k for k in ("r8_derange_feed", "r8_rc_roll", "r8_roll_targets", "r8_roll_speed_input")
             if getattr(args, k, None)]
    if _regr and int(getattr(args, "batch", 0) or 0) < 2:
        raise SystemExit("[refcv8] ⛔--%s needs --batch >= 2: a roll by one row over a batch of one is "
                         "the identity, so the regression arm would be the treatment arm" % " / --".join(
                             k.replace("_", "-") for k in _regr))
    if bool(getattr(args, "r8_rc_roll", False)) and (not getattr(args, "r8_v9_labels", None)
                                                       or bool(getattr(args, "r8_no_rc", False))):
        raise SystemExit("[refcv8] ⛔--r8-rc-roll needs a route checkpoint to roll (--r8-v9-labels, "
                         "and not --r8-no-rc)")
    _rt = getattr(args, "r8_roll_targets", None)
    if _rt == "map" and not (str(getattr(args, "map_hires", "off")) == "on"
                              and float(getattr(args, "w_map_hires", 0.0) or 0.0) > 0.0):
        raise SystemExit("[refcv8] ⛔--r8-roll-targets map needs --map-hires on with --w-map-hires > 0 "
                         "(no 10 cm map target to roll)")
    if _rt == "tac" and not float(getattr(args, "w_tac_v6", 0.0) or 0.0) > 0.0:
        raise SystemExit("[refcv8] ⛔--r8-roll-targets tac needs --w-tac-v6 > 0 (no tactical loss "
                         "would read the rolled targets)")
    if bool(getattr(args, "r8_nav_from_v9", False)) and not getattr(args, "r8_v9_labels", None):
        raise SystemExit("[refcv8] ⛔ --r8-nav-from-v9 without --r8-v9-labels: there is no v9 nav token to feed")
    if (float(args.r8_rc_noise_along_m) < r8train.RC_NOISE_ALONG_M
            or float(args.r8_rc_noise_lat_m) < r8train.RC_NOISE_LAT_M):
        raise SystemExit(f"[refcv8] ⛔ route-checkpoint training noise ({args.r8_rc_noise_along_m}, "
                         f"{args.r8_rc_noise_lat_m}) m is below the E2'-CERTIFIED ({r8train.RC_NOISE_ALONG_M}, "
                         f"{r8train.RC_NOISE_LAT_M}) m: the CLEAN checkpoint carries future speed (WP-A INTEGRATION "
                         f"sec. 4)")
    # ---- X3 (SPEC_REFCV8 sec. 8.3; MM ruling Q5): the speed input is PAST-ONLY; the v8 future-max sidecar is refused -- #
    _si = getattr(args, "r8_speed_input", None)
    _side = [f for f in ("speed_max_sidecar_v6", "speed_max_sidecar_v6_eval") if getattr(args, f, None)]
    if _side and _si != r8train.R8_SPEED_LABEL:      # PI 2026-10-11: `label` IS the sidecar; n2 / n3 / none refuse it
        raise SystemExit("[refcv8] ⛔ X3: --%s on a refcv8 run feeds the v8 FUTURE-MAX sidecar -- a future-ego "
                         "speed ORACLE input (K12; D4 LEAK 0.238 against the 0.05 bar, SPEC_REFCV8 sec. 8.3). The speed "
                         "channel's source is --r8-speed-input n2 (past-only, MM ruling Q5)."
                         % " / --".join(f.replace("_", "-") for f in _side))
    if bool(getattr(args, "max_speed_input_v6", False)) and not _si:
        raise SystemExit("[refcv8] ⛔ X3: --max-speed-input-v6 on a refcv8 run without --r8-speed-input: the "
                         "channel has no past-only source (N2 / N3, MM ruling Q5)")
    if _si:
        if not bool(getattr(args, "max_speed_input_v6", False)):
            raise SystemExit("[refcv8] --r8-speed-input names the SOURCE of the 4-way set-speed channel; the "
                             "channel itself is --max-speed-input-v6 (pass both)")
        if _si == r8train.R8_SPEED_LABEL:
            _pin_r8_label_source(args)
        elif not getattr(args, "r8_v9_labels", None):
            raise SystemExit("[refcv8] --r8-speed-input reads the v9 release's past-only column: pass --r8-v9-labels")
        _sp = getattr(args, "r8_speed_unknown_p", None)
        if _sp is not None and not 0.0 < float(_sp) < 1.0:
            raise SystemExit(f"[refcv8] --r8-speed-unknown-p {_sp} must be in (0, 1): the unknown row is a TRAINED "
                             f"input (X3) and a known row must exist")
    if bool(getattr(args, "r8_speed_enc8", False)) and _si != "n2":
        raise SystemExit("[refcv8] --r8-speed-enc8 encodes the N2 LADDER: it needs --r8-speed-input n2 (N3 has three "
                         "classes, `label` has the four road-type steps; with no source there is nothing to encode)")
    if not _si and (getattr(args, "r8_speed_unknown_p", None) is not None
                    or bool(getattr(args, "r8_roll_speed_input", False))):
        raise SystemExit("[refcv8] --r8-speed-unknown-p / --r8-roll-speed-input without --r8-speed-input: "
                         "there is no past-only speed input to drop or roll (a dead flag)")
    if bool(getattr(args, "r8_speed_unknown_always", False)) and _si != "label":
        raise SystemExit("[refcv8] --r8-speed-unknown-always (H-NT-DECIDE-1) declares the LABEL source's train "
                         "sidecar all-unknown: it needs --r8-speed-input label (a dead flag otherwise)")
    if getattr(args, "agent_join", None) and not getattr(args, "join_defect_masks", None):
        # MM binding 2026-10-04 item 6: the 693-box ego-footprint mask is APPLIED on refcv8 (the 8-clip drop list
        # is NOT -- PI decision 8 is open, the default is keep). WP-C's list reproduces D3's 693 boxes / 18 clips.
        raise SystemExit("[refcv8] ⛔ --refcv8 with --agent-join needs --join-defect-masks "
                         "(stack/tanitad/configs/refcv8_join_label_defects.json): the ego-as-agent boxes must be "
                         "masked on refcv8 (MM binding 2026-10-04)")
    r = cfg.refcv8
    r.enable = True
    r.modulate_base = not bool(args.r8_no_modulate_base)
    r.base_constraints = bool(args.r8_base_constraints)
    r.n_alloc = int(args.r8_n_alloc)
    r.alloc_top_k = int(args.r8_alloc_top_k)
    r.alloc_emit = bool(args.r8_alloc_emit)
    r.prior_free_group = bool(args.r8_prior_free_group)
    r.prior_free_emit = bool(args.r8_prior_free_emit)
    r.lat_prior_dropout = float(args.r8_lat_prior_dropout)
    r.cond_dropout = float(args.r8_cond_dropout)
    r.tf_start, r.tf_end = float(args.r8_tf_start), float(args.r8_tf_end)
    r.w_cons = float(args.w_r8_cons)
    r.w_sat = float(args.w_r8_sat)
    r.w_alloc_l1 = float(args.w_r8_alloc_l1)
    r.w_listwise = float(args.w_r8_listwise)
    r.w_subscore = float(args.w_r8_subscore)
    r.w_v9_cons = float(getattr(args, "w_r8_v9_cons", 0.0) or 0.0)
    r.v9_cons = r.w_v9_cons > 0.0
    if r.v9_cons and not getattr(args, "r8_v9_labels", None):
        raise SystemExit("[refcv8] --w-r8-v9-cons > 0 without --r8-v9-labels: the v9 constraint heads would be built "
                         "and supervised by nothing (MM ruling Q2 reads the v9 release's constraint vectors)")
    r.seed = int(args.r8_seed)
    r.speed_input = str(_si or "")
    r.speed_enc8 = bool(getattr(args, "r8_speed_enc8", False))
    if r.w_sat > 0.0 and r.n_alloc <= 0:
        raise SystemExit("[refcv8] --w-r8-sat > 0 with no allocated candidates: L_sat acts on the allocated set "
                         "only (never the base fan) -- it would train nothing")
    if r.w_cons <= 0.0:
        raise SystemExit("[refcv8] --w-r8-cons 0: the constraint heads would be built and never supervised "
                         "(pass it explicitly; SPEC_WPB uses 0.05 -- the default is 0.0 by the weight invariant)")
    if r.n_alloc > 0 and r.w_alloc_l1 <= 0.0:
        raise SystemExit("[refcv8] --r8-n-alloc > 0 with --w-r8-alloc-l1 0: the allocated candidates would be "
                         "generated and never matched to GT (SPEC_WPB T2 uses 1.0)")
    # ---- MM ruling Q1 (SPEC_REFCV8 sec. 3.1, I-2): the extra candidates' EMISSION schedule ---------------------- #
    _es = getattr(args, "r8_alloc_emit_start", None)
    # ⭐ refcv9 WARM START (MM 2026-10-27, R9W-EMIT-START): the run warm-starts from refcv8's EMA model, whose extra
    # candidates were EMITTED from refcv8 step 1,000 to its end -- so emission from step 0 IS the step-0 identity of
    # the emitted plan (I-2 read against the model actually loaded), and a start >= 1 would HIDE them. Declared as an
    # explicit `--r8-alloc-emit-start 0`, admitted ONLY with --r9-train-only; absent / every other run: unchanged.
    _es0_r9 = _es is not None and int(_es) == 0 and _mof.is_r9(args)
    if _es is not None:
        if int(_es) < 1 and not _es0_r9:
            raise SystemExit(f"[refcv8] --r8-alloc-emit-start {_es} must be >= 1: emission from step 0 is the "
                             f"un-scheduled default (pass no start)")
        if not (r.alloc_emit or r.prior_free_emit):
            raise SystemExit("[refcv8] --r8-alloc-emit-start without --r8-alloc-emit / --r8-prior-free-emit: a start "
                             "for an emission that is never switched on (a dead flag)")
    r.emit_start = int(_es or 0)
    # ---- the drivable-area critic (MM 2026-10-04, D6 P1'): opt-in, zero-init score term, map-head feature ------- #
    r.critic_drivable = bool(getattr(args, "r8_critic_drivable", False))
    r.w_drivable = float(getattr(args, "w_r8_drivable", 0.0) or 0.0)
    r.critic_banded = bool(r.critic_drivable and getattr(args, "r9_map_banded", False))      # refcv9 C8 W-MAP-1 (OFF: the tip's False)
    if r.critic_drivable and str(getattr(args, "map_hires", "off") or "off") != "on":
        raise SystemExit("[refcv8] --r8-critic-drivable reads the model's OWN 10 cm map head at inference and its "
                         "SAM3 target in training: pass --map-hires on")
    if r.critic_drivable and r.w_drivable <= 0.0:
        raise SystemExit("[refcv8] --r8-critic-drivable with --w-r8-drivable 0: the critic would be built and never "
                         "supervised")
    if r.w_drivable > 0.0 and not r.critic_drivable:
        raise SystemExit("[refcv8] --w-r8-drivable > 0 without --r8-critic-drivable: a weight with no critic")
    if getattr(args, "init_from", None) and r8train.emits_at_step0(r) and not _es0_r9:
        raise SystemExit("[refcv8] ⛔ a WARM-STARTED run (--init-from) that emits extra candidates from step 0 "
                         "breaks step-0 identity of the emitted plan (I-2, MM ruling Q1): pass --r8-alloc-emit-start "
                         "S_emit >= 1, or drop the emission flag")


def _pin_refcv7(cfg, args) -> None:
    """refcv7 (PI 2026-09-19, `SPEC_REFCV7.md`) — argv -> cfg, with refusals.

    ⛔ Every refusal fires before `config.json` and before a batch: each is a
    dead-flag or zero-gradient class this trainer already refuses elsewhere.
    """
    on = bool(getattr(args, "refcv7", False))
    w_wta = float(getattr(args, "w_r7_wta", 0.0) or 0.0)
    w_sc = float(getattr(args, "w_r7_scorer", 0.0) or 0.0)
    if not on:
        if w_wta > 0.0 or w_sc > 0.0:
            raise SystemExit(
                "[refcv7] ⛔ --w-r7-wta / --w-r7-scorer > 0 without --refcv7: "
                "the heads are not built, so the weights would be stamped and "
                "read by nothing.")
        return
    if r7h is None or r7o is None:
        raise SystemExit(
            "[refcv7] ⛔ --refcv7, but tanitad.refs.refcv7_heads / refcv7_oracle are "
            "NOT IN THIS TREE -- the refcv7 stream has not landed its modules on this "
            "branch. Land them (with refc_v3.py's refcv7 fields and their tests), or "
            "run without --refcv7.")
    if args.arm != "hier":
        raise SystemExit("[refcv7] ⛔ --refcv7 needs --arm hier (it rides the "
                         "hierarchy's refcv6 scene hook).")
    if not bool(getattr(args, "tac_decoder_v6", False)):
        raise SystemExit(
            "[refcv7] ⛔ --refcv7 needs --tac-decoder-v6: the scene (agent "
            "slots + BEV tokens) and the [nav, max-speed, v0, a0] condition "
            "exist only in the refcv6 scene hook.")
    if str(getattr(args, "trunk", "refc")) != "timm":
        raise SystemExit("[refcv7] ⛔ --refcv7 needs --trunk timm (the image "
                         "tokens are the stride-16 map).")
    if w_wta <= 0.0 and w_sc <= 0.0:
        raise SystemExit(
            "[refcv7] ⛔ --refcv7 with BOTH weights 0: two heads built and "
            "trained at zero gradient (the tac_goal_tok_head defect).")
    if w_wta <= 0.0:
        raise SystemExit(
            "[refcv7] ⛔ --w-r7-wta 0: the WTA decoder would be built and never "
            "supervised, and its 64 untrained proposals would still enter "
            "selection. Pass a weight, or drop --refcv7.")
    sel = not bool(getattr(args, "r7_no_select", False))
    if w_sc <= 0.0 and sel:
        raise SystemExit(
            "[refcv7] ⛔ scorer selection with --w-r7-scorer 0: the DEPLOYED "
            "pick would come from an untrained scorer. Pass --w-r7-scorer > 0, "
            "or --r7-no-select.")
    if w_sc > 0.0:
        if not (float(getattr(args, "r7_nav_tau_rad", 0.0) or 0.0) > 0.0):
            raise SystemExit(
                "[refcv7] ⛔ --w-r7-scorer > 0 needs --r7-nav-tau-rad > 0. The "
                "nav sub-score is how selection FOLLOWS nav (PI: mandatory); "
                "`compliance_target` has no default tolerance and an invented "
                "one is a number with no evidence class. Derive it on the TRAIN "
                "split: scripts/refcv7_derive_nav_tau.py.")
        if not getattr(args, "agent_join", None):
            raise SystemExit(
                "[refcv7] ⛔ --w-r7-scorer > 0 needs --agent-join: without GT "
                "agents the NC/TTC oracle abstains on EVERY window and the "
                "scorer's safety heads are never supervised.")
        if not (float(getattr(args, "w_map", 0.0) or 0.0) > 0.0):
            raise SystemExit(
                "[refcv7] ⛔ --w-r7-scorer > 0 needs the SAM3 map (--map-gt-root "
                "with --w-map > 0): the DAC oracle reads it, and without it "
                "drivable-area compliance is never supervised.")
    hc = cfg.refcv7_head_cfg
    hc.d_model = int(args.r7_d_model)
    hc.n_layers = int(args.r7_layers)
    hc.n_heads = int(args.r7_heads)
    hc.n_queries = int(args.r7_queries)
    hc.scorer_self_attn = bool(getattr(args, "r7_scorer_self_attn", False))
    cfg.refcv7 = True
    cfg.refcv7_img_pool = int(args.r7_img_pool)
    cfg.refcv7_select = sel
    cfg.refcv7_w_ttc = float(args.r7_w_ttc)
    cfg.refcv7_w_ep = float(args.r7_w_ep)
    cfg.refcv7_w_comf = float(args.r7_w_comf)
    if bool(getattr(args, "r7_toad", False)):
        if w_sc <= 0.0:
            raise SystemExit(
                "[refcv7] ⛔ --r7-toad with --w-r7-scorer 0: the search's reward "
                "IS the scorer, so an untrained one would be optimised against "
                "(TOAD's own finding: a scorer that does not generalise off its "
                "proposals makes the search WORSE than the base planner).")
        cfg.refcv7_toad = True
        cfg.refcv7_toad_iters = int(args.r7_toad_iters)
        cfg.refcv7_toad_samples = int(args.r7_toad_samples)
        cfg.refcv7_toad_seed = int(args.r7_toad_seed)


def _pin_refcv6_tactical(cfg, args) -> None:
    """refcv6 §4/§5 — the behaviour decoder and the 4-way set-speed, from argv.

    ⛔⛔ THE REFUSAL THIS FUNCTION EXISTS FOR IS ``--tac-decoder-v6`` WITH A
    ZERO WEIGHT, and it is not symmetry-for-its-own-sake. MEASURED at tip
    837c308: the decoder builds 2,262,020 parameters (``d_bev`` 256), runs in
    the forward, writes ``cache["tacv6_*"]`` — and NOTHING read them, so every
    one of those parameters sat at ``grad_abs_sum`` EXACTLY 0. A run that
    built the head, converged, wrote a checkpoint and stamped
    ``tac_decoder_v6: true`` would read as *"the tactical layer does not
    help"*. That is the ``tac_goal_tok_head`` post-mortem (11,286 params, 0
    gradient, 40,284 steps) at 200x the scale, and the ``--conflict-detector
    on`` refusal one file down is the same rule in its established shape.

    ⛔ EVERY refusal here fires BEFORE ``config.json`` is written and before a
    batch is loaded, so a misconfigured arm costs seconds, not a GPU-day.
    """
    _w6 = float(getattr(args, "w_tac_v6", 0.0) or 0.0)
    _on6 = bool(getattr(args, "tac_decoder_v6", False))
    if _on6:
        if args.arm != "hier":
            raise SystemExit(
                "[v3] ⛔ --tac-decoder-v6 on a FLAT arm. The behaviour "
                "decoder's keys are the agent slots and its feeds enter the "
                "hierarchy's selection seam, both of which exist only under "
                "--arm hier, so the decoder would be built and never read. "
                "Pass --arm hier, or drop --tac-decoder-v6.")
        if str(getattr(cfg, "tac_vocab_version", "")) == "kin3":
            raise SystemExit(
                "[v3] ⛔ --tac-decoder-v6 with the kin3 vocabulary. kin3 is "
                "the 3x3 KINEMATIC derivation and has no 22-token tactical "
                "goal set, so the decoder's 22 behaviour queries would have "
                "no label to learn from. Pass --v7-labels (which pins "
                "tac_vocab_version=v7.0), or drop --tac-decoder-v6.")
        if bool(getattr(args, "tac_goal_tok_head", False)):
            raise SystemExit(
                "[v3] ⛔ --tac-goal-tok-head AND --tac-decoder-v6 both emit a "
                "22-token tactical goal posterior from the same labels. Two "
                "heads on one target is two experiments in one arm and the "
                "result is non-attributable. Pick one.")
        # ⛔⛔ THE CORE REFUSAL. A BUILT HEAD WITH NO LIVE WEIGHT.
        if _w6 <= 0.0:
            raise SystemExit(
                "[v3] ⛔ --tac-decoder-v6 with --w-tac-v6 %.6g: the behaviour "
                "decoder would be BUILT (2,262,020 params at d_bev 256, "
                "2,229,252 at d_bev 128), forward-run, stamped into "
                "config.json — and receive NO GRADIENT, because at a "
                "non-positive weight the term never enters the graph. That is "
                "exactly the defect this flag exists to close: "
                "`tac_goal_tok_head` took grad_abs_sum EXACTLY 0.0 for all "
                "40,284 steps of refcv5-v2 and nothing in the run record said "
                "so. Pass --w-tac-v6 > 0 (1.0 reproduces the spec's weights), "
                "or drop --tac-decoder-v6." % _w6)
        # ⭐⭐⭐ THE MAP HALF, UNBLOCKED BY PI RULING 2026-09-17 (R2/R3).
        # ⛔ The old refusal here was STRUCTURAL — no BEV token existed at the
        # instant the scene hook fired, because the BEV encoder ran AFTER the
        # core forward on the trainer's wrapper. That is no longer true: the
        # encoder now runs INSIDE the forward (`refc_v3.RefCV3Model._bev_hook`
        # -> `refc.py`'s `bev_hook` seam), so the tokens exist where the hook
        # reads them. What replaces it is a PRECONDITION guard, not an absence
        # of one — the failure the old refusal protected against (a decoder
        # declaring a 'bev' source it never receives) is still reachable, just
        # by a different route: asking for BEV keys with no BEV branch built.
        _dbev = int(getattr(args, "tac_decoder_d_bev", 0) or 0)
        if _dbev > 0:
            _wmap = float(getattr(args, "w_map", 0.0) or 0.0)
            # ⭐ refcv7 A6: the 10 cm branch's pooled 0.25 m BEV is a supervised BEV
            # too; the tokens then come from `PlannerBEVPool`.
            _pool = (_map_hires_on(args) and str(getattr(args, "bev_source", "s16_lift"))
                     == "map_hires_pool")
            if _wmap <= 0.0 and not _pool:
                raise SystemExit(
                    "[v3] ⛔ --tac-decoder-d-bev %d with --w-map %.6g. The BEV "
                    "tokens ARE the supervised map branch's features "
                    "(`BEVMapBranch.bev_feats`, pooled); with no live map "
                    "weight the lift and the BEV encoder are NOT BUILT "
                    "(`PerceptionBranchConfig.use_bev` is `w_map > 0`), so the "
                    "decoder would declare a 'bev' key/value source it never "
                    "receives — the arm would read as 'the map adds nothing to "
                    "behaviours' while never having had a map. ⇒ Pass --w-map "
                    "> 0 with --map-gt-root, or run agent-only "
                    "(--tac-decoder-d-bev 0) and SAY which arm you ran."
                    % (_dbev, _wmap))
            # ⛔ THE WIDTH IS DERIVED, NEVER TYPED. `BEVEncoderConfig.d_out`
            # is what the branch emits; a hand-set width that disagreed would
            # size `Linear(d_bev, d_model)` for a tensor that never arrives and
            # raise only at the first forward — after config.json was written.
            # Same family as C-ANCHOR-UNITS: a correct number in the wrong unit.
            _want = int(_perc.BEVEncoderConfig().d_out)
            if _dbev != _want:
                raise SystemExit(
                    "[v3] ⛔ --tac-decoder-d-bev %d but this build's BEV "
                    "encoder emits %d-wide tokens "
                    "(`BEVEncoderConfig.d_out`). The width is DERIVED from the "
                    "branch, not chosen: a mismatch sizes the decoder's "
                    "`Linear(d_bev, d_model)` for a tensor that never arrives. "
                    "Pass --tac-decoder-d-bev %d, or 0 for agent-only."
                    % (_dbev, _want, _want))
        _tdc = v6tac.TacticalDecoderConfig(
            d_agent=int(cfg.core.decoder.d), d_bev=_dbev,
            sources=("agent",) if _dbev <= 0 else ("agent", "bev"))
        cfg.tac_decoder_v6 = True
        cfg.tac_decoder_cfg = _tdc
        cfg.tac_decoder_valid_threshold = float(
            getattr(args, "tac_decoder_valid_threshold", 0.5))
        # ⭐ PI RULING 2026-09-17 R3. Attached is the RULING; detach is the
        # ABLATION. ⛔ Refused outright when there is no BEV path to detach —
        # a flag that is silently inert while config.json stamps it on is the
        # dead-flag class this trainer already refuses five times.
        _bdet = bool(getattr(args, "tac_decoder_bev_detach", False))
        if _bdet and _dbev <= 0:
            raise SystemExit(
                "[v3] ⛔ --tac-decoder-bev-detach with --tac-decoder-d-bev 0: "
                "there is no BEV path to detach, so the flag would be "
                "SILENTLY INERT while config.json stamped it on. It is the "
                "ablation of PI ruling R3 (*\"you can backpropagate to the "
                "trunk\"*) and only means something on a BEV arm.")
        cfg.tac_decoder_bev_detach = _bdet
    elif _w6 > 0.0:
        # ⚠️ `REFC_WEIGHT_GATES` also refuses this, and deliberately so: that
        # audit is the EXHAUSTIVE instrument and must stay able to see the
        # term. This raise is the EARLY, NAMED one — the pin runs on both
        # launch paths and before the model is constructed.
        raise SystemExit(
            "[v3] ⛔ --w-tac-v6 %.6g without --tac-decoder-v6: no behaviour "
            "decoder is built, so `out` carries no `tacv6_goal_logits` and "
            "the loss would have nothing to read. Pass --tac-decoder-v6, or "
            "--w-tac-v6 0." % _w6)
    if bool(getattr(args, "graft_behaviour_sel", False)):
        if not _on6:
            raise SystemExit(
                "[v3] ⛔ --graft-behaviour-sel without --tac-decoder-v6. The "
                "selection term is produced by the decoder's `planner_feeds` "
                "and by nothing else, so with no decoder the flag is "
                "SILENTLY INERT while config.json stamps it on — the dead-flag "
                "class this trainer already refuses five times. Pass "
                "--tac-decoder-v6, or drop --graft-behaviour-sel.")
        cfg.core.graft_behaviour_sel = True
    # ---- ⛔⛔ FIX-4 (D-REFCV6-CONFIG-BUILD, 2026-09-26): the OTHER three refcv6 selection
    # levers. `RefCConfig` declared them and the decoder builds them (refc.py), but NO FLAG
    # reached them, while `provenance_roles()` declared all of them whenever v6 was on. OFF by
    # default -- a run that passes none is bit-identical -- and every dead combination REFUSES.
    # ⚠️ Turning any of them ON changes the arm; that is a design decision, not wiring.
    if bool(getattr(args, "graft_tac8_prior", False)):
        if not _on6:
            raise SystemExit(
                "[v3] ⛔ --graft-tac8-prior without --tac-decoder-v6: the 8x8 tactical "
                "posterior is produced by the behaviour decoder's scene hook and by nothing "
                "else, so the zero-init 8 -> n_anchors grafts would be built and never fed.")
        cfg.core.graft_tac8_prior = True
    _navc = bool(getattr(args, "graft_nav_compliance", False))
    _navc_tau = float(getattr(args, "nav_compliance_tau_rad", 0.0) or 0.0)
    # ⛔ SPEC_REFCV7 §7 (A2): the τ's BANKED file. The pin records its path and never OPENS it (an
    # eval rebuild re-runs this pin on boxes without the file); `train()` holds the float against
    # it (`_verify_navc_tau_file`) and stamps {path, sha256, tau} into config.json.
    _navc_file = getattr(args, "nav_compliance_tau_file", None)
    if _navc_file and not _navc:
        raise SystemExit(
            "[v3] ⛔ --nav-compliance-tau-file without --graft-nav-compliance: the banked "
            "tolerance of a term that is not built -- stamped and read by nothing.")
    if _navc_file and not _navc_tau > 0.0:
        raise SystemExit(
            "[v3] ⛔ --nav-compliance-tau-file needs --nav-compliance-tau-rad as well: the FILE "
            "verifies the float (train() refuses any difference > 1e-12 and stamps the file's "
            "sha256), and the FLOAT is what an eval rebuild on a box without the file builds "
            "from. Pass the file's `tau` exactly.")
    if _navc_file:
        cfg.nav_compliance_tau_file = str(_navc_file)
    if _navc and not _navc_tau > 0.0:
        raise SystemExit(
            "[v3] ⛔ --graft-nav-compliance needs --nav-compliance-tau-rad > 0. The tolerance "
            "is DERIVED per corpus on the TRAIN split "
            "(`taniteval.nav_compliance.derive_tolerance(pos, neg)`) and the arm must state it; "
            "an invented one decides what 'compliant' means with no evidence class.")
    if _navc_tau and not _navc:
        raise SystemExit(
            "[v3] ⛔ --nav-compliance-tau-rad %.6g without --graft-nav-compliance: the "
            "tolerance of a term that is not built -- stamped and read by nothing." % _navc_tau)
    if _navc:
        cfg.core.graft_nav_compliance = True
        cfg.core.nav_compliance_tau_rad = _navc_tau
    if bool(getattr(args, "speed_ceiling_filter", False)):
        if not bool(getattr(args, "max_speed_input_v6", False)):
            raise SystemExit(
                "[v3] ⛔ --speed-ceiling-filter without --max-speed-input-v6: the filter's "
                "ceiling IS the fed 4-way set speed; with no channel every row's limit is "
                "+inf and the argmax filter is built and INERT.")
        cfg.core.speed_ceiling_filter = True
    # ⭐ v7F R1 EQUIVALENT (audit 2026-10-18; PI 2026-09-27 "must not be exceeded"): the CLAMP on the emitted
    # plan, beside the argmax filter above. INFERENCE ONLY. Needs the ceiling channel (else every limit is +inf).
    if bool(getattr(args, "plan_vmax_clamp", False)):
        if not bool(getattr(args, "max_speed_input_v6", False)):
            raise SystemExit(
                "[v3] ⛔ --plan-vmax-clamp without --max-speed-input-v6: the clamp's limit IS the fed 4-way set "
                "speed; with no channel every row's limit is +inf and the clamp is built and INERT.")
        cfg.plan_vmax_clamp = True
    # ---- §5: the 4-way one-hot set-speed -------------------------------- #
    if bool(getattr(args, "max_speed_input_v6", False)):
        if args.arm != "hier":
            raise SystemExit(
                "[v3] ⛔ --max-speed-input-v6 on a FLAT arm: the one-hot "
                "enters the behaviour decoder's condition, which exists only "
                "in the hierarchy. Pass --arm hier, or drop the flag.")
        if bool(getattr(args, "max_speed_input", False)):
            raise SystemExit(
                "[v3] ⛔ --max-speed-input (E16, CONTINUOUS 8-step ladder over "
                "the v8 `speed_max_input` block) AND --max-speed-input-v6 "
                "(refcv6, 4-way one-hot over `SPEED_BAND.v_hi_ms`) are two "
                "DIFFERENT quantizations of a ceiling, from two different "
                "source fields. Feeding both makes the channel's effect "
                "non-attributable and `RefCV3Model.__init__` refuses the pair "
                "as well. Pick one.")
        # refcv8 X3: with --r8-speed-input n2 / n3 the channel's SOURCE is the v9 past-only column (and `_pin_refcv8`
        # refuses the sidecar there), so the sidecar is not required on that path. PI 2026-10-11: with `label` the
        # source IS the sidecar, so it is required (as on refcv7).
        if (not getattr(args, "speed_max_sidecar_v6", None)
                and getattr(args, "r8_speed_input", None) not in r8train.R8_SPEED_PAST_ONLY):
            raise SystemExit(
                "[v3] ⛔ --max-speed-input-v6 without --speed-max-sidecar-v6. "
                "The 4-value ladder is NOT a field of the label blob: it is "
                "the CONTAINING-WINDOW quantization of "
                "`g_tac.goals.SPEED_BAND.v_hi_ms`, produced by "
                "`scripts/build_refcv6_speed_max_window.py`. Without the "
                "sidecar the condition's 4 slots would be a constant all-zero "
                "pad ('not known') on every window and the arm would measure "
                "the channel as noise. Build the sidecar and pass it.")
        if not _on6:
            raise SystemExit(
                "[v3] ⛔ --max-speed-input-v6 without --tac-decoder-v6: the "
                "one-hot's ONLY consumer is the behaviour decoder's condition "
                "(`refc_v3.py:1597`), so with no decoder the encoder is built "
                "and read by nothing. Pass --tac-decoder-v6, or drop the flag.")
        cfg.max_speed_onehot_v6 = True


def _pin_refcv5_seams(cfg, args) -> None:
    """refcv5 WP-4 / WP-6 — install the sampler and the agent seam from argv.

    ⛔ EVERY seam here is OFF by default, and OFF means NOT CONSTRUCTED. A run
    that does not pass these flags builds a model that is bit-identical to
    refcv4b, RNG draw order included, so an existing checkpoint keeps loading
    strictly. That is checked by a test, not asserted here.
    """
    core = cfg.core
    # --- WP-4: the control-space DDIM sampler ---------------------------- #
    sampler = str(getattr(args, "sampler", "none"))
    core.decoder.sampler = sampler
    core.decoder.sampler_space = str(getattr(args, "sampler_space", "control"))
    core.decoder.sampler_train_t_max = int(getattr(args, "sampler_train_t_max",
                                                   50))
    core.decoder.sampler_infer_t = int(getattr(args, "sampler_infer_t", 8))
    core.decoder.sampler_steps = int(getattr(args, "sampler_steps", 2))
    core.decoder.sampler_groups = int(getattr(args, "sampler_groups", 1))
    if sampler == "ddim" and not core.anchors.v0_conditioned:
        raise SystemExit(
            "[v3] ⛔ --sampler ddim needs a v0-CONDITIONED vocabulary. The "
            "sampler's state IS the control sequence; a fixed-path bank "
            "carries anchor_controls of all zeros, so the anchored Gaussian "
            "would be centred on 'do nothing' — a plausible-looking WRONG "
            "experiment. Pass an --anchor-file built with controls.")
    # ⛔⛔ THE REFUSAL STANDS; ITS ORIGINAL REASON DOES NOT. This used to say
    # `control_head` "would stay at exactly zero". MEASURED 2026-09-10
    # (`tests/test_u0_control_head_reachability.py`): the head reaches
    # `out["anchor_traj"]`, which is what the matched-anchor L1 at `:2245-2247`
    # gathers, so it receives grad_abs_sum 9.39e4 from that path alone with the
    # u0 loss absent from the graph entirely — against exactly 0.0 for three
    # same-forward controls. ⚠️ So the arm is NOT "no denoiser at all"; it is a
    # denoiser supervised only through the integrator, which is a weaker claim
    # and a real experiment-design question (refcv6 arm D). Kept as a refusal
    # because that question is the PI's, not this gate's — but stated honestly,
    # so the decision is made against the measurement.
    if sampler == "ddim" and float(getattr(args, "w_u0", 0.0)) <= 0.0:
        # ⭐⭐ THE PI RULED 2026-09-11: "follow your recommendation" — authorise
        #     this configuration behind an EXPLICIT ACKNOWLEDGEMENT, so the run
        #     record shows a deliberate operator choice rather than a bypass.
        #     Same shape as `control_units_source: cli-override-legacy-file`.
        # ⛔ THE REFUSAL IS NOT REMOVED. Without the acknowledgement it still
        #     raises, because the thing it protects against is REAL: the arm is
        #     a denoiser supervised only through the integrator, and every log
        #     row still says 'sampler: ddim'.
        # ⛔ AND THE ACKNOWLEDGEMENT IS NOT A FIX — it is a RECORD. It changes
        #     nothing about the training; it only makes the choice attributable.
        if not bool(getattr(args, "ack_ddim_no_u0", False)):
            raise SystemExit(
                "[v3] ⛔ --sampler ddim with --w-u0 0 trains the sampler with NO "
                "loss on its OWN prediction: `control_head` is zero-init and would "
                "then be supervised only INDIRECTLY, through the matched-anchor L1 "
                "on the integrated fan (MEASURED: it does receive gradient that "
                "way, ~9.4e4 vs ~1.07e5 through the x0 loss — it does NOT stay at "
                "zero). That is a different experiment from a trained sampler, and "
                "every log row would still say 'sampler: ddim'. Pass --w-u0 > 0, "
                "run --sampler none, or — if this is refcv6 arm D and the PI has "
                "ruled — pass --ack-ddim-no-u0, which PERMITS it and STAMPS the "
                "choice into config.json as an operator decision.")
        # ⛔ PINNED ONTO THE CONFIG, not only onto `args`: `rebuild_config`
        #     rebuilds through this helper, so a stamp living only on the
        #     Namespace would be LOST on every roll — the same reason the
        #     max-speed mode is pinned above.
        cfg.u0_absent_under_ddim = "pi-acknowledged-2026-09-11-refcv6-arm-D"
    # --- STAGE 0: the feasibility-aware decode ---------------------------- #
    # ⛔ REFUSED AT STARTUP, NOT AT THE FIRST FORWARD. `refc.py::_feasible`
    # raises on a non-uniform prefix -- correctly -- but that raise arrives
    # after the model is built, the corpus is loaded and the optimiser is
    # allocated. Same class as the analysis-time import that died AFTER both
    # arms had rolled all 40 episodes: a preflight failure must cost seconds.
    feas = bool(getattr(args, "feasible_decode", False))
    core.decoder.feasible_decode = feas
    core.decoder.feasible_mu = float(getattr(args, "feasible_mu", 0.7))
    core.decoder.feasible_entry = bool(getattr(args, "feasible_entry", False))
    core.decoder.feasible_a_max = float(getattr(args, "feasible_a_max", 4.0))
    core.decoder.feasible_kappa_max = float(
        getattr(args, "feasible_kappa_max", 0.2))
    core.decoder.feasible_prefix_slots = int(
        getattr(args, "feasible_prefix_slots", 4))
    if feas:
        _hz = tuple(core.trajectory.horizons)
        _sl = [int(h) - 1 for h in _hz]
        _k = min(int(core.decoder.feasible_prefix_slots), len(_sl))
        _steps = [_sl[0] + 1] + [_sl[i] - _sl[i - 1] for i in range(1, _k)]
        if _k < 2 or len(set(_steps)) != 1:
            raise SystemExit(
                f"[v3] ⛔ --feasible-decode needs a UNIFORM prefix grid: "
                f"horizons {_hz[:_k]} give tick spacings "
                f"{_steps}. Projecting at a dt the scorer does not "
                f"differentiate produces an APPROXIMATELY feasible fan whose "
                f"residual reads as noise. Refusing rather than guessing -- "
                f"pass --feasible-prefix-slots N for the uniform head of the "
                f"grid.")
        if core.decoder.feasible_entry and not core.anchors.v0_conditioned:
            raise SystemExit(
                "[v3] ⛔ --feasible-entry without a v0-CONDITIONED vocabulary. "
                "The entry clamp binds the first step's speed to v0 +- a*dt; "
                "with no v0 the clamp is a no-op that would still be stamped "
                "into config.json, and the arm would read as the +entry "
                "variant while being the plain one. Pass an --anchors file "
                "built with controls, or drop --feasible-entry.")
        print(f"[v3] feasible decode ON: prefix {_k} slots at dt="
              f"{_steps[0] * 0.1:.2f} s, a_max {core.decoder.feasible_a_max}, "
              f"kappa_max {core.decoder.feasible_kappa_max}, mu "
              f"{core.decoder.feasible_mu}, entry "
              f"{core.decoder.feasible_entry}", flush=True)
    # --- WP-D: the BEV auxiliary head (TRAINING-ONLY) --------------------- #
    # ⛔ Its refusals mirror the `--w-agent` family EXACTLY, because the failure
    # they prevent is the same one and it has already happened here: a seam
    # declared in config.json whose loss term is silently skipped, so the run
    # record claims a lever that never entered the gradient.
    _bev_mode = str(getattr(args, "bev_aux", "off"))
    _w_bev = float(getattr(args, "w_bev_aux", 0.0))
    if _bev_mode != "off":
        if _w_bev <= 0.0:
            raise SystemExit(
                "[v3] ⛔ --bev-aux %s with --w-bev-aux 0 builds a head, stamps "
                "it into config.json and puts ZERO gradient into the trunk. "
                "Set --w-bev-aux > 0, or --bev-aux off." % _bev_mode)
        if not getattr(args, "agent_join", None):
            raise SystemExit(
                "[v3] ⛔ --bev-aux %s without --agent-join has NO LABELS. The "
                "BEV target is built from the SAME obstacle.offline join the "
                "detection head uses; without it every window is NO_LABEL and "
                "the term would be an exact 0.0 for the whole run. Pass "
                "--agent-join <joins/train2400_agents.jsonl.xz>." % _bev_mode)
        _gh, _gw = core.encoder.grid_shape
        core.bev_aux = _refc_bev_aux.BEVAuxConfig(
            enable=True, kind=_bev_mode,
            n_rng=int(getattr(args, "bev_aux_rng", 24)),
            n_az=int(_gw),
            d_tok=int(getattr(args, "bev_aux_dtok", 64)),
            hidden=int(getattr(args, "bev_aux_hidden", 256)),
            w=_w_bev,
            pos_weight=float(getattr(args, "bev_aux_pos_weight", 30.61)),
            occlusion=str(getattr(args, "bev_aux_occlusion", "mask")),
            detach_trunk=bool(getattr(args, "bev_aux_detach", False)))
        print("[v3] WP-D BEV aux ON: kind=%s grid=%dx%d target=%dx%d w=%.4g "
              "occlusion=%s detach=%s pos_weight=%.4g"
              % (_bev_mode, _gh, _gw, core.bev_aux.n_rng, core.bev_aux.n_az,
                 _w_bev, core.bev_aux.occlusion, core.bev_aux.detach_trunk,
                 core.bev_aux.pos_weight), flush=True)
    elif _w_bev > 0.0:
        # ⛔⛔ THE SILENT ONE, and the reason this branch exists: with
        # `--bev-aux off` no head is built, so `out` carries no `bev_logits`
        # and the loss-time guard skips the term -- while `w_bev_aux` is
        # stamped into config.json. That is the `w_agent` defect verbatim.
        raise SystemExit(
            "[v3] ⛔ --bev-aux off, but --w-bev-aux %.4g > 0. No head is "
            "built, so `bev_logits` never appears in `out` and the term is "
            "SILENTLY SKIPPED while the weight is stamped into config.json. "
            "Pass --bev-aux col|xcol, or --w-bev-aux 0." % _w_bev)
    # --- WP-6: the agent seam -------------------------------------------- #
    if getattr(args, "agents", "off") != "off":
        acfg = _refc_agents.AgentSeamConfig(
            enable=True,
            oracle=(args.agents == "oracle"),
            oracle_sigma_range_m=float(getattr(args, "agent_sigma_range", 0.0)),
            oracle_miss_rate=float(getattr(args, "agent_miss_rate", 0.0)),
            queries=int(getattr(args, "agent_queries",
                                AGENT_QUERIES_DEFAULT)),
            w_project=float(getattr(args, "agent_w_project", 0.0)),
            w_ground=float(getattr(args, "agent_w_ground", 0.0)),
            presence_hard=bool(getattr(args, "agent_presence_hard", False)),
            # ⭐⭐ refcv7 A9: the refined head, from the four --slot-* flags
            **_slot_refine_kwargs(args))
        core.agents = acfg
        core.decoder.cross_agent = True
        # ⛔⛔ THE CAMERA IS BUILT HERE, AT PIN TIME, SO A CAMERA THAT CANNOT
        # BE BUILT FAILS BEFORE THE GPU AND NOT AT THE FIRST LOSS CALL.
        # `_build_rig_camera` REFUSES every configuration in which a non-zero
        # `--agent-w-project` / `--agent-w-ground` could not be computed.
        _build_rig_camera(cfg, args)
        if args.agents == "head" and float(getattr(args, "w_agent", 0.0)) <= 0.0:
            raise SystemExit(
                "[v3] ⛔ --agents head with --w-agent 0 builds a detector that "
                "is never supervised. Its tokens would be noise, the "
                "zero-init gate would have no reason to open, and the arm "
                "would read as 'agent tokens do not help' — a REFUTATION "
                "manufactured by a missing loss. Pass --w-agent > 0, or use "
                "--agents oracle (which needs no detector loss).")
        if args.agents == "head" and not getattr(args, "agent_join", None):
            raise SystemExit(
                "[v3] ⛔ --agents head without --agent-join has NO LABELS. "
                "The detector would be shaped only by the planner loss "
                "through its token gate and the arm would read as 'the "
                "learned agent head does not help' -- a REFUTATION "
                "manufactured by missing supervision. This fires HERE, before "
                "the GPU, rather than at the first batch. Pass --agent-join "
                "(HF Sayood/tanitad-ph0-aug120 -> "
                "joins/train2400_agents.jsonl.xz), or --agents oracle.")
    else:
        # ⛔⛔ --agents off MAKES EVERY AGENT WEIGHT A NO-OP, AND ONE OF THEM
        # IS A SILENT ONE THAT THE M18 AUDIT DID NOT NAME. MEASURED at source:
        # with `--agents off` no `AgentSeamConfig` is built, so `out` carries
        # no `agent_slots`; `compute_losses_v3`'s first guard only fires when
        # `agent_box` is ABSENT from the batch, so
        # `--agents off --w-agent 1.0 --agent-join <file>` passes that guard
        # (the join DOES put `agent_box` in the batch), then falls through the
        # `"agent_slots" in out` condition and computes NOTHING -- while
        # `w_agent 1.0` is stamped into config.json. Exactly the
        # `--agent-w-project` defect, one flag over.
        # ⇒ every agent weight is refused here rather than silently dropped,
        # and the camera with it. There is no third state in this direction
        # either.
        _dead = {k: float(getattr(args, k, 0.0) or 0.0)
                 for k in ("w_agent", "agent_w_project", "agent_w_ground")}
        _dead = {k: v for k, v in _dead.items() if v > 0.0}
        _cam = str(getattr(args, "agent_rig_camera", "off"))
        # ⚠️ refcv6 §2: THE CAMERA IS NOT DEAD UNDER `--w-map > 0`, and
        # refusing it there would be a FALSE REFUSAL -- the mirror of the
        # defect this guard exists for, and just as costly: it would make
        # `--agents off --w-map 1.0` (a legitimate map-only arm) unlaunchable,
        # so an operator would switch the detector on to get past the guard
        # and quietly run a different experiment. The BEV lift reads the SAME
        # per-clip extrinsics table through `LiftGeometryBank`, so under a live
        # map weight the camera has a consumer. The three WEIGHTS above stay
        # refused: none of them has one.
        if float(getattr(args, "w_map", 0.0) or 0.0) > 0.0:
            _cam = "off"
        # ⭐ refcv7 A6: the 10 cm branch's 0.25 m lift bank reads the same table.
        if _map_hires_on(args):
            _cam = "off"
        if _dead or _cam != "off":
            raise SystemExit(
                "[v3] ⛔ --agents off, but "
                + (f"{_dead} " if _dead else "")
                + (f"--agent-rig-camera {_cam} " if _cam != "off" else "")
                + "is set. With no agent seam the model emits no "
                "`agent_slots` and `refc_agents.agent_losses` is never "
                "called, so every one of these parses, is STAMPED INTO "
                "config.json, and trains nothing -- the run record would "
                "state a configuration that did not happen (mm-decisions "
                "M18). ⚠️ `--w-agent > 0` with a join is the silent one: "
                "the join puts `agent_box` in the batch, so the loss-time "
                "guard does not fire and the detection loss is simply "
                "skipped. Pass --agents head/oracle, or set these to their "
                "defaults.")
    # --- WP-B: the waypoint index on the agent cross-attention ------------ #
    #
    # ⛔ ORDER IS LOAD-BEARING: this runs AFTER the WP-6 block above, because
    # it reads `core.decoder.cross_agent`, which that block sets. Placed before
    # it, the `--agents head --wp-index on` combination would refuse itself.
    _wpx = str(getattr(args, "wp_index", "off"))
    if _wpx != "off":
        if str(getattr(args, "agents", "off")) == "off":
            raise SystemExit(
                "[v3] ⛔ --wp-index %s with --agents off. WP-B is a "
                "waypoint-indexed cross-attention INTO THE SPARSE AGENT "
                "TOKENS; with no agent seam there are no tokens to address, "
                "so the bias heads would be built, STAMPED INTO config.json "
                "and never called -- and the arm would read as 'the waypoint "
                "index does not help' while never having had an index. That "
                "is a REFUTATION MANUFACTURED BY A MISSING SEAM, and it "
                "refuses here, before the GPU, rather than at the first "
                "batch. Pass --agents head|oracle, or --wp-index off."
                % _wpx)
        core.decoder.wp_index = _refc_wp_index.WaypointIndexConfig(
            enable=True,
            hidden=int(getattr(args, "wp_index_hidden", 32)),
            scale_m=float(getattr(args, "wp_index_scale_m", 10.0)),
            mode=str(getattr(args, "wp_index_mode", "geom")),
            const_xy=tuple(float(v) for v in
                           getattr(args, "wp_index_const_xy", (10.0, 0.0))),
            detach=bool(getattr(args, "wp_index_detach", False)),
            radius_m=float(getattr(args, "wp_index_radius_m", 0.0)))
        print("[v3] WP-B waypoint index ON: mode=%s detach=%s radius_m=%.3g "
              "hidden=%d scale_m=%.3g -> %d decoder layers"
              % (core.decoder.wp_index.mode, core.decoder.wp_index.detach,
                 core.decoder.wp_index.radius_m, core.decoder.wp_index.hidden,
                 core.decoder.wp_index.scale_m, int(core.decoder.layers)),
              flush=True)
    else:
        # ⛔⛔ --wp-index off MAKES EVERY WP-B KNOB A NO-OP THAT STILL LANDS IN
        # config.json. Same class as the `--agent-w-project` and `--w-bev-aux`
        # defects one seam over: the flag parses, the value is stamped, and the
        # run record states a configuration that did not happen. There is no
        # third state -- the knobs are refused, not silently dropped.
        # ⚠️ EVERY knob, not just the interesting three. The first draft
        # refused only mode/detach/radius and left `--wp-index-hidden`,
        # `--wp-index-scale-m` and `--wp-index-const-xy` free -- and those
        # three PARSE, land in `agent_knobs` in config.json, and do nothing,
        # which is the M18 no-op-flag defect verbatim. It was caught by
        # `test_refc_v3_agent_provenance.py::test_P2_every_knob_is_recoverable_
        # from_the_stamp_BY_VALUE`, which derives the knob list FROM ARGPARSE
        # rather than from a hand-written list that can rot.
        _dead_wp = {}
        if str(getattr(args, "wp_index_mode", "geom")) != "geom":
            _dead_wp["--wp-index-mode"] = getattr(args, "wp_index_mode")
        if bool(getattr(args, "wp_index_detach", False)):
            _dead_wp["--wp-index-detach"] = True
        if float(getattr(args, "wp_index_radius_m", 0.0)) != 0.0:
            _dead_wp["--wp-index-radius-m"] = getattr(args, "wp_index_radius_m")
        if int(getattr(args, "wp_index_hidden", 32)) != 32:
            _dead_wp["--wp-index-hidden"] = getattr(args, "wp_index_hidden")
        if float(getattr(args, "wp_index_scale_m", 10.0)) != 10.0:
            _dead_wp["--wp-index-scale-m"] = getattr(args, "wp_index_scale_m")
        if tuple(float(v) for v in
                 getattr(args, "wp_index_const_xy", (10.0, 0.0))) \
                != (10.0, 0.0):
            _dead_wp["--wp-index-const-xy"] = list(
                getattr(args, "wp_index_const_xy"))
        if _dead_wp:
            raise SystemExit(
                "[v3] ⛔ --wp-index off, but %s is set. With the index off no "
                "`WaypointIndexConfig` is built and no bias head is attached, "
                "so every one of these parses, is STAMPED INTO config.json, "
                "and does nothing -- the run record would state a "
                "configuration that did not happen (mm-decisions M18). "
                "⚠️ --wp-index-mode is the dangerous one: it names a CONTROL "
                "ARM, so a reader would believe a control had been run. Pass "
                "--wp-index on, or leave these at their defaults." % _dead_wp)
    # ---- refcv6 coupling (1) -- BREAK C, the missing config route --------- #
    # ⛔ `DecoderConfig.bev_coupling` was assigned in exactly ONE file in the
    # repository (`integration/verify_patch.py`), so NO TRAINING RUN COULD BUILD
    # THE SAMPLER AT ALL. `refc.py` reads it and calls `attach_bev_coupling`.
    # MEASURED 2026-09-22: a forward hook on `BEVWaypointSampler.forward` fired
    # **0 times** on the default path -- one of the three DiffusionDrive
    # couplings in the SPEC's own diagram was built and never called.
    if bool(getattr(args, "bev_coupling", False)):
        _pool = (_map_hires_on(args) and str(getattr(args, "bev_source", "s16_lift"))
                 == "map_hires_pool")                     # refcv7 A6: the pooled BEV
        if float(getattr(args, "w_map", 0.0) or 0.0) <= 0.0 and not _pool:
            raise SystemExit(
                "[v3] ⛔ --bev-coupling with --w-map 0. Coupling (1) reads "
                "the DENSE `bev_feats` the MAP BRANCH produces; with no map "
                "branch the sampler would be BUILT, counted in "
                "param_breakdown, STAMPED into config.json and handed no map "
                "-- the exact 0-forward-hook-fires state the 2026-09-22 review "
                "MEASURED, and an arm in it would publish 'the BEV coupling "
                "does not help' while never having had a BEV map.")
        core.decoder.bev_coupling = _bevc.BEVCouplingConfig(
            enable=True,
            learned_offsets=bool(
                getattr(args, "bev_coupling_learned_offsets", False)),
            offset_max_m=float(
                getattr(args, "bev_coupling_offset_max_m", 2.0)))
        # ⛔ NOT A LITERAL: `d_bev` is the BEV ENCODER's `d_out`, downstream
        # of the stride-16 map whose own width is 1024 on resnet101 and 256 on
        # resnet34. Read from the SAME config object the branch is built from.
        core.decoder.bev_coupling_d_bev = int(
            _perc.PerceptionBranchConfig(
                w_map=float(getattr(args, "w_map", 0.0) or 0.0),
                w_box3d=float(getattr(args, "w_box3d", 0.0) or 0.0),
                bev_source=str(getattr(args, "bev_source", "s16_lift") or "s16_lift")
            ).bev_cfg.d_out)
        print("[v3] refcv6 coupling (1) ON: d_bev=%d learned_offsets=%s "
              "offset_max_m=%.3g -> %d decoder layers"
              % (core.decoder.bev_coupling_d_bev,
                 core.decoder.bev_coupling.learned_offsets,
                 core.decoder.bev_coupling.offset_max_m,
                 int(core.decoder.layers)), flush=True)
    _pin_refcv6_perception(cfg, args)
    _pin_slot_refine(cfg, args)
    _pin_map_hires(cfg, args)


# ============================================================================
# ⛔⛔ refcv6 §2/§6 — THE PERCEPTION BRANCH'S REFUSALS
# ============================================================================
# EVERY ONE OF THESE FIRES BEFORE `config.json` IS WRITTEN AND BEFORE A SINGLE
# BATCH IS LOADED, which is the whole point: the defect class they close is a
# head that PARSES, is STAMPED `enabled`, and reaches nothing. The programme has
# now measured that class five times (`--w-agent`, `--agent-w-project`,
# `--agent-w-ground`, `--w-bev-aux`, `--conflict-detector on`), and once with
# the object being a HEAD rather than a weight: `tac_goal_tok_head`, 11,286
# parameters with `grad_abs_sum` EXACTLY 0 for all 40,284 steps.

def _slot_refine_kwargs(args) -> dict:
    """refcv7 A9 -- the four --slot-* flags as the config fields BOTH slot heads declare
    (``AgentSeamConfig`` and ``PerceptionBranchConfig``: one spelling of the mapping)."""
    return {"presence_loss": str(getattr(args, "slot_presence_loss", "bce") or "bce"),
            "presence_prior": float(getattr(args, "slot_presence_prior", 0.05)),
            "deep_supervision": bool(getattr(args, "slot_deep_supervision", False)),
            "vis1": bool(getattr(args, "slot_vis1", False))}


def _slot_refine_active(args) -> bool:
    k = _slot_refine_kwargs(args)
    return (k["presence_loss"] != "bce" or abs(k["presence_prior"] - 0.05) > 1e-12
            or k["deep_supervision"] or k["vis1"]
            or bool(getattr(args, "vis1_sidecar", None)))


def _pin_wpc_fixes(args) -> None:
    """refcv8 WP-C I1-I3 (``INTEGRATION_WPC.md``; wired by WP-B, 2026-10-04): the three OPT-IN perception-fix flags.

    Each ABSENT is the pre-change code path (no key, no read, no RNG). Each PRESENT is refused here -- before
    config.json -- when its file is invalid or would be read by nothing (mm-decisions M18):

    * ``--det-nms`` (I1): the centre-distance NMS census of the in-run eval; needs ``--slot-vis1`` (the packs).
    * ``--det-zh-trust`` (I2): z / h by range of the box3d eval packs; needs ``--slot-vis1``, ``--w-box3d > 0`` and
      ``--join3d`` (the z / h labels exist only with the 3-D join).
    * ``--join-defect-masks`` (I3): the ego-box + id-switch masks of the TRAIN join reader; needs ``--agent-join``.

    None of the three reaches the model, the planner or a loss input other than I3's TRAIN labels."""
    if getattr(args, "det_nms", None):
        if not bool(getattr(args, "slot_vis1", False)):
            raise SystemExit(
                "[v3] ⛔--det-nms without --slot-vis1: the detection packs the NMS census reads exist only "
                "with VIS-1 targets; the file would be named in config.json and read by nothing (M18).")
        try:
            _det_nms.load_head_nms(args.det_nms)
        except (ValueError, OSError, KeyError, TypeError) as e:
            raise SystemExit("[v3] ⛔--det-nms %r: %s" % (str(args.det_nms), e)) from None
    if getattr(args, "det_zh_trust", None):
        _miss = [n for n, ok in (("--slot-vis1", bool(getattr(args, "slot_vis1", False))),
                                 ("--w-box3d > 0", float(getattr(args, "w_box3d", 0.0) or 0.0) > 0.0),
                                 ("--join3d", bool(getattr(args, "join3d", None)))) if not ok]
        if _miss:
            raise SystemExit(
                "[v3] ⛔--det-zh-trust without %s: z / h labels and the matched box3d pairs exist only with "
                "VIS-1, a box head and the 3-D join; the report would be all-NaN and the file read by nothing "
                "(M18)." % " / ".join(_miss))
        try:
            _det_zh.load_zh_trust(args.det_zh_trust)
        except (ValueError, OSError, KeyError, TypeError) as e:
            raise SystemExit("[v3] ⛔--det-zh-trust %r: %s" % (str(args.det_zh_trust), e)) from None
    if getattr(args, "join_defect_masks", None):
        if not getattr(args, "agent_join", None):
            raise SystemExit(
                "[v3] ⛔--join-defect-masks without --agent-join: the masks act on the agent join's TRAIN "
                "reader; without it the file would be named in config.json and read by nothing (M18).")
        try:
            _jlh.JoinDefectMasks.load(args.join_defect_masks)
        except (ValueError, OSError, KeyError, TypeError) as e:
            raise SystemExit("[v3] ⛔--join-defect-masks %r: %s"
                             % (str(args.join_defect_masks), e)) from None


def _wpc_eval_keys(packs, head: str, det_nms_cfg=None, det_zh_cfg=None) -> dict:
    """refcv8 WP-C I1 + I2: the NEW eval-row keys of one detection head, pooled over the eval packs.

    ``det_nms_cfg`` (``--det-nms``) -> the 13 ``eval_<head>_nms_*`` keys, read at the file's OWN gate (radius and gate
    are one operating point); ``det_zh_cfg`` (``--det-zh-trust``) -> the ``eval_box3d_zh_*`` keys, box3d only (the
    agent head has no ``cz`` / ``h``). Both ``None`` -> ``{}``: a default run adds no key and computes nothing. Never
    touches a declared key and never mutates ``packs``."""
    out = dict(_det_nms.nms_census_keys(packs, head, det_nms_cfg))
    if head == "box3d" and det_zh_cfg is not None:
        out.update(_det_zh.zh_range_keys(packs, "box3d", det_zh_cfg))
    return out


def _pin_slot_refine(cfg, args) -> None:
    """⛔ refcv7 A9: refuse every --slot-* / --vis1-sidecar combination that cannot train.

    The M18 rule, again: a flag that parses, is STAMPED, and reaches no head is refused
    here -- before config.json and before a batch -- never discovered from a flat metric.
    """
    if str(getattr(args, "slot_query_select", "learned") or "learned") == "heatmap":
        if not float(getattr(args, "w_box3d", 0.0) or 0.0) > 0.0:
            raise SystemExit("[v3] ⛔ --slot-query-select heatmap with --w-box3d 0: HQS selects the BOX head's "
                             "queries; with no box head it would be stamped and train nothing (M18).")
        if not (float(getattr(args, "w_map", 0.0) or 0.0) > 0.0
                or str(getattr(args, "bev_source", "s16_lift") or "s16_lift") == "map_hires_pool"):
            raise SystemExit("[v3] ⛔ --slot-query-select heatmap needs BEV features (--w-map > 0 or "
                             "--bev-source map_hires_pool): the heatmap would read nothing.")
    if str(getattr(args, "slot_query_select", "learned") or "learned") == "learned_ref" \
            and not float(getattr(args, "w_box3d", 0.0) or 0.0) > 0.0:
        raise SystemExit("[v3] ⛔ --slot-query-select learned_ref with --w-box3d 0: the anchors belong to the "
                         "BOX head; with no box head they would be stamped and train nothing (M18).")
    if getattr(args, "det_presence_gates", None):
        # ⭐ refcv7 diagnostics F4 (2026-10-04): the per-head detection gate. The detection metrics
        # exist only with VIS-1; a gates file with them off would be NAMED and READ BY NOTHING (M18).
        if not bool(getattr(args, "slot_vis1", False)):
            raise SystemExit(
                "[v3] ⛔ --det-presence-gates without --slot-vis1: the P0 detection metrics (and "
                "so the census the gates are read at) exist only with VIS-1 targets; the file would "
                "be named in config.json and read by nothing (mm-decisions M18).")
        try:
            _det_metrics.load_head_gates(args.det_presence_gates)
        except (ValueError, OSError) as e:
            raise SystemExit("[v3] ⛔ --det-presence-gates %r: %s"
                             % (str(args.det_presence_gates), e)) from None
    _pin_wpc_fixes(args)                 # refcv8 WP-C I1-I3 (OPT-IN; absent = the pre-change path)
    if not _slot_refine_active(args):
        return
    k = _slot_refine_kwargs(args)
    if not 0.0 < k["presence_prior"] < 1.0:
        raise SystemExit("[v3] ⛔ --slot-presence-prior must be in (0, 1).")
    agent_head = str(getattr(args, "agents", "off")) == "head"
    box_head = float(getattr(args, "w_box3d", 0.0) or 0.0) > 0.0
    if not (agent_head or box_head):
        raise SystemExit(
            "[v3] ⛔ --slot-* / --vis1-sidecar set (%s) but NO learned slot head is built "
            "(--agents head or --w-box3d > 0). The refinement would be STAMPED and train "
            "nothing (mm-decisions M18)." % k)
    if k["vis1"] and not getattr(args, "vis1_sidecar", None):
        raise SystemExit(
            "[v3] ⛔ --slot-vis1 without --vis1-sidecar: VIS-1 visibility is PRECOMPUTED "
            "(scripts/precompute_vis1_sidecar.py) and never guessed.")
    if getattr(args, "vis1_sidecar", None) and not k["vis1"]:
        raise SystemExit(
            "[v3] ⛔ --vis1-sidecar without --slot-vis1: the sidecar would be loaded, "
            "joined into every batch and read by no loss (mm-decisions M18).")
    if k["vis1"] and not (getattr(args, "agent_join", None)
                          and getattr(args, "join3d", None)):
        raise SystemExit(
            "[v3] ⛔ --slot-vis1 needs --agent-join AND --join3d: the sidecar is keyed by "
            "the 2-D join's rows and was z-buffered over the 3-D cuboids.")


def agent_queries_as_trained(config: dict, args=None) -> tuple:
    """``(n, why)`` -- the agent head's query count AS TRAINED, for a loader that re-parses a
    RECORDED argv with THIS parser.

    ⛔ refcv7 A9 R4 moved the ONE spelling from 100 to 300. A record whose argv never passed
    ``--agent-queries`` (refcv6-r101-s0 included) would otherwise be rebuilt at the NEW default and
    fail its strict load -- or, worse, be compared at a count it never had. The stamp
    ``seams.agents.queries`` is what the run BUILT, so it wins over the parser default; an
    explicit argv value wins over both. ``(None, why)`` when the record carries neither.
    """
    argv = list((config or {}).get("argv") or [])
    if any(str(x) == "--agent-queries" or str(x).startswith("--agent-queries=")
           for x in argv):
        return (int(getattr(args, "agent_queries")) if args is not None else None,
                "argv --agent-queries")
    st = (((config or {}).get("seams") or {}).get("agents") or {})
    if "queries" in st:
        return int(st["queries"]), "config.json seams.agents.queries (argv silent)"
    return None, "no --agent-queries in argv and no seams.agents stamp"


def _vis1_batch_block(model, batch: dict, device, keep=None):
    """refcv7 A9 R3: the batch's VIS-1 block for the loss, or ``None`` when VIS-1 is off.

    ⛔ REFUSE, DO NOT SKIP -- the `agent_box` rule: VIS-1 on and no `agent_vis_known` in the
    batch means the dataset never joined the sidecar, and a silent fallback would train the
    pre-A9 target set while config.json states VIS-1.
    """
    if not bool(getattr(model, "_vis1", False)):
        return None
    miss = [k for k in ("agent_vis_full", "agent_vis_px", "agent_vis_known")
            if k not in batch]
    if miss:
        raise SystemExit(
            "[v3] ⛔ --slot-vis1 but the batch carries no %s: the dataset never joined the "
            "VIS-1 sidecar (`ds.enable_vis1`)." % miss)
    v = {"n_full": batch["agent_vis_full"].to(device),
         "n_vis": batch["agent_vis_px"].to(device),
         "known": batch["agent_vis_known"].to(device)}
    if keep is not None:
        sel = keep.to(device).nonzero(as_tuple=False).flatten()
        v = {k2: t.index_select(0, sel) for k2, t in v.items()}
    return v


def _slot_refine_block(args, model) -> dict | None:
    """config.json[`slot_refine`]: the refinement AS BUILT, per head; ``None`` for a pre-A9 arm."""
    if not _slot_refine_active(args):
        return None
    heads = {}
    ah = getattr(getattr(model, "core", model), "agent_head", None)
    if ah is not None and hasattr(ah, "deep_supervision"):
        heads["agent"] = {"n_queries": int(ah.n_queries),
                          "deep_supervision": bool(ah.deep_supervision),
                          "presence_prior": float(ah.presence_prior),
                          "n_decoder_layers": len(ah.blocks.layers),
                          "n_params": int(ah.n_params)}
    br = getattr(model, "_perception", None)
    bd = getattr(br, "box_dec", None) if br is not None else None
    if bd is not None:
        heads["box3d"] = {"n_queries": int(bd.n_queries),
                          "deep_supervision": bool(bd.deep_supervision),
                          "presence_prior": float(bd.presence_prior),
                          "n_decoder_layers": len(bd.blocks.layers),
                          "n_params": int(bd.n_params)}
    k = _slot_refine_kwargs(args)
    return {**_slot_presence.refine_stamp(k["presence_loss"], k["vis1"]),
            "presence_prior": k["presence_prior"],
            "deep_supervision": k["deep_supervision"], "heads_built": heads,
            "g_live_presence_max_confident_frac":
                _slot_presence.G_LIVE_PRESENCE_MAX_CONFIDENT_FRAC,
            "p0_keys": {h: len(_det_metrics.metric_keys(h)) for h in heads}}


def _pin_refcv6_perception(cfg, args) -> None:
    """Refuse every ``--w-map`` / ``--w-box3d`` combination that cannot train.

    ⛔ The REVERSE refusal is here too — a supplied artifact with a zero weight.
    An operator who passes ``--map-gt-root`` and forgets ``--w-map`` gets a run
    whose ``config.json`` names the SAM3 corpus and whose trunk never saw one
    cell of it, and there is no artifact that would later reveal it.
    """
    w_map = float(getattr(args, "w_map", 0.0) or 0.0)
    w_b3d = float(getattr(args, "w_box3d", 0.0) or 0.0)
    root = getattr(args, "map_gt_root", None)
    j3d = getattr(args, "join3d", None)
    if w_map < 0.0 or w_b3d < 0.0:
        raise SystemExit("[v3] ⛔ --w-map / --w-box3d must be >= 0.")
    if w_map == 0.0 and w_b3d == 0.0:
        # The DEFAULT path. Nothing is built; the only thing that can be wrong
        # is an artifact supplied with no weight to consume it.
        # ⭐ refcv7 A6: under --map-hires on the SAM3 root (and its coverage floor) IS
        # read -- by the 10 cm head, the only map (`_pin_map_hires` requires it there).
        _hi = _map_hires_on(args)
        _dead = {k: v for k, v in (("--map-gt-root", None if _hi else root),
                                   ("--join3d", j3d)) if v}
        if float(getattr(args, "map_min_coverage", None) or 0.0) > 0.0 and not _hi:
            _dead["--map-min-coverage"] = getattr(args, "map_min_coverage")
        if _dead:
            raise SystemExit(
                "[v3] ⛔ --w-map 0 and --w-box3d 0, but %s is set. No "
                "perception branch is built at zero weight, so the label "
                "corpus would be NAMED in config.json and READ BY NOTHING -- "
                "a run record stating a configuration that did not happen "
                "(mm-decisions M18). Pass a weight, or drop the artifact."
                % _dead)
        return
    # ---- from here on at least one head is live -------------------------- #
    if str(getattr(args, "trunk", "refc")) != "timm":
        raise SystemExit(
            "[v3] ⛔ --w-map/--w-box3d > 0 needs --trunk timm. refcv6 "
            "perception reads the STRIDE-16 map, and the legacy REF-C "
            "ResNetEncoder exposes only stride 32 -- `fmap_s16` would be None "
            "and the branch would have nothing to read. (An oracle on the "
            "stride-32 map caps at AP 0.3341 vs 0.4713, SPEC_REFCV6_V2 §2.)")
    if w_map > 0.0:
        if not root:
            raise SystemExit(
                "[v3] ⛔ --w-map > 0 without --map-gt-root has NO LABELS. The "
                "BEV branch would be built, stamped, and shaped only by the "
                "box head's gradient -- and the arm would read as 'the map "
                "head does not help' while never having had a map.")
        if str(getattr(args, "agent_rig_camera", "off")) != "extrinsics":
            raise SystemExit(
                "[v3] ⛔ --w-map > 0 needs --agent-rig-camera extrinsics "
                "--agent-rig-extrinsics <table>. The lift back-projects "
                "through the ROAD PLANE, so the mount pose sets which image "
                "pixel fills which BEV cell; one pose for a corpus whose "
                "MEASURED height spans 1.2131-1.6672 m over 554 distinct "
                "values in 2,400 clips teaches the head that geometry as "
                "truth. A nominal camera is not admissible here.")
    if w_b3d > 0.0 and not getattr(args, "agent_join", None):
        raise SystemExit(
            "[v3] ⛔ --w-box3d > 0 without --agent-join has NO LABELS. The "
            "3-D set loss IS the 2-D set loss plus two masked metre terms; "
            "with no 2-D targets there is nothing to Hungarian-match against.")
    if j3d and w_b3d == 0.0:
        raise SystemExit(
            "[v3] ⛔ --join3d with --w-box3d 0: the cuboid heights would be "
            "loaded, joined, emitted into every batch and multiplied by zero, "
            "while config.json names the 3-D join. Pass --w-box3d > 0.")
    if w_b3d > 0.0 and not j3d:
        # ⚠️ A WARNING, NOT A REFUSAL, and the difference is real: this is a
        # LEGAL arm (the 2-D-only rung `box3d_set_loss` itself documents, whose
        # total is EXACTLY the 2-D total). It is announced because a run that
        # believes it is training 3-D and is not would otherwise be invisible.
        print("[v3] ⚠️ --w-box3d > 0 with NO --join3d: `zh_mask` is all-False, "
              "so `loss_z`/`loss_h` are 0.0 over n=0 items and the total is "
              "EXACTLY the 2-D set loss. This is the 2-D rung, not a 3-D arm.",
              flush=True)


def _bev_consumers(args) -> dict:
    """The BEV CONSUMERS argv builds (refcv7 A6, SPEC_REFCV7 §11.1): the box memory
    (``--w-box3d > 0``), the tactical decoder's BEV tokens (``--tac-decoder-d-bev >
    0``) and the planner's BEV coupling (``--bev-coupling``). Only the live ones."""
    c = {"--w-box3d": float(getattr(args, "w_box3d", 0.0) or 0.0) > 0.0,
         "--tac-decoder-d-bev": int(getattr(args, "tac_decoder_d_bev", 0) or 0) > 0,
         "--bev-coupling": bool(getattr(args, "bev_coupling", False))}
    return {k: v for k, v in c.items() if v}


def _map_hires_on(args) -> bool:
    return str(getattr(args, "map_hires", "off") or "off") == "on"


def _map_hires_class_thresholds(args, class_weight):
    """refcv7 diagnostics F1/F2 (OPT-IN): ``--map-hires-class-thresholds`` -> ``(logit
    thresholds [8], stamp)``, or ``(None, None)`` when unset (a default run: nothing is read,
    nothing is stamped). The file is BOUND to ``class_weight`` -- the frozen weights the loss
    and the decision use (``p_hat = softmax(z - log w)`` depends on them), so thresholds fitted
    under other weights are REFUSED here, at build time, with the file named."""
    path = getattr(args, "map_hires_class_thresholds", None)
    if not path:
        return None, None
    try:
        return _mhr.load_class_thresholds(path, class_weight=class_weight)
    except (ValueError, OSError) as e:
        raise SystemExit("[v3] ⛔ --map-hires-class-thresholds %r: %s" % (str(path), e)) from None


def _pin_map_hires(cfg, args) -> None:
    """⛔ refcv7 NEW-2 + A6/A7 (SPEC_REFCV7 §6.2, §11, §12): refuse every ``--map-hires``
    combination that cannot train -- BEFORE config.json is written and before a batch
    loads.

    ``off`` (the DEFAULT) builds nothing: no trunk tap, no branch, no target, no
    config.json block beyond a null, and ``--bev-source`` stays ``s16_lift`` (refcv6).
    The REVERSE refusal applies there: any NEW-2 value supplied to a run that will not
    read it. ``on`` needs every input the branch reads, each refused by name:

    * ``--w-map-hires > 0``   -- a built branch at weight 0 trains nothing;
    * ``--trunk timm``        -- the legacy REF-C trunk has no stride-8 map;
    * ``--trunk-frozen-bn``   -- the tap re-runs stem..stride-8 on the current frame,
      the same function as the main pass ONLY with BN frozen
      (``TimmResNetTrunk.enable_s8_tap``); ``--trunk-chunk-ckpt`` already implies it;
    * ``--map-gt-root``       -- the 10 cm target (``/3`` at the declared extent);
    * ``--agent-rig-camera extrinsics`` -- the per-clip table the 0.25 m lift reads;
    * ``--w-map 0``           -- A6 REMOVED the 0.5 m map head and loss;
    * ``--bev-source map_hires_pool`` whenever a BEV consumer is built (box3d, the
      tactical BEV tokens, the coupling): ONE lift feeds them all; and never the pool
      with no consumer (it would train on nothing);
    * ``--bev-planner-crop-m 60 16`` (unset): the only grid the consumers are built for;
    * ``--map-hires-class-weights <json>`` -- the pre-registered loss is weighted
      (median-frequency, TRAIN split, clipped at 25) AT THE DECLARED EXTENT; the
      loader refuses a DRY RUN and weights counted on another extent.
    """
    mode = str(getattr(args, "map_hires", "off") or "off")
    w = float(getattr(args, "w_map_hires", 0.0) or 0.0)
    cw = getattr(args, "map_hires_class_weights", None)
    src = str(getattr(args, "bev_source", _perc.BEV_SOURCES[0]) or _perc.BEV_SOURCES[0])
    ck = getattr(args, "map_hires_grad_ckpt", None)
    xm = getattr(args, "map_hires_x_max_m", None)
    yh = getattr(args, "map_hires_y_half_m", None)
    crop = getattr(args, "bev_planner_crop_m", None)
    nl = getattr(args, "map_hires_near_lift_m", None)       # NEW-2 R2 (A12)
    nrb = getattr(args, "map_hires_near_refine_blocks", None)   # NEW-2 R3 (A15)
    cth = getattr(args, "map_hires_class_thresholds", None)     # refcv7 diagnostics F1/F2 (2026-10-04)
    if mode not in ("off", "on"):
        raise SystemExit(f"[v3] ⛔ --map-hires {mode!r} not in (off, on)")
    if src not in _perc.BEV_SOURCES:
        raise SystemExit(f"[v3] ⛔ --bev-source {src!r} not in {_perc.BEV_SOURCES}")
    if ck is not None and str(ck) not in ("on", "off"):
        raise SystemExit(f"[v3] ⛔ --map-hires-grad-ckpt {ck!r} not in (on, off)")
    if not math.isfinite(w) or w < 0.0:
        raise SystemExit("[v3] ⛔ --w-map-hires must be a finite value >= 0.")
    rule = str(getattr(args, "map_hires_decision_rule", _mhr.DECISION_RULES[0])
               or _mhr.DECISION_RULES[0])
    if rule not in _mhr.DECISION_RULES:
        raise SystemExit(f"[v3] ⛔ --map-hires-decision-rule {rule!r} not in "
                         f"{_mhr.DECISION_RULES}")
    try:
        ext = _mhr.declared_extent(args)
    except ValueError as e:
        raise SystemExit(f"[v3] ⛔ --map-hires-x-max-m / --map-hires-y-half-m: {e}") \
            from None
    if mode == "off":
        _dead = {k: v for k, v in (("--w-map-hires", w or None),
                                   ("--map-hires-class-weights", cw),
                                   ("--map-hires-decision-rule",
                                    None if rule == _mhr.DECISION_RULES[0] else rule),
                                   ("--map-hires-x-max-m", xm),
                                   ("--map-hires-y-half-m", yh),
                                   ("--map-hires-grad-ckpt", ck),
                                   ("--map-hires-near-lift-m", nl),
                                   ("--map-hires-near-refine-blocks", nrb),
                                   ("--map-hires-class-thresholds", cth),
                                   ("--bev-planner-crop-m", crop),
                                   ("--bev-source",
                                    None if src == _perc.BEV_SOURCES[0] else src))
                 if v is not None and v != 0.0}
        if _dead:
            raise SystemExit(
                "[v3] ⛔ --map-hires off, but %s is set. Nothing at 10 cm is built "
                "when the branch is off (and without it there is no 0.25 m encoder to "
                "pool), so the value would be NAMED in config.json and READ BY NOTHING "
                "(mm-decisions M18). Pass --map-hires on, or drop it." % _dead)
        return
    # ⭐ refcv7 diagnostics F1/F2 (2026-10-04): the per-class thresholds. OPT-IN. The rule
    # `class_threshold` IS those thresholds, so it cannot exist without the file; the file
    # alone (rule unchanged) switches on the thresholded + 0.2 m-tolerant MONITOR keys.
    if rule == "class_threshold" and not cth:
        raise SystemExit(
            "[v3] ⛔ --map-hires-decision-rule class_threshold without "
            "--map-hires-class-thresholds <json>: the rule is `cell is class c iff p_hat_c >= "
            "tau_c`, and without the per-class tau there is no rule. Pass the TRAIN-fitted file "
            "(stack/tanitad/configs/refcv7_map_hires_class_thresholds_train.json), or keep "
            "--map-hires-decision-rule prior_corrected.")
    if cth:
        try:
            _mhr.load_class_thresholds(cth)
        except (ValueError, OSError) as e:
            raise SystemExit("[v3] ⛔ --map-hires-class-thresholds %r: %s" % (str(cth), e)) from None
    if w <= 0.0:
        raise SystemExit(
            "[v3] ⛔ --map-hires on with --w-map-hires 0: the 10 cm branch would be "
            "built, put in the optimiser and the checkpoint, and train on nothing.")
    if str(getattr(args, "trunk", "refc")) != "timm":
        raise SystemExit(
            "[v3] ⛔ --map-hires on needs --trunk timm: the legacy REF-C trunk "
            "exposes no stride-8 map, so `fmap_s8` would be None.")
    if not bool(getattr(args, "trunk_frozen_bn", False)):
        raise SystemExit(
            "[v3] ⛔ --map-hires on needs --trunk-frozen-bn (or --trunk-chunk-ckpt, "
            "which requires it). The stride-8 tap re-runs the stem..stride-8 stage "
            "on the current frame; with BatchNorm training on the batch that is a "
            "different function from the main pass and a second running-statistics "
            "update per step.")
    if float(getattr(args, "w_map", 0.0) or 0.0) != 0.0:
        raise SystemExit(
            "[v3] ⛔ --map-hires on with --w-map %.6g: SPEC_REFCV7 §11.1 (A6) REMOVED "
            "the stride-16 lift and the 0.5 m map head and loss -- nothing at 0.5 m is "
            "supervised as a map, and the 10 cm head is THE map. Pass --w-map 0."
            % float(getattr(args, "w_map", 0.0) or 0.0))
    if not getattr(args, "map_gt_root", None):
        raise SystemExit(
            "[v3] ⛔ --map-hires on without --map-gt-root has NO LABELS: the 10 cm "
            "target is the SAM3 GT at the declared extent (%g m x +-%g m, schema "
            "tanitad.sam3_map_gt/3 beyond the /2 window)." % (ext.x_max_m, ext.y_half_m))
    if str(getattr(args, "agent_rig_camera", "off")) != "extrinsics" \
            or not getattr(args, "agent_rig_extrinsics", None):
        raise SystemExit(
            "[v3] ⛔ --map-hires on needs --agent-rig-camera extrinsics "
            "--agent-rig-extrinsics <per-clip table>: the 0.25 m lift back-projects "
            "through the ROAD PLANE, and one mount pose for a corpus whose MEASURED "
            "height spans 1.2131-1.6672 m over 554 distinct values in 2,400 clips "
            "teaches every consumer that geometry as truth.")
    cons = _bev_consumers(args)
    if cons and src != "map_hires_pool":
        raise SystemExit(
            "[v3] ⛔ --map-hires on with BEV consumers %s but --bev-source %s: A6 "
            "builds ONE lift (stride 8 at 0.25 m); every consumer reads its pooled "
            "BEV. Pass --bev-source map_hires_pool." % (sorted(cons), src))
    if src == "map_hires_pool" and not cons:
        raise SystemExit(
            "[v3] ⛔ --bev-source map_hires_pool with NO BEV consumer (--w-box3d 0, "
            "--tac-decoder-d-bev 0, no --bev-coupling): the pool would be built, put in "
            "the optimiser and train on nothing. Drop --bev-source.")
    if crop is not None and tuple(float(v) for v in crop) != _mhr.PLANNER_CROP_DEFAULT:
        raise SystemExit(
            "[v3] ⛔ --bev-planner-crop-m %s: the planner window is %s (SPEC_REFCV7 §12 "
            "item 2) -- the BEV tokens, the coupling and the box memory are built for "
            "the refcv6 120 x 64 grid, and another crop reaches them SILENTLY. A "
            "different window is a PI decision." % (list(crop),
                                                    list(_mhr.PLANNER_CROP_DEFAULT)))
    if nl is not None:
        # ⭐ NEW-2 R2 (SPEC_REFCV7 A12): the 0.1 m near lift -- MapHiresConfig validates the
        # same rules at build time; refused here, before config.json is written.
        _nl = float(nl)
        _k = _nl / _mhr.NEAR_LIFT_STEP_M
        if not math.isfinite(_nl) or _nl < 0.0 or abs(_k - round(_k)) > 1e-9 \
                or _nl > float(ext.x_max_m) + 1e-9:
            raise SystemExit(
                "[v3] ⛔ --map-hires-near-lift-m %r: the 0.1 m near lift covers x in [0, M) "
                "m and M must be a finite multiple of %g m, >= 0, and at most the map "
                "extent (%g m). 0 = no near lift." % (nl, _mhr.NEAR_LIFT_STEP_M, ext.x_max_m))
    if nrb is not None:
        # ⭐ NEW-2 R3 (SPEC_REFCV7 §20, A15): the near refine block(s) -- validated again by
        # MapHiresConfig at build time; refused here, before config.json is written.
        if int(nrb) != nrb or not 0 <= int(nrb) <= _mhr.NEAR_REFINE_MAX_BLOCKS:
            raise SystemExit(
                "[v3] ⛔ --map-hires-near-refine-blocks %r: an integer in [0, %d] (0 = none)."
                % (nrb, _mhr.NEAR_REFINE_MAX_BLOCKS))
        if int(nrb) > 0 and not float(nl or 0.0) > 0.0:
            raise SystemExit(
                "[v3] ⛔ --map-hires-near-refine-blocks %d without --map-hires-near-lift-m > 0: "
                "the block refines the NEAR rows at 0.1 m, which only the near lift creates "
                "(SPEC_REFCV7 §20 stacks the decoder lever ON the near lift)." % int(nrb))
    if not cw:
        raise SystemExit(
            "[v3] ⛔ --map-hires on needs --map-hires-class-weights <json>: the "
            "registered loss is sqrt(median-frequency) weighted (SPEC_REFCV7 §13, A8: "
            "`sqrt_mf`) from the TRAIN split's 10 cm GT at the declared extent "
            "(stack/scripts/compute_map_class_weights.py), frozen and recorded. An "
            "unweighted run is a different experiment.")


# ============================================================================
# ⛔⛔ THE RIG CAMERA — the flag that used to PARSE, STAMP AND DO NOTHING
# ============================================================================

#: ``--agent-rig-camera`` sources. ``off`` = no camera (and then a non-zero
#: image-plane / ground weight REFUSES); ``nominal`` = boresight-forward mount,
#: NO pitch, admissible only where the caller records that; ``extrinsics`` =
#: the corpus constructor, from a ``sensor_extrinsics`` quaternion on file.
AGENT_RIG_CAMERA_SOURCES = ("off", "nominal", "extrinsics")

#: a parameter gradient at or below this is INDISTINGUISHABLE FROM ZERO in
#: float32 and is treated as "this term trains nothing". The measured
#: tautology reads 8.73e-11; a live term reads O(1e-3) or more, so the
#: floor sits three orders below the smallest live signal and seven above
#: the dead one -- it separates them by construction, not by tuning.
_GROUND_GRAD_FLOOR: float = 1e-7

#: ``_build_rig_camera`` is called at pin time (three times, via the config
#: delta), at model setup and at stamp time — deliberately, so a camera that
#: cannot be built refuses at the earliest of them. Its human-facing lines are
#: printed ONCE: a warning repeated five times reads as five warnings.
_RIG_CAM_ANNOUNCED: set = set()

#: ``(height, width) -> CanonicalFrame`` for every geometry the corpus is
#: resampled into. ⛔ A frame is NOT its pixel count: it also carries ``f_ref``
#: and the PROJECTION, and this corpus is **cylindrical**, where the column is
#: LINEAR IN AZIMUTH. Applying the pinhole formula to it reads 92.6° for a
#: 120° camera and looks entirely plausible (`CLAUDE.md`, the cylindrical-FOV
#: trap), so an unknown geometry is REFUSED rather than given an invented
#: ``f_ref``.
def _agent_cam_frames() -> dict:
    from tanitad.data import calib as _calib
    from tanitad.models import trunk_shapes as _ts
    return {(256, 640): _calib.PHYSICALAI_WIDE120_256x640,
            (176, 624): _calib.PHYSICALAI_RIG_CLEAN_176x624,
            (128, 576): _calib.PHYSICALAI_RIG_CLEAN_128x576,
            # ⭐ The PI's 2026-09-16 geometry. ⛔ TAKEN FROM
            # `trunk_shapes.FRAME_256x1024`, NOT written out here: that module
            # derives `f_ref` as the 640 frame's scaled by 1024/640
            # (305.5774907364391 x 1.6 = 488.92398517830253), which holds the
            # field at EXACTLY 120.0000 deg. Re-typing "488.92" gives
            # 120.0010 deg, and a SECOND spelling of a camera constant is how
            # two files drift apart while both look right.
            # ⚠️ Until 2026-09-17 this table had no 256x1024 row and
            # `--agent-rig-camera extrinsics` REFUSED the PI's own cache --
            # a correct refusal (a frame is not its pixel count; this corpus
            # is CYLINDRICAL and the pinhole formula reads 92.6 deg for a
            # 120 deg camera) against a frame that was ALREADY DECLARED one
            # module over. MEASURED here: it blocked the first live refcv6
            # perception run.
            (256, 1024): _ts.FRAME_256x1024,
            # ⭐ The PI's 2026-09-17 geometry, replacing 256x1024. Same discipline
            # as the row above: TAKEN FROM `trunk_shapes.FRAME_416x1024`, which
            # derives it through `frame_for_width`, never re-typed here.
            # ⚠️ This row exists because the SAME omission bit twice: the first
            # resnet101 run on the freshly built 416x1024 cache was REFUSED by
            # this very table (MEASURED 2026-09-17, 20:39Z) exactly as the
            # 256x1024 cache had been the day before. A new geometry is not
            # finished when its cache is built -- it is finished when every
            # table that must declare it does.
            (416, 1024): _ts.FRAME_416x1024}


def _extr_from_obj(d: dict, path: str, where: str):
    """One ``FrontWideExtrinsics`` from a JSON object, or REFUSE."""
    from tanitad.data.physicalai import FrontWideExtrinsics
    miss = [k for k in ("qx", "qy", "qz", "qw") if k not in d]
    if miss:
        raise SystemExit(
            f"[v3] ⛔ --agent-rig-extrinsics {path} [{where}] declares no "
            f"{miss}. The file must carry the sensor_extrinsics quaternion "
            "(rotation_cam_to_vehicle) as qx/qy/qz/qw, plus optional x/y/z "
            "[m] in the rig frame. A camera whose MOUNT POSE is guessed "
            "biases `ground_range_prior` directly (it back-projects through "
            "the road plane), so it is read from the file or refused.")
    return FrontWideExtrinsics(
        qx=float(d["qx"]), qy=float(d["qy"]), qz=float(d["qz"]),
        qw=float(d["qw"]), x=float(d.get("x", 0.0)),
        y=float(d.get("y", 0.0)), z=float(d.get("z", 1.5)))


def _read_rig_extrinsics(path: str):
    """``-> (single | None, {clip_id: FrontWideExtrinsics} | None)``.

    Two shapes are accepted and they are DISTINGUISHED, never conflated:

    * a **single** ``FrontWideExtrinsics``-shaped object (``qx qy qz qw``
      + optional ``x y z``) — ONE mount pose for the whole run;
    * a **per-CLIP TABLE**, ``{clip_id: {qx, qy, qz, qw, x, y, z, ...}}`` —
      the shape ``taniteval/tools/pai_extrinsics_table.py`` already emits and
      that ``taniteval/results/videos/refcv3_five_panel_step40284/
      extrinsics_used.json`` already holds.

    ⛔⛔ **WHY BOTH, AND WHY THE DIFFERENCE IS STAMPED.** MEASURED over 40
    PhysicalAI clips from the dataset's own ``calibration/sensor_extrinsics``:
    mount height **1.245-1.607 m**, median 1.306, **37 distinct values in 40
    clips**, CV 7.4 %; forward offset ~2.0-2.1 m; pitch -1.15..+2.34 deg. The
    rig label does NOT stand in for it — the two rigs' medians differ by 1.5 %
    while the WITHIN-rig spread is 29 %. ``ground_range_prior`` back-projects
    through the road plane, so its supervised range is directly proportional
    to the mount height: a single 1.5 m camera on a 1.245 m clip biases every
    range it teaches by **+20 %**. A run may still declare one camera — it is
    a legal coarse arm — but ``config.json`` says ``mount_pose_scope:
    SINGLE-CAMERA-WHOLE-CORPUS`` so no reader can mistake it for a per-clip
    one. That is the whole M18 lesson applied to the mount pose.

    ⚠️ Read from a FILE, never guessed.
    """
    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    if not isinstance(d, dict):
        raise SystemExit(f"[v3] ⛔ {path} is not a JSON object.")
    d = d.get("front_wide", d) if "front_wide" in d else d
    quat = ("qx", "qy", "qz", "qw")
    vals = [v for v in d.values() if isinstance(v, dict)]
    is_table = (bool(d) and len(vals) == len(d)
                and all(all(k in v for k in quat) for v in vals))
    if is_table:
        return None, {str(k): _extr_from_obj(v, path, str(k))
                      for k, v in d.items()}
    return _extr_from_obj(d, path, "front_wide"), None


def _build_rig_camera(cfg, args):
    """Build ``model._rig_camera`` — or REFUSE. Returns ``(cam, stamp)``.

    ⛔⛔ **WHY THIS FUNCTION EXISTS.** MEASURED 2026-09-05 (`Decisions/
    2026-09-05-mm-decisions.md` §M18, DataFlyWheel escalation #2):
    ``refc_v3_train.py`` set ``model._rig_camera = None`` and **never assigned
    it**, while ``refc_agents.agent_losses`` guards both monocular terms on
    ``cam is not None``. So a run could pass ``--agent-w-project 0.2``, have it
    written into ``config.json``, and **compute nothing** — the run record
    stating a training configuration that did not happen. That is worse than a
    missing flag: it makes every later comparison between arms unfalsifiable,
    because the record lies about the arms.

    ⛔ **There is no third state.** Either a camera is built and the terms
    compute, or the non-zero weight REFUSES here, at pin time, before the GPU.
    A weight that silently no-ops is not reachable from any argv.

    ⚠️ **The mount pose carries its provenance**, exactly as
    ``anchor_meta.control_units_source`` does for the anchor artifact: a
    ``nominal`` camera is stamped ``mount_pose = "NOMINAL-no-pitch"`` and says
    so in the log, because ``ground_range_prior`` back-projects through the
    road plane and a wrong pitch biases its range directly (the projection
    term is a DIFFERENCE of two projections and cancels a common mount error
    to first order; the ground term does not).
    """
    src = str(getattr(args, "agent_rig_camera", "off"))
    if src not in AGENT_RIG_CAMERA_SOURCES:
        raise SystemExit(f"[v3] ⛔ --agent-rig-camera {src!r} not in "
                         f"{AGENT_RIG_CAMERA_SOURCES}.")
    w_pj = float(getattr(args, "agent_w_project", 0.0))
    w_gr = float(getattr(args, "agent_w_ground", 0.0))
    if src == "off":
        if w_pj > 0.0 or w_gr > 0.0:
            raise SystemExit(
                "[v3] ⛔ --agent-w-project "
                f"{w_pj} / --agent-w-ground {w_gr} > 0 with "
                "--agent-rig-camera off. Both terms are computed by "
                "`refc_agents.agent_losses` ONLY when a RigCamera is passed, "
                "so this run would stamp the weights into config.json and "
                "train NEITHER term -- a run record that states a "
                "configuration that did not happen, which makes every later "
                "comparison between arms unfalsifiable. MEASURED as a live "
                "defect 2026-09-05 (mm-decisions M18); it now REFUSES rather "
                "than no-ops. Pass --agent-rig-camera nominal (declares a "
                "pitch-free mount) or --agent-rig-camera extrinsics "
                "--agent-rig-extrinsics <sensor_extrinsics.json> (the "
                "corpus constructor), or set both weights to 0.")
        return None, {"source": "off", "reason": "not requested",
                      "mount_pose_scope": "NONE", "n_clips": 0,
                      "w_project": w_pj, "w_ground": w_gr}
    from tanitad.data.rig_projection import CAM_HEIGHT_RANGE_M, RigCamera
    hw = tuple(int(v) for v in cfg.core.encoder.image_hw())
    frames = _agent_cam_frames()
    frame = frames.get(hw)
    if frame is None:
        raise SystemExit(
            f"[v3] ⛔ --agent-rig-camera {src} at image_hw {hw}: no canonical "
            "frame is DECLARED for that geometry, and one cannot be invented. "
            "A CanonicalFrame is not its pixel count -- it also carries f_ref "
            "and the PROJECTION, and this corpus is CYLINDRICAL (the column "
            "is linear in azimuth). Guessing an f_ref, or applying the "
            "pinhole formula, reads 92.6 deg for a 120 deg camera and looks "
            "entirely plausible. Declared geometries: "
            f"{sorted(frames)}. To train the monocular terms at another "
            "geometry, add its CanonicalFrame to `tanitad.data.calib` (with "
            "its f_ref and projection) and register it here.")
    if src == "nominal":
        h_m = float(getattr(args, "agent_cam_height", 1.5))
        lo, hi = CAM_HEIGHT_RANGE_M
        if not (0.5 <= h_m <= 3.0):
            raise SystemExit(
                f"[v3] ⛔ --agent-cam-height {h_m} m is not a plausible "
                f"front-wide mount (MEASURED corpus range {lo}-{hi} m).")
        cam = RigCamera.nominal(frame, height_m=h_m)
        stamp = {"source": "nominal", "mount_pose": "NOMINAL-no-pitch",
                 "mount_pose_scope": "SINGLE-CAMERA-WHOLE-CORPUS",
                 "n_clips": 1,
                 "height_m": h_m, "extrinsics_path": None,
                 "in_measured_height_band": bool(lo <= h_m <= hi)}
        _say = ("nominal", hw, h_m) not in _RIG_CAM_ANNOUNCED
        _RIG_CAM_ANNOUNCED.add(("nominal", hw, h_m))
        if _say and not (lo <= h_m <= hi):
            print(f"[v3] ⚠️ --agent-cam-height {h_m} m is outside the "
                  f"MEASURED corpus band {lo}-{hi} m.", flush=True)
        if _say:
            print("[v3] ⚠️ rig camera = NOMINAL (boresight forward, NO mount "
                  "pitch). `ground_range_prior` back-projects through the "
                  "road plane, so any real mount pitch biases its range "
                  "DIRECTLY; `monocular_projection_loss` is a difference of "
                  "two projections and cancels a common mount error to first "
                  "order. Use --agent-rig-camera extrinsics for corpus "
                  "work.", flush=True)
    else:
        path = getattr(args, "agent_rig_extrinsics", None)
        if not path:
            raise SystemExit(
                "[v3] ⛔ --agent-rig-camera extrinsics needs "
                "--agent-rig-extrinsics <sensor_extrinsics.json>. "
                "`RigCamera.from_extrinsics` is the ONLY admissible "
                "constructor for corpus work -- the per-clip mount pitch is "
                "what puts the horizon on the right row.")
        extr, table = _read_rig_extrinsics(path)
        if table is not None:
            # ---- PER-CLIP BANK ------------------------------------------ #
            from tanitad.data.v2_dataset import stable_episode_id
            from tanitad.refs.refc_agents import RigCameraBank
            by_ep = {}
            for cid, e in table.items():
                sid = int(stable_episode_id(str(cid)))
                if sid in by_ep:
                    # ⛔ A collision would attach one clip's mount pose to
                    # another clip's rows -- a label corruption no downstream
                    # metric could attribute. 63-bit ids make this ~4e-12, so
                    # it is asserted rather than assumed.
                    raise SystemExit(
                        f"[v3] ⛔ --agent-rig-extrinsics {path}: two clip_ids "
                        f"collide on stable_episode_id {sid}. Refusing rather "
                        "than attaching one clip's camera to another's rows.")
                by_ep[sid] = RigCamera.from_extrinsics(e, frame)
            cam = RigCameraBank(by_episode=by_ep, default=None)
            zs = sorted(float(e.z) for e in table.values())
            ps = sorted(float(e.optical_axis_pitch_rad())
                        for e in table.values())
            stamp = {"source": "extrinsics",
                     "mount_pose": "from-sensor_extrinsics",
                     "mount_pose_scope": "PER-CLIP",
                     "extrinsics_path": str(path),
                     "n_clips": len(by_ep),
                     "key": "stable_episode_id(clip_id)",
                     "height_m_min": zs[0], "height_m_max": zs[-1],
                     "height_m_median": zs[len(zs) // 2],
                     "optical_axis_pitch_rad_min": ps[0],
                     "optical_axis_pitch_rad_max": ps[-1]}
            if ("per-clip", hw, str(path)) not in _RIG_CAM_ANNOUNCED:
                _RIG_CAM_ANNOUNCED.add(("per-clip", hw, str(path)))
                print("[v3] rig camera = PER-CLIP EXTRINSICS from %s "
                      "(%d clips, z %.3f-%.3f m, pitch %+.4f..%+.4f rad)"
                      % (path, len(by_ep), zs[0], zs[-1], ps[0], ps[-1]),
                      flush=True)
        else:
            cam = RigCamera.from_extrinsics(extr, frame)
            stamp = {"source": "extrinsics",
                     "mount_pose": "from-sensor_extrinsics",
                     # ⛔ STATED, so a reader of config.json cannot mistake a
                     # ONE-camera arm for a per-clip one. The corpus mount
                     # pose is per CLIP (1.245-1.607 m over 40 clips, 37
                     # distinct values, CV 7.4 %); one camera per RUN is a
                     # legal coarse arm and this is the word that says so.
                     "mount_pose_scope": "SINGLE-CAMERA-WHOLE-CORPUS",
                     "n_clips": 1,
                     "height_m": float(extr.z), "extrinsics_path": str(path),
                     "optical_axis_pitch_rad":
                         float(extr.optical_axis_pitch_rad()),
                     "quat_cam_to_vehicle": [extr.qx, extr.qy, extr.qz,
                                             extr.qw]}
            if ("extrinsics", hw, str(path)) not in _RIG_CAM_ANNOUNCED:
                _RIG_CAM_ANNOUNCED.add(("extrinsics", hw, str(path)))
                print(f"[v3] rig camera = EXTRINSICS from {path} (pitch "
                      f"{stamp['optical_axis_pitch_rad']:+.4f} rad, z "
                      f"{stamp['height_m']:.3f} m)", flush=True)
                if w_gr > 0.0:
                    print("[v3] ⚠️ ONE camera for the whole corpus with "
                          "--agent-w-ground > 0. `ground_range_prior` "
                          "back-projects through the road plane, so its "
                          "supervised range scales with the mount height, and "
                          "the MEASURED corpus height spans 1.245-1.607 m "
                          "(37 distinct values in 40 clips). Pass a PER-CLIP "
                          "extrinsics table (the shape "
                          "taniteval/tools/pai_extrinsics_table.py emits) to "
                          "remove that bias; config.json records "
                          "mount_pose_scope so the arm is identifiable "
                          "either way.", flush=True)
    stamp.update({"frame": frame.to_dict() if hasattr(frame, "to_dict") else
                  {"height": frame.height, "width": frame.width,
                   "f_ref": float(frame.f_ref),
                   "projection": frame.projection},
                  "image_hw": list(hw), "w_project": w_pj, "w_ground": w_gr})
    if w_pj <= 0.0 and w_gr <= 0.0 and ("zero", hw) not in _RIG_CAM_ANNOUNCED:
        _RIG_CAM_ANNOUNCED.add(("zero", hw))
        print("[v3] ⚠️ a rig camera is built but --agent-w-project and "
              "--agent-w-ground are both 0: neither monocular term "
              "contributes. That is a legal ablation baseline and the stamp "
              "records it, but it is not a projection arm.", flush=True)
    return cam, stamp


# ============================================================================
# Dataset — parity-preserving 6 s
# ============================================================================

def assert_nav_token_alignment() -> None:
    """⛔ The position pin: ``vocab_v7.NAV_COMMAND_TOKENS[i]`` must name
    ``refb.NAV_COMMANDS[i]`` through :data:`NAV_TOKEN_TO_LEGACY`, and the core
    must one-hot against the same tuple (``refc.NAV_COMMANDS``). Verified, not
    assumed — a silent re-ordering would land the token on the wrong nav row
    and train on a plausible wrong signal."""
    toks = tuple(vocab_v7.NAV_COMMAND_TOKENS)
    legacy = tuple(refb.NAV_COMMANDS)
    for i, tok in enumerate(toks):
        want = NAV_TOKEN_TO_LEGACY.get(tok)
        have = legacy[i] if i < len(legacy) else None
        if want is None or want != have:
            raise AssertionError(
                f"[v3 nav-from-v7] nav index alignment broken: "
                f"NAV_COMMAND_TOKENS[{i}]={tok!r} maps to {want!r} but "
                f"refb.NAV_COMMANDS[{i}]={have!r} — the v7.2 token would land "
                f"on the wrong nav row")
    if tuple(refc.NAV_COMMANDS) != legacy:
        raise AssertionError(
            f"[v3 nav-from-v7] refc.NAV_COMMANDS {tuple(refc.NAV_COMMANDS)} != "
            f"refb.NAV_COMMANDS {legacy} — the core one-hots nav_cmd against "
            f"its own tuple (refc.py:2024); the two must stay identical")
    if legacy.index("follow") != refb_labels.NAV_FOLLOW:
        raise AssertionError(
            f"[v3 nav-from-v7] 'follow' sits at {legacy.index('follow')} in "
            f"refb.NAV_COMMANDS but refb_labels.NAV_FOLLOW is "
            f"{refb_labels.NAV_FOLLOW} — the unlabeled default would not be "
            f"'follow'")


def _check_nav_from_v7_args(args) -> None:
    """Refuse AT START a --nav-from-v7 launch that would die or mislead later.

    * without ``--v7-labels`` there is no token to read — the flag would be a
      dead switch that LOOKS switched;
    * with an in-training eval (``--eval-cache`` + ``--eval-every``) but no
      ``--eval-labels``, train and eval would be fed DIFFERENT nav sources and
      every eval row would compare a v7.2-fed model against the v1 input —
      an eval that silently measures something else.
    ``getattr`` throughout: test rigs build partial Namespaces."""
    if not getattr(args, "nav_from_v7", False):
        return
    if not getattr(args, "v7_labels", None):
        raise SystemExit("[v3] ⛔ --nav-from-v7 needs --v7-labels: the nav "
                         "token is read from the v7.2 label records, and "
                         "without them the flag would be a dead switch that "
                         "looks switched.")
    if (getattr(args, "eval_cache", None) and getattr(args, "eval_every", 0)
            and not getattr(args, "eval_labels", None)):
        raise SystemExit("[v3] ⛔ --nav-from-v7 with an in-training eval needs "
                         "--eval-labels: the eval dataset must see the SAME "
                         "nav source as training, or every eval row compares "
                         "against the v1 derivation.")


def _check_max_speed_args(args) -> None:
    """Refuse AT START a ``--max-speed-input`` launch that would mislead.

    ⛔ A DEAD FLAG IS A REFUSAL, NOT A NO-OP. ``speed_max_input`` is a v8
    field: the v7.2 release carries it on 0 of 4,572 train records and the
    v8 release on 4,572/4,572 and 147/147 (MEASURED 2026-09-06). Pointed at
    a v7.2 blob the flag would look switched, feed nothing, and the arm
    would report as +max-speed while running without a ceiling. The
    LOADER's own refusal names the split and the field; this one fires
    before any GPU work, on both launch paths.
    """
    if not getattr(args, "max_speed_input", False):
        return
    # ⛔ --preflight CANNOT EXERCISE THIS CHANNEL, and it must say so HERE rather
    # than die inside the loss step. MEASURED 2026-09-07: preflight builds its
    # corpus with `_synth_episodes` (CI-only, 2 clips) and a synthetic clip
    # carries no `speed_max_input`, so `enable_max_speed` is never called and the
    # forward correctly refuses a batch with no `v_max_ms` -- 20 lines into the
    # run, after the gates have printed PASS. An operator preflighting their real
    # launch line would read that as "the flag is broken" and drop it. ⭐ It is
    # NOT the flag failing, and the refusal says so.
    if getattr(args, "preflight", False):
        raise SystemExit(
            "[v3] ⛔ --preflight --max-speed-input is not runnable, and this is "
            "NOT the flag failing: preflight's corpus is SYNTHETIC "
            "(`_synth_episodes`, CI-only) and a synthetic clip carries no "
            "`speed_max_input` block, so the loss step would meet a batch with "
            "no `v_max_ms`. ⇒ Preflight the arm WITHOUT the flag to check the "
            "build, the delta and the gates. The channel's OWN preflight is the "
            "census `enable_max_speed` prints at train() startup, which refuses "
            "a label blob carrying the field on 0 clips -- and the seam's "
            "parameter cost is pinned by "
            "stack/tests/test_max_speed_wiring.py.")
    if not getattr(args, "v7_labels", None):
        raise SystemExit(
            "[v3] ⛔ --max-speed-input needs --v7-labels: the ceiling is "
            "read from the label record's `speed_max_input` block (v8 "
            "schema `speed_max_input/1`), and without the labels the flag "
            "would be a dead switch that looks switched.")
    if (getattr(args, "eval_cache", None) and getattr(args, "eval_every", 0)
            and not getattr(args, "eval_labels", None)):
        raise SystemExit(
            "[v3] ⛔ --max-speed-input with an in-training eval needs "
            "--eval-labels: the eval dataset must be fed the SAME ceiling "
            "channel as training, or every eval row scores a "
            "max-speed-conditioned model on windows that carry none.")


# ============================================================================
# ⭐⭐ THE EFFECTIVE-WEIGHT AUDIT — `_check_goal_point_args` MADE GENERAL
# ============================================================================
#
# `_check_goal_point_args` below refuses `--goal-point-inject --goal-point-w 0`
# because it would "build a head, stamp the edge, and train it on nothing".
# That judgement is right and it is PER-FLAG. This is the same judgement as a
# CONTRACT over every weight the parser accepts.
#
# ⚠ HONEST SCOPE, MEASURED 2026-09-06: this trainer has FIVE weight-like
# flags -- `--w-u0`, `--w-agent`, `--agent-w-project`, `--agent-w-ground`,
# `--goal-point-w` -- and ALL FIVE ARE ALREADY GATED by hand-written refusals.
# So this layer is NOT plugging a live hole in refc the way it is in
# `train_v6_staged.py`, and saying otherwise would be manufacturing a defect.
# It earns its place three other ways:
#   1. it FAILS EARLIER. `w_u0 > 0` with no `control_head` is caught today by
#      `assert_seams_are_built`, which runs AFTER the corpus mounts and the
#      model is built; this catches it in the preflight, in milliseconds -- the
#      `--gate-probes` lesson;
#   2. it makes the run record AUDITABLE. `config.json` stamps `w_agent` and
#      `w_u0` as NUMBERS today, with nothing saying whether the operator typed
#      them or whether the term builds a graph at all;
#   3. ⛔ it is EXHAUSTIVE OVER THE PARSER. `REFC_WEIGHT_GATES` must cover
#      every weight-like flag, and `tests/test_v6_effective_weights.py` fails
#      if a new one is added without a gate -- so the NEXT `--w-*` cannot ship
#      ungated. That contract is the durable half; the refusals are the cheap
#      half.
#
# ⛔ refc has NO stage layer, so the v6 `DISCARDED` verdict (an explicitly
# passed weight zeroed by `for_stage`) cannot arise here. The verdict that does
# arise is `NO_GRAPH`: a weight whose MODE GATE was never opened.

#: ⛔ EXHAUSTIVENESS CONTRACT — every weight-like flag, with the gate that
#: decides whether its loss term is ever reached, and the guard that already
#: covers it. ``gate`` returns ``(met, why-not)``.
REFC_WEIGHT_GATES: dict[str, dict] = {
    "w_u0": {
        "flag": "--w-u0", "term": "u0 control-space x0 loss (WP-4)",
        # `refc.py`: `control_head` is built IFF `sampler == "ddim"` (a
        # zero-init `nn.Linear(d, n_steps * 2)`); with `--sampler none` there
        # is no `u0_hat` in `out` and `compute_losses_v3` skips the term.
        "gate": lambda a: (str(getattr(a, "sampler", "none")) == "ddim",
                           "--sampler none: `control_head` is built only for "
                           "--sampler ddim, so `u0_hat` is absent from `out` "
                           "and the term is skipped"),
        "mask": None,
        "already": "assert_seams_are_built (w_u0>0 + no control_head) and "
                   "_pin_refcv5_seams (ddim + w_u0<=0) -- but both AFTER the "
                   "model build",
    },
    "w_agent": {
        "flag": "--w-agent", "term": "GT-supervised detection set loss (WP-6)",
        "gate": lambda a: (str(getattr(a, "agents", "off")) == "head"
                           and bool(getattr(a, "agent_join", None)),
                           "--w-agent needs `--agents head` AND `--agent-join` "
                           "(no seam => no `agent_slots` in `out`; no join => "
                           "no labels)"),
        "mask": None,
        "already": "_pin_refcv5_seams: the `--agents off` branch and the "
                   "`--agents head` w_agent/agent_join refusals",
    },
    "w_bev_aux": {
        "flag": "--w-bev-aux", "term": "WP-D BEV auxiliary loss",
        "gate": lambda a: (str(getattr(a, "bev_aux", "off")) != "off"
                           and bool(getattr(a, "agent_join", None)),
                           "--w-bev-aux needs `--bev-aux col|xcol` AND "
                           "`--agent-join` (no head => no `bev_logits` in "
                           "`out`; no join => no target)"),
        "mask": None,
        "already": "_pin_refcv5_seams: the `--bev-aux off` branch and the "
                   "`--bev-aux` w/join refusals",
    },
    # ⭐⭐ D-TACGOAL-TRAINER-SEAM-OPEN (2026-09-09). This row is HALF THE FIX.
    # MEASURED 2026-09-07 on the live refcv5-v2 argv: `tac_goal_tok_head`
    # took `p.grad is None` on BOTH tensors over a 40,284-step run -- 11,286
    # parameters built, stamped and unable to learn -- and BOTH standing
    # guards were green and NEITHER was wrong. `assert_seams_are_built` asks
    # *"is it built?"* (it was). This audit enumerates DECLARED LOSS WEIGHTS
    # and asks which build a graph -- and the head HAD NO WEIGHT FLAG, so it
    # produced NO ROW AT ALL. ⛔ An instrument that enumerates weights is
    # structurally blind to a head that has none, which is why giving the head
    # a real weight flag is not packaging around the fix: it IS part of it.
    "w_tac_goal": {
        "flag": "--w-tac-goal",
        "term": "D-TACGOAL 22-token tactical goal SET (multi-label BCE)",
        # `refc_v3.py:1015` builds the head IFF `_vv != "kin3" AND
        # cfg.tac_goal_tok_head`, and `:1320` is the only writer of
        # `cache["tac_goal_logits"]`; the target comes from the v7.2 join
        # (`V3Dataset.tac_goal_targets`), so BOTH are required.
        "gate": lambda a: (bool(getattr(a, "tac_goal_tok_head", False))
                           and bool(getattr(a, "v7_labels", None)),
                           "--w-tac-goal needs `--tac-goal-tok-head` (no head "
                           "=> no `tac_goal_logits` in `out`) AND `--v7-labels` "
                           "(no join => no `tac_goal_y`/`tac_goal_w` target)"),
        "mask": None,
        "already": "NOTHING, until 2026-09-09 -- this is the first weight this "
                   "head has ever had, and until it existed the head was "
                   "invisible to this audit by construction "
                   "(D-TACGOAL-TRAINER-SEAM-OPEN).",
    },
    "agent_w_project": {
        "flag": "--agent-w-project", "term": "agent projection consistency",
        "gate": lambda a: (str(getattr(a, "agents", "off")) != "off",
                           "--agents off: no AgentSeamConfig is built, so "
                           "`refc_agents.agent_losses` is never called"),
        "mask": None,
        "already": "_pin_refcv5_seams `--agents off` branch + _build_rig_camera",
    },
    "agent_w_ground": {
        "flag": "--agent-w-ground", "term": "agent ground-plane prior",
        "gate": lambda a: (str(getattr(a, "agents", "off")) != "off",
                           "--agents off: no AgentSeamConfig is built, so "
                           "`refc_agents.agent_losses` is never called"),
        "mask": None,
        "already": "_pin_refcv5_seams `--agents off` branch + _build_rig_camera",
    },
    "goal_point_w": {
        "flag": "--goal-point-w", "term": "E15 geometric goal point (GP-2)",
        "gate": lambda a: (bool(getattr(a, "goal_point_inject", False)),
                           "no --goal-point-inject: the head that predicts the "
                           "point is never built"),
        "mask": None,
        "already": "_check_goal_point_args (both directions)",
    },
    # ---- refcv6 §2/§6: the perception branch ---------------------------- #
    # ⛔ THESE ROWS ARE NOT BOILERPLATE. `test_v6_effective_weights.py::
    # test_REFC_WEIGHT_GATES_covers_every_weight_flag_the_parser_accepts` is
    # EXHAUSTIVE over the parser, so a `--w-*` flag added without a row here
    # FAILS THE SUITE -- which is what made me write them, and is the guard
    # working exactly as the `tac_goal_tok_head` post-mortem designed it.
    "w_map": {
        "flag": "--w-map", "term": "refcv6 SAM3 BEV map soft-CE (§2)",
        # THREE conditions, and each one has its own silent failure. No
        # `--trunk timm` => `fmap_s16` is None and the branch reads nothing.
        # No `--map-gt-root` => the BEV branch is built and never supervised.
        # No per-clip extrinsics => the lift back-projects through ONE road
        # plane for a corpus with 554 distinct mount heights.
        "gate": lambda a: (
            str(getattr(a, "trunk", "refc")) == "timm"
            and bool(getattr(a, "map_gt_root", None))
            and str(getattr(a, "agent_rig_camera", "off")) == "extrinsics",
            "--w-map needs `--trunk timm` (stride-16 map), `--map-gt-root` "
            "(the labels) AND `--agent-rig-camera extrinsics` (the per-clip "
            "lift geometry)"),
        "mask": None,
        "already": "_pin_refcv6_perception (all three, plus the REVERSE "
                   "refusal: an artifact supplied with a zero weight)",
    },
    "w_box3d": {
        "flag": "--w-box3d", "term": "refcv6 3-D cuboid set loss (§6)",
        # ⚠️ `--join3d` is deliberately NOT in this gate. Without it the arm
        # is the LEGAL 2-D rung whose total is exactly the 2-D set loss
        # (`box3d_set_loss`'s own test), so gating on it would refuse a real
        # experiment; `_pin_refcv6_perception` PRINTS the distinction instead.
        "gate": lambda a: (
            str(getattr(a, "trunk", "refc")) == "timm"
            and bool(getattr(a, "agent_join", None)),
            "--w-box3d needs `--trunk timm` (stride-16 tokens) AND "
            "`--agent-join` (the 2-D targets the Hungarian matches against)"),
        "mask": None,
        "already": "_pin_refcv6_perception",
    },
    # ---- refcv7 NEW-2 (SPEC_REFCV7 §6.2): the map at 10 cm --------------- #
    "w_map_hires": {
        "flag": "--w-map-hires", "term": "refcv7 NEW-2 SAM3 map CE at 10 cm",
        # SIX conditions, each with its own silent failure: `--map-hires off`
        # => no branch is built; no `--trunk timm` => no stride-8 map; no frozen
        # BN => the tap is a different function; no `--map-gt-root` => no labels;
        # no per-clip extrinsics => no 0.25 m lift geometry; no class weights =>
        # not the pre-registered loss. (A6: `--w-map` must be 0 -- refused by the pin.)
        "gate": lambda a: (
            str(getattr(a, "map_hires", "off")) == "on"
            and str(getattr(a, "trunk", "refc")) == "timm"
            and bool(getattr(a, "trunk_frozen_bn", False))
            and bool(getattr(a, "map_gt_root", None))
            and str(getattr(a, "agent_rig_camera", "off")) == "extrinsics"
            and bool(getattr(a, "map_hires_class_weights", None)),
            "--w-map-hires needs `--map-hires on`, `--trunk timm`, "
            "`--trunk-frozen-bn`, `--map-gt-root`, `--agent-rig-camera extrinsics` "
            "(the per-clip 0.25 m lift) AND `--map-hires-class-weights`"),
        "mask": None,
        "already": "_pin_map_hires (all six, plus the REVERSE refusal)",
    },
    # ---- refcv6 §4: the tactical behaviour decoder ---------------------- #
    # ⭐⭐ THE ROW THAT MAKES THE HEAD VISIBLE TO THIS AUDIT AT ALL. The
    # `tac_goal_tok_head` post-mortem is explicit that this instrument
    # ENUMERATES DECLARED LOSS WEIGHTS and is therefore *structurally blind to
    # a head that has none* — which is why `--w-tac-v6` is not packaging
    # around the fix, it IS part of it. Before this row existed, 2,262,020
    # parameters could be built and trained at zero gradient and every
    # standing guard stayed green.
    "w_tac_v6": {
        "flag": "--w-tac-v6",
        "term": "refcv6 §4 tactical behaviour decoder "
                "(22-token BCE + lat/lon CE + confidence)",
        # THREE conditions, each with its own silent failure. No decoder =>
        # no `tacv6_goal_logits` in the cache. No --v7-labels => no 22-token
        # target and no lat/lon class ids. No --agents => `agent_tokens` is
        # None and the hook's only live key/value source is absent, which
        # `refc.py:4146` refuses at the first forward rather than at launch.
        "gate": lambda a: (
            bool(getattr(a, "tac_decoder_v6", False))
            and bool(getattr(a, "v7_labels", None))
            and str(getattr(a, "agents", "off")) != "off",
            "--w-tac-v6 needs `--tac-decoder-v6` (no decoder => no "
            "`tacv6_goal_logits`), `--v7-labels` (no join => no 22-token "
            "target and no lat/lon class ids) AND `--agents` (the agent "
            "slots are the decoder's only live key/value source)"),
        "mask": None,
        "already": "_pin_refcv6_tactical — which refuses the CONVERSE too "
                   "(`--tac-decoder-v6` with a zero weight), the case this "
                   "audit cannot see because a zero weight is a legal value.",
    },
    # ---- refcv7 (PI 2026-09-19): DrivoR's two heads ---------------------- #
    "w_r7_wta": {
        "flag": "--w-r7-wta",
        "term": "refcv7 WTA proposal decoder (winner-takes-all L1, 64 queries)",
        "gate": lambda a: (
            bool(getattr(a, "refcv7", False)),
            "--w-r7-wta needs --refcv7 (no decoder => no `r7_wta`)"),
        "mask": None,
        "already": "_pin_refcv7",
    },
    "w_r7_scorer": {
        "flag": "--w-r7-scorer",
        "term": "refcv7 disentangled scorer vs the PhysicalAI oracle "
                "(7 sub-score BCE: nc dac ttc ep comf spd nav)",
        "gate": lambda a: (
            bool(getattr(a, "refcv7", False))
            and bool(getattr(a, "agent_join", None))
            and float(getattr(a, "w_map", 0.0) or 0.0) > 0.0
            and float(getattr(a, "r7_nav_tau_rad", 0.0) or 0.0) > 0.0,
            "--w-r7-scorer needs --refcv7, --agent-join (NC/TTC oracle), the "
            "SAM3 map with --w-map > 0 (DAC oracle) and --r7-nav-tau-rad > 0 "
            "(nav oracle)"),
        "mask": None,
        "already": "_pin_refcv7",
    },
    # ---- refcv8 WP-B (2026-10-04): the tactical conditioning ----------------------------------------- #
    # ⛔ ALL FIVE DEFAULT TO 0.0 -- the zero-default invariant `refc_weight_specs` states. `classify` sets
    # NO_GRAPH on `effective > 0 and gate shut` WITHOUT consulting explicitness, so a non-zero default here would
    # refuse every run that does not pass --refcv8 (the r7 sub-weight lesson, test_v6_effective_weights). A
    # refcv8 launch therefore states its weights; `_pin_refcv8` refuses the CONVERSE (seams built, weight 0).
    "w_r8_cons": {
        "flag": "--w-r8-cons",
        "term": "refcv8 constraint heads (masked smooth-L1 on the GT-active lat / lon action query)",
        # the heads (`cons_lat` / `cons_lon`) are attached to the behaviour decoder by `enable_refcv8`, which
        # runs only with --refcv8; the decoder exists only with --tac-decoder-v6. Targets: the window's future.
        "gate": lambda a: (bool(getattr(a, "refcv8", False)) and bool(getattr(a, "tac_decoder_v6", False)),
                           "--w-r8-cons needs --refcv8 AND --tac-decoder-v6 (no seams => no `r8_cons_lat` in "
                           "`out`, the term is skipped)"),
        "mask": None,
        "already": "_pin_refcv8 (dead flag without --refcv8; --refcv8 with --w-r8-cons 0 refused)",
    },
    "w_r8_alloc_l1": {
        "flag": "--w-r8-alloc-l1",
        "term": "refcv8 matched L1 on the best allocated candidate of the GT hypothesis",
        # `r8_losses` returns before this term when `r8_alloc` is absent, i.e. with --r8-n-alloc 0.
        "gate": lambda a: (bool(getattr(a, "refcv8", False)) and int(getattr(a, "r8_n_alloc", 0) or 0) > 0,
                           "--w-r8-alloc-l1 needs --refcv8 AND --r8-n-alloc > 0 (no allocated candidates => no "
                           "`r8_alloc` in `out`, the term is skipped)"),
        "mask": None,
        "already": "_pin_refcv8 (dead flag without --refcv8; --r8-n-alloc > 0 with weight 0 refused)",
    },
    "w_r8_sat": {
        "flag": "--w-r8-sat",
        "term": "refcv8 constraint-satisfaction loss L_sat (allocated candidates only)",
        "gate": lambda a: (bool(getattr(a, "refcv8", False)) and int(getattr(a, "r8_n_alloc", 0) or 0) > 0,
                           "--w-r8-sat needs --refcv8 AND --r8-n-alloc > 0 (L_sat acts on the allocated set "
                           "only, never the base fan)"),
        "mask": None,
        "already": "_pin_refcv8 (dead flag without --refcv8; w_sat > 0 with no allocation refused)",
    },
    "w_r8_listwise": {
        "flag": "--w-r8-listwise",
        "term": "refcv8 listwise soft-target selection CE over the reach survivors (X1; replaces SEL CE)",
        "gate": lambda a: (bool(getattr(a, "refcv8", False)) and str(getattr(a, "sampler", "none")) == "ddim",
                           "--w-r8-listwise needs --refcv8 AND --sampler ddim (the r8 selection path rides the "
                           "DDIM fan)"),
        "mask": None,
        "already": "_pin_refcv8 (dead flag without --refcv8; --refcv8 needs --sampler ddim)",
    },
    "w_r8_subscore": {
        "flag": "--w-r8-subscore",
        "term": "refcv8 Hydra-style per-candidate sub-score critics (X1h BCE)",
        # the critic heads are built IFF --refcv8 and w_subscore > 0 (G-DVB `_c_sub` reads it off the model)
        "gate": lambda a: (bool(getattr(a, "refcv8", False)),
                           "--w-r8-subscore needs --refcv8 (no seams => no `r8_sub_logits`)"),
        "mask": None,
        "already": "_pin_refcv8 (dead flag without --refcv8) + G-DVB `w_r8_subscore` (head built iff weight)",
    },
    "w_r10_scorer": {
        "flag": "--w-r10-scorer",
        "term": "refcv10 R10-SCR joint online per-term PDM scorer BCE (NC, DAC, TTC, C, EP on the model's own fan, lag-0 labels)",
        # the heads are built IFF --online-pdm-scorer (G-DVB `online_pdm_scorer` / `w_r10_scorer` read it off the decoder);
        # they read the emitting pass's query, which exists only with --refcv8
        "gate": lambda a: (bool(getattr(a, "online_pdm_scorer", False)) and bool(getattr(a, "refcv8", False)),
                           "--w-r10-scorer needs --online-pdm-scorer AND --refcv8 (no heads / no `r10_term_logits` => the "
                           "term is skipped)"),
        "mask": None,
        "already": "_pin_r10 (both directions: the switch with weight 0, or the weight without the switch) + G-DVB "
                   "`online_pdm_scorer` / `w_r10_scorer` (heads built iff the switch)",
    },
    "w_r8_drivable": {
        "flag": "--w-r8-drivable",
        "term": "refcv8 drivable-area critic BCE (SAM3 10 cm label of each candidate's footprint)",
        "gate": lambda a: (bool(getattr(a, "refcv8", False)) and bool(getattr(a, "r8_critic_drivable", False))
                           and str(getattr(a, "map_hires", "off") or "off") == "on",
                           "--w-r8-drivable needs --refcv8, --r8-critic-drivable AND --map-hires on (no critic => no "
                           "`r8_drv_logit` in `out`)"),
        "mask": None,
        "already": "_pin_refcv8 (dead without --refcv8; critic <-> weight both ways) + G-DVB `r8_critic_drivable`",
    },
    "w_map_fp": {
        "flag": "--w-map-fp",
        "term": "refcv9 map precision: mean over GT-drivable near-field corridor cells (x 0-20 m, |y| < 3 m) of the "
                "10 cm head's p_sidewalk + p_edge",
        # the term reads the 10 cm head's logits and the batch's map_fine (the CE's labelled windows): every condition
        # of `w_map_hires`, plus that weight itself being live
        "gate": lambda a: (
            str(getattr(a, "map_hires", "off")) == "on"
            and float(getattr(a, "w_map_hires", 0.0) or 0.0) > 0.0
            and REFC_WEIGHT_GATES["w_map_hires"]["gate"](a)[0],
            "--w-map-fp needs `--map-hires on` AND a live --w-map-hires (every condition of the 10 cm map term): it "
            "reads that head's logits and that term's labelled windows"),
        "mask": None,
        "already": "map_precision.pin_args (needs the 10 cm head; refused under a freeze that does not train the map) "
                   "+ G-DVB `w_map_fp` (model._w_map_fp is the declared weight; absent at 0)",
    },
    "w_r9_prog": {
        "flag": "--w-r9-prog",
        "term": "refcv9 R9-PF progress L1 (teacher-forced decision profile vs the human's arc over the prior)",
        "gate": lambda a: (bool(getattr(a, "r9_progress_head", False))
                           and (bool(getattr(a, "r9_calib_stage", False)) or bool(getattr(a, "r9_prog_joint", False))),
                           "--w-r9-prog needs --r9-progress-head AND (--r9-calib-stage OR --r9-prog-joint) (no head => no `r9_profiles`)"),
        "mask": None,
        "already": "refcv9_progress.pin_args (head without stage refused; weight 0 with the head refused) + G-DVB",
    },
    "w_r9_regime": {
        "flag": "--w-r9-regime",
        "term": "refcv9 R9-PF decision CE (decel / cruise / accel, the MD/FD metric's GT definition)",
        "gate": lambda a: (bool(getattr(a, "r9_progress_head", False)) and bool(getattr(a, "r9_calib_stage", False)),
                           "--w-r9-regime needs --r9-progress-head AND --r9-calib-stage (no head => no "
                           "`r9_regime_logits`)"),
        "mask": None,
        "already": "refcv9_progress.pin_args (weight 0 refused under --r9-decision regime) + G-DVB",
    },
    "w_r8_v9_cons": {
        "flag": "--w-r8-v9-cons",
        "term": "refcv8 v9 CONSTRAINT vectors (MM ruling Q2): Huber on the GT-active action query, masked where the "
                "v9 row is PARTIAL / absent / undefined",
        # the heads exist iff --refcv8 and w > 0 (G-DVB `w_r8_v9_cons`); the targets come from the v9 release only
        "gate": lambda a: (bool(getattr(a, "refcv8", False)) and bool(getattr(a, "r8_v9_labels", None))
                           and bool(getattr(a, "tac_decoder_v6", False)),
                           "--w-r8-v9-cons needs --refcv8, --tac-decoder-v6 AND --r8-v9-labels (the targets are the v9 "
                           "release's constraint vectors)"),
        "mask": None,
        "already": "_pin_refcv8 (dead flag without --refcv8; no v9 release refused) + G-DVB `w_r8_v9_cons`",
    },
    "w_box_persp": {
        "flag": "--w-box-persp",
        "term": "refcv9 C4: B2 perspective 3D aux head (FCOS3D-style on s8 + s16) (TRAINING-ONLY; targets from the batch's own cuboids through the cylindrical model)",
        # the head exists iff --r9-box-persp-aux; the loss is called by the perception rig's loss AND (AUX-FULL) the full model's, so the
        # gate does not name the rig: --w-box3d > 0 builds the perception branch the head hangs on (persp3d_aux_flag.pin_args, the same list)
        "gate": lambda a: (
            bool(getattr(a, "r9_box_persp_aux", False))
            and float(getattr(a, "w_box3d", 0.0) or 0.0) > 0.0
            and str(getattr(a, "map_hires", "off") or "off") == "on"
            and bool(str(getattr(a, "join3d", "") or "")) and bool(str(getattr(a, "agent_join", "") or ""))
            and str(getattr(a, "agent_rig_camera", "off") or "off") == "extrinsics",
            "--w-box-persp needs --r9-box-persp-aux, --w-box3d > 0, --map-hires on, --join3d, --agent-join and "
            "--agent-rig-camera extrinsics"),
        "mask": None,
        "already": "persp3d_aux_flag.pin_args (orphan weight / weight 0 with the flag / both heads / every missing input refused) "
                   "+ G-DVB `w_box_persp`",
    },
    "w_box_bev2": {
        "flag": "--w-box-bev2",
        "term": "refcv9 C4: B2c parameter-matched second BEV head (B2's capacity control) (TRAINING-ONLY; targets from the batch's own cuboids through the cylindrical model)",
        # the head exists iff --r9-box-bev2-aux; the loss is called by the perception rig's loss AND (AUX-FULL) the full model's, so the
        # gate does not name the rig: --w-box3d > 0 builds the perception branch the head hangs on (persp3d_aux_flag.pin_args, the same list)
        "gate": lambda a: (
            bool(getattr(a, "r9_box_bev2_aux", False))
            and float(getattr(a, "w_box3d", 0.0) or 0.0) > 0.0
            and str(getattr(a, "map_hires", "off") or "off") == "on"
            and bool(str(getattr(a, "join3d", "") or "")) and bool(str(getattr(a, "agent_join", "") or ""))
            and str(getattr(a, "agent_rig_camera", "off") or "off") == "extrinsics",
            "--w-box-bev2 needs --r9-box-bev2-aux, --w-box3d > 0, --map-hires on, --join3d, --agent-join and "
            "--agent-rig-camera extrinsics"),
        "mask": None,
        "already": "persp3d_aux_flag.pin_args (orphan weight / weight 0 with the flag / both heads / every missing input refused) "
                   "+ G-DVB `w_box_bev2`",
    },
    "w_box_depth": {
        "flag": "--w-box-depth",
        "term": "refcv9 C3 (arm B1): the TRAINING-ONLY box-derived depth head's soft LID cross-entropy over object cells "
                "(s8 + s16; targets ray-cast from the batch's own cuboids through the cylindrical model)",
        # the head exists iff --r9-box-depth-aux; the loss is called by the perception rig's loss AND (AUX-FULL) the full model's, and the
        # targets need the s8 tap, the join3d cuboids and the clip's own camera (box_depth_aux_flag.pin_args, the same list). The head hangs
        # on the perception branch: the rig builds it as before; the full model builds it with --w-box3d > 0
        "gate": lambda a: (
            bool(getattr(a, "r9_box_depth_aux", False))
            and (bool(getattr(a, "r9_perc_rig", False)) or float(getattr(a, "w_box3d", 0.0) or 0.0) > 0.0)
            and str(getattr(a, "map_hires", "off") or "off") == "on"
            and bool(str(getattr(a, "join3d", "") or "")) and bool(str(getattr(a, "agent_join", "") or ""))
            and str(getattr(a, "agent_rig_camera", "off") or "off") == "extrinsics",
            "--w-box-depth needs --r9-box-depth-aux, (--r9-perc-rig or --w-box3d > 0), --map-hires on, --join3d, --agent-join and "
            "--agent-rig-camera extrinsics (the head, the perception branch it hangs on, and the ray-cast inputs)"),
        "mask": None,
        "already": "box_depth_aux_flag.pin_args (orphan weight / weight 0 with the flag / every missing input refused) + G-DVB "
                   "`w_box_depth` (model._w_box_depth is the declared weight)",
    },
    "w_r10_bev_sem": {
        "flag": "--w-r10-bev-sem",
        "term": "refcv10 R10-BEV: the BEV semantic head's cross-entropy on the pooled planner BEV (7 NAVSIM/TransFuser classes, training-only)",
        # the head exists iff --r10-bev-sem; it reads the pooled planner BEV (--bev-source map_hires_pool, which needs --map-hires on) and the batch's
        # `r10_bev_sem` labels (--r10-bev-labels); the loss is called by `compute_losses_v3` (the full model) only
        "gate": lambda a: (bool(getattr(a, "r10_bev_sem", False)) and str(getattr(a, "map_hires", "off") or "off") == "on"
                           and str(getattr(a, "bev_source", "") or "") == "map_hires_pool" and bool(getattr(a, "r10_bev_labels", None)),
                           "--w-r10-bev-sem needs --r10-bev-sem, --map-hires on, --bev-source map_hires_pool and --r10-bev-labels (the head, the pooled BEV it reads, "
                           "and the labels it trains on)"),
        "mask": None,
        "already": "refcv10_bevsem.pin_args (both directions: the switch with weight 0, or the weight / labels / md5 without the switch) + G-DVB "
                   "`w_r10_bev_sem` (model._w_r10_bev_sem is the declared weight)",
    },
    "w_r10_wps": {
        "flag": "--w-r10-wps",
        "term": "refcv10 P1 R10-WPS: waypoint scene supervision (drivable / agent-occupied-at-its-own-time / distance-to-agent) on the bev_wp samples, training-only",
        # the heads exist iff --r10-wps; they read the sampler's per-waypoint feature (--bev-coupling) and the batch's four r10_wps_* keys (--r10-wps-labels)
        "gate": lambda a: (bool(getattr(a, "r10_wps", False)) and bool(getattr(a, "bev_coupling", False)) and bool(getattr(a, "r10_wps_labels", None)),
                           "--w-r10-wps needs --r10-wps, --bev-coupling and --r10-wps-labels (the heads, the sampler whose feature they read, and the labels they train on)"),
        "mask": None,
        "already": "refcv10_wps.pin_args (both directions: the switch with weight 0, or the weight / labels / md5 without the switch) + G-DVB "
                   "`w_r10_wps` (model._w_r10_wps is the declared weight)",
    },
    "w_map_pv_aux": {
        "flag": "--w-map-pv-aux",
        "term": "refcv9 F1: the image-plane class CE on the FPN-fused map, target = the GT 10 cm raster re-projected through the lift's own ground-plane geometry",
        # the head exists iff --r9-map-pv-aux (which needs --r9-map-fpn, --r9-map-banded, --map-hires on); the loss rides `_map_hires_loss` (both rigs) and needs the
        # batch's map_fine and a live --w-map-hires (the labelled windows come from the 10 cm map term's own batch fields)
        "gate": lambda a: (
            bool(getattr(a, "r9_map_pv_aux", False)) and bool(getattr(a, "r9_map_fpn", False))
            and str(getattr(a, "map_hires", "off")) == "on" and float(getattr(a, "w_map_hires", 0.0) or 0.0) > 0.0
            and REFC_WEIGHT_GATES["w_map_hires"]["gate"](a)[0],
            "--w-map-pv-aux needs --r9-map-pv-aux, --r9-map-fpn, --map-hires on and a live --w-map-hires (the head, the fused map it reads and the 10 cm map term's "
            "labelled windows)"),
        "mask": None,
        "already": "map_f1_flag.pin_args (flag without weight / weight without flag / no FPN refused) + G-DVB `w_map_pv_aux` (model._w_map_pv_aux is the declared weight)",
    },
    "w_trunk_l2sp": {
        "flag": "--w-trunk-l2sp",
        "term": "FAM-1 FL2: the trunk L2-SP anchor, lambda * sum ||theta - theta_0||^2 over the trainable core.encoder parameters",
        # the term exists iff the weight is > 0 AND the ref is named (attach_anchor reads it); it is computed by compute_losses_v3 (the FULL model, not the perception rig)
        "gate": lambda a: (float(getattr(a, "w_trunk_l2sp", 0.0) or 0.0) > 0.0 and bool(getattr(a, "r9_trunk_l2sp_ref", None))
                           and not bool(getattr(a, "r9_perc_rig", False)),
                           "--w-trunk-l2sp needs --r9-trunk-l2sp-ref (theta_0) and the full model (the perception rig has no L2-SP term)"),
        "mask": None,
        "already": "fam1_levers.pin_args (weight without ref / ref without weight / the rig refused) + G-DVB `w_trunk_l2sp`, `r9_trunk_l2sp_ref` + fam1_levers.anchor_check in train()",
    },
}


def refc_weight_specs(args) -> list[_ew.TermSpec]:
    """Every weight-like flag: declared -> gate -> effective."""
    specs: list[_ew.TermSpec] = []
    for dest, g in REFC_WEIGHT_GATES.items():
        w = float(getattr(args, dest, 0.0) or 0.0)
        met, why = g["gate"](args)
        specs.append(_ew.TermSpec(
            term=g["term"], flag=g["flag"], dest=dest,
            # ⛔ every refc weight defaults to 0.0 ON PURPOSE, so that adding a
            # seam to the code cannot change a run that does not ask for it.
            declared=0.0, requested=w, effective=w, layer=None,
            needs=(met, why), mask=g["mask"]))
    return specs


def effective_weight_rows_v3(args) -> tuple[list[_ew.WeightRow], str]:
    explicit = _ew.explicit_dests(getattr(args, "_ew_parser", None),
                                 getattr(args, "_ew_argv", None))
    src = _ew.SRC_ARGV if explicit is not None else _ew.SRC_UNAVAILABLE
    return _ew.classify_all(refc_weight_specs(args), explicit), src


def _pin_r10(args) -> None:
    """refcv10 R10-SCR: the lever's own refusals, BOTH directions (the `tac_goal_tok_head` / `--w-tac-goal` default-0.0 class)."""
    on = bool(getattr(args, "online_pdm_scorer", False))
    w = float(getattr(args, "w_r10_scorer", 0.0) or 0.0)
    if on and w <= 0.0:
        raise SystemExit("[r10] --online-pdm-scorer with --w-r10-scorer <= 0: the heads would be built and never trained (an eval pick "
                         "from random heads). Name a positive weight in the argv.")
    if (not on) and w > 0.0:
        raise SystemExit("[r10] --w-r10-scorer > 0 without --online-pdm-scorer: the weight reaches nothing")
    if not on:
        return
    if not bool(getattr(args, "refcv8", False)):
        raise SystemExit("[r10] --online-pdm-scorer needs --refcv8 (the heads read the emitting pass's per-candidate query)")
    if not getattr(args, "v2_cache", None):
        raise SystemExit("[r10] --online-pdm-scorer needs --v2-cache with --nt-token-table (the labels are NAVSIM tokens)")
    if not getattr(args, "nt_token_table", None):
        raise SystemExit("[r10] --online-pdm-scorer needs --nt-token-table: it is the clip -> (token, log) map the labeller resolves")
    be = str(getattr(args, "r10_label_backend", "pdm"))
    if be == "pdm" and not getattr(args, "r10_metric_cache", None):
        raise SystemExit("[r10] --r10-label-backend pdm needs --r10-metric-cache (the NAVSIM v1.1 metric cache of every train token)")


def _r10_setup(model, args, cfg) -> None:
    """Attach the labeller object and the weight to the model (read by compute_losses_v3). Reads NO file, so it runs before the launch gate's
    capture point (the gate's G-DVB/G-EVAL FAILED at b2f076ce with the heads/labeller built after the DataLoader). OFF: no attribute exists."""
    if not cfg.enabled:
        return
    from tanitad.refs import refcv10_labeller as _r10l
    model._r10_labeller = _r10l.OnlineLabeller(
        backend=cfg.backend, workers=int(getattr(args, "r10_label_workers", 8)), code_dir=str(getattr(args, "r10_pdm_code_dir", "") or ""),
        timeout_s=float(getattr(args, "r10_label_timeout", 900.0)), python=getattr(args, "r10_label_python", None), n_cand=0)
    model._w_r10 = float(args.w_r10_scorer)


def _r10_attach_resolver(model, args, cfg) -> None:
    """Attach the clip -> (token, metric-cache path) resolver (reads the v2 clip table, the token table and the metric-cache index: data, so it
    stays after the data source). OFF: nothing."""
    if not cfg.enabled:
        return
    import glob as _glob
    import os                                                  # the module imports no `os` at top level (test_no_unresolved_globals found the NameError)
    from tanitad.train import nt_guard as _ntg
    sid2clip, _n = _clip_table_for_caches(args.v2_cache)
    table = _ntg.load_token_table(args.nt_token_table)          # {clip_id: {token, log_name, ...}}
    index = {}
    if cfg.backend == "pdm":
        for pth in _glob.glob(os.path.join(str(args.r10_metric_cache), "**", "metric_cache.pkl"), recursive=True):
            index[os.path.basename(os.path.dirname(pth))] = pth
        if not index:
            raise SystemExit(f"[r10] --r10-metric-cache {args.r10_metric_cache!r} holds no metric_cache.pkl")
    cache: dict[int, dict] = {}

    def resolver(sid: int) -> dict:
        m = cache.get(sid)
        if m is None:
            cid = sid2clip.get(int(sid))
            if cid is None or cid not in table:
                raise SystemExit(f"[r10] episode {sid}: no clip / token in the v2 manifest + --nt-token-table (unknown provenance)")
            row = table[cid]
            tok = str(row["token"])
            path = index.get(tok) if cfg.backend == "pdm" else None
            m = cache[sid] = {"log_name": str(row["log_name"]), "token": tok, "path": path}
        return m

    model._r10_resolver = resolver


def check_effective_weights(args) -> None:
    """⛔ REFUSE, AT START, a weight whose loss term can never be reached.

    ⚠ Called from BOTH :func:`preflight` and :func:`train`, which is this
    file's established idiom (`_check_nav_from_v7_args`, `_check_goal_point_args`
    and `_read_anchor_artifact` are all double-called) and NOT belt-and-braces:
    ``main`` runs ``preflight`` only under ``--preflight`` and otherwise goes
    straight to ``train``, so a guard called from ``preflight`` alone is wired
    into ONE launch path of two. Pinned by
    ``tests/test_v6_effective_weights.py::test_refc_guard_is_on_the_real_path``.
    """
    rows, _src = effective_weight_rows_v3(args)
    problems = _ew.refusals(rows, where="this arm")
    if problems:
        # ⚠ ASCII: a SystemExit message is written to stderr, and non-ASCII
        # is fatal on the cp1252 dev box -- a guard that crashes on its own
        # refusal text has refused nothing legible.
        raise SystemExit("[v3] REFUSED (effective-weight audit): "
                         + " | ".join(problems))


def effective_weights_stamp_v3(args, *, echo: bool = False) -> dict:
    """The ``config.json`` block; ``echo`` prints the table at launch."""
    rows, src = effective_weight_rows_v3(args)
    if echo:
        warn = _ew.unknown_explicitness_warning(rows)
        if warn:
            print(f"[v3] WARNING: {warn}", flush=True)
        print(_ew.render_table(rows, where="this arm", tag="v3"), flush=True)
    return _ew.stamp(rows, where="this arm", explicit_source=src)


def _check_goal_point_args(args) -> None:
    """⭐⭐ E15 (GP-2): refuse AT START a goal-point launch that would train,
    converge, and mean nothing.

    Four refusals, each naming the arm it would have manufactured:

    * ``--goal-point-geo-prior`` without ``--goal-point-inject`` — the S7 gate
      would be built with nothing to feed it (the head that predicts the point
      lives behind ``--goal-point-inject``), the ``r_terms`` entry would be
      skipped on every forward, and the arm would report **"the geometric goal
      prior is inert"** while never having had a goal. Same class as
      ``--agents head --w-agent 0``.
    * ``--goal-point-inject`` with ``--goal-point-w <= 0`` — a head that is
      built, stamped, and **supervised by nothing**. Its prediction would be
      whatever the zero-init projections drift to, and the pre-registered HEAD
      GATE (PREREG §5: RMS lateral <= 1.0 m, RMS range <= 2.0 m) would fail for
      a reason that is not about the goal form. A failure that is not about the
      lever is worse than no run.
    * ``--goal-point-t`` at or inside the scored horizon — this is the LEAK
      GUARD, and it is enforced STRUCTURALLY in
      ``GoalPointConfig.__post_init__``, which RAISES. It is re-checked here
      only so the message names the flag instead of surfacing as a dataclass
      traceback 400 lines later; the refusal itself is the constructor's.
    * ``--goal-point-w > 0`` without ``--goal-point-inject`` — a stamped weight
      whose loss term is silently skipped (the ``w_agent`` defect verbatim).

    ``getattr`` throughout: test rigs build partial Namespaces.
    """
    inject = bool(getattr(args, "goal_point_inject", False))
    geo = bool(getattr(args, "goal_point_geo_prior", False))
    w = float(getattr(args, "goal_point_w", GOAL_POINT_WEIGHT_DEFAULT))
    if geo and not inject:
        raise SystemExit(
            "[v3] ⛔ --goal-point-geo-prior needs --goal-point-inject: the S7 "
            "ranking term is fed by the E15 head's own prediction. Without "
            "the head the gate is built, the term is never appended, and the "
            "run would report the geometric seam as inert while it was never "
            "wired.")
    if w > 0.0 and not inject:
        raise SystemExit(
            f"[v3] ⛔ --goal-point-w {w} without --goal-point-inject: the "
            f"weight would be STAMPED in config.json while the loss term is "
            f"silently skipped, which is the `w_agent` defect verbatim.")
    if not inject:
        return
    if w <= 0.0:
        raise SystemExit(
            "[v3] ⛔ --goal-point-inject with --goal-point-w 0: this builds "
            "the E15 head, stamps the edge, and SUPERVISES IT WITH NOTHING. "
            "The head gate (PREREG §5: <= 1.0 m lateral / <= 2.0 m range RMS) "
            "would then fail for a reason that is not about the goal FORM, "
            "and PREREG §5 says a head-gate failure is NOT evidence about the "
            "form. Pass --goal-point-w 1.0 (the pre-registered value).")
    # The leak guard, surfaced with the flag's name on it. The REFUSAL lives in
    # GoalPointConfig.__post_init__ — this raises the same way, earlier.
    t_goal = float(getattr(args, "goal_point_t", 4.0))
    t_pred = float(gpm.GoalPointConfig().t_pred_s)
    if t_goal <= t_pred:
        raise SystemExit(
            f"[v3] ⛔⛔ --goal-point-t {t_goal} is at or inside the scored "
            f"horizon ({t_pred} s). A goal point inside the horizon IS THE "
            f"ANSWER, not a route signal. Refused here and refused again by "
            f"GoalPointConfig, so no arm that leaks the scored horizon can be "
            f"built at all.")
    try:
        gpm.goal_slot_index(t_goal, v3.V3_HORIZONS)
    except ValueError as e:
        raise SystemExit(
            f"[v3] ⛔ --goal-point-t {t_goal}: {e}. The goal and the anchor "
            f"must be compared AT THE SAME TIME; an approximate slot compares "
            f"two different horizons and still trains.") from e


def smoke_seed_windows(ds, k: int) -> list:
    """The first ``k`` window indices (dataset order) whose NOW frame is a LISTED ego-footprint frame of the train
    reader's ``--join-defect-masks`` -- the frames whose rows the VIS-1 re-key must handle."""
    dm = getattr(getattr(ds, "agent_join", None), "defect_masks", None)
    s12 = getattr(ds, "_vis1_sha12", None) or {}
    if dm is None or not s12 or getattr(ds, "vis1_sidecar", None) is None:
        raise SystemExit("[v3] --smoke-seed-ego-frames needs --join-defect-masks AND --vis1-sidecar (nothing to seed)")
    ego = getattr(dm, "ego_frames", {}) or {}
    out = []
    for i, (e_i, t) in enumerate(ds.index):
        eid = int(ds.episodes[e_i].episode_id)
        fr = ego.get(s12.get(eid))
        if fr and int(t + ds.window - 1) in fr:
            out.append(i)
            if len(out) >= int(k):
                break
    if not out:
        raise SystemExit("[v3] --smoke-seed-ego-frames: no window of this split has a listed ego frame at NOW")
    return out


def smoke_seed_batch(ds, dl, k: int) -> dict:
    """The seeded FIRST batch, collated by the train loader's own collate_fn, in this process."""
    idx = smoke_seed_windows(ds, k)
    return dl.collate_fn([ds[i] for i in idx])


def vis1_rows_by_track(sidecar, sha12: str, f: int, track_ids) -> "_np.ndarray":
    """The ORIGINAL join row of every dataset row of ONE frame, recovered by TRACK ID from the VIS-1 sidecar.

    Needed only where a read-time mask REMOVED rows (refcv8 WP-C I3's ego-footprint strip): the sidecar is keyed by
    the join's row positions, which the strip shifts. A row whose track the sidecar does not hold gets a unique
    NEGATIVE index (-1 - j), which matches no stored row -- so an in-scope labelled row that really is absent is still
    REFUSED by ``vis1_block_for_rows``, exactly as before. Nothing is guessed: the track and the float32 centre are
    re-checked there."""
    tids = list(track_ids)
    out = _np.array([-1 - j for j in range(len(tids))], dtype=_np.int64)
    sl = sidecar.frame(str(sha12), int(f))
    if sl is None:
        return out
    lo, hi = sl
    a = sidecar.a
    t2r = {}
    for t, r in zip(a["track"][lo:hi].tolist(), a["row"][lo:hi].tolist()):
        if int(t) in t2r:
            raise SystemExit(f"[v3] ⛔ VIS-1: track {int(t)} twice in one sidecar frame -- the re-key is ambiguous")
        t2r[int(t)] = int(r)
    for j, t in enumerate(tids):
        st = str(t)
        if st.isdigit() and int(st) in t2r:
            out[j] = t2r[int(st)]
    return out


class V3Dataset(RouteV21Dataset):
    #: ⭐ refcv8 X4 (D1 F2): the v7 negative policy of THIS split, snapshotted right after its labels load
    #: (`r8train.V7PolicyScope`) and applied around every target computation -- so a worker computes the train
    #: targets under the TRAIN policy whatever was loaded last. None = the legacy (module-state) behaviour.
    _v7_scope = None
    #: ⭐ refcv8 WP-B: the v9 per-frame join (`r8train.R8LabelJoin`), keyed (sid, k = t + w - 1 + raw offset).
    r8_join = None
    #: feed the v9 per-frame announced nav token as `nav_cmd` (R8-2), instead of the per-clip v7 token
    r8_nav_from_v9 = False
    #: the v9 release SUPERVISES lat / lon (partial labels) and the 22 goals instead of v7.2 (set by enable_r8_v9)
    r8_v9_targets = False
    #: refcv8 X3: the past-only speed source ("n2" / "n3") that feeds `v_max_ms` from the v9 join (enable_r8_speed)
    r8_speed_mode = None
    #: refcv8 Q2: emit the v9 CONSTRAINT vectors (`r8_v9_lat_c` / `r8_v9_lon_c` / `r8_v9_speed`) from the join
    r8_v9_cons = False
    #: clip-stable-id -> V7Label, or None for the kin3 path. Set by the trainer
    #: rather than passed through the ctor, because the base class owns the
    #: signature and widening it would touch every RouteV21 consumer.
    v7_by_sid: dict | None = None
    v7_dt: float = 0.1
    #: --w-tac-goal (D-TACGOAL-TRAINER-SEAM-OPEN): when True every item carries
    #: ``tac_goal_y``/``tac_goal_w`` ``[22]`` from
    #: :func:`v7_labels.tactical_goal_targets`. ⛔ Default False keeps the batch
    #: BYTE-IDENTICAL for a recipe that does not ask for the term -- the same
    #: discipline as ``nav_from_v7`` above, and the reason the OFF path can be
    #: proven bit-identical to the pre-wiring trainer at a fixed seed.
    tac_goal_targets: bool = False
    #: ⭐ refcv6 §2b: emit ``pose_hist``, the OBSERVED window's ego track.
    #: ⛔ Default False keeps the item's KEY SET byte-identical to the base
    #: contract — pinned by ``test_refc_v3_u8_batches.py``, which compares the
    #: emitted keys against ``_contract.py``'s. The gate is per-DATASET (set
    #: once at construction), never per-ROW: a key that appeared on only some
    #: rows would make the loss-time refusal fire at random instead of at
    #: launch, which is the ``nav_args`` lesson.
    ego_history: bool = False
    #: ⭐ refcv8 X10 (PI data audit D3): the POSE-TO-IMAGE timing correction, ``tanitad/data/pose_sync.py``.
    #: ``None`` = OFF, the DEFAULT: ``__getitem__`` is then byte-for-byte the pre-X10 path (no new key, no new
    #: branch taken). Set by :meth:`enable_pose_sync` from ``--pose-sync-sidecar``. It re-samples the WINDOW's ego
    #: state at the NOW image's capture instant and touches ONLY the fields listed in :meth:`_pose_sync_apply`.
    #: ⛔ It does not move a row index, the label clock, or any ``(sid, k)`` join.
    pose_sync = None
    #: sids the sidecar did not cover (counted at enable time, capped there); they are read UNSHIFTED.
    pose_sync_uncovered_sids: frozenset = frozenset()
    #: ⭐ refcv7 (PI 2026-09-19): emit the GT agent boxes at each of the 8 V3
    #: waypoint slots, in the window's t0 ego frame, for the scorer's NC/TTC
    #: ORACLE. LABEL-ONLY (future agents). ⛔ Default False keeps the item's
    #: KEY SET byte-identical (`test_refc_v3_u8_batches.py`); per-DATASET gate.
    r7_agent_future: bool = False
    #: ⛔ NOT a literal in the loss. The negative policy is a property of THE
    #: LOADED SPLIT (`v7_labels.tactical_goal_targets.__doc__`: 3,574 of 4,572
    #: clips were never ASKED the traffic-light question, so their absence is
    #: NOT-PROBED rather than negative). Surfaced as ``--tac-goal-negatives``
    #: so the cheap arm is comparable rather than hidden.
    tac_goal_negatives: str = "measured"
    #: ⭐ PI 2026-09-16. ``None`` = the provenance policy above. Set only from
    #: ``--cot-negative-sidecar``, and the two must agree: the loader refuses a
    #: sidecar without the policy and the policy without a sidecar, so this
    #: field can never be a permission the loss quietly ignored.
    cot_negative_sidecar = None
    #: --nav-from-v7 (E-ARCH-NAVSRC-1): when True, ``nav_cmd``/``nav_valid``
    #: are OVERRIDDEN per window from the clip's v7.2 ``nav_command`` token
    #: (see :meth:`enable_nav_from_v7`). ⛔ Default False keeps the v1
    #: derivation (``refb_labels.nav_command`` via ``FailLoudWindowDataset``)
    #: byte-identical — the live run resumes through this class.
    nav_from_v7: bool = False
    v7_manifest = None
    _nav_by_sid: dict | None = None
    nav_from_v7_stats: dict | None = None
    #: --nav-args (D-GSTR-1 P3): the nav token's CONTINUOUS ARGS, which this
    #: loader has never read. ``_nav_args_by_sid[sid] = (distance_m, time_s,
    #: valid)`` in RAW UNITS (metres, seconds); ``nav_arg_stats`` is the
    #: FIT-SPLIT normaliser and MUST be handed to the eval dataset from the
    #: TRAIN one — fitting it on the scored split is the 2026-08-22 ridge
    #: failure in a new costume.
    nav_args_enabled: bool = False
    _nav_args_by_sid: dict | None = None
    nav_arg_stats = None
    nav_args_report: dict | None = None
    #: --max-speed-input (E16): the map/nav posted-limit ceiling.
    #: ``_max_speed_by_sid[sid] = (v_max_ms, valid)`` in the RAW SHIPPED
    #: value's units (m/s). ⛔ RAW, NOT PRE-QUANTIZED -- see
    #: :meth:`enable_max_speed`. Default False keeps every banked arm's
    #: recipe byte-identical.
    max_speed_enabled: bool = False
    _max_speed_by_sid: dict | None = None
    max_speed_report: dict | None = None
    #: ``obstacle.offline`` agent join (refcv5 WP-6 / ``E-AGT-HEAD``), set by
    #: :meth:`enable_agent_join`. While it is None the batch carries NO
    #: ``agent_box`` and ``--w-agent > 0`` REFUSES in ``compute_losses_v3`` --
    #: which is the guard that caught an arm training no detector at all.
    agent_join = None
    #: ``n_pad`` for the padded target block. 0 = the reader's own MEASURED
    #: ``max_agents_per_frame``, so nothing is truncated before ``match_slots``
    #: applies its own counted nearest-N policy. Fixing it here instead would
    #: hide drops the loss is supposed to report.
    agent_pad: int = 0
    agent_join_stats: dict | None = None
    #: WP-D. ``PolarBEVSpec | None`` -- while it is None the batch carries NO
    #: ``bev_occ``/``bev_mask`` and ``--w-bev-aux > 0`` REFUSES at loss time,
    #: for exactly the reason the ``agent_join`` guard above exists.
    bev_spec = None
    bev_occlusion: str = "mask"
    #: ⭐⭐ refcv6 §2/§6 -- THE SAM3 MAP GT, set by :meth:`enable_map_gt`.
    #: While it is None the batch carries NO ``map_frac``/``map_seen`` and
    #: ``--w-map > 0`` REFUSES at loss time, for exactly the reason the
    #: ``agent_join`` guard above exists. ``map_clip_of_ep`` is the
    #: ``stable_episode_id -> clip_id`` table: ``LazyV2Episode`` carries only
    #: the id, and :class:`MapGTStore` resolves files by clip id / sha12.
    map_store = None
    map_clip_of_ep: dict | None = None
    #: The cache's OWN ``n_stack``, read from the v2 manifest. ⛔ NOT a
    #: literal 3: ``semantic_map_gt.raw_frame_index`` adds ``n_stack - 1`` to
    #: convert a stacked-row index into the RAW v2ep frame the labels are
    #: indexed by, and a wrong value shifts EVERY window's map by that many
    #: frames -- 1.7 m at 30 km/h, inside the tolerance of nothing and visible
    #: in no metric (``perception_targets.assert_frame_alignment.__doc__``).
    map_n_stack: int = 0
    map_stats: dict | None = None
    #: ⭐ refcv7 NEW-2 -- the 10 cm codes (``semantic_map_gt_fine.FineMapGTStore``),
    #: set by :meth:`enable_map_hires`. While it is None the batch carries NO
    #: ``map_fine`` and ``--map-hires on`` REFUSES at loss time.
    map_fine_store = None
    map_fine_stats: dict | None = None
    #: ``agent_cuboid_gt.AgentJoin3D | None`` (refcv6 §6), set by
    #: :meth:`enable_join3d`. It WIDENS the 2-D agent block with ``cz``/``h``
    #: and a MASK; with it None the mask is all-False and ``box3d_set_loss``
    #: reports ``n["z"] == 0`` rather than training on zeros.
    join3d = None
    join3d_stats: dict | None = None
    #: ⭐⭐ refcv7 A9 R3 -- the VIS-1 sidecar (`tanitad.data.vis1.VIS1Sidecar`), set by
    #: :meth:`enable_vis1`. While it is None the batch carries NO `agent_vis_*` and a
    #: `--slot-vis1` loss REFUSES (`_vis1_batch_block`).
    vis1_sidecar = None
    vis1_stats: dict | None = None
    _vis1_sha12: dict | None = None

    """RouteV21Dataset + clamped/masked 6 s future + E4.1 tactical goals.

    ``max_horizon`` MUST stay at the caller's 20: enumeration parity. The
    extended future is fetched here per item from the episode's own poses."""

    def enable_nav_from_v7(self, manifest) -> dict:
        """Switch THIS dataset's ``nav_cmd`` INPUT to the clip's v7.2 token.

        Per-clip constant (the release's ``t0_constant`` semantics — token
        and args are window-independent, ``v7_labels.NavEmitter``), resolved
        once here so ``__getitem__`` is a lookup. Requires the v7.2 join
        (``v7_by_sid``) and the loaded labels' ``LabelManifest`` carrying
        ``allow_oracle_nav=True``: ``v7_labels.oracle_nav`` is the ONLY route
        to the token and it checks the MANIFEST, so the permission and the
        run's recorded config cannot disagree. Returns the per-clip stats
        that go into config.json — the token distribution over THIS
        dataset's clips and the count of clips without a record.
        """
        if self.v7_by_sid is None:
            raise ValueError(
                "[v3] --nav-from-v7 needs the v7.2 join (v7_by_sid is None) — "
                "the trainer sets it from --v7-labels / --eval-labels first")
        if not getattr(manifest, "allow_oracle_nav", False):
            raise v7l.OracleNavRefused(
                "[v3] --nav-from-v7 reads an ORACLE nav (provenance ego-future) "
                "— load_v7_labels(..., allow_oracle_nav=True) is required so "
                "the manifest carries the stamp")
        assert_nav_token_alignment()
        nav_by_sid: dict[int, int] = {}
        args_by_sid: dict[int, tuple] = {}
        for sid, lab in self.v7_by_sid.items():
            nav = v7l.oracle_nav(lab, manifest) or {}      # ⭐ the gate
            tok = nav.get("token")
            if tok not in NAV_TOKEN_TO_LEGACY:
                raise ValueError(
                    f"[v3] ⛔ clip {lab.clip_id!r}: nav token {tok!r} has no "
                    f"legacy mapping (known: {sorted(NAV_TOKEN_TO_LEGACY)}) — "
                    f"vocabulary drift is a different experiment, refused")
            nav_by_sid[sid] = refb.NAV_COMMANDS.index(NAV_TOKEN_TO_LEGACY[tok])
            # ⭐ D-GSTR-1 P3 — THE ARGS, WHICH THIS LINE USED TO THROW AWAY.
            # ⛔ VALIDITY IS READ FROM THE KEY'S PRESENCE, NEVER FROM THE
            # VALUE. `NavEmitter._args_for_window` defaults a missing slot to
            # 0.0, so `distance_m == 0.0` is AMBIGUOUS: it is either "the turn
            # is 0 m away" or "there is no turn". MEASURED: `NAV_FOLLOW_ROAD`
            # carries `args: {}` on 2,897/2,897 train and 96/96 eval records,
            # and 69.97 % of train records present distance 0.0 to a consumer.
            # Presence of the KEY is the only signal that separates the two.
            _a = nav.get("args") or {}
            _ok = ("distance_m" in _a) and ("time_s" in _a)
            args_by_sid[sid] = (float(_a.get("distance_m", 0.0)),
                                float(_a.get("time_s", 0.0)),
                                1.0 if _ok else 0.0)
        counts = {name: 0 for name in NAV_TOKEN_TO_LEGACY.values()}
        missing = 0
        for ep in self.episodes:
            idx = nav_by_sid.get(int(ep.episode_id))
            if idx is None:
                missing += 1
            else:
                counts[refb.NAV_COMMANDS[idx]] += 1
        n = len(self.episodes)
        if n and missing == n:
            raise ValueError(
                f"[v3] ⛔ --nav-from-v7 joined ZERO of {n} clips — wrong label "
                f"blob for this corpus (md5={manifest.md5})")
        self._nav_by_sid = nav_by_sid
        self._nav_args_by_sid = args_by_sid
        self.v7_manifest = manifest
        self.nav_from_v7 = True
        self.nav_from_v7_stats = {
            "n_clips": n, **counts, "missing": missing,
            "derivation": NAV_FROM_V7_DERIVATION,
            "unlabeled_default": "nav_cmd=0 ('follow') + nav_valid=False "
                                 "(refav1_loader convention)",
            "label_md5": manifest.md5,
            "allow_oracle_nav": bool(manifest.allow_oracle_nav)}
        # ASCII-only by design: this prints at dataset init.
        print(f"[v3] nav_from_v7: follow {counts['follow']} / left "
              f"{counts['left']} / right {counts['right']}, missing {missing} "
              f"(of {n} clips; md5={manifest.md5})", flush=True)
        return self.nav_from_v7_stats

    # ---- ⭐⭐ E16: the MAX-SPEED ceiling ---------------------------------

    def enable_max_speed(self, manifest, mode: str = msi.DEFAULT_MODE
                         ) -> dict:
        """Turn the map/nav posted-limit ceiling ON for this dataset.

        ⛔⛔ THE VALUE THIS SHIPS IS THE RECORD'S OWN ``v_max_ms``, RAW, AND
        THE LADDER IS APPLIED EXACTLY ONCE -- inside
        ``max_speed_input.encode_block``, on the model side, under the
        arm's ``mode``. Quantizing here as well is not a harmless
        belt-and-braces: the record's ``v_max_bucket_ms`` is rounded to
        4 dp (13.8889) while the ladder's 50 km/h step is 13.888888..., so
        the shipped bucket is strictly GREATER than the step it names and
        snaps UP to the next one. MEASURED on the v8 train blob: feeding
        the shipped bucket back through the ladder moves **2,631 of 4,572
        clips (57.5 %) one step up** (50->70 on 1,593, 20->30 on 809,
        100->120 on 229). That is the same mechanism that manufactured
        2,203 phantom violations from a re-derived ``v_hi``: a rounding
        difference in the third decimal, read as a different quantity.

        ⛔ UNITS ARE REQUIRED, NEVER ASSUMED. ``read_max_speed_field``
        raises on a payload that declares none; that raise is re-raised
        here as a ``SystemExit`` NAMING THE FIELD and the clip, because
        m/s vs km/h vs mph is a 1.61x spread and this programme published
        a 396 g anchor table from exactly this error.

        ⭐ THE CONTENT ASSERTION. The module's pinned ladder and the
        record's own ``bucket_steps_kmh`` must agree, and the module's
        snap of the shipped ``v_max_ms`` must reproduce the record's
        ``v_max_bucket_kmh`` on EVERY clip. MEASURED 2026-09-06: 4,572/4,572
        train and 147/147 eval, 0 mismatches. A disagreement means the
        DataFlyWheel re-pinned the ladder under us, and the run REFUSES
        rather than training on two different quantizations at once.

        Returns the census that goes into ``config.json``.
        """
        if mode not in msi.MODES:
            raise SystemExit(f"[v3] ⛔ --max-speed-mode must be one of "
                             f"{msi.MODES}, got {mode!r}")
        if self.v7_by_sid is None:
            raise SystemExit(
                "[v3] ⛔ --max-speed-input needs the label join "
                "(v7_by_sid is None) — the trainer sets it from "
                "--v7-labels / --eval-labels first")
        by_sid: dict[int, tuple] = {}
        n_rec = n_block = n_over = 0
        for sid, lab in self.v7_by_sid.items():
            n_rec += 1
            smi = v7l.oracle_max_speed(lab, manifest)   # ⭐ the oracle gate
            if not smi:
                by_sid[sid] = (0.0, 0.0)
                continue
            n_block += 1
            # ⛔ THE LADDER THE RECORD SHIPPED MUST BE THE LADDER WE PIN.
            steps = tuple(smi.get("bucket_steps_kmh") or ())
            if steps and steps != msi.POSTED_LIMIT_STEPS_KMH:
                raise SystemExit(
                    f"[v3] ⛔ clip {lab.clip_id!r}: the record's "
                    f"`speed_max_input.bucket_steps_kmh` is {list(steps)} "
                    f"but this build pins "
                    f"{list(msi.POSTED_LIMIT_STEPS_KMH)}. Two ladders is "
                    f"two experiments; refusing rather than quantizing "
                    f"the corpus two different ways.")
            try:
                got = msi.read_max_speed_field(smi, mode="quantized")
            except msi.MaxSpeedUnitsError as exc:
                raise SystemExit(
                    f"[v3] ⛔ --max-speed-input: clip {lab.clip_id!r}'s "
                    f"`speed_max_input` block carries a max speed and its "
                    f"UNITS cannot be established. Refusing to guess — m/s "
                    f"vs km/h vs mph is a 1.61x spread. {exc}") from None
            if not got["valid"]:
                by_sid[sid] = (0.0, 0.0)
                continue
            # ⭐ THE CONTENT ASSERTION, against the SHIPPED bucket.
            want = smi.get("v_max_bucket_kmh")
            if want is not None:
                have = round(float(got["quantized_ms"]) * 3.6)
                if have != int(want):
                    raise SystemExit(
                        f"[v3] ⛔ clip {lab.clip_id!r}: this build snaps "
                        f"v_max_ms={smi.get('v_max_ms')} to {have} km/h but "
                        f"the record shipped {int(want)} km/h. The channel "
                        f"is scored against the SHIPPED value; a "
                        f"disagreement is a re-derivation, which is what "
                        f"manufactured 2,203 phantom violations.")
            n_over += int(bool(got["over_ceiling"]))
            # ⛔ RAW m/s, in the record's declared units. The mode lives on
            # the MODEL (`cfg.max_speed_cfg.mode`); see the docstring.
            by_sid[sid] = (float(got["raw_ms"]), 1.0)
        n_win = n_win_valid = 0
        for (e_i, _t) in self.index:
            v = by_sid.get(int(self.episodes[e_i].episode_id))
            n_win += 1
            if v is not None and v[1] > 0.5:
                n_win_valid += 1
        if n_win and n_win_valid == 0:
            raise SystemExit(
                f"[v3] ⛔ --max-speed-input: NOT ONE of this split's "
                f"{n_win} windows receives a `speed_max_input` value. The "
                f"field is a v8 addition — the v7.2 release carries it on "
                f"0/4,572 records — so this is almost certainly a v7.2 "
                f"label blob (md5={manifest.md5}). The channel would be a "
                f"constant invalid pad and the arm would measure it as "
                f"noise. Refusing rather than feeding nothing.")
        self._max_speed_by_sid = by_sid
        self.max_speed_enabled = True
        self.max_speed_report = {
            **msi.artifact_meta(mode),
            "label_md5": manifest.md5,
            "allow_oracle_nav": bool(manifest.allow_oracle_nav),
            "quantized_by": "tanitad.refs.max_speed_input.encode_block "
                            "(model side, ONCE); the loader ships the RAW "
                            "shipped v_max_ms",
            "bucket_cross_check": "module snap == record v_max_bucket_kmh "
                                  "on every clip (refused otherwise)",
            "n_clips": n_rec, "n_clips_with_block": n_block,
            "n_clips_over_ceiling": n_over,
            "n_windows": n_win, "n_windows_with_ceiling": n_win_valid,
            #: ⭐ THE NUMBER THAT DECIDES THE CLAIM. Quote this before
            #: saying the channel carries information.
            "window_ceiling_frac": round(n_win_valid / max(n_win, 1), 4),
        }
        print(f"[v3] max_speed_input ({mode}): {n_block}/{n_rec} clips "
              f"carry a ceiling, {n_win_valid}/{n_win} windows fed, "
              f"{n_over} over the 130 km/h top step (md5={manifest.md5})",
              flush=True)
        return self.max_speed_report

    # ---- ⭐⭐ refcv6 §5: the PI's FOUR-VALUE set-speed, from the SIDECAR --

    def enable_max_speed_v6(self, sidecar_path: str, manifest=None) -> dict:
        """Turn the 4-way one-hot set-speed ON for this dataset.

        ⛔⛔ A DIFFERENT SOURCE FIELD FROM :meth:`enable_max_speed`, and that
        is the whole reason it is a second method. E16 reads the v8
        ``speed_max_input`` block (a POSTED LIMIT, 8-step ladder
        {20,30,50,70,80,100,120,130}); this reads
        ``g_tac.goals.SPEED_BAND.v_hi_ms`` (the ego's own realised maximum over
        ``[t0+2 s, +6 s]``, 4-step ladder {30,50,100,120}). Same-looking
        quantity, different provenance, different ladder — and
        ``RefCV3Model.__init__`` refuses the pair precisely so an arm cannot
        feed both and become non-attributable.

        ⛔ IT SHIPS THE RAW ``v_hi_ms`` AND THE LADDER IS APPLIED ONCE, on the
        model side, in ``MaxSpeedOneHotEncoder`` — the E16 rule, whose own
        docstring records the 2,631-of-4,572 (57.5 %) step shift that
        double-quantizing produced.

        ⛔ THE WINDOW COVERAGE IS THE NUMBER THAT DECIDES WHETHER THE CHANNEL
        CARRIES ANYTHING, so a split where NO window is fed REFUSES here
        rather than training a constant all-zero pad and reporting it as a
        measured channel.
        """
        by_sid, report = v6ms.read_speed_max_sidecar_v6(
            str(sidecar_path),
            label_md5=(getattr(manifest, "md5", None) if manifest else None))
        n_win = n_win_valid = 0
        for (e_i, _t) in self.index:
            v = by_sid.get(int(self.episodes[e_i].episode_id))
            n_win += 1
            if v is not None and v[1] > 0.5:
                n_win_valid += 1
        if n_win and n_win_valid == 0:
            raise SystemExit(
                f"[v3] ⛔ --max-speed-input-v6: NOT ONE of this split's "
                f"{n_win} windows joins to a sidecar row with a ceiling. The "
                f"sidecar has {report['n_valid']} valid rows, so this is a "
                f"JOIN failure, not an empty sidecar — most likely a sidecar "
                f"built over a different split. The channel would be a "
                f"constant all-zero pad and the arm would measure it as "
                f"noise. Refusing rather than feeding nothing.")
        self._max_speed_by_sid = by_sid
        self.max_speed_enabled = True
        self.max_speed_report = {
            **report,
            "channel": "refcv6 4-way one-hot (§5)",
            "label_md5": getattr(manifest, "md5", None) if manifest else None,
            "n_windows": int(n_win),
            "n_windows_fed": int(n_win_valid),
            # ⭐ THE number: the fraction of WINDOWS that receive a real
            # ceiling. A per-CLIP coverage of 100 % can still be a low window
            # coverage if the join misses, and the window figure is the one
            # the model actually experiences.
            "window_ceiling_frac": round(n_win_valid / max(n_win, 1), 6),
        }
        print(f"[v3] max_speed_input_v6 (4-way one-hot): "
              f"{report['n_valid']}/{report['n_rows']} sidecar rows carry a "
              f"ceiling, {n_win_valid}/{n_win} windows fed "
              f"({100.0 * n_win_valid / max(n_win, 1):.1f} %), "
              f"{report['n_over_ceiling']} clips ABOVE the 120 km/h top step "
              f"(clamped, and on those the fed ceiling is one the ego "
              f"demonstrably exceeded)", flush=True)
        return self.max_speed_report

    # ---- D-GSTR-1 P3: the nav command's CONTINUOUS ARGS ------------------

    def enable_nav_args(self, stats=None) -> dict:
        """Turn the ``distance_m`` / ``time_s`` channel ON for this dataset.

        ⛔ ``stats`` IS THE FIT SPLIT'S NORMALISER AND THE EVAL DATASET MUST BE
        HANDED THE TRAIN ONE. Passing ``None`` FITS on this dataset's own
        clips, which is correct exactly once — on the train split. An eval
        dataset that fits its own statistics is the 2026-08-22 ridge-probe
        failure wearing a loader costume: a statistic fitted on the data it
        will later score makes the channel look more informative than it is.
        The trainer therefore fits once and passes the object down; this
        method REFUSES to fit twice by recording which happened.

        ⛔ FIT ON THE **VALID** ROWS ONLY. `NAV_FOLLOW_ROAD` presents 0.0/0.0
        with `valid = 0`, and on our corpus that is the MAJORITY (2,897/4,572
        train records). Folding those zeros into the mean/std would compress
        the real turn distances toward the pad value and hand the model a
        normaliser fitted mostly on padding.

        Returns the census that goes into ``config.json`` — including THE
        NUMBER THAT DECIDES WHETHER THIS CHANNEL CARRIES INFORMATION: the
        fraction of this dataset's WINDOWS that receive a real distance.
        """
        from tanitad.models.nav_conditioning import NavArgStats
        if not self.nav_from_v7 or self._nav_args_by_sid is None:
            raise ValueError(
                "[v3] --nav-args needs --nav-from-v7: the args live on the "
                "v7.2 nav_command record and there is no other supplier. "
                "Refusing rather than feeding a zero channel.")
        fitted_here = stats is None
        if fitted_here:
            d = [v[0] for v in self._nav_args_by_sid.values() if v[2] > 0.5]
            t = [v[1] for v in self._nav_args_by_sid.values() if v[2] > 0.5]
            if not d:
                raise ValueError(
                    "[v3] ⛔ --nav-args: NOT ONE clip in this split carries "
                    "`distance_m`/`time_s`. The channel would be a constant "
                    "pad and the arm would measure it as noise. Refusing.")
            stats = NavArgStats.from_fit_split(d, t)
        self.nav_arg_stats = stats
        self.nav_args_enabled = True
        # ---- the census, per CLIP and per WINDOW ------------------------
        n_clip = n_clip_valid = 0
        n_win = n_win_valid = 0
        for ep in self.episodes:
            v = self._nav_args_by_sid.get(int(ep.episode_id))
            n_clip += 1
            if v is not None and v[2] > 0.5:
                n_clip_valid += 1
        for (e_i, _t) in self.index:
            v = self._nav_args_by_sid.get(int(self.episodes[e_i].episode_id))
            n_win += 1
            if v is not None and v[2] > 0.5:
                n_win_valid += 1
        self.nav_args_report = {
            "slots": ["distance_norm", "time_norm", "args_valid"],
            "raw_units": ["distance_m:metres", "time_s:seconds"],
            "semantics": "t0_constant (v7_labels.NavEmitter's default; the "
                         "clip's t0 values are constant across its windows)",
            "normaliser": stats.to_dict(),
            "normaliser_fitted_here": bool(fitted_here),
            "n_clips": n_clip, "n_clips_with_real_args": n_clip_valid,
            "clip_valid_frac": round(n_clip_valid / max(n_clip, 1), 4),
            "n_windows": n_win, "n_windows_with_real_args": n_win_valid,
            #: ⭐ THE NUMBER THAT DECIDES THE CLAIM. Quote this, not the clip
            #: fraction, before saying the channel carries information.
            "window_real_distance_frac": round(n_win_valid / max(n_win, 1), 4),
            "_reads": ("args_valid=0 rows carry pad values that the MODEL "
                       "re-zeroes (refc_v3.py E13b); the bit itself always "
                       "passes, so 'no range known' stays a distinct input."),
        }
        print(f"[v3] nav_args: {n_clip_valid}/{n_clip} clips and "
              f"{n_win_valid}/{n_win} windows carry a REAL distance "
              f"({self.nav_args_report['window_real_distance_frac']}); "
              f"normaliser fitted_here={fitted_here} "
              f"n_fit={stats.n_fit}", flush=True)
        return self.nav_args_report

    # ---- refcv5 WP-6: obstacle.offline -> the batch ---------------------
    def enable_agent_join(self, reader, pad: int = 0,
                          allow_legacy_ids: bool = False) -> dict:
        """Attach the ``obstacle.offline`` join so ``__getitem__`` emits the
        ``agent_*`` target block ``compute_losses_v3`` consumes.

        ``reader`` is a ``train_p8_occupancy.JoinFileReader`` -- the SAME
        reader ``build_obstacle_join.py``'s output was verified through. No
        second label path is built here; this method is a join and a census.

        WHAT IT REFUSES, AND WHY EACH REFUSAL EXISTS
        --------------------------------------------
        * **Zero joined clips** -- the wrong join for this corpus. The same
          shape as ``--nav-from-v7``'s "joined ZERO of N clips": a flag that
          silently supervises nothing is worse than a crash.
        * **Only LEGACY-id matches** -- ``JoinFileReader`` accepts the 63-bit
          stable id AND the legacy 16-bit (first-4-BYTES-of-the-clip-id) key.
          The legacy key COLLIDES (MEASURED on this join: 34 of 2,308 clips
          share a prefix), so an episode that is NOT in the join can still
          match one that is, and the head would then be trained on ANOTHER
          CLIP'S agents while every count looked healthy. That is a label
          corruption no downstream metric could attribute, so it must be asked
          for BY NAME (``allow_legacy_ids=True``) and it is stamped into
          config.json.

        Returns the stats that go into config.json -- including the NOW-frame
        label coverage over this dataset's OWN window index, which is the
        number that decides how much supervision the run actually gets, and is
        NOT the same as clip coverage.
        """
        eps_ids = [int(e.episode_id) for e in self.episodes]
        n_stable = sum(1 for i in eps_ids if i in reader._clip_of_uid)
        n_legacy = sum(1 for i in eps_ids
                       if i not in reader._clip_of_uid
                       and i in reader._clip_of_legacy)
        n_ambig = len(reader._ambiguous_legacy)
        if (n_stable + n_legacy) == 0:
            raise SystemExit(
                f"[v3] REFUSING: the agent join covers ZERO of "
                f"{len(eps_ids)} episodes ({reader.path}). That is the wrong "
                f"join for this corpus -- a run would stamp the flag and "
                f"train no detector.")
        if n_stable == 0 and not allow_legacy_ids:
            raise SystemExit(
                f"[v3] REFUSING: the agent join matches this corpus ONLY "
                f"through the LEGACY 16-bit episode id ({n_legacy}/"
                f"{len(eps_ids)} episodes; {n_ambig} ids are ambiguous WITHIN "
                f"the join itself). That key is the first 4 BYTES of the clip "
                f"id and collides, so an episode absent from the join can "
                f"match a different clip that is present, and the detector "
                f"would train on another clip's agents. Pass "
                f"--agent-join-allow-legacy-ids to accept that risk by name "
                f"(it is stamped into config.json), or use a v2 cache whose "
                f"providers carry stable ids.")

        self.agent_join = reader
        self.agent_pad = int(pad or reader.max_agents_per_frame)
        if self.agent_pad <= 0:
            raise SystemExit("[v3] REFUSING: the agent join carries no agents "
                             "at all (max_agents_per_frame == 0).")

        # NOW-frame coverage over THIS dataset's own window index. Clip
        # coverage is not supervision coverage: the join's label span ends
        # ~20 s in, and a window whose NOW frame is past it is NO_LABEL.
        w = self.window
        n_lab = n_clear = 0
        n_boxes = 0
        for e_i, t in self.index:
            ep = self.episodes[e_i]
            ag = reader.lookup(int(ep.episode_id), t + w - 1)
            if ag is None:
                continue
            n_lab += 1
            n_boxes += int(ag.shape[0])
            if ag.shape[0] == 0:
                n_clear += 1
        n_win = len(self.index)
        self.agent_join_stats = {
            "path": str(reader.path),
            "n_episodes": len(eps_ids),
            "n_episodes_joined_stable_id": n_stable,
            "n_episodes_joined_legacy_id": n_legacy,
            "n_ambiguous_legacy_ids_in_join": n_ambig,
            "id_space": ("stable-63bit" if n_legacy == 0 else
                         ("mixed" if n_stable else "legacy-16bit-COLLIDING")),
            "allow_legacy_ids": bool(allow_legacy_ids),
            "n_windows": n_win,
            "n_windows_labelled": n_lab,
            "frac_windows_labelled": round(n_lab / max(n_win, 1), 4),
            "n_windows_labelled_clear": n_clear,
            "n_target_boxes_prefilter": n_boxes,
            "agent_pad": int(self.agent_pad),
            "reader_max_agents_per_frame": int(reader.max_agents_per_frame),
            "reader_n_records": int(reader.n_records),
            "reader_n_clips": int(reader.n_clips),
            "reader_has_classes": bool(reader.has_classes),
            "reader_has_occlusion_flags": bool(reader.has_occlusion_flags),
            "reader_with_rates": bool(getattr(reader, "with_rates", False)),
        }
        if n_lab == 0:
            raise SystemExit(
                f"[v3] REFUSING: the agent join covers "
                f"{n_stable + n_legacy}/{len(eps_ids)} episodes but ZERO of "
                f"{n_win} window NOW-frames. Every window would be NO_LABEL "
                f"and the detection loss would never be computed -- the "
                f"silent-skip failure with the labels present.")
        print("[v3] agent join: %d/%d episodes (%s), %d/%d windows labelled "
              "(%.1f %%), %d prefilter target boxes, pad %d"
              % (n_stable + n_legacy, len(eps_ids),
                 self.agent_join_stats["id_space"], n_lab, n_win,
                 100.0 * n_lab / max(n_win, 1), n_boxes, self.agent_pad),
              flush=True)
        return self.agent_join_stats

    def _agent_future_item(self, ep, f: int) -> dict:
        """refcv7 ORACLE block: the GT agent set at each V3 waypoint slot.

        For slot ``h`` (ticks) the join is read at frame ``f + h`` — the SAME
        stacked-row index convention ``_agent_item`` and ``future_poses_ext``
        use (``future_poses_ext[h - 1]`` is frame ``f + h``) — and each box is
        moved from that frame's rig into the rig at ``f`` through the ego's own
        poses: rig(f+h) -> world -> rig(f). Rows are ``(x, y, l, w, yaw)``.

        ⚠️ ASSUMPTION, stated: ``ep.poses`` are the RIG poses the join's boxes
        are expressed in (both are ego-frame at their frame, and
        ``waypoint_targets`` uses the same poses for the plan's GT). A slot past
        the clip end or absent from the join is marked UNLABELLED — the loss
        then refuses to let NC/TTC pass or fail that window (abstain, never a
        silent "no collision").
        """
        import math as _m
        r = self.agent_join
        eid = int(ep.episode_id)
        pad = int(self.agent_pad)
        hz = tuple(int(h) for h in v3.V3_HORIZONS)
        S = len(hz)
        T = int(ep.poses.shape[0])
        box = torch.zeros(S, pad, 5, dtype=torch.float32)
        valid = torch.zeros(S, pad, dtype=torch.bool)
        lab = torch.zeros(S, dtype=torch.bool)
        p0 = [float(v) for v in ep.poses[f][:3]]
        c0, s0 = _m.cos(p0[2]), _m.sin(p0[2])
        for k, h in enumerate(hz):
            fk = int(f) + h
            if fk > T - 1:
                continue
            ag = r.lookup(eid, fk)
            if ag is None:
                continue                      # NO_LABEL: stays unlabelled
            lab[k] = True
            a = _np.asarray(ag, dtype=_np.float64).reshape(-1, 6)
            if a.shape[0] == 0:
                continue                      # labelled CLEAR
            if a.shape[0] > pad:
                a = a[_np.argsort(_np.hypot(a[:, 0], a[:, 1]))[:pad]]
            pk = [float(v) for v in ep.poses[fk][:3]]
            ck, sk = _m.cos(pk[2]), _m.sin(pk[2])
            wx = pk[0] + ck * a[:, 0] - sk * a[:, 1]
            wy = pk[1] + sk * a[:, 0] + ck * a[:, 1]
            dx, dy = wx - p0[0], wy - p0[1]
            lx = c0 * dx + s0 * dy
            ly = -s0 * dx + c0 * dy
            lyaw = a[:, 2] + pk[2] - p0[2]
            n = a.shape[0]
            box[k, :n] = torch.from_numpy(_np.stack(
                [lx, ly, a[:, 3], a[:, 4], lyaw], axis=1)).float()
            valid[k, :n] = True
        return {"r7_agent_fut": box, "r7_agent_fut_valid": valid,
                "r7_agent_fut_label": lab}

    def _agent_item(self, ep, f: int) -> dict:
        """The padded target block for ONE window, at its NOW frame ``f``.

        NO_LABEL and LABELLED-CLEAR are DIFFERENT STATES and are emitted
        differently: both carry ``valid`` all-False, but ``agent_label`` is
        False for NO_LABEL and True for labelled-clear. Collapsing them would
        train the head that an unlabelled frame is an empty road -- the
        ``"no agents"`` defect the join doc calls out by name.

        Targets are emitted RAW (no visibility filter here). The filter lives
        in ``refc_agents.agent_losses`` where it can be turned OFF by name for
        the deliberate-regression arm; filtering at the dataset would delete
        that control.
        """
        r = self.agent_join
        eid = int(ep.episode_id)
        pad = int(self.agent_pad)
        ag = r.lookup(eid, int(f))
        has = ag is not None
        if not has:
            ag = _np.zeros((0, 6), dtype=_np.float64)
            cls = rates = rmask = None
        else:
            cls = r.lookup_classes(eid, int(f))
            rr = r.lookup_rates(eid, int(f))
            rates, rmask = (rr if rr is not None else (None, None))
        n_raw = int(ag.shape[0])
        if n_raw > pad:
            # Should be impossible when pad came from the reader's own
            # measured max; kept as a COUNTED nearest-N truncation rather than
            # an exception so a caller-supplied --agent-pad degrades the way
            # match_slots does, visibly.
            order = _np.argsort(_np.hypot(ag[:, 0], ag[:, 1]))[:pad]
            ag = ag[order]
            if cls is not None:
                cls = _np.asarray(cls)[order]
            if rates is not None:
                rates, rmask = _np.asarray(rates)[order], \
                    _np.asarray(rmask)[order]
        t = _agent_slots.targets_from_join(ag, classes=cls, rates=rates,
                                           rates_mask=rmask, n_pad=pad)
        # ⭐ THE EPISODE ID TRAVELS WITH THE TARGETS. Without it a
        # per-clip RigCamera cannot be resolved at loss time and the
        # run silently falls back to ONE mount pose for a corpus whose
        # MEASURED mount height spans 1.245-1.607 m (37 distinct
        # values in 40 clips). `agent_ep` is the join key the loss
        # uses; it is the SAME id the join itself was matched on.
        item = {"agent_ep": torch.tensor(eid, dtype=torch.long),
                "agent_box": t["box"][0], "agent_yaw": t["yaw"][0],
                "agent_cls": t["cls"][0], "agent_valid": t["valid"][0],
                "agent_occ": t["occ"][0], "agent_rates": t["rates"][0],
                "agent_rates_mask": t["rates_mask"][0],
                "agent_label": torch.tensor(bool(has)),
                "agent_n_raw": torch.tensor(int(n_raw), dtype=torch.long),
                "agent_n_truncated": torch.tensor(max(n_raw - pad, 0),
                                                  dtype=torch.long)}
        # ⭐ WP-D. Built from the RAW join rows (``ag``, pre-truncation and
        # pre-visibility-filter), not from the padded slot block: the slot
        # targets are a DETECTION parameterisation with a fixed query budget,
        # and rasterising them would silently drop whatever `--agent-pad`
        # truncated. `labelled=has` keeps NO_LABEL and labelled-clear apart --
        # both give an all-zero occupancy and they differ ONLY in the mask.
        if self.bev_spec is not None:
            _occ, _msk = _bev_aux.build_target(
                ag, labelled=bool(has), spec=self.bev_spec,
                occlusion=self.bev_occlusion)
            item["bev_occ"] = torch.from_numpy(_occ)
            item["bev_mask"] = torch.from_numpy(_msk)
        # ---- refcv6 §6: WIDEN the 2-D block to 3-D, by TRACK ID ----------- #
        # ⛔ BY TRACK ID, never by position. `zh_for_frame` is the module's own
        # designed call and it aligns on the id, so a filter that ever reorders
        # either file cannot silently attach agent k's height to agent k+1.
        # ⛔ THE INDEX SPACES DIFFER AND BOTH ARE IN THIS EXPRESSION. The 2-D
        # join's `frame_idx` is POST-n_stack-trim (the episode index `f` above);
        # the 3-D join's key `frame` is the RAW v2ep index, which is
        # `f + n_stack - 1`. MEASURED on the eval join: line 1 is
        # `{"frame": 0, "frame_idx": -2}`, i.e. exactly that offset at n_stack 3.
        if self.join3d is not None:
            tids = r.lookup_track_ids(eid, int(f))
            cid = (self.map_clip_of_ep or {}).get(eid)
            if tids is None or cid is None or not has:
                _t3 = _box3d_head.zh_targets(t)          # all-False mask
            else:
                if n_raw > pad:
                    tids = _np.asarray(tids)[order]
                _cz, _h, _m = _agent_cuboid.zh_for_frame(
                    cid, int(f) + int(self.map_n_stack) - 1, list(tids),
                    join3d=self.join3d)
                _pad_f = pad - len(tids)
                if _pad_f > 0:                # pad to the slot block's width
                    _cz = _np.concatenate([_cz, _np.zeros(_pad_f)])
                    _h = _np.concatenate([_h, _np.zeros(_pad_f)])
                    _m = _np.concatenate([_m, _np.zeros(_pad_f, dtype=bool)])
                _t3 = _box3d_head.zh_targets(
                    t, torch.from_numpy(_cz).to(t["box"].dtype)[None],
                    torch.from_numpy(_h).to(t["box"].dtype)[None],
                    mask=torch.from_numpy(_m)[None])
            item["agent_cz"] = _t3["cz"][0]
            item["agent_h"] = _t3["h"][0]
            item["agent_zh_mask"] = _t3["zh_mask"][0]
        # ---- refcv7 A9 R3: VIS-1, joined from the sidecar BY ROW AND TRACK ---- #
        if self.vis1_sidecar is not None:
            item.update(self._vis1_item(eid, int(f), item, int(n_raw), pad,
                                        order if n_raw > pad else None))
        return item

    # ---- refcv6 §2: the SAM3 map GT ------------------------------------- #
    def enable_map_gt(self, store, clip_of_ep: dict, n_stack: int,
                      min_coverage: float | None = None) -> dict:
        """Attach the SAM3 BEV labels so ``__getitem__`` emits ``map_*``.

        ⛔ **COVERAGE IS A REFUSAL, NOT A WARNING.**
        :func:`perception_targets.require_map_coverage` is run over THIS
        dataset's own window index -- the windows that will actually be drawn,
        not the clips that happen to have files -- and a run below the floor
        raises :class:`MapCoverageTooLow` HERE, before the GPU. ⚠️ Its
        comparison uses ``frac_ok``, the LOWER bound, so an inconclusive window
        counts against the run: "we could not tell" is not coverage.
        """
        if int(n_stack) < 1:
            raise SystemExit(
                "[v3] ⛔ enable_map_gt needs the cache's own n_stack; it is "
                "what converts a stacked-row index into the RAW v2ep frame "
                "the labels are indexed by, and a literal here shifts every "
                "window's map by (wrong - right) frames, silently.")
        self.map_store = store
        self.map_clip_of_ep = dict(clip_of_ep)
        self.map_n_stack = int(n_stack)
        w = self.window
        miss = [int(self.episodes[e_i].episode_id) for e_i, _ in self.index
                if int(self.episodes[e_i].episode_id) not in self.map_clip_of_ep]
        if miss:
            raise SystemExit(
                f"[v3] ⛔ {len(set(miss))} episodes in this dataset have no "
                f"clip_id in the v2 manifest table, so their SAM3 labels "
                f"cannot be resolved at all. Refusing rather than counting "
                f"them as uncovered -- that would be a MEASUREMENT of the "
                f"manifest, reported as map coverage.")
        # ⛔ (clip_id, STACKED-ROW index of the window's NOW frame). The store
        # applies `+ (n_stack - 1)` itself; passing the raw frame here would
        # label every window `n_stack - 1` steps late instead.
        windows = [(self.map_clip_of_ep[int(self.episodes[e_i].episode_id)],
                    t + w - 1) for e_i, t in self.index]
        kw = {} if min_coverage is None else {"min_frac": float(min_coverage)}
        rep = _perception_targets.require_map_coverage(
            windows, store, n_stack=self.map_n_stack, **kw)
        # ⛔ THE PER-STATE COUNTS ARE `n_ok` / `n_no_file` / ... AT THE TOP
        # LEVEL, not a nested `states` dict. MEASURED here 2026-09-17: reading
        # a `states` key that does not exist printed "0/23,772 windows covered"
        # beside `frac_ok 0.9712` -- the total right and EVERY COLUMN ZERO,
        # which is the exact diagnostic shape `require_map_coverage`'s own
        # docstring warns about, reproduced one layer up in its caller.
        _states = {k[2:]: int(v) for k, v in rep.items()
                   if k.startswith("n_") and k not in
                   ("n_windows", "n_clips", "n_stack")}
        self.map_stats = {
            "root": str(getattr(store, "root", "")),
            "n_windows": int(rep.get("n_windows", 0)),
            "n_clips": int(rep.get("n_clips", 0)),
            "frac_ok": float(rep.get("frac_ok", float("nan"))),
            "frac_ok_upper": float(rep.get("frac_ok_upper", float("nan"))),
            "verdict": str(rep.get("verdict", "")),
            "min_coverage": (float(min_coverage) if min_coverage is not None
                             else float(_perception_targets.MIN_MAP_COVERAGE)),
            "states": _states,
            "reasons": dict(rep.get("reasons", {})),
            "n_stack": self.map_n_stack,
            "layouts": sorted(set((rep.get("layout_of") or {}).values())),
        }
        print("[v3] SAM3 map GT: %d/%d windows covered (%.4f, floor %.2f, "
              "verdict %s) over %d clips; states %s; layouts %s"
              % (_states.get("ok", 0), self.map_stats["n_windows"],
                 self.map_stats["frac_ok"], self.map_stats["min_coverage"],
                 self.map_stats["verdict"], self.map_stats["n_clips"],
                 _states, self.map_stats["layouts"]), flush=True)
        return self.map_stats

    def _map_item(self, ep, win_idx: int) -> dict:
        """One window's map target. NO_LABEL and LABELLED are different states.

        A clip with no GT file emits an all-zero ``map_frac`` with an ALL-FALSE
        ``map_seen`` and ``map_label`` False -- so ``map_soft_ce`` scores zero
        cells on it and the log's ``n_map_cells`` says so, rather than the loss
        reading 0.0 as "supervised, and perfect" (the ``tac_goal`` precedent).
        """
        cid = self.map_clip_of_ep[int(ep.episode_id)]
        try:
            mf = self.map_store.frames_for_windows(
                cid, [int(win_idx)], n_stack=self.map_n_stack)
        except (FileNotFoundError, IndexError, OSError):
            return {"map_frac": torch.zeros((_sem_map.N_CHANNELS,)
                                            + _sem_map.CART_SHAPE,
                                            dtype=torch.float32),
                    "map_seen": torch.zeros(_sem_map.CART_SHAPE,
                                            dtype=torch.bool),
                    "map_label": torch.tensor(False),
                    "map_raw_frame": torch.tensor(-1, dtype=torch.long)}
        return {"map_frac": torch.from_numpy(mf.cart[0]).to(torch.float32),
                "map_seen": torch.from_numpy(mf.seen[0]),
                "map_label": torch.tensor(True),
                "map_raw_frame": torch.tensor(int(mf.frame_idx[0]),
                                              dtype=torch.long)}

    # ---- refcv7 NEW-2 (SPEC_REFCV7 §6.2, A6/A7): the SAM3 map at 10 cm ---------- #
    def enable_map_hires(self, store, clip_of_ep: dict | None = None,
                         n_stack: int | None = None,
                         min_coverage: float | None = None) -> dict:
        """Attach the 10 cm codes so ``__getitem__`` emits ``map_fine`` + ``map_ep``.

        ⭐ refcv7 A6: STANDALONE -- the 10 cm head is the only map, so the 0.5 m store
        is NOT attached (a ``/3`` file past the old window has no ``/2`` twin to read).
        The window -> clip table and ``n_stack`` are passed here, exactly as
        :meth:`enable_map_gt` takes them; if a 0.5 m store IS attached, its table is
        reused and both targets are read at ONE instant, asserted per window.
        ⛔ Its OWN coverage census, through the FINE reader at the store's DECLARED
        extent: a file of another extent or schema is INCONCLUSIVE and counts against
        the run (``FineMapGTStore.extent``, SPEC_REFCV7 §11.2 item 4).
        """
        if self.map_store is not None and self.map_clip_of_ep:
            if clip_of_ep is not None and dict(clip_of_ep) != dict(self.map_clip_of_ep):
                raise SystemExit("[v3] ⛔ enable_map_hires: a window->clip table that "
                                 "differs from the 0.5 m map's")
        else:
            if clip_of_ep is None or n_stack is None or int(n_stack) < 1:
                raise SystemExit(
                    "[v3] ⛔ enable_map_hires needs the window->clip table and the "
                    "cache's own n_stack (the 0.5 m store is not attached under A6): "
                    "n_stack converts a stacked-row index into the RAW v2ep frame the "
                    "labels are indexed by.")
            self.map_clip_of_ep = dict(clip_of_ep)
            self.map_n_stack = int(n_stack)
            miss = [int(self.episodes[e_i].episode_id) for e_i, _ in self.index
                    if int(self.episodes[e_i].episode_id) not in self.map_clip_of_ep]
            if miss:
                raise SystemExit(
                    f"[v3] ⛔ {len(set(miss))} episodes in this dataset have no "
                    f"clip_id in the v2 manifest table, so their 10 cm labels cannot "
                    f"be resolved at all. Refusing rather than counting them as "
                    f"uncovered.")
        self.map_fine_store = store
        w = self.window
        windows = [(self.map_clip_of_ep[int(self.episodes[e_i].episode_id)],
                    t + w - 1) for e_i, t in self.index]
        kw = {} if min_coverage is None else {"min_frac": float(min_coverage)}
        rep = _perception_targets.require_map_coverage(
            windows, store, n_stack=self.map_n_stack, **kw)
        ext = getattr(store, "extent", _sem_fine.EXTENT_V2)
        self.map_fine_stats = {
            "root": str(getattr(store, "root", "")),
            "n_windows": int(rep.get("n_windows", 0)),
            "n_clips": int(rep.get("n_clips", 0)),
            "frac_ok": float(rep.get("frac_ok", float("nan"))),
            "frac_ok_upper": float(rep.get("frac_ok_upper", float("nan"))),
            "verdict": str(rep.get("verdict", "")),
            "states": {k[2:]: int(v) for k, v in rep.items()
                       if k.startswith("n_") and k not in
                       ("n_windows", "n_clips", "n_stack")},
            "reasons": dict(rep.get("reasons", {})),
            "n_stack": int(self.map_n_stack),
            "extent": ext.as_dict(),
            "fine_spec": dict(ext.fine_spec)}
        print("[v3] SAM3 map GT at 10 cm (%g m x +-%g m): frac_ok %.4f of %d windows "
              "over %d clips (verdict %s)" % (ext.x_max_m, ext.y_half_m,
                                              self.map_fine_stats["frac_ok"],
                                              self.map_fine_stats["n_windows"],
                                              self.map_fine_stats["n_clips"],
                                              self.map_fine_stats["verdict"]), flush=True)
        return self.map_fine_stats

    def _map_fine_item(self, ep, win_idx: int, coarse_raw: int = -1) -> dict:
        """One window's 10 cm target: ``map_fine`` ``[*extent.fine_shape]`` uint8 codes
        (255 = not seen) and ``map_fine_label``. A window without a file is ALL-255
        with ``map_fine_label`` False -- zero supervised cells, counted, never a zero
        map. ⛔ When a 0.5 m target exists too (``coarse_raw >= 0``), the fine raw frame
        must equal it (ONE conversion of the same window); a mismatch REFUSES."""
        cid = self.map_clip_of_ep[int(ep.episode_id)]
        ext = getattr(self.map_fine_store, "extent", _sem_fine.EXTENT_V2)
        try:
            fm = self.map_fine_store.frames_for_windows(
                cid, [int(win_idx)], n_stack=self.map_n_stack)
        except (FileNotFoundError, IndexError, OSError):
            return {"map_fine": torch.full(tuple(ext.fine_shape),
                                           _sem_fine.NOT_SEEN_CODE,
                                           dtype=torch.uint8),
                    "map_fine_label": torch.tensor(False)}
        if int(coarse_raw) >= 0 and int(fm.frame_idx[0]) != int(coarse_raw):
            raise SystemExit(
                f"[v3] ⛔ the 10 cm target of window {int(win_idx)} (clip sha12 "
                f"{_sem_fine.sha12(cid)}) is raw frame {int(fm.frame_idx[0])}, the "
                f"0.5 m target's is {int(coarse_raw)}: two instants for one window.")
        return {"map_fine": torch.from_numpy(fm.codes[0].copy()),
                "map_fine_label": torch.tensor(True)}

    def enable_join3d(self, join3d) -> dict:
        """Attach the 3-D cuboid join. A census, not a second label path."""
        self.join3d = join3d
        self.join3d_stats = {
            "path": str(getattr(join3d, "path", "")),
            "n_lines": int(getattr(join3d, "n_lines", 0)),
            "n_agents": int(getattr(join3d, "n_agents", 0)),
            "n_clips": int(getattr(join3d, "n_clips", 0))}
        return self.join3d_stats

    # ---- refcv7 A9 R3: the VIS-1 sidecar ------------------------------------------ #
    def enable_vis1(self, sidecar, *, split: str) -> dict:
        """Attach the VIS-1 sidecar so `_agent_item` emits `agent_vis_full/px/known`.

        ⛔ REFUSES (never degrades) when the 3-D join or the clip table is absent, or when
        ANY clip of THIS dataset is missing from the sidecar -- a missing clip would train
        all its targets as IGNORE while config.json states VIS-1. A frame or row the sidecar
        lacks refuses at `_agent_item` (`vis1.vis1_block_for_rows`).
        """
        import hashlib as _hl
        if self.agent_join is None or self.join3d is None or not self.map_clip_of_ep:
            raise SystemExit(
                "[v3] ⛔ enable_vis1 needs the 2-D agent join, the 3-D join and the "
                "manifest clip table: the sidecar is keyed by the join's rows and was "
                "z-buffered over the 3-D cuboids.")
        eids = sorted({int(self.episodes[e_i].episode_id) for e_i, _ in self.index})
        miss = [e for e in eids if e not in self.map_clip_of_ep]
        if miss:
            raise SystemExit(f"[v3] ⛔ enable_vis1: {len(miss)} episodes have no clip id")
        self._vis1_sha12 = {e: _hl.sha256(str(self.map_clip_of_ep[e]).encode())
                            .hexdigest()[:12] for e in eids}
        sidecar.require_clips(self._vis1_sha12.values(), where=f"{split} dataset")
        if int(sidecar.meta.get("n_stack", -1)) != int(self.map_n_stack):
            raise SystemExit(
                f"[v3] ⛔ the VIS-1 sidecar was built at n_stack "
                f"{sidecar.meta.get('n_stack')} but this cache is {self.map_n_stack}: the "
                f"3-D frame offset differs, so the z-buffered cuboids are not these rows.")
        self.vis1_sidecar = sidecar
        self.vis1_stats = {"split": split, "n_clips": len(set(self._vis1_sha12.values())),
                           "sidecar_sha256": sidecar.sha256,
                           "sidecar_n_clips": sidecar.n_clips}
        return self.vis1_stats

    def _vis1_item(self, eid: int, f: int, item: dict, n_raw: int, pad: int,
                   order) -> dict:
        """`agent_vis_full` / `agent_vis_px` (int32 pixel counts) and `agent_vis_known`
        (bool) for ONE window, padded like the target block. ⛔ Every key is emitted for a
        NO_LABEL window too (all unknown) -- `default_collate` needs one key set per batch."""
        nf = _np.zeros(int(pad), dtype=_np.int32)
        nv = _np.zeros(int(pad), dtype=_np.int32)
        kn = _np.zeros(int(pad), dtype=bool)
        n = int(item["agent_valid"].sum())
        rekeyed = 0
        if bool(item["agent_label"]) and n > 0:
            tids = self.agent_join.lookup_track_ids(int(eid), int(f))
            if tids is None:
                raise SystemExit("[v3] ⛔ VIS-1: the 2-D join carries no track ids")
            tids = _np.asarray(list(tids), dtype=object)
            s12 = self._vis1_sha12[int(eid)]
            src = None
            dm = getattr(self.agent_join, "defect_masks", None)
            if dm is not None and int(f) in (getattr(dm, "ego_frames", {}).get(s12) or ()):
                # refcv8 WP-C I3 x VIS-1 (MEASURED 2026-10-05, the Thor L1 smoke): the ego-footprint rows of this
                # LISTED frame were removed at read time, so the dataset's row positions are no longer the join's --
                # and the sidecar is keyed by the join's. Re-key by TRACK ID (unique per frame); the sidecar's own
                # track + float32-centre checks still refuse any row that is not the same box.
                src = vis1_rows_by_track(self.vis1_sidecar, s12, int(f), tids)
                rekeyed = 1
            if order is not None:
                tids = tids[order]
            rows_ = order if src is None else (src if order is None else src[_np.asarray(order, dtype=_np.int64)])
            nf, nv, kn = _vis1.vis1_block_for_rows(
                self.vis1_sidecar, s12, int(f),
                box=item["agent_box"][:n].numpy(), track_ids=list(tids[:n]),
                zh_mask=item["agent_zh_mask"][:n].numpy(), pad=int(pad), order=rows_)
        return {"agent_vis_full": torch.from_numpy(nf), "agent_vis_px": torch.from_numpy(nv),
                "agent_vis_known": torch.from_numpy(kn),
                # refcv8 WP-B: 1 iff this window's rows were RE-KEYED (an ego-stripped frame); logged per step as
                # `vis1_rekeyed` so the re-key path is read on the real run, not only in the unit test
                "vis1_rekeyed": torch.tensor(int(rekeyed), dtype=torch.int64)}

    # ======================================================================= #
    # ⭐⭐ A16 2026-09-26 -- THE LABEL CLOCK (`tanitad/data/clip_clock.py`).     #
    # ======================================================================= #
    #: ``sid -> (grid_start_s, dt_s, source)``: the true RAW-timeline clock of each clip. Filled
    #: by :meth:`enable_clip_clock`; a clip it does not hold is clocked on first use from its OWN
    #: poses (``clip_clock.pose_dt``) with ``grid_start_s = 0.0``.
    _label_clock: dict | None = None
    label_clock_report: dict | None = None
    #: ⛔ THE DELIBERATE-REGRESSION SWITCH, for tests ONLY: True restores the historical
    #: ``(t + w - 1) * v7_dt`` so a guard can prove it goes RED on the defect it exists for.
    legacy_label_clock: bool = False
    #: ⛔ G3's EVAL mode (E2(b), 2026-09-26): clips whose label clock could not be MEASURED (the
    #: sidecar refused them). Their TACTICAL targets read as "clip has no record" (IGNORE), so
    #: the tactical family is scored on verified clips only; nav, ego and every other input and
    #: target are untouched, so the other three families keep every clip.
    tactical_excluded_sids: frozenset = frozenset()

    def assert_label_clock_true(self, sidecar_path: str | None, *, split: str,
                                synthetic: bool = False,
                                tol_s: float | None = None,
                                max_unverified_frac: float | None = None,
                                exclude_unverified_tactical: bool = False) -> dict:
        """⛔⛔ G3 / G-CLOCK (SPEC_REFCV7 FIX-2): every label read lands within ``tol_s`` of the
        clip's MEASURED clock, or the run REFUSES.

        ``t_true`` is computed HERE from the sidecar table read afresh and the literal rule
        *provider row r is raw row r + n_stack - 1, and raw row k sits at grid_start + k * dt*
        -- never through :meth:`_now_s`, which is the code under test. Three rows per clip
        (its first, middle and last window). The historical ``(t + w - 1) * 0.1`` read labels
        0.369 s early at the median (A16, q4d) and is this guard's regression arm.

        * a synthetic corpus has no true clock: skipped and STAMPED as skipped;
        * a real corpus with no ``--clip-clock-sidecar``: REFUSED -- the fallback reads
          ``grid_start_s = 0.0``, +0.113 s off at the corpus median, so nothing is verifiable;
        * clips the sidecar does not cover are UNVERIFIED; more than ``max_unverified_frac`` of
          the split REFUSES, fewer are counted and stamped by name-count;
        * ``exclude_unverified_tactical=True`` (the EVAL split): instead of refusing, the
          unverified clips' TACTICAL targets are excluded and the family is scored on the
          verified clips, with n and the reason stamped -- the four-families rule's per-family n,
          never a raised cap (MEASURED: eval-139 has 3 unverified clips = 2.16 %, all refused
          by the sidecar for "fewer than 20 moving rows").
        """
        from tanitad.data import clip_clock as _cc
        tol = float(LABEL_CLOCK_TOL_S if tol_s is None else tol_s)
        cap = float(LABEL_CLOCK_MAX_UNVERIFIED_FRAC if max_unverified_frac is None
                    else max_unverified_frac)
        if synthetic:
            return {"g3": "SKIPPED: synthetic corpus (no true clock exists)", "split": split}
        if not sidecar_path:
            raise SystemExit(
                f"[v3] ⛔ G3 ({split}): v7/v8 labels on a REAL corpus with no "
                f"--clip-clock-sidecar. The pose-dt fallback clocks every clip from "
                f"grid_start 0.0, which is +0.113 s off at the corpus median -- no label time "
                f"can be shown within {tol} s of the truth. Build it with "
                f"scripts/build_clip_clock_sidecar.py and pass it.")
        table = _cc.read_clip_clock_sidecar(str(sidecar_path)).table
        by_ep: dict = {}
        for e_i, t in self.index:
            by_ep.setdefault(int(e_i), []).append(int(t))
        w = int(self.window)
        worst, bad, unverified, n_checked = 0.0, [], [], 0
        for e_i, ts in by_ep.items():
            ep = self.episodes[e_i]
            sid = int(ep.episode_id)
            if sid not in table:
                unverified.append(sid)
                continue
            g0, dt = table[sid]
            n_stack = int(ep.frames.shape[1]) // 3
            ts = sorted(ts)
            for t in {ts[0], ts[len(ts) // 2], ts[-1]}:
                want = float(g0) + (t + w - 1 + (n_stack - 1)) * float(dt)
                got = float(self._now_s(ep, t))
                err = abs(got - want)
                n_checked += 1
                worst = max(worst, err)
                if err > tol:
                    bad.append((sid, t, round(got, 4), round(want, 4)))
        if bad:
            raise SystemExit(
                f"[v3] ⛔ G3 ({split}): {len(bad)} of {n_checked} label reads are more than "
                f"{tol} s from the clip's MEASURED clock (worst {worst:.4f} s). The trainer "
                f"would supervise the tactical heads at the wrong instant "
                f"(D-REFCV6-LABEL-CLOCK). First (sid, t, t_trainer, t_true): {bad[:4]}")
        n_ep = len(by_ep)
        frac = len(unverified) / max(n_ep, 1)
        if exclude_unverified_tactical:
            self.tactical_excluded_sids = frozenset(int(x) for x in unverified)
            return {"g3": "PASS", "split": split, "tol_s": tol,
                    "n_clips": n_ep, "n_reads_checked": n_checked,
                    "worst_abs_err_s": round(worst, 6),
                    "n_unverified_clips": len(unverified),
                    "tactical_scored_on_clips": n_ep - len(unverified),
                    "tactical_excluded_clips": len(unverified),
                    "tactical_excluded_sids": sorted(int(x) for x in unverified),
                    "tactical_excluded_reason": (
                        "no MEASURED label clock (absent from the clip-clock sidecar): their "
                        "tactical targets cannot be shown within tol_s of the truth"),
                    "families_on_all_clips": ["longitudinal", "lateral", "strategic"],
                    "mode": "per-family: TACTICAL on verified clips only (E2(b))",
                    "rule": "t_true = grid_start_s + (t + w - 1 + n_stack - 1) * dt_s (sidecar)"}
        if frac > cap:
            raise SystemExit(
                f"[v3] ⛔ G3 ({split}): {len(unverified)} of {n_ep} clips ({frac:.2%}) have no "
                f"measured clock in {sidecar_path} -- above the {cap:.0%} the guard admits "
                f"(LABEL_CLOCK_MAX_UNVERIFIED_FRAC). Rebuild the sidecar over this split, or "
                f"raise the cap as a RECORDED operator decision (--label-clock-max-unverified).")
        return {"g3": "PASS", "split": split, "tol_s": tol,
                "n_clips": n_ep, "n_reads_checked": n_checked,
                "worst_abs_err_s": round(worst, 6),
                "n_unverified_clips": len(unverified),
                "max_unverified_frac": cap,
                "max_unverified_frac_source": ("default" if max_unverified_frac is None
                                               else "operator (--label-clock-max-unverified)"),
                "rule": "t_true = grid_start_s + (t + w - 1 + n_stack - 1) * dt_s (sidecar)"}

    @staticmethod
    def _raw_offset(ep) -> int:
        """PROVIDER row -> RAW clip row: the provider drops the first ``n_stack - 1`` frames
        (``v2_dataset.py:36``) and the labels live on the RAW timeline -- the conversion
        ``s2_labels.py:738-740`` already applies."""
        return max(int(ep.frames.shape[1]) // 3 - 1, 0)

    def _clock_for(self, ep) -> tuple:
        from tanitad.data import clip_clock as _cc
        if self._label_clock is None:
            self._label_clock = {}
        sid = int(ep.episode_id)
        clk = self._label_clock.get(sid)
        if clk is None:
            dt = _cc.pose_dt(ep.poses)
            clk = ((0.0, float(dt), "pose_dt") if dt is not None
                   else (0.0, float(_cc.NOMINAL_DT_S), "nominal_dt"))
            self._label_clock[sid] = clk
        return clk

    def _now_s(self, ep, t: int) -> float:
        """The window NOW (row ``t + w - 1``) on the label's RAW timeline, in seconds."""
        r = int(t) + int(self.window) - 1
        if self.legacy_label_clock:              # the historical defect, tests only
            return r * float(self.v7_dt)
        g0, dt, _src = self._clock_for(ep)
        return float(g0) + (r + self._raw_offset(ep)) * float(dt)

    def enable_r8_v9(self, join, *, targets: bool = True) -> dict:
        """Attach the v9 join (refcv8 WP-B) and JOIN EVERY WINDOW NOW, through the reader's own refusing lookup
        (``row_for_now``: unknown clip, frame outside the clip, or |release now_s - trainer now_s| > 1e-6 s), so a
        bad join fails at launch and never mid-run. Returns the census config.json stamps; ``rows`` (the joined
        release rows, one per window) is what the goal census counts over."""
        import numpy as _npx
        w = int(self.window)
        rows = _npx.empty(len(self.index), dtype=_npx.int64)
        sids = set()
        for i, (e_i, t) in enumerate(self.index):
            ep = self.episodes[e_i]
            sid = int(ep.episode_id)
            sids.add(sid)
            rows[i] = join.row(sid, int(t) + w - 1 + self._raw_offset(ep), self._now_s(ep, t))
        self.r8_join = join
        self.r8_v9_targets = bool(targets)
        self._r8_rows = rows
        return {"n_windows": int(len(rows)), "n_joined": int(len(rows)), "n_clips": len(sids),
                "n_tactical_excluded_clips": len(sids & set(self.tactical_excluded_sids)),
                "key": "(sid, k = t + w - 1 + raw_offset), now_s checked to 1e-6 s", "rows": rows}

    def enable_r8_speed(self, mode: str) -> dict:
        """refcv8 X3: the 4-way set-speed channel's SOURCE becomes the v9 PAST-ONLY column (`speed_n2_kmh` / `speed_n3`)
        on the windows `enable_r8_v9` joined -- never the v8 future-max sidecar (the two are refused together).
        Returns the census config.json stamps; REFUSES a column the release lacks, a value off its ladder, and a
        split where no window is known (the v6 join-failure rule)."""
        if self.r8_join is None:
            raise SystemExit("[refcv8] enable_r8_speed before enable_r8_v9: the speed is read off the v9 join")
        if self.max_speed_enabled:
            raise SystemExit("[refcv8] ⛔ X3: the v8 sidecar is already feeding `v_max_ms` on this dataset; one "
                             "channel, one source")
        rep = r8train.speed_input_census(self.r8_join, self._r8_rows, str(mode))
        self.r8_speed_mode = str(mode)
        self.max_speed_report = dict(rep, channel="refcv8 X3 past-only -> the refcv6 4-way one-hot")
        print(f"[v3] refcv8 X3 speed input {mode} ({rep['column']}): {rep['n_known']}/{rep['n_windows']} windows "
              f"known, 4-way bins {rep.get('bin4_shares_of_known')}, over the 120 km/h top step "
              f"{rep.get('over_ceiling_frac_of_known')}", flush=True)
        return self.max_speed_report

    def enable_r8_speed_label(self, sidecar_path: str, manifest=None, *, all_unknown: bool = False) -> dict:
        """refcv8 ``--r8-speed-input label`` (PI 2026-10-11): the 4-way set-speed channel's SOURCE is refcv7's ROAD-TYPE
        sidecar ({30, 50, 100, 120} km/h), fed as the ROAD-TYPE STEP and never as the sidecar's exact ``v_hi_ms``
        (``r8train.read_road_type_sidecar`` refuses a sidecar that carries anything else). Rides the same
        ``_max_speed_by_sid`` -> ``item["v_max_ms"]`` path as :meth:`enable_max_speed_v6`, so ``r8_before_forward``'s
        trained unknown row / V-VSHUF roll apply unchanged. REFUSES a split where NOT ONE window joins a known row (a
        join failure, not a channel). Returns the census config.json stamps, with the per-step histogram.

        ``all_unknown`` (H-NT-DECIDE-1 ``--r8-speed-unknown-always``, the TRAIN split only): the sidecar is ALL
        UNKNOWN by design (the NavSim inference feed). Then EVERY window must join a sidecar row (a sidecar for
        another split still refuses: it would join nothing) and NOT ONE may carry a road type."""
        if self.max_speed_enabled:
            raise SystemExit("[refcv8] ⛔ the label source: a max-speed channel is already feeding `v_max_ms` on this "
                             "dataset; one channel, one source")
        by_sid, report = r8train.read_road_type_sidecar(
            str(sidecar_path), label_md5=(getattr(manifest, "md5", None) if manifest else None),
            allow_all_unknown=bool(all_unknown))
        _wsids = [int(self.episodes[e_i].episode_id) for (e_i, _t) in self.index]
        win = r8train.road_type_histogram(by_sid, _wsids)
        n_fed = win["n_windows"] - win["n_unknown"]
        if all_unknown:
            n_absent = sum(1 for s_ in _wsids if s_ not in by_sid)
            if n_absent or n_fed:
                raise SystemExit(f"[refcv8] ⛔ --r8-speed-unknown-always: {n_absent} of {win['n_windows']} windows join "
                                 f"NO sidecar row and {n_fed} join a KNOWN road type -- the declared feed is an explicit "
                                 f"unknown row on every window, nothing else")
        elif win["n_windows"] and n_fed == 0:
            raise SystemExit(f"[refcv8] ⛔ --r8-speed-input label: NOT ONE of this split's {win['n_windows']} windows "
                             f"joins a sidecar row with a road type -- a sidecar for another split; the channel would "
                             f"be a constant unknown row")
        self._max_speed_by_sid = by_sid
        self.max_speed_enabled = True
        self.max_speed_report = dict(report, label_md5=getattr(manifest, "md5", None) if manifest else None,
                                     n_windows=int(win["n_windows"]), n_windows_fed=int(n_fed),
                                     window_ceiling_frac=round(n_fed / max(win["n_windows"], 1), 6),
                                     window_histogram_kmh=win["histogram_kmh"], window_n_unknown=int(win["n_unknown"]))
        print(f"[v3] refcv8 label speed input (road-type sidecar {report['sidecar']}): {n_fed}/{win['n_windows']} "
              f"windows fed, per-step windows {win['histogram_kmh']}, per-clip rows {report['histogram_kmh']}",
              flush=True)
        return self.max_speed_report

    def enable_clip_clock(self, sidecar_path: str | None = None) -> dict:
        """Resolve every episode's clock ONCE and return the census config.json stamps.

        ``sidecar_path`` (``--clip-clock-sidecar``): the clock MEASURED from each clip's 100 Hz
        egomotion log (``scripts/build_clip_clock_sidecar.py``). Without it -- or for a clip it
        does not cover -- ``dt`` comes from the clip's own poses and ``grid_start_s`` is 0.0, and
        the census COUNTS it: the measured corpus median is +0.113 s, so that residual is stated,
        never hidden. ⛔ A sidecar that covers NONE of this split's clips REFUSES: that is a
        sidecar for another corpus, not a partial one."""
        from tanitad.data import clip_clock as _cc
        side = _cc.read_clip_clock_sidecar(str(sidecar_path)) if sidecar_path else None
        self._label_clock = {}
        n_side = n_pose = n_nom = 0
        dts, offs = [], set()
        for ep in self.episodes:
            sid = int(ep.episode_id)
            if sid in self._label_clock:
                continue
            if side is not None and sid in side.table:
                g0, dt = side.table[sid]
                self._label_clock[sid] = (float(g0), float(dt), "sidecar")
                n_side += 1
            else:
                clk = self._clock_for(ep)
                n_pose += int(clk[2] == "pose_dt")
                n_nom += int(clk[2] == "nominal_dt")
            dts.append(self._label_clock[sid][1])
            offs.add(self._raw_offset(ep))
        if side is not None and n_side == 0:
            raise SystemExit(
                f"[v3] ⛔ --clip-clock-sidecar {sidecar_path}: it covers NONE of this split's "
                f"{len(self._label_clock)} clips -- a sidecar for another corpus. Refusing rather "
                f"than clocking every clip on the fallback while config.json names the sidecar.")
        dts_s = sorted(dts)
        self.label_clock_report = {
            "rule": "t_now = grid_start_s + (t + w - 1 + n_stack - 1) * dt_s "
                    "(tanitad/data/clip_clock.py; A16 2026-09-26)",
            "sidecar": None if side is None else side.path,
            "sidecar_rows": None if side is None else side.n_rows,
            "n_clips": len(self._label_clock), "n_from_sidecar": n_side,
            "n_pose_dt_grid_start_0": n_pose, "n_nominal_dt_grid_start_0": n_nom,
            "raw_offsets": sorted(offs),
            "dt_s_median": dts_s[len(dts_s) // 2] if dts_s else None,
            "dt_s_min": dts_s[0] if dts_s else None,
            "dt_s_max": dts_s[-1] if dts_s else None}
        return self.label_clock_report

    def enable_pose_sync(self, sidecar_path: str, *, sign: float = 1.0,
                         max_uncovered_frac: float = 0.01) -> dict:
        """⭐ refcv8 X10 -- OPT-IN pose-to-image timing correction. Returns the census ``config.json`` stamps.

        ``sidecar_path`` (``--pose-sync-sidecar``): JSON-lines ``{sid, dt_s, n_rows, delta_us}`` built by
        ``scripts/build_pose_sync_sidecar.py`` from each clip's camera ``timestamps.parquet``.

        ⛔ REFUSES, at launch and never mid-run: a sidecar that covers NONE of this split's clips; one that covers
        fewer than ``1 - max_uncovered_frac`` of them; and any COVERED clip whose row count is not
        ``len(poses) + raw_offset`` (a sidecar for another timeline). ``sign`` exists only for the tests'
        deliberate-regression arm."""
        from tanitad.data import pose_sync as _ps
        ps = _ps.read_pose_sync_sidecar(str(sidecar_path), sign=sign)
        n_cov = 0
        unc = set()
        bad = []
        for ep in self.episodes:
            sid = int(ep.episode_id)
            row = ps.table.get(sid)
            if row is None:
                unc.add(sid)
                continue
            n_cov += 1
            want = int(ep.poses.shape[0]) + self._raw_offset(ep)
            if row.delta_s.shape[0] != want:
                bad.append((sid, int(row.delta_s.shape[0]), want))
        n_all = n_cov + len(unc)
        if n_cov == 0:
            raise SystemExit(f"[v3] ⛔ --pose-sync-sidecar {sidecar_path}: it covers NONE of this split's {n_all} "
                             f"clips -- a sidecar for another corpus. Refusing rather than running every clip "
                             f"unshifted while config.json names the sidecar.")
        if bad:
            raise SystemExit(f"[v3] ⛔ --pose-sync-sidecar {sidecar_path}: {len(bad)} covered clip(s) disagree on the "
                             f"row count (sid, sidecar rows, needed) e.g. {bad[:3]} -- it was built on another "
                             f"timeline than this cache.")
        if len(unc) > max_uncovered_frac * n_all:
            raise SystemExit(f"[v3] ⛔ --pose-sync-sidecar {sidecar_path}: {len(unc)}/{n_all} clips are uncovered "
                             f"(cap {max_uncovered_frac:.1%}).")
        self.pose_sync = ps
        self.pose_sync_uncovered_sids = frozenset(unc)
        return {"sidecar": ps.path, "sidecar_rows": ps.n_rows, "sidecar_meta": ps.meta, "sign": ps.sign,
                "n_clips": n_all, "n_covered": n_cov, "n_uncovered_read_unshifted": len(unc),
                "rule": "window re-sampled at t_pose + delta[NOW raw row]; rows, label clock and (sid,k) joins unchanged",
                "fields_shifted": ["pose_last", "future_poses", "future_poses_ext", "pose_hist", "goal_tac",
                                   "actions", "future_actions"]}

    def _pose_sync_apply(self, item: dict, ep, t: int) -> None:
        """Re-sample this window's ego state at the NOW image's capture instant (X10). In place.

        Shifted (one common shift, the NOW row's): ``pose_last`` (hence ``v0 = pose_last[:, 3]``),
        ``future_poses``, ``future_poses_ext`` (hence ``waypoint_targets`` and the tactical factored labels),
        ``pose_hist`` when ``ego_history``, ``goal_tac``, ``actions`` and ``future_actions``.
        NOT shifted: anything that reads ``ep.poses`` through another dataset layer (``nav_cmd``, route labels,
        ``lan``, the agent-future transform) -- those are coarse/oracle labels on the pose clock the agent, v9 and
        map joins are keyed on."""
        from tanitad.data import pose_sync as _ps
        sid = int(ep.episode_id)
        if sid in self.pose_sync_uncovered_sids:
            return
        w = self.window
        now = t + w - 1
        got = _ps.window_shifted_tracks(self.pose_sync, sid, now, self._raw_offset(ep), ep.poses, ep.actions)
        if got is None:                                   # covered at enable time, so this is a bug: FAIL LOUD
            raise RuntimeError(f"[v3] pose-sync: sid {sid} NOW raw row {now + self._raw_offset(ep)} is outside "
                               f"the sidecar although enable_pose_sync validated its length")
        P, A, _s = got
        pv = torch.from_numpy(P)
        av = torch.from_numpy(A)
        T = pv.shape[0]
        idx = torch.arange(t + w, t + w + MAX_H_EXT)
        item["pose_last"] = pv[now]
        item["future_poses"] = pv[t + w:t + w + self.max_horizon]
        item["future_poses_ext"] = pv[idx.clamp(max=T - 1)]
        if self.ego_history:
            item["pose_hist"] = pv[t:t + w]
        g, gv = refb_labels.goal_tac_targets(pv, now, v3.GOAL_TAU_STEPS)
        item["goal_tac"] = g
        item["goal_tac_valid"] = gv
        item["actions"] = av[t:t + w]
        item["future_actions"] = av[t + w:t + w + self.max_horizon]

    #: ⭐ refcv9 S1 (`--r9-perc-rig`, instance attribute -- the `u8_frames` idiom; class default False = every other arm untouched).
    #: The E1 rig reads ONLY the newest window row (`compute_losses_perc_rig`: `batch["frames"][:, -1:]`) and never `future_frames`,
    #: yet the loader decoded `window + max_horizon` rows (8 + 20 = 28 rows = 32 raw PNGs per sample at n_stack 3, MEASURED 0.22 s)
    #: and shipped 1.718 GB per collated batch through /dev/shm. True: `frames` is the ONE newest row [1, C, H, W] (3 raw decodes;
    #: stacking is per-frame-independent, so it is bit-identical to row -1 of the full window) and `future_frames` is EMPTY [0, C, H, W].
    #: ⛔ Needs `u8_frames` (the float path is the shared base contract and is not overridden here).
    newest_row_only: bool = False

    def _window_u8(self, i: int) -> dict:
        if not (self.newest_row_only and self.u8_frames):
            return super()._window_u8(i)                     # the tip's window, byte for byte
        e_i, t = self.index[i]
        ep = self.episodes[e_i]
        w = self.window
        return {
            "frames": ep.frames[t + w - 1:t + w],
            "actions": ep.actions[t:t + w],
            "future_frames": ep.frames[t + w:t + w],
            "future_actions": ep.actions[t + w:t + w + self.max_horizon],
            "future_poses": ep.poses[t + w:t + w + self.max_horizon],
            "pose_last": ep.poses[t + w - 1],
            "episode_id": ep.episode_id,
        }

    def __getitem__(self, i: int):
        item = super().__getitem__(i)
        e_i, t = self.index[i]
        ep = self.episodes[e_i]
        w = self.window
        T = ep.poses.shape[0]
        idx = torch.arange(t + w, t + w + MAX_H_EXT)
        item["future_poses_ext"] = ep.poses[idx.clamp(max=T - 1)]   # [60, 4]
        item["future_valid_ext"] = idx <= (T - 1)                   # [60] bool
        # ---- refcv6 §2b: the OBSERVED window's ego track -------------------
        # ⛔ EXACTLY `[t, t + w)`. The window's NOW is `t + w - 1`, the same
        # index `pose_last` reads (`_contract.py:137`), so this slice ENDS at
        # the present and contains no future sample. `future_poses_ext` above
        # starts at `t + w`; the two do not overlap, and that non-overlap is
        # the admissibility boundary the PI's 2026-09-02 ruling draws.
        # ⛔ Gated PER DATASET, never per row. Off, the item's KEY SET is
        # byte-identical to the base contract (`test_refc_v3_u8_batches.py`
        # pins exactly that); on, EVERY row carries it, so the trainer's
        # refusal fires at launch rather than at a random batch.
        if self.ego_history:
            item["pose_hist"] = ep.poses[t:t + w]                   # [W, 4]
        g, gv = refb_labels.goal_tac_targets(ep.poses, t + w - 1,
                                             v3.GOAL_TAU_STEPS)
        item["goal_tac"] = g                                        # [K, 4]
        item["goal_tac_valid"] = gv                                 # [K] bool
        # ---- ⭐ refcv8 X10: pose-to-image timing (OPT-IN; None = this line is a no-op) ----
        if self.pose_sync is not None:
            self._pose_sync_apply(item, ep, t)
        # ---- v7.2 tactical labels (PI 2026-09-02: MANDATORY) --------------
        # ⭐ Joined on `stable_episode_id(clip_id)` — the v7.2 clip index names
        # it "the ONLY admissible join key", and `LazyV2Episode` carries the
        # stable id (not the clip_id string), so this is the join the artifacts
        # were built for rather than a string match we invented.
        # The window's NOW is the last OBSERVED frame: t + w - 1 at dt.
        if self.v7_by_sid is not None:
            lab = self.v7_by_sid.get(int(ep.episode_id))
            if int(ep.episode_id) in self.tactical_excluded_sids:
                lab = None            # G3 eval mode: no measured clock -> tactical EXCLUDED
            _scope = self._v7_scope.applied() if self._v7_scope is not None else _nullctx()
            if lab is None:
                lat_v7 = lon_v7 = v7l.IGNORE_ID       # clip has no record
            else:
                with _scope:
                    lat_v7, lon_v7 = v7l.tactical_class_ids(
                        lab, self._now_s(ep, t))
            item["lat_v7"] = torch.tensor(lat_v7, dtype=torch.long)
            item["lon_v7"] = torch.tensor(lon_v7, dtype=torch.long)
            # ---- --w-tac-goal: the 22-token goal SET target ---------------
            # ⛔ ALWAYS EMITTED WHEN THE CHANNEL IS ON, including for a clip
            # with NO record -- as an explicitly all-ignored row, never a
            # missing key. That is the `nav_args` convention three blocks
            # down, and for the same measured reason: a batch that sometimes
            # carries the key would make the loss-time refusal fire at random
            # instead of at launch.
            # ⚠️ The window's NOW is `(t + w - 1) * v7_dt`, the SAME expression
            # `tactical_class_ids` is called with above. Passing the record's
            # own anchor instead would make `window_in_band` a tautology.
            if self.tac_goal_targets:
                if lab is None:
                    _n_tg = len(v7l.TAC_GOAL_TOKENS)
                    _tg_y = (0.0,) * _n_tg
                    _tg_w = (v7l.IGNORE_W,) * _n_tg
                else:
                    with (self._v7_scope.applied() if self._v7_scope is not None else _nullctx()):
                        _tg_y, _tg_w = v7l.tactical_goal_targets(
                            lab, self._now_s(ep, t),
                            negatives=self.tac_goal_negatives,
                            sidecar=self.cot_negative_sidecar)
                item["tac_goal_y"] = torch.tensor(_tg_y, dtype=torch.float32)
                item["tac_goal_w"] = torch.tensor(_tg_w, dtype=torch.float32)
        # ---- --nav-from-v7: the nav INPUT from the clip's v7.2 token -------
        # ⛔ OVERRIDES the v1 nav_cmd/nav_valid the base chain assigned
        # (refb_train.py:220-222, refb_labels.nav_command). `route_target` /
        # `route_valid` are the aux TARGET and stay untouched — RouteV21Dataset
        # documents that separation. A clip with NO record feeds NAV_FOLLOW +
        # nav_valid=False — refav1_loader's convention (index 0 is the
        # codebase's unlabeled default, refb.py:60) — counted at init and
        # stamped into config.json.
        if self.nav_from_v7:
            nav_idx = self._nav_by_sid.get(int(ep.episode_id))
            if nav_idx is None:
                item["nav_cmd"] = torch.tensor(refb_labels.NAV_FOLLOW,
                                               dtype=torch.long)
                item["nav_valid"] = torch.tensor(False)
            else:
                item["nav_cmd"] = torch.tensor(nav_idx, dtype=torch.long)
                item["nav_valid"] = torch.tensor(True)
            # ---- --nav-args: (distance_norm, time_norm, args_valid) -------
            # ⛔ ALWAYS EMITTED WHEN THE CHANNEL IS ON, including for a clip
            # with no record — as an EXPLICITLY INVALID row, never a missing
            # key. A batch that sometimes carries `nav_args` and sometimes
            # does not would make the model's own "supplied but no seam /
            # seam but not supplied" refusals fire at random.
            if self.nav_args_enabled:
                st = self.nav_arg_stats
                raw = (self._nav_args_by_sid or {}).get(int(ep.episode_id))
                if raw is None or raw[2] <= 0.5:
                    item["nav_args"] = torch.zeros(3, dtype=torch.float32)
                else:
                    dn = (raw[0] - st.distance_mean) / st.distance_std
                    tn = (raw[1] - st.time_mean) / st.time_std
                    item["nav_args"] = torch.tensor([dn, tn, 1.0],
                                                    dtype=torch.float32)
        # ---- --max-speed-input: the map/nav posted-limit ceiling ----------
        # ⛔ ALWAYS EMITTED WHEN THE CHANNEL IS ON, including for a clip
        # with no block — as an EXPLICITLY INVALID row, never a missing key.
        # The `nav_args` rule verbatim: a batch that sometimes carries the
        # key and sometimes does not would make the model's own
        # "supplied but no seam / seam but not supplied" refusals fire at
        # random. A silent 0.0 in the VALUE slot reads as "the limit here is
        # 0 m/s — stop", which is a LIE; the validity slot is what says
        # "no limit known".
        if self.max_speed_enabled:
            raw = (self._max_speed_by_sid or {}).get(int(ep.episode_id))
            v_ms, ok = (0.0, 0.0) if raw is None else raw
            item["v_max_ms"] = torch.tensor(v_ms, dtype=torch.float32)
            item["v_max_valid"] = torch.tensor(ok, dtype=torch.float32)
        # ---- refcv5 WP-6: the obstacle.offline target block ---------------
        # The window's NOW is the last OBSERVED frame -- the same t + w - 1
        # the v7.2 tactical labels above are read at, so the detector and the
        # tactical heads are supervised at ONE instant, not two.
        if self.agent_join is not None:
            item.update(self._agent_item(ep, t + w - 1))
            if self.r7_agent_future:
                item.update(self._agent_future_item(ep, t + w - 1))
        # ---- refcv6 §2: the SAM3 map target at the SAME instant ------------
        # ⛔ `t + w - 1` -- the window's NOW as a STACKED-ROW index, which is
        # what `MapGTStore.raw_frames` converts. The detector, the tactical
        # heads and the map are then supervised at ONE instant, not three.
        # ⭐ `map_ep` travels with it for the same reason `agent_ep` does: the
        # BEV lift geometry is PER CLIP (mount height spans 1.2131-1.6672 m
        # over 554 distinct values in 2,400 clips) and the loss has no episode
        # ids of its own.
        if self.map_store is not None:
            item.update(self._map_item(ep, t + w - 1))
            item["map_ep"] = torch.tensor(int(ep.episode_id), dtype=torch.long)
        # ⭐ refcv7 NEW-2 / A6: the 10 cm target at the SAME instant. Standalone under
        # A6 (no 0.5 m store: `map_ep` travels with the 10 cm target, the per-clip
        # 0.25 m lift needs it); beside a 0.5 m store, asserted against its raw frame.
        if self.map_fine_store is not None:
            item.update(self._map_fine_item(
                ep, t + w - 1, int(item.get("map_raw_frame", -1))))
            item["map_ep"] = torch.tensor(int(ep.episode_id), dtype=torch.long)
        # ---- refcv8 WP-B: the v9 per-frame nav + route checkpoint (v9 SPEC sec. 2.1 key) -----------
        if self.r8_join is not None:
            _j8 = self.r8_join.item(int(ep.episode_id), int(t) + int(w) - 1 + self._raw_offset(ep),
                                    self._now_s(ep, t), speed_mode=self.r8_speed_mode, cons=self.r8_v9_cons)
            item.update({_k: _v for _k, _v in _j8.items() if not _k.startswith(("v9_", "r8_speed_"))})
            if self.r8_speed_mode:
                # X3: the channel's value + validity from the PAST-ONLY column (an unknown row is zeros next to a 0)
                item["v_max_ms"] = _j8["r8_speed_ms"]
                item["v_max_valid"] = _j8["r8_speed_known"].to(torch.float32)
            _tok8 = int(item.pop("r8_nav_token"))
            if self.r8_nav_from_v9:
                item["nav_cmd"] = torch.tensor(R8_V9_NAV_TO_NAV_CMD[_tok8], dtype=torch.long)
                item["nav_valid"] = torch.tensor(True)
            if self.r8_v9_targets:
                # the v9 TARGETS replace v7.2's (frozen v7 ids, D-WPA-2); a G3-excluded clip stays IGNORED, as above
                _x8 = int(ep.episode_id) in self.tactical_excluded_sids
                _ig = torch.tensor(v7l.IGNORE_ID, dtype=torch.long)
                item["lat_v7"] = _ig if _x8 else _j8["v9_lat"]
                item["lon_v7"] = _ig if _x8 else _j8["v9_lon"]
                item["lat_allowed_v7"] = _j8["v9_lat_allowed"] & (not _x8)
                item["lon_allowed_v7"] = _j8["v9_lon_allowed"] & (not _x8)
                # ---- refcv10 P7(b)+(c) R10-REDHOLD (--r10-redhold-labels): the censored HOLD ({HOLD} as the allowed set, exact label stays IGNORE) on the listed (sid, k); OFF: ds._r10_redhold is unset ---- #
                if getattr(self, "_r10_redhold", None) is not None:
                    item["lon_allowed_v7"] = _r10rh.override_lon(self._r10_redhold, int(ep.episode_id), int(t) + int(w) - 1 + self._raw_offset(ep), item["lon_v7"], item["lon_allowed_v7"], _x8)
                if self.tac_goal_targets:
                    item["tac_goal_y"] = _j8["v9_goal_y"]
                    item["tac_goal_w"] = _j8["v9_goal_w"] * (0.0 if _x8 else 1.0)
                    # ---- refcv10 P7(d) R10-LIGHT (--r10-light-labels): goal cell 17 (TRAFFIC_LIGHT_REACT_RED) replaced from the md5-bound store, keyed by clip; OFF: ds._r10_light is unset ---- #
                    if getattr(self, "_r10_light", None) is not None:
                        item["tac_goal_y"], item["tac_goal_w"] = _r10l.override_goal(self._r10_light, int(ep.episode_id), item["tac_goal_y"], item["tac_goal_w"], _x8)
        # ---- refcv9 C3B (--r9-box-depth-aux): B1's depth targets are built HERE, in the DataLoader worker (off the step); OFF: ds._r9_bd is unset ---- #
        if getattr(self, "_r9_bd", None) is not None:
            item.update(_bda.item_targets(item, self._r9_bd))
        # ---- refcv9 C4 (--r9-box-persp-aux / --r9-box-bev2-aux): B2's / B2c's compact targets are built HERE, in the DataLoader worker; OFF: ds._r9_p3 is unset ---- #
        if getattr(self, "_r9_p3", None) is not None:
            item.update(_p3f.item_targets(item, self._r9_p3))
        # ---- refcv9 T1 (--r9-bev-warp): the PAST frames + the PAST poses (rows <= NOW only) are read HERE, in the DataLoader worker; OFF: ds._r9_bw is unset ---- #
        if getattr(self, "_r9_bw", None) is not None:
            item.update(_bw.item_fields(self.episodes, e_i, t + w - 1, self._r9_bw))
        # ---- refcv10 R10-BEV (--r10-bev-sem): the NAVSIM BEV-semantic label of the window's t0 frame, joined on (clip, raw row); ALWAYS both keys when on; OFF: ds._r10_bev is unset ---- #
        if getattr(self, "_r10_bev", None) is not None:
            item.update(_r10b.item_fields(self._r10_bev, int(ep.episode_id), int(t) + int(w) - 1 + self._raw_offset(ep)))
        # ---- refcv10 P1 R10-WPS (--r10-wps): the NAVSIM scene of the window's t0 frame (drivable mask + the future agent boxes at the labelled slots' frames), joined on clip; ALWAYS all four keys when on; OFF: ds._r10_wps is unset ---- #
        if getattr(self, "_r10_wps", None) is not None:
            item.update(_r10w.item_fields(self._r10_wps, int(ep.episode_id), int(t) + int(w) - 1 + self._raw_offset(ep)))
        return item


#: refcv8: v9 `nav_token` {FOLLOW 0, TURN_L 1, TURN_R 2} (v9 SPEC sec. 5.2 order) -> refc.NAV_COMMANDS index
#: {follow 0, left 1, right 2} -- WP-A INTEGRATION.md sec. 3.2 ("the same 3-way index the trainer's nav one-hot
#: already reads"); pinned by tests/test_refcv8_v9_wiring.py against refc.NAV_COMMANDS.
R8_V9_NAV_TO_NAV_CMD = {0: 0, 1: 1, 2: 2}


def _nullctx():
    import contextlib
    return contextlib.nullcontext()


def _synth_episodes(n: int, cfg: refc.RefCConfig, seed: int = 0,
                    min_frames: int = 40, clip_ids=None):
    """CI-only synthetic corpus (unicycle drives, tiny frames). NEVER a
    substitute for the parity cache — refused alongside --data-root.

    ⛔⛔ ``clip_ids`` EXISTS BECAUSE THE SYNTHETIC CORPUS COULD NOT JOIN A LABEL
    BLOB AT ALL, AND THE FAILURE WAS A BARE ``ValueError``, NOT A REFUSAL.
    MEASURED 2026-09-10: ``episode_id`` was the STRING ``f"synth-{e:03d}"``
    while the v7.2/v8 join is ``by_sid = {stable_episode_id(l.clip_id): l}``
    looked up as ``int(e.episode_id)`` (``train`` :4217). So
    ``--synth-episodes --v7-labels`` died with
    ``invalid literal for int() with base 10: 'synth-000'`` — i.e. **no CI or
    local smoke of ANY v7-label channel (nav, tac-goal, nav-args, max-speed)
    was possible**, and the crash looked like a broken flag rather than a
    corpus that structurally cannot carry a label.

    ⇒ When ``clip_ids`` is given, episode ``e`` is stamped with
    ``stable_episode_id(clip_ids[e])`` — a real integer id from a real label
    record — so the join HITS and the channel under test is exercised end to
    end. ⚠️ The FRAMES stay synthetic; this makes the label join real, not the
    perception. A run using it is identifiable from ``config.json``
    (``synth_clip_ids_from_labels``), because a synthetic corpus must never
    masquerade as a training cache.

    ⛔ Default ``None`` keeps the historical string id EXACTLY, so no existing
    CI path, preflight or test moves.

    ``min_frames`` exists because the DEFAULT corpus is too SHORT to carry a
    LAN route and that is not obvious from reading it: T=40 at 2-8 m/s is
    ~8-32 m of total path, while the shortest LAN anchor sits at 20 m ARC-LENGTH
    *beyond* a leak guard of ~2 s x v + 5 m. MEASURED (D-LAN-COV, this package):
    every anchor of every window is masked on the default corpus, so a LAN
    preflight built on it would compute ``goal_str`` over an all-invalid label
    and report a green 0.0 — a loss that exists and cannot learn. The LAN arm
    therefore asks for a corpus long enough for the question to be answerable.
    """
    import types
    from tanitad.data.v2_dataset import stable_episode_id
    if clip_ids is not None and len(clip_ids) < n:
        raise SystemExit(
            f"[v3] ⛔ --synth-episodes {n} but only {len(clip_ids)} label "
            f"clip_ids were supplied to stamp them with. Refusing rather than "
            f"reusing a clip_id twice — two episodes sharing one stable id "
            f"would silently collapse into one label and the join count would "
            f"still read 100 %.")
    g = torch.Generator().manual_seed(seed)
    h, wpx = cfg.encoder.image_hw()
    eps = []
    for e in range(n):
        T = max(min_frames, 40) + 8 * e
        v = 2.0 + 6.0 * torch.rand((), generator=g)
        yr = (torch.rand((), generator=g) - 0.5) * 0.4
        yaw = torch.cumsum(torch.full((T,), float(yr)) * 0.1, dim=0)
        xy = torch.cumsum(
            torch.stack([v * torch.cos(yaw), v * torch.sin(yaw)], -1) * 0.1, 0)
        poses = torch.cat([xy, yaw[:, None],
                           torch.full((T, 1), float(v))], dim=-1)
        eps.append(types.SimpleNamespace(
            frames=(torch.rand(T, cfg.encoder.in_channels, h, wpx,
                               generator=g) * 255).to(torch.uint8),
            actions=torch.zeros(T, 2),
            poses=poses,
            episode_id=(f"synth-{e:03d}" if clip_ids is None
                        else stable_episode_id(str(clip_ids[e])))))
    return eps


# ============================================================================
# Losses — masked 6 s + hierarchy terms
# ============================================================================

def frames_to_device(x: torch.Tensor, device) -> torch.Tensor:
    """THE ONE frame-ingest point of this trainer (training AND held-out eval).

    ``--u8-batches`` ships frames as uint8; here they become the float32 [0,1]
    the encoder expects (``refc.py:994`` — a bare Conv2d stem, no
    normalisation anywhere inside the model) by ``x.float().div_(<0-dim
    tensor 255.0 on x.device>)``: the SAME map as
    ``tanitad.data._contract.to_float_frames`` (``x.float().div(255.0)``,
    ``_contract.py:56``), the division IN PLACE on the fresh fp32 tensor (one
    full-size fp32 allocation fewer on the device — 2.36 GB at the live
    future-frames shape) and by a TENSOR divisor so that CUDA performs a true
    division — bit-identical to the CPU contract over all 256 uint8 values on
    BOTH devices (pinned, with the scalar form's 1-ulp drift as the control,
    in ``tests/test_refc_v3_u8_batches.py``). A float input passes through
    untouched, exactly as ``to_float_frames`` passes it: with the flag OFF
    (the live run, the preflight, every existing dump) this is
    ``x.to(device)`` and nothing else.
    """
    x = x.to(device)
    if x.dtype == torch.uint8:
        # ⛔ A 0-dim DEVICE-TENSOR divisor, NOT the Python scalar 255.0.
        # MEASURED 2026-09-02 (torch 2.11.0+cu128, RTX 4060, exhaustive over
        # the 256 uint8 values): with a Python scalar, CUDA's div kernel takes
        # the multiply-by-reciprocal fast path and 126/256 values land 1 ulp
        # (5.96e-8) off the CPU contract — `to_float_frames` itself, run on
        # CUDA, would silently drift from HEAD's inputs. With a tensor divisor
        # the kernel is a true IEEE division: 0/256 off, on CPU and on CUDA.
        return x.float().div_(torch.full((), 255.0, device=x.device,
                                         dtype=torch.float32))
    return x


def _resolve_rig_cameras(model, ep_ids, n_rows: int):
    """``model._rig_camera`` -> what ``refc_agents.agent_losses`` takes.

    ``None`` / a single ``RigCamera`` pass straight through (every banked arm
    is untouched). A :class:`refc_agents.RigCameraBank` is resolved to a
    per-ROW list using the batch's own ``agent_ep``.

    ⛔ A bank with no ``agent_ep`` in the batch REFUSES. Falling back to the
    bank's default would train the monocular terms against ONE mount pose
    while ``config.json`` says ``mount_pose_scope: PER-CLIP`` -- the M18
    dead-flag defect with the object swapped from a weight to a camera.
    """
    cam = getattr(model, "_rig_camera", None)
    if not isinstance(cam, _refc_agents.RigCameraBank):
        return cam
    if ep_ids is None:
        raise SystemExit(
            "[v3] \u26d4 REFUSING: a PER-CLIP rig camera bank was built "
            "(--agent-rig-extrinsics carries a clip table) but the batch "
            "carries no `agent_ep`. The dataset emits it only alongside the "
            "agent join, so this arm would train the monocular terms against "
            "no camera at all while config.json records mount_pose_scope "
            "PER-CLIP. Pass --agent-join, or use a single-camera "
            "extrinsics file.")
    cams = cam.for_episodes(ep_ids)
    if len(cams) != int(n_rows):
        raise SystemExit(
            "[v3] \u26d4 REFUSING: %d per-clip cameras for %d supervised rows "
            "-- the episode ids were not selected with the same mask as the "
            "targets, so a camera would attach to the wrong clip."
            % (len(cams), int(n_rows)))
    return cams


# ---- A7 (2026-09-19): BatchNorm recalibration for the timm trunk ---------- #
def _bn_recalib_resolve(model):
    """-> ``(core, trunk)``. ⛔ Resolved, never assumed: ``RefCV3Model`` holds the
    trunk at ``core.encoder`` and ``RefCModel`` at ``encoder``."""
    core = getattr(model, "core", model)
    trunk = getattr(core, "encoder", None)
    if trunk is None or not hasattr(trunk, "recalibrate_bn_"):
        raise SystemExit(
            "[v3] ⛔ --trunk-bn-recalib: this model's encoder is %r and cannot "
            "recalibrate. Refusing rather than stamping a recalibration that did "
            "not happen." % type(trunk).__name__)
    return core, trunk


def bn_recalib_trunk_input(core, frames: torch.Tensor) -> torch.Tensor:
    """EXACTLY the tensor ``refc.py``'s forward hands the encoder.

    ⛔ Pinned by ``test_bn_recalib.py``, which captures the encoder's REAL input with
    a forward pre-hook during a real forward and requires ``torch.equal`` -- so if
    the forward's reshape ever changes, recalibration cannot silently keep
    calibrating on a different input from the one the model trains on.
    """
    if bool(getattr(core.cfg, "hierarchy", False)):
        b, w = frames.shape[:2]
        return frames.reshape(b * w, *frames.shape[2:])
    return frames[:, -1]


def _bn_recalib_loader(dl, args):
    """The FIXED recalibration windows, drawn by ``--trunk-bn-recalib-seed``."""
    ds = dl.dataset
    n = int(args.trunk_bn_recalib)
    if n > len(ds):
        raise SystemExit("[v3] ⛔ --trunk-bn-recalib %d exceeds the %d training "
                         "windows" % (n, len(ds)))
    g = torch.Generator().manual_seed(int(args.trunk_bn_recalib_seed))
    idx = sorted(torch.randperm(len(ds), generator=g)[:n].tolist())
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, idx), batch_size=args.batch, shuffle=False,
        num_workers=0, drop_last=False, collate_fn=dl.collate_fn)
    return loader, idx


def _bn_recalib_feed(loader, core, device):
    for b in loader:
        yield bn_recalib_trunk_input(core, frames_to_device(b["frames"], device))


class _RngIsolated:
    """Fork every RNG the recalibration could touch, seeded from the recal seed.

    ⛔ Two properties, both required. (1) Creating a DataLoader ITERATOR draws from
    the global torch RNG even with ``shuffle=False`` (its worker base seed), so
    without the fork the recalibration would SHIFT THE TRAINING RNG STREAM and an ON
    arm would differ from an OFF arm in data order, not only in BN statistics.
    (2) Seeding inside the fork makes any dataset randomness a function of the
    recalibration seed, never of ``--seed``.
    """

    def __init__(self, device, seed):
        self.dev = ([torch.device(device).index or 0]
                    if str(device).startswith("cuda") else [])
        # ``seed=None``: fork WITHOUT reseeding -- every stream is left exactly
        # where it was found (the W-BOOTSTRAP dump pass uses this form).
        self.seed = None if seed is None else int(seed)

    def __enter__(self):
        import random as _r
        self._np, self._py = _np.random.get_state(), _r.getstate()
        self._fork = torch.random.fork_rng(devices=self.dev)
        self._fork.__enter__()
        if self.seed is not None:
            torch.manual_seed(self.seed)
            _np.random.seed(self.seed % (2 ** 32))
            _r.seed(self.seed)
        return self

    def __exit__(self, *exc):
        import random as _r
        try:
            return self._fork.__exit__(*exc)
        finally:
            _np.random.set_state(self._np)
            _r.setstate(self._py)


def _bn_recalib_start(model, dl, args, device, out_dir):
    """Recalibrate once, before step 1. -> ``(loader, stamp)``."""
    import hashlib
    core, trunk = _bn_recalib_resolve(model)
    loader, idx = _bn_recalib_loader(dl, args)
    before = trunk.bn_stats_snapshot()
    with _RngIsolated(device, args.trunk_bn_recalib_seed):
        stamp = trunk.recalibrate_bn_(_bn_recalib_feed(loader, core, device))
    start = trunk.bn_stats_snapshot()
    _atomic_save({"start": start, "before": before, "window_idx": idx},
               out_dir / "bn_recalib_stats.pt")
    stamp.update({
        "n_windows": len(idx), "seed": int(args.trunk_bn_recalib_seed),
        "windows_sha12": hashlib.sha256(
            ",".join(map(str, idx)).encode()).hexdigest()[:12],
        "changed": bool(not torch.equal(before["var"], start["var"])),
        "var_median_before": float(before["var"].median()),
        "var_median_after": float(start["var"].median()),
        "stats_file": "bn_recalib_stats.pt"})
    print("[v3] A7 BN recalibration: %d windows (seed %d, sha12 %s) -> %d batches, "
          "%d trunk images, %d BN layers; median running_var %.6g -> %.6g; "
          "chunking bypassed=%s"
          % (stamp["n_windows"], stamp["seed"], stamp["windows_sha12"],
             stamp["n_batches"], stamp["n_images"], stamp["n_bn"],
             stamp["var_median_before"], stamp["var_median_after"],
             stamp["chunk_bypassed"]), flush=True)
    if not stamp["changed"]:
        raise SystemExit("[v3] ⛔ --trunk-bn-recalib ran and the statistics did NOT "
                         "change -- the pass reached nothing. Refusing to train on it.")
    return loader, stamp


def _bn_recalib_finish(model, loader, args, device, out_dir, run_config, step):
    """The EXACT freeze-held identity, then the measured staleness (A7.4)."""
    from tanitad.models.timm_trunk import bn_staleness
    core, trunk = _bn_recalib_resolve(model)
    bank = torch.load(out_dir / "bn_recalib_stats.pt", weights_only=False)
    end = trunk.bn_stats_snapshot()
    # ⛔ AN IDENTITY, NOT AN ESTIMATE: frozen statistics are never written during
    # training, so the step-N statistics must equal the recalibrated ones BYTE FOR
    # BYTE. Anything else means the freeze did not hold and the arm is not what its
    # stamp says.
    held = bool(torch.equal(bank["start"]["mean"], end["mean"])
                and torch.equal(bank["start"]["var"], end["var"]))
    rec = {"step": int(step), "freeze_held": held, "staleness": None,
           "staleness_error": None}
    try:
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        with _RngIsolated(device, args.trunk_bn_recalib_seed):
            true = trunk.measure_true_bn_stats_(
                _bn_recalib_feed(loader, core, device))
        rec["staleness"] = bn_staleness(end, true)
        bank["true_at_end"] = true
        _atomic_save(bank, out_dir / "bn_recalib_stats.pt")
    except Exception as exc:                         # noqa: BLE001 (recorded)
        rec["staleness_error"] = "%s: %s" % (type(exc).__name__, exc)
    (out_dir / "bn_recalib.json").write_text(json.dumps(rec, indent=1),
                                             encoding="utf-8")
    if isinstance(run_config.get("trunk_bn_recalib"), dict):
        run_config["trunk_bn_recalib"]["final"] = rec
        (out_dir / "config.json").write_text(json.dumps(run_config, indent=1),
                                             encoding="utf-8")
    print("[v3] A7 BN freeze held through %d steps: %s | staleness %s%s"
          % (step, "YES (exact)" if held else "⛔ NO -- the arm is VOID",
             rec["staleness"], "" if rec["staleness_error"] is None
             else " | ⛔ " + rec["staleness_error"]), flush=True)


def _map_banded_loss(model, out: dict, batch: dict, device, extra: dict, with_metrics: bool = True):
    """refcv9 C1 (``--r9-map-banded``): the banded map term, WEIGHTED. Every input is REFUSED rather than skipped, as the 8-way
    term's are: no ``map_banded`` on the forward's perception output is the D-REFCV6-F3-WHITELIST class (the branch ran, its
    channels did not reach the loss). Targets are built on the batch's device from ``batch["map_fine"]`` (the 8-code 10 cm GT the
    refcv8 head trains on). Returns ``w * L`` and emits one telemetry key per channel x band (``map_banded_loss_<ch>_<band>``).
    refcv9 K2 (``--r9-bev-warp-supervise-hist`` with the banded head): the per-band ``unobs`` the loss masks by becomes ``unobs_masks(lift_valid_now | hist_valid)``
    (``bev_warp_flag.supervised_banded_unobs``) and one counter ``n_map_banded_hist_cells_<band>`` is logged; flag OFF: the emitted ``unobs`` itself, no counter."""
    br = model._map_hires
    mb = (out.get("perception") or {}).get("map_banded")
    if mb is None:
        raise SystemExit(
            "[v3] ⛔ --r9-map-banded but the forward's perception output carries no `map_banded`: the banded head did not run "
            "(or the BEV hook did not pass its channels through). Refusing rather than training a head on nothing.")
    if "map_fine" not in batch or "map_fine_label" not in batch:
        raise SystemExit("[v3] ⛔ --r9-map-banded but the batch carries no `map_fine` (ds.enable_map_hires was never called).")
    w = float(getattr(model, "_w_map_hires", 0.0) or 0.0)
    lab = batch["map_fine_label"].to(device)
    sel = lab.nonzero(as_tuple=False).flatten()
    extra["map_hires_n_windows"] = float(lab.shape[0])
    extra["map_hires_n_labelled"] = float(int(lab.sum()))
    if not int(lab.sum()):
        term = sum((z.sum() * 0.0 for z in mb["logits"]), mb["logits"][0].sum() * 0.0)       # a COUNTED zero on the graph
        extra["map_hires"] = term
        extra["n_map_hires_cells"] = 0.0
        return term
    sub = {"logits": [z.index_select(0, sel) for z in mb["logits"]], "unobs": [u.index_select(0, sel) for u in mb["unobs"]]}
    _un_now = sub["unobs"]
    sub["unobs"] = _bw.supervised_banded_unobs(model, out.get("perception") or {}, _un_now, sel, br.banded.geom)       # refcv9 K2 (T1h + banded): unobs_masks(lift_valid_now | hist_valid); OFF: the emitted list itself (bit-identical)
    if sub["unobs"] is not _un_now:                                  # T1h ON only: per band, the coarse cells the history turned from unobserved to observed (a LIVE counter in the run's own log)
        for _bn, _a, _b in zip(_mband.BAND_NAMES, _un_now, sub["unobs"]):
            extra["n_map_banded_hist_cells_%s" % _bn] = float((_a & ~_b).sum())
    tg = _mband.build_banded_targets(batch["map_fine"].to(device).index_select(0, sel),
                                     x_max_m=float(br.cfg.x_max_m), y_half_m=float(br.cfg.y_half_m),
                                     near_m=float(br.cfg.banded_near_m))     # E1-NEAR20: the targets' bands = the BUILT head's (10 = the tip)
    row = _mband.banded_map_loss(sub, tg, with_metrics=bool(with_metrics))
    extra["map_hires"] = row["loss"]
    extra["n_map_hires_cells"] = float(sum(row["map_banded_n_%s" % b] for b in _mband.BAND_NAMES))
    extra["n_map_hires_cells_seen"] = float(sum(int(t["seen"].sum()) for t in tg))
    for k, v in row.items():
        if k != "loss":
            extra[k] = v
    return w * row["loss"]


def _map_hires_loss(model, out: dict, batch: dict, device, extra: dict,
                    with_metrics: bool = True):
    """refcv7 NEW-2 + A6 (SPEC_REFCV7 §6.2, §11): the 10 cm map term, WEIGHTED, or None.

    Returns ``None`` when the branch is not built (``--map-hires off``: nothing
    below runs, nothing is logged, the graph is the tip's). Otherwise every input is
    REFUSED rather than skipped:

    * ⛔⛔ ``out["fmap_s8"]`` is None -- THE D-REFCV6-F3-WHITELIST CLASS. refcv6's F3
      cascade loss was skipped for 34,500 steps because the forward did not pass
      its per-stage outputs through and the consumer read ``out.get(...)``. The
      stride-8 map is exactly such a pass-through (``refc.py``,
      ``RefCModel.DECODER_PASSTHROUGH``), so a missing one is a SystemExit here, on
      the first step, not a branch that trains nothing;
    * no 10 cm logits on ``out["perception"]``: under A6 the branch runs INSIDE the
      forward (``refc_v3.RefCV3Model._bev_hook``) -- ONE lift, whose encoder is also
      every BEV consumer's -- and a forward that did not run it cannot be patched up
      here by a second, separate pass;
    * no ``map_fine`` in the batch (the dataset's 10 cm store was never attached).
    """
    br = getattr(model, "_map_hires", None)
    w = float(getattr(model, "_w_map_hires", 0.0) or 0.0)
    if br is None and w == 0.0:
        return None
    if br is None or w <= 0.0:
        raise SystemExit(
            "[v3] ⛔ map-hires: the branch and its weight disagree (built=%s, "
            "w=%.4g) -- a trainer wiring error, not an argv one." % (br is not None, w))
    if out.get("fmap_s8") is None:
        raise SystemExit(
            "[v3] ⛔ --map-hires on but `out['fmap_s8']` is None: the stride-8 map "
            "did not reach the loss (tap off, or the forward did not pass it "
            "through). This is the D-REFCV6-F3-WHITELIST class -- refusing rather "
            "than training a 10 cm head on nothing while config.json stamps it.")
    if bool(getattr(model, _mbf.MODEL_ATTR, False)):          # refcv9 C1 (--r9-map-banded); OFF: never entered.  refcv9 K2: T1h's OR is taken INSIDE `_map_banded_loss` (`_bw.supervised_banded_unobs`)
        _bterm = _map_banded_loss(model, out, batch, device, extra, with_metrics)
        return _f1.add_pv_aux(model, out, batch, device, extra, _bterm)       # refcv9 F1 (--r9-map-pv-aux): + w * the image-plane aux; OFF: `_bterm` itself
    pout = out.get("perception") or {}
    if pout.get("map_hires_logits") is None or pout.get("map_hires_lift_valid") is None:
        raise SystemExit(
            "[v3] ⛔ --map-hires on but the forward's perception output carries no "
            "10 cm logits: the ONE lift did not run in the forward (no BEV hook, or "
            "no 0.25 m geometry passed as perception_grid/perception_valid).")
    if "map_fine" not in batch or "map_fine_label" not in batch:
        raise SystemExit(
            "[v3] ⛔ --map-hires on but the batch carries no `map_fine`: the "
            "dataset's 10 cm store was never attached (ds.enable_map_hires).")
    logits = pout["map_hires_logits"]
    lab = batch["map_fine_label"].to(device)
    sel = lab.nonzero(as_tuple=False).flatten()
    extra["map_hires_n_windows"] = float(lab.shape[0])
    extra["map_hires_n_labelled"] = float(int(lab.sum()))
    _w_fp = float(getattr(model, _mfp.MODEL_ATTR, 0.0) or 0.0)    # refcv9 --w-map-fp (absent: 0, nothing below)
    if not int(lab.sum()):
        # a COUNTED zero on the branch's own graph, never an absent key
        term = logits.sum() * 0.0
        extra["map_hires"] = term
        extra["n_map_hires_cells"] = 0.0
        if _w_fp > 0.0:
            extra[_mfp.LOSS_KEY] = logits.sum() * 0.0
            extra[_mfp.COUNT_KEY] = 0.0
        return term
    lv = (pout["map_hires_lift_valid"].index_select(0, sel)
          if bool(getattr(model, "_map_lift_valid_mask", True)) else None)
    _lv_now = lv
    lv = _bw.supervised_lift_valid(model, pout, lv, sel)       # refcv9 T1h (--r9-bev-warp-supervise-hist): lift_valid_now | hist_valid; OFF: lv itself (bit-identical)
    if lv is not _lv_now:                                      # T1h ON only: how many 0.25 m cells the history widened the supervision by (a LIVE counter in the run's own log)
        extra["n_map_hires_hist_cells025"] = float((lv & ~_lv_now).sum())
    row = _mhr.map_hires_loss_row(
        logits.index_select(0, sel),
        batch["map_fine"].to(device).index_select(0, sel),
        class_weight=getattr(model, "_map_hires_class_weight", None),
        lift_valid_025=lv,
        # the DECLARED rule, read off the BUILT branch config (G-DVB checks it)
        decision_rule=str(br.cfg.decision_rule),
        # ⭐ refcv7 diagnostics F1/F2: None unless --map-hires-class-thresholds (then the row also
        # carries the thresholded + 2-cell-tolerant keys; no existing key changes)
        class_thresholds=getattr(model, "_map_hires_class_thresholds", None),
        # ⭐ refcv7 step-cost lever 2 (2026-09-28): the per-class 10 cm signal is PURE
        # (no_grad, no RNG) and only a LOG row reads it -- compute it on logged steps only.
        with_metrics=bool(with_metrics))
    extra["map_hires"] = row["loss"]
    for k, v in row.items():
        if k != "loss":
            extra[k] = v
    if _w_fp > 0.0:
        # ⭐ refcv9 --w-map-fp (PI 2026-10-27): the near-field corridor's false-positive mass on GT-drivable cells, on
        # the SAME labelled windows and codes as the CE (tanitad/train/map_precision.py); logged every step
        _fp = _mfp.map_fp_loss(logits.index_select(0, sel), batch["map_fine"].to(device).index_select(0, sel),
                               x_max_m=float(br.cfg.x_max_m), y_half_m=float(br.cfg.y_half_m))
        extra[_mfp.LOSS_KEY] = _fp["loss"]
        extra[_mfp.COUNT_KEY] = float(_fp["n_cells"])
        return w * row["loss"] + _w_fp * _fp["loss"]
    return w * row["loss"]


def _eval_row_from_acc(acc: dict, nb_e: int, model) -> dict:
    """The in-run eval row: the MEAN over the eval batches of every scalar the loss
    emitted, rounded to 5 dp as it always was -- EXCEPT the refcv7 NEW-2 per-class
    10 cm signal (``map_hires_*``), which is kept exact (a rare class's gradient norm
    is ~1e-6; 5 dp would write the 0.0 that reads as "no signal").

    ⭐ With the 10 cm branch built, the row also carries the POOLED per-class IoU
    (``mean inter / mean union == sum / sum``) and loss share for ALL 8 classes x
    EVERY 20 m band of the declared extent (``map_head_hires.derived_per_class``;
    SPEC_REFCV7 A3 G-DVB logging: drivable-only FAILS; §11.2: every band, never
    dropped -- 8 x 5 = 40 ``eval_map_hires_iou_*`` keys at the A7 extent).
    Factored out of ``train`` so the row is testable."""
    erow = {f"eval_{k}": (v / nb_e if _mhr.is_exact_log_key(k)
                          else round(v / nb_e, 5))
            for k, v in acc.items()}
    if getattr(model, "_map_hires", None) is not None:
        erow.update(_mhr.derived_per_class(erow, prefix="eval_",
                                           band_keys=_mhr.band_keys_of(model)))
    return erow


def _ema_eval_row(model, ema, eval_dl, args, device, det_gates=None, det_nms_cfg=None, det_zh_cfg=None) -> dict:
    """refcv8 R8-WARMUP: the in-run eval row of the EMA WEIGHTS -- the same aggregate metrics as the live block of
    ``train()`` (the loss means, the pooled detection grid / NMS census / gated census), every key prefixed ``ema_``.

    ``ema.swapped_in(model)`` puts the EMA weights into the model for the pass and takes the live ones back on ANY
    exit; the pass is RNG-isolated, so evaluating the EMA moves nothing the training stream reads (the run with
    ``--ema-decay`` is the run without it, step for step). The calibration and per-window-dump passes of the live block
    are not repeated. A failure inside is returned as ``{"ema_eval_error": ...}`` (an in-run eval never takes the run
    down) -- but a swap that did NOT come back is fatal: continuing would train the EMA weights."""
    acc, nb_e, det_packs, err = {}, 0, {}, None
    model.eval()
    try:
        with ema.swapped_in(model), _RngIsolated(device, None), torch.no_grad():
            for eb in eval_dl:
                if nb_e >= args.eval_batches:
                    break
                el = compute_losses_v3(model, eb, device, mode=args.mode, ablate_frames=args.ablate_frames)
                for k, v in el.items():
                    if torch.is_tensor(v) and v.ndim == 0:
                        acc[k] = acc.get(k, 0.0) + float(v.detach())
                    elif isinstance(v, (int, float, bool)):
                        acc[k] = acc.get(k, 0.0) + float(v)
                for _hd in _det_metrics.HEADS:
                    if el.get(f"_det_pack_{_hd}"):
                        det_packs.setdefault(_hd, []).extend(el[f"_det_pack_{_hd}"])
                nb_e += 1
    except Exception as exc:          # noqa: BLE001 (by design: a diagnostic never takes the run down)
        import traceback
        traceback.print_exc()
        err = f"{type(exc).__name__}: {exc}"
    finally:
        model.train()
    if ema.swapped:
        raise SystemExit("[v3] ⛔ the EMA swap-out did not complete: the model still holds the EMA weights. "
                         "Training on them would be silent corruption; refusing to continue.")
    if err is not None:
        return {"ema_eval_error": err, "ema_eval_batches_done": nb_e}
    if not nb_e:
        return {"ema_eval_error": "the eval loader yielded no batch", "ema_eval_batches_done": 0}
    erow = _eval_row_from_acc(acc, nb_e, model)
    for _hd, _pk in det_packs.items():
        for _dk, _dv in _det_metrics.summarise(_pk, _hd).items():
            erow[_dk] = None if (isinstance(_dv, float) and _dv != _dv) else round(float(_dv), 5)
        for _dk, _dv in _det_metrics.gated_census_keys(_pk, _hd, det_gates).items():
            erow[_dk] = None if (isinstance(_dv, float) and _dv != _dv) else round(float(_dv), 5)
        for _dk, _dv in _wpc_eval_keys(_pk, _hd, det_nms_cfg, det_zh_cfg).items():
            erow[_dk] = None if (isinstance(_dv, float) and _dv != _dv) else round(float(_dv), 5)
    return {f"ema_{k}": v for k, v in erow.items()}


def _resume_ema_guard(state: dict, args):
    """refcv8 R8-WARMUP: what a RESUME may do with the EMA and the B1 guard -> ``(ema_state, b1_state)``.

    A resume must continue the same experiment, so every mismatch REFUSES (never silently re-initialises or drops):
    ``--ema-decay > 0`` on a checkpoint without ``ema`` (a re-initialised EMA is an average over a different run);
    ``--ema-decay 0`` on a checkpoint WITH one (the flag was lost from the launch line); the guard armed on a checkpoint
    that carries no guard state, or carries one the argv does not match (the guard decides once, from step 0)."""
    d = getattr(args, "ema_decay", 0.0)
    d = 0.0 if d is None else float(d)
    ema_sd, b1_sd = state.get("ema"), state.get("b1_guard")
    if d > 0.0 and ema_sd is None:
        raise SystemExit(
            "[v3] ⛔ resume REFUSED: --ema-decay %g but ckpt.pt carries no EMA state. Re-initialising the shadow from the "
            "current weights would average a different run than the one the flag declares." % d)
    if d == 0.0 and ema_sd is not None:
        raise SystemExit(
            "[v3] ⛔ resume REFUSED: ckpt.pt carries an EMA (decay %r, %s updates) but --ema-decay is 0. The flag was "
            "dropped from the launch line; resuming would silently discard the average." %
            (ema_sd.get("decay"), ema_sd.get("num_updates")))
    ref = getattr(args, "b1_guard_ref_ap2m", None)
    if ref is None and b1_sd is not None:
        raise SystemExit("[v3] ⛔ resume REFUSED: ckpt.pt carries B1-guard state but --b1-guard-ref-ap2m is not set.")
    if ref is not None:
        if b1_sd is None:
            raise SystemExit("[v3] ⛔ resume REFUSED: --b1-guard-ref-ap2m is set but ckpt.pt carries no guard state; the "
                             "guard decides once, from step 0 of the run it guards.")
        gs = _wema.B1_DEFAULT_STEP if getattr(args, "b1_guard_step", None) is None else int(args.b1_guard_step)
        if float(b1_sd.get("ref_ap2m")) != float(ref) or int(b1_sd.get("guard_step")) != gs:
            raise SystemExit("[v3] ⛔ resume REFUSED: the checkpoint's B1 guard (ref %r, step %r) is not the argv's "
                             "(ref %r, step %r)." % (b1_sd.get("ref_ap2m"), b1_sd.get("guard_step"), float(ref), gs))
    return ema_sd, b1_sd


def _p10_identity(dec) -> "dict | None":
    """v8F alpha-1: ``{"path", "file_sha256", "content_sha256", "meta"}`` of the P10, or ``None`` when there is none.

    Two readers, deliberately different facts. On the BUILT decoder (``AnchoredDiffusionDecoder``, which has a
    ``p10`` attribute -- ``None`` when absent) it is read off the LIVE BUFFERS, never off argv. On a DECODER CONFIG
    (``DecoderConfig``: no ``p10`` attribute) it is the INTENT -- the file the config names, loaded and hashed here --
    which ``assert_seams_are_built`` then compares to the built one."""
    if hasattr(dec, "p10"):
        p10 = dec.p10
        if p10 is None:
            return None
        return {"path": str(p10.source), "file_sha256": str(p10.file_sha), "content_sha256": str(p10.content_sha()),
                "variant": str(p10.variant), "meta": dict(p10.meta)}
    _mode = str(getattr(dec, "residual_prior", "off"))
    if _mode not in _kp.P10_MODES:
        return None
    from tanitad.models.p10_prior import load_frozen_p10
    f = load_frozen_p10(getattr(dec, "p10_prior_path"), expect_file_sha256=getattr(dec, "p10_prior_sha256") or None,
                        variant=("pose" if _mode == _kp.P10_POSE_MODE else "steer"))
    return {"path": str(f.source), "file_sha256": str(f.file_sha), "content_sha256": str(f.content_sha()),
            "variant": str(f.variant), "meta": dict(f.meta)}


def _p10_ckpt_extra(model) -> dict:
    """The key ``ckpt.pt`` gains on a p10 build ({} otherwise: every other checkpoint, key for key). The P10 weights
    are NOT in ``model.state_dict()`` (non-persistent buffers), so the checkpoint carries their IDENTITY."""
    idn = _p10_identity(getattr(getattr(model, "core", model), "decoder", None))
    return {} if idn is None else {"p10_prior": {k: idn[k] for k in ("file_sha256", "content_sha256")}}


def _resume_p10_guard(state: dict, model) -> None:
    """A resume continues the SAME experiment: the checkpoint's P10 identity must be the built model's. Both
    directions REFUSE (a p10 checkpoint into a non-p10 build, a non-p10 checkpoint into a p10 build, or a different
    P10), BEFORE any state is loaded."""
    have = state.get("p10_prior")
    idn = _p10_identity(getattr(getattr(model, "core", model), "decoder", None))
    if (have is None) != (idn is None):
        raise SystemExit("[v3] ⛔ resume REFUSED: ckpt.pt %s a P10 identity but this build %s a P10 prior -- the "
                         "resumed run would be a different experiment." %
                         ("carries" if have is not None else "carries no",
                          "has no" if idn is None else "HAS"))
    if idn is not None:
        for k in ("file_sha256", "content_sha256"):
            if str(have.get(k)) != str(idn[k]):
                raise SystemExit("[v3] ⛔ resume REFUSED: ckpt.pt P10 %s %s != the built P10's %s." %
                                 (k, str(have.get(k))[:16], str(idn[k])[:16]))


def _ema_ckpt_extra(ema, b1) -> dict:
    """The keys ``ckpt.pt`` gains when the EMA is on ({} when off: the tip's checkpoint, key for key)."""
    if ema is None:
        return {}
    out = {"ema": ema.state_dict()}
    if b1 is not None:
        out["b1_guard"] = dict(b1)
    return out


def _opt_param_names(model, opt) -> list:
    """The names of the optimizer's registered parameters, in OPTIMIZER-ID order -- the ``param_names`` key of
    ``ckpt.pt`` that ``stack/scripts/zerograd_gate.py`` reads to name an untrained parameter EXACTLY.

    ``Optimizer.state_dict()`` numbers the parameters by walking ``param_groups`` in order, so this walks them the
    same way and looks each tensor up by identity in ``model.named_parameters()``. That is NOT the same list as
    ``[n for n, _ in model.named_parameters()]``: ``--opt dd`` puts the encoder group FIRST, and a frozen parameter
    is registered by the ``adam`` path (``model.parameters()``) but absent from the ``dd`` path. A tensor the
    optimizer holds that the model does not name gets ``<unnamed:i>`` (the gate then reports it as such rather
    than guessing). Names only: no tensors, so the cost per save is a list of ~350 short strings."""
    by_id = {id(p): n for n, p in model.named_parameters()}
    out = []
    for g in opt.param_groups:
        for p in g["params"]:
            out.append(by_id.get(id(p), "<unnamed:%d>" % len(out)))
    return out


# ---- RNG-RESUME (MM 207ebd, 2026-11-03): a resumed run must equal the uninterrupted run ------------------------- #
# ⛔⛔ THE DEFECT, MEASURED BY C6 (superseded_by_int1_hold_r9_c6/HANDOFF.md): `ckpt.pt` carried NO RNG state and
# `train()` re-seeds from `--seed` at launch, so a relaunched run's losses differed from the uninterrupted run's
# (92.78 vs 148.98 at step 5, same lr). The DATA ORDER already resumed (`data_pos`); the stochastic draws did not
# (diffusion noise, dropout, scheduled-sampling coins, the DataLoader iterator's base seed). Every arm under
# `supervise_run.sh` (MAX_RELAUNCH=4) therefore silently became a DIFFERENT run after a relaunch -- training variance
# the paired bootstrap cannot see (H-ESTIM-SEED-1).
# ⭐ THE FIX, in four parts:
#   (1) every checkpoint the trainer resumes from (`ckpt.pt`, `ckpt_full_<s>.pt`) carries `ckpt["rng"]`: the torch CPU
#       + CUDA streams, numpy's and python's global streams, and every model-owned dedicated generator (the refcv8
#       `R8Generator`'s `_g` dict) -- plain tensors / ints / floats, so `torch.load(weights_only=True)` reads it;
#   (2) `train()` restores it LAST: after every launch-time seeding / consumption (`torch.manual_seed`, the model's init
#       draws, `iter(dl)`, which DRAWS the worker base seed from the global stream even at `--workers 0`), immediately
#       before the first step -- so the restored state is the one the next step consumes;
#   (3) the in-training eval is STREAM-NEUTRAL (`EVAL_STREAM_NEUTRAL`): the checkpoint is written BEFORE the eval (load-
#       bearing, see the loop) and the eval draws from the global stream, so without this a relaunch from an eval-
#       coinciding checkpoint (every full run: --save-every 500 = --eval-every 500) resumed from a stream the
#       uninterrupted run had already moved past. The W-BOOTSTRAP dump and the calibration pass were made neutral the
#       same way (`_RngIsolated`); the aggregate eval was the remaining one;
#   (4) an OLD checkpoint (no `rng`) still resumes, with a WARNING naming the missing key -- never a silent re-seed.
# ⚠️ SCOPE. Exact on CPU (the tiny rig, `tests/test_resume_rng.py`). On CUDA the stream is restored but atomicAdd
# kernels are not bitwise-deterministic run to run, so GPU bit-exactness is not claimed. DataLoader workers: this
# trainer's datasets draw NO RNG in `__getitem__` (every generator in the data path is a private, seeded one), so
# worker-side streams are inert and the resume is exact at `--workers > 0` too; a dataset that DID draw would restart
# its worker streams at the resume (persistent workers seed once, from the base seed of the FIRST iterator).
RNG_CKPT_KEY = "rng"
RNG_SCHEMA = "trainer-rng/1"
#: wrap the aggregate in-training eval (and the B1 catch-up eval) so it leaves the training stream where it found it.
#: True = a resume from an eval-coinciding checkpoint is exact; False = the tip's behaviour (an eval-on uninterrupted run
#: keeps the eval's draws in its training stream, and such a resume diverges). Changes eval-ON trajectories only.
EVAL_STREAM_NEUTRAL = True


def _dedicated_generator_owners(model) -> dict:
    """``{"<module path>:<attr>": owner}`` for every object a module holds whose ``_g`` is a dict of ``torch.Generator``
    (the refcv8 ``R8Generator`` duck type -- the same walk ``grad_share._dedicated_generators`` does, with a STABLE key)."""
    out = {}
    named = getattr(model, "named_modules", None)
    if named is None:
        return out
    for mname, mod in named():
        for attr, v in list(vars(mod).items()):
            g = getattr(v, "_g", None)
            if isinstance(g, dict) and hasattr(v, "get") and all(isinstance(x, torch.Generator) for x in g.values()):
                out[f"{mname}:{attr}"] = v
    return out


def rng_state_capture(model=None) -> dict:
    """Every random stream the training loop consumes, as plain data (tensors / ints / floats / strings).
    READ-ONLY: it consumes nothing, so an uninterrupted run's stream is unchanged by saving it."""
    import random as _r
    npk = _np.random.get_state()
    py = _r.getstate()
    cuda = None
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        cuda = [s.detach().cpu().clone() for s in torch.cuda.get_rng_state_all()]
    return {"schema": RNG_SCHEMA,
            "torch_cpu": torch.get_rng_state().clone(),
            "torch_cuda": cuda,
            "numpy": {"alg": str(npk[0]), "keys": [int(x) for x in npk[1]], "pos": int(npk[2]),
                      "has_gauss": int(npk[3]), "cached_gaussian": float(npk[4])},
            "python": {"version": int(py[0]), "internal": [int(x) for x in py[1]],
                       "gauss_next": None if py[2] is None else float(py[2])},
            "dedicated": {k: {dk: g.get_state().detach().cpu().clone() for dk, g in o._g.items()}
                          for k, o in _dedicated_generator_owners(model).items()}}


def rng_state_restore(state: dict, model=None) -> dict:
    """Put every stream back as ``rng_state_capture`` found it -> ``{"restored": [...], "skipped": {stream: reason}}``.
    Each stream is restored on its own: one that cannot be (CUDA device count changed, a generator on a device this
    process lacks) is NAMED in ``skipped`` and never aborts the others, and never passes silently."""
    import random as _r
    rep = {"restored": [], "skipped": {}}
    if not isinstance(state, dict) or state.get("schema") != RNG_SCHEMA:
        rep["skipped"]["*"] = "unknown RNG schema %r (this build reads %r)" % (
            state.get("schema") if isinstance(state, dict) else type(state).__name__, RNG_SCHEMA)
        return rep

    def _cpu(t):                       # `torch.load(map_location=<cuda>)` moves the state tensors; a state must be a CPU ByteTensor
        return t.detach().to("cpu", dtype=torch.uint8)
    try:
        owners = _dedicated_generator_owners(model)
        for k, saved in (state.get("dedicated") or {}).items():
            o = owners.get(k)
            if o is None:
                rep["skipped"]["dedicated:" + k] = "no such generator owner in this model"
                continue
            for dk in [dk for dk in o._g if dk not in saved]:
                del o._g[dk]                       # created since the checkpoint (e.g. at launch): re-created fresh on use, as it was
            for dk, st in saved.items():
                o.get(dk).set_state(_cpu(st))
            rep["restored"].append("dedicated:" + k)
    except Exception as e:                                         # noqa: BLE001 -- recorded, never silent
        rep["skipped"]["dedicated"] = "%s: %s" % (type(e).__name__, str(e)[:160])
    try:
        n = state["numpy"]
        _np.random.set_state((n["alg"], _np.asarray(n["keys"], dtype=_np.uint32), int(n["pos"]),
                              int(n["has_gauss"]), float(n["cached_gaussian"])))
        rep["restored"].append("numpy")
    except Exception as e:                                         # noqa: BLE001
        rep["skipped"]["numpy"] = "%s: %s" % (type(e).__name__, str(e)[:160])
    try:
        p = state["python"]
        _r.setstate((int(p["version"]), tuple(int(x) for x in p["internal"]), p["gauss_next"]))
        rep["restored"].append("python")
    except Exception as e:                                         # noqa: BLE001
        rep["skipped"]["python"] = "%s: %s" % (type(e).__name__, str(e)[:160])
    try:
        torch.set_rng_state(_cpu(state["torch_cpu"]))
        rep["restored"].append("torch_cpu")
    except Exception as e:                                         # noqa: BLE001
        rep["skipped"]["torch_cpu"] = "%s: %s" % (type(e).__name__, str(e)[:160])
    cu = state.get("torch_cuda")
    if cu is not None:
        try:
            if not torch.cuda.is_available():
                rep["skipped"]["torch_cuda"] = "the checkpoint carries %d CUDA stream(s); this process has no CUDA" % len(cu)
            elif len(cu) != torch.cuda.device_count():
                rep["skipped"]["torch_cuda"] = "the checkpoint carries %d CUDA stream(s); this process has %d device(s)" % (
                    len(cu), torch.cuda.device_count())
            else:
                torch.cuda.set_rng_state_all([_cpu(s) for s in cu])
                rep["restored"].append("torch_cuda[%d]" % len(cu))
        except Exception as e:                                     # noqa: BLE001
            rep["skipped"]["torch_cuda"] = "%s: %s" % (type(e).__name__, str(e)[:160])
    return rep


def _rng_ckpt_extra(model) -> dict:
    """The ONE key every resumable checkpoint gains (``ckpt.pt`` and ``ckpt_full_<s>.pt`` alike, so G-CKPT's
    key-set equality holds): ``{"rng": ...}``."""
    return {RNG_CKPT_KEY: rng_state_capture(model)}


def _ckpt_payload(model, opt, step, dpos, n_windows, args, ema, b1) -> dict:
    """The ``ckpt.pt`` dict for the B1 guard's RE-SAVE -- the same payload as the loop's own save (the tip's four keys
    ``model``, ``opt``, ``step``, ``data_pos`` plus ``param_names`` and ``_ema_ckpt_extra``), written a second time once the guard has
    decided, because the loop saves BEFORE it evals (see ``train``). The loop's own save stays inline, textually, because
    ``tests/test_refc_v3_save_before_eval.py`` pins its position; ``tests/test_refcv8_ema_guard.py`` pins that the two
    payloads have the same keys and ``data_pos``."""
    return {"model": model.state_dict(),
            "opt": opt.state_dict(), "step": step,
            "data_pos": {"scheme": ResumableEpochSampler.SCHEME,
                         "epoch": int(dpos["epoch"]),
                         "batch": int(dpos["batch"]),
                         "n": n_windows, "seed": int(args.seed),
                         "batch_size": int(args.batch)},
            "param_names": _opt_param_names(model, opt),
            **_bdc.ckpt_extra(model), **_r10d.ckpt_extra(model), **_ema_ckpt_extra(ema, b1), **_mdc.ckpt_extra(model), **_p10_ckpt_extra(model), **_rng_ckpt_extra(model)}


def _ema_summary_extra(ema, b1) -> dict:
    """The keys ``summary.json`` gains when the EMA is on ({} when off)."""
    if ema is None:
        return {}
    out = {"ema_decay": ema.decay, "ema_num_updates": int(ema.num_updates)}
    if b1 is not None:
        out["b1_guard"] = dict(b1)
    return out


def _save_ema_model(ema, model, step: int, path) -> None:
    """The model-only EMA file (``{"model": <state_dict with EMA values>, "step", "ema_decay", "num_updates"}``) --
    the same layout as the ``ckpt_<milestone>.pt`` files, so every loader that takes one takes this."""
    _atomic_save({"model": ema.model_state_dict(model), "step": int(step), "ema_decay": ema.decay,
                "num_updates": int(ema.num_updates), "kind": "ema_model_only"}, path)


def _train_row_scalars(losses: dict, model) -> dict:
    """The scalars of one TRAINING log row: every 0-dim tensor / plain number the loss
    emitted, rounded to 5 dp as it always was -- EXCEPT the refcv7 NEW-2 keys
    (``map_head_hires.is_exact_log_key``: the 10 cm loss ``map_hires`` and its
    per-class statistics), which stay exact. With the 10 cm branch built, the row
    also carries the per-class x band IoU (both rules) and loss shares
    (``derived_per_class``; never drivable-only). Factored out of ``train`` so the
    row is testable; with ``--map-hires off`` it is the tip's row, key for key."""
    def _val(k, v):
        f = float(v.detach()) if torch.is_tensor(v) else float(v)
        return f if _mhr.is_exact_log_key(k) else round(f, 5)
    row = {k: _val(k, v) for k, v in losses.items()
           if (torch.is_tensor(v) and v.ndim == 0)
           or isinstance(v, (int, float, bool))}
    if getattr(model, "_map_hires", None) is not None:
        row.update(_mhr.derived_per_class(row, band_keys=_mhr.band_keys_of(model)))
    return row


def compute_losses_v3(model: v3.RefCV3Model, batch: dict, device: str,
                      mode: str = "diffusion",
                      ablate_frames: bool = False,
                      log_metrics: bool = True) -> dict:
    if getattr(getattr(model, "core", None), "_perc_rig", False):    # refcv9 C7 (--r9-perc-rig); OFF: never entered
        return compute_losses_perc_rig(model, batch, device, mode=mode, ablate_frames=ablate_frames,
                                       log_metrics=log_metrics)
    # ⭐ refcv9 R9-PF CALIBRATION STAGE: the frozen model runs its INFERENCE path (eval: no ego / prior / conditioning
    # dropout, no teacher) so the head is fitted on the features it will read at deployment; only the head's own
    # BatchNorm accumulates its standardisation statistics. OFF (or not training): this block is not entered.
    if model.training and _r9p.calib_stage_active(model):
        model.eval()
        model.r9_prog.train()
        try:
            return compute_losses_v3(model, batch, device, mode=mode, ablate_frames=ablate_frames,
                                     log_metrics=log_metrics)
        finally:
            model.train()
    cfg = model.cfg
    core = cfg.core
    # refcv8 SPEC_WPB_LADDER: the information control of a regression arm (training only; roll-by-one, no RNG)
    if model.training and getattr(model, "_r8_roll_targets", None):
        batch = r8train.roll_targets(batch, model._r8_roll_targets)
    # --u8-batches: uint8 in flight -> float32 [0,1] HERE, on the device, by
    # the contract's own /255 (frames_to_device). Float batches pass through.
    frames = frames_to_device(batch["frames"], device)
    fut_frames = frames_to_device(batch["future_frames"], device)
    _r9ph.maybe_apply_(model, frames, fut_frames)       # refcv9 C10 --r9-photometric: IN PLACE, one draw per sample, TRAINING forward only (OFF / eval: nothing)
    # ⛔⛔ THE DELIBERATE-REGRESSION LEVER (rig only, `--ablate-frames`).
    # Replace the OBSERVED window with a scalar constant, so every sample sees
    # the SAME information-free image. The arm keeps every ego channel and
    # therefore can ONLY solve the task by echoing its own dynamics — it is an
    # echo BY CONSTRUCTION, and `TanitAD_ValidateAIDesign` §2 requires it: if
    # the anti-echo gate does not FAIL this arm, a PASS on the real arm means
    # nothing.
    # ⚠️ CONSTANT, NOT ZERO, and not noise. Zeros push the trunk's activation
    # statistics off-distribution, so a failure could be read as "the encoder
    # broke" rather than "the scene carries nothing"; fresh noise per step
    # would make the input a random variable the model can average out, which
    # is a DIFFERENT ablation. A constant removes exactly the information and
    # nothing else. ⛔ `fut_frames` is deliberately NOT ablated: it is the
    # LAW auxiliary's TARGET, and ablating a target changes the objective
    # rather than the input — a second lever hidden inside the first.
    if ablate_frames:
        frames = torch.full_like(frames, float(frames.mean()))
    fut_ext = batch["future_poses_ext"].to(device)          # [B, 60, 4]
    fut_valid = batch["future_valid_ext"].to(device)        # [B, 60] bool
    pose_last = batch["pose_last"].to(device)
    nav_cmd = batch["nav_cmd"].to(device)
    nav_valid = batch["nav_valid"].to(device)
    # ⭐ D-GSTR-1 P3 (E13b): the nav command's range and time, if the loader
    # emitted them. Absent from the batch = the channel is off, and the model
    # REFUSES the mismatch in either direction rather than dropping it.
    nav_args = (batch["nav_args"].to(device) if "nav_args" in batch else None)
    # ⭐⭐ E16 — the map/nav posted-limit ceiling, if the loader emitted it.
    # ⛔ THE REVERSE REFUSAL LIVES HERE, where the BATCH is the fact. A build
    # that asked for the seam and is handed a batch without the key would
    # train the conditioner on nothing while `config.json` stamps the edge —
    # the false-provenance class `assert_seams_are_built` exists to close.
    # ⛔ refcv6 §5 SHARES THE `v_max_ms` BATCH KEY, and that is safe ONLY
    # because the two channels are mutually exclusive: `_pin_refcv6_tactical`
    # and `RefCV3Model.__init__` both refuse `--max-speed-input` together with
    # `--max-speed-input-v6`. What travels in the key is the RAW m/s value in
    # both cases; the LADDER that turns it into a condition differs, lives on
    # the model, and is applied exactly once there.
    v_max_ms = v_max_valid = None
    _vmax_on = (bool(getattr(cfg, "max_speed_input", False))
                or bool(getattr(cfg, "max_speed_onehot_v6", False)))
    if _vmax_on:
        if "v_max_ms" not in batch:
            raise SystemExit(
                "[v3] ⛔ this build is --max-speed-input/--max-speed-input-v6 "
                "but the batch carries no `v_max_ms`: the loader's "
                "`enable_max_speed`/`enable_max_speed_v6` was never called on "
                "this dataset. The seam would be stamped and fed nothing.")
        v_max_ms = batch["v_max_ms"].to(device)
        v_max_valid = batch["v_max_valid"].to(device)
    route_tgt = batch["route_target"].to(device)
    goal_tac = batch["goal_tac"].to(device)                 # [B, K, 4]
    goal_valid = batch["goal_tac_valid"].to(device)         # [B, K] bool
    lan = batch["lan"].to(device) if "lan" in batch else None
    v0 = pose_last[:, 3]
    b = frames.shape[0]
    steps = core.decoder.diffusion_steps if mode == "diffusion" else 0

    # ⭐⭐ REF-C v4 (E11'): the MEASURED ego state at t0. Derived from
    # `pose_last` + `actions[:, -1]`, both of which sit at the LAST OBSERVED
    # frame and both of which the window contract ALREADY returns - no new
    # dataset field and no cache rebuild. `future_poses_ext` is NOT read here
    # and must not be: that is the edge E11' pins interventionally.
    ego_state = None
    if getattr(cfg, "ego_state_inject", False):
        ego_state = v3.ego_state_from_batch(
            {"pose_last": pose_last, "actions": batch["actions"]},
            device=device)

    # ⛔⛔ refcv5 WP-6 ORACLE: THE FORWARD-SIDE AGENT PLUMBING, WHICH WAS ABSENT.
    # MEASURED 2026-09-09 on `tanitad-refcv3` by the WP-C oracle gate's 20-step
    # smoke: `--agents oracle` reached `RefCV3Model.forward` with `agent_gt=None`
    # and the model's own guard REFUSED the run (`refc_v3.py:1404`,
    # `refc.py:3355`). The token `agent_gt` did not occur ANYWHERE in this file.
    #
    # The join was never the problem and the census proves it: 4427/4572 train
    # episodes, 729,243/781,635 windows labelled (93.3 %), 24,166,608 prefilter
    # target boxes. `refc.py:3346-3347` states the design exactly — *"The
    # detection LABELS never enter here at all; they enter the LOSS, in the
    # trainer, from `batch["agent_box"]`"* — which is true of the `head` path and
    # leaves the ORACLE path with no supplier, because on that path the same
    # tensors are the TOKENS rather than the targets.
    #
    # ⭐ Why this is a wiring gap and not a design choice: `--agents head` needs
    # these tensors only in the loss (its tokens come from the image), so the
    # loss-side block at `tgt_ag` below was sufficient for every arm that has
    # ever run. The oracle rung is the first consumer of the forward side.
    #
    # ⛔ STRICTLY GATED ON THE ORACLE SEAM, in BOTH directions, because the model
    # refuses both: supplying `agent_gt` to a build with no seam raises
    # (`refc_v3.py:1398`), and withholding it from an oracle build raises
    # (`:1404`). So `--agents off` and `--agents head` are bit-unchanged: the
    # branch below cannot fire for them.
    _ag_cfg = getattr(core, "agents", None)
    agent_gt = None
    if (_ag_cfg is not None and getattr(_ag_cfg, "enable", False)
            and getattr(_ag_cfg, "oracle", False)):
        if "agent_box" not in batch:
            # A refusal, never a silent None: an oracle arm whose batch carries
            # no boxes would read as "agent tokens do not help" while never
            # having had any — the manufactured negative the model's own guard
            # exists to prevent, one layer up where the cause is legible.
            raise SystemExit(
                "[v3] ⛔ --agents oracle but the batch carries no `agent_box`. "
                "The oracle's tokens ARE the ground-truth boxes, so without "
                "them the seam emits nothing and the arm would report as "
                "+agents while running without them. Pass --agent-join <file>.")
        # Mirrors the loss-side `tgt_ag` construction below key-for-key; the
        # forward reads a strict SUBSET (`refc.py:3364-3365` takes box, yaw,
        # cls, valid and an optional rates) and no `occ`/`rates_mask`.
        agent_gt = {"box": batch["agent_box"].to(device),
                    "yaw": batch["agent_yaw"].to(device),
                    "cls": batch["agent_cls"].to(device),
                    "valid": batch["agent_valid"].to(device),
                    "rates": batch.get(
                        "agent_rates",
                        torch.zeros(*batch["agent_yaw"].shape, 3)).to(device)}

    # ---- refcv6 §2b: hand the core THIS batch's OBSERVED ego window ------- #
    # ⛔ `pose_hist` is `ep.poses[t : t + w]` — the observed window, ending at
    # the same index `pose_last` reads. `n_past` is its FULL length because
    # every step of it is past; the encoder slices again, so a future read
    # would have to defeat two independent cuts. ⚠️ `set_ego_window` is a ONE-
    # SHOT channel (`RefCModel.set_ego_window`): it exists only because
    # `refc_v3.RefCV3Model.forward` does not forward unknown kwargs to the
    # core, and that file is another agent's.
    if getattr(model.core, "ego_hist", None) is not None:
        if "pose_hist" not in batch:
            raise SystemExit(
                "[v3] ⛔ --ego-history but the batch carries no `pose_hist`: "
                "the encoder would be stamped and fed nothing. Rebuild the "
                "dataset through V3Dataset, which emits it unconditionally.")
        ph = batch["pose_hist"].to(device)
        # refcv7 NEW-1 (`ha0_ext` only): the observed window's RECORDED
        # actions ride with the window; every other mode reads the poses.
        _rpm = str(getattr(core.decoder, "residual_prior",
                           _kp.RESIDUAL_PRIOR_OFF))
        _acts = (batch["actions"].to(device)
                 if (_rpm != _kp.RESIDUAL_PRIOR_OFF
                     and _kp.needs_actions(_rpm)) else None)
        model.core.set_ego_window(ph, int(ph.shape[1]), actions=_acts)
    # ---- refcv6 §2/§6 + PI RULING 2026-09-17 R2: THIS BATCH'S LIFT GEOMETRY --
    # ⛔ RESOLVED BEFORE THE FORWARD, because the BEV encoder now runs INSIDE
    # it. Until tonight the branch ran after `model(...)` returned and could
    # look the geometry up itself; that ordering is precisely what kept the
    # behaviour decoder from ever seeing a map. ⚠️ An EXPLICIT argument, not a
    # one-shot setter: `set_ego_window`'s POP idiom exists only because
    # `RefCV3Model.forward` could not be edited, and it can be here.
    _pgrid = _pvalid = None
    _pbr = getattr(model, "_perception", None)
    if _pbr is not None and _pbr.lift is not None:
        _bank = getattr(model, "_lift_bank", None)
        if _bank is None:
            raise SystemExit(
                "[v3] ⛔ the BEV lift is built but no per-clip geometry bank "
                "is attached. One mount pose for a corpus whose MEASURED "
                "height spans 1.2131-1.6672 m (554 distinct values in 2,400 "
                "clips) biases every cell the lift fills.")
        if "map_ep" not in batch:
            raise SystemExit(
                "[v3] ⛔ the BEV lift needs `map_ep` and the batch carries "
                "none — a camera would attach to the wrong clip, silently, "
                "with every count still looking healthy.")
        _pgrid, _pvalid = _bank.for_episodes(batch["map_ep"], device=device)
    elif getattr(model, "_map_hires", None) is not None:
        # ⭐ refcv7 A6: the forward's ONE lift is the 10 cm branch's (stride 8 at
        # 0.25 m over the declared extent); its per-clip geometry is THE perception
        # geometry, and the perception branch (the planner pool) takes none.
        _hbank = getattr(model, "_lift_bank_hires", None)
        if _hbank is None or "map_ep" not in batch:
            raise SystemExit(
                "[v3] ⛔ --map-hires on without a 0.25 m lift bank or `map_ep`: the "
                "one lift would sample the trunk at no camera.")
        _pgrid, _pvalid = _hbank.for_episodes(batch["map_ep"], device=device)
    # ⭐ refcv8 WP-B: the GT hypothesis + constraint targets + the scheduled-sampling teacher (one-shot on the model)
    # and the nav-argument / route-checkpoint inputs with their TRAINING dropouts -- all BEFORE the forward.
    _r8_prep = None
    if bool(getattr(model, "r8_enabled", False)):
        _tt = refb_labels.waypoint_targets(pose_last, fut_ext, core.trajectory.horizons)
        _svv = torch.stack([fut_valid[:, h - 1] for h in core.trajectory.horizons], dim=1)
        _r8_prep = r8train.r8_before_forward(model, batch, device, _tt, _svv, pose_last, fut_ext,
                                             fut_valid, v0)
    if ablate_frames:
        _bw.refuse_ablate(model)                  # refcv9 T1: the information-free control cannot run with a history built (OFF: nothing)
    _bw.stage(model, batch, device)               # refcv9 T1 (FULL model): the past frames s8 maps + the PAST-pose transforms, staged for the lift hook BEFORE the forward (OFF: nothing)
    _bbf.prepare(model, batch, device)            # refcv9 B3 --r9-box-dn: the DN pack BEFORE the forward (training only; OFF: nothing)
    _bc5.stage(model, batch, device)              # refcv9 C5 lever 4 --r9-box-perframe-queries: the per-row rig camera for the seed lift, BEFORE the forward (OFF: nothing)
    # refcv8: the r8 inputs ride a wrapper, so the refcv7 call below -- and the pinned mutation anchor of
    # test_refc_v3_agent_gt_reaches_forward -- is byte-for-byte the tip's. None -> the model itself.
    # X3: `fwd` may carry the TREATED v_max_ms / v_max_valid (dropout / roll / legal row); they REPLACE the batch's.
    # X3 speed-only (no refcv8 seams; SPEC_WPB_LADDER's V0): the same treatment on a model-level generator
    if _r8_prep is None and str(getattr(cfg.refcv8, "speed_input", "") or "") and "v_max_ms" in batch:
        _r8_prep = {"fwd": r8train.speed_only_fwd(model, batch, device), "speed_only": True}
    _fwd = model if _r8_prep is None else (lambda *_a, **_k: model(*_a, **{**_k, **_r8_prep["fwd"]}))
    _r10w.begin(model)       # refcv10 P1 R10-WPS: clear the sampler tap before the training forward (OFF: nothing)
    out = _fwd(frames, nav_cmd=nav_cmd, v0=v0, steps=steps, lan=lan,
                ego_state=ego_state, nav_args=nav_args,
                v_max_ms=v_max_ms, v_max_valid=v_max_valid,
                agent_gt=agent_gt,
                perception_grid=_pgrid, perception_valid=_pvalid)

    # ---- trajectory target over the 8-slot 6 s horizon, masked -------------
    traj_tgt = refb_labels.waypoint_targets(pose_last, fut_ext,
                                            core.trajectory.horizons)
    slot_valid = torch.stack([fut_valid[:, h - 1]
                              for h in core.trajectory.horizons], dim=1)
    sv = slot_valid.to(traj_tgt.dtype)                      # [B, S]
    # ⛔ THE TARGET MUST BE MEASURED AGAINST THE BANK THAT WAS ACTUALLY
    # DECODED. With a v0-conditioned vocabulary `decoder.anchors` is the family
    # rolled at the REFERENCE speed, not this window's fan, so scoring `a_star`
    # against it would supervise the anchor classifier on a geometry the model
    # never emitted — silently, and with `anchor_acc` still reading plausibly.
    # `out["anchor_bank"]` is [B, N, S, 2] and is EXACTLY `x0`; for a fixed
    # vocabulary it is `anchors[None].expand(...)`, so this line is unchanged
    # arithmetic there (verified bit-identical, 2026-09-04).
    anchors = out["anchor_bank"].to(traj_tgt.dtype)          # [B, N, S, 2]
    dist = (((traj_tgt[:, None] - anchors) ** 2).sum(-1)
            * sv[:, None]).sum(-1)                          # [B, N] valid-only
    a_star = dist.argmin(dim=1)
    ar = torch.arange(b, device=device)
    # ---- refcv6 F5: DD classifies with a SIGMOID FOCAL loss, not a softmax -- #
    # `multimodal_loss.py:146-157`, gamma 2.0 / alpha 0.25, reduction 'mean'
    # over B x N. ⛔ With `f5_focal` off this is the same `cross_entropy` call
    # it has always been -- same tensor, same reduction, same scale.
    _rv6f = _refcv6_flags_of(model)
    if _rv6f.f5_focal:
        loss_cls = _rv6.focal_cls_loss(out["anchor_logits"], a_star,
                                       gamma=float(_rv6f.f5_focal_gamma),
                                       alpha=float(_rv6f.f5_focal_alpha))
    else:
        loss_cls = F.cross_entropy(out["anchor_logits"], a_star)
    recon = out["anchor_traj"][ar, a_star]                  # [B, S, 2]
    denom = (sv.sum() * 2).clamp_min(1.0)
    loss_traj = (((recon - traj_tgt).abs().sum(-1)) * sv).sum() / denom

    # ---- factored tactical CE (2 s labels; the shared aux surface) ---------
    # ⭐ TWO SUPERVISION SOURCES, ONE REFUSAL EACH (PI 2026-09-02 made v7.2
    # MANDATORY for this launch). `lat_v7` present => the released v7.2
    # tactical vocabulary (8x8), joined per window by stable episode id;
    # absent => the runtime kin3 derivation (3x3) from poses. The head width
    # must match ITS OWN source, and a mismatch is REFUSED, never truncated --
    # a wider head fed narrower labels trains silently wrong classes, which is
    # exactly the defect found in this trainer on 2026-09-01.
    # ⛔⛔ TWO TACTICAL SURFACES, TWO VOCABULARIES — AND THE CORE'S IS FIXED.
    # MEASURED 2026-09-02: the core's heads are `nn.Linear(aux_hidden,
    # N_LAT_MAN)` with `N_LAT_MAN = tac.N_LAT` a MODULE-LEVEL CONSTANT
    # (refc.py:146,1742) — the REF-C core is STRUCTURALLY kin3, and
    # `tac_vocab_version` only sizes v3's OWN z_tac heads. Widening the core
    # would also have to redefine `derive_man5_logprobs` (a push-forward
    # DEFINED on the 3x3 kinematic vocabulary) and the H19 `lat_to_anchor`
    # prior — a change to the shared core, not a wiring job.
    # ⇒ v7.2 supervises the surface it can actually reach: the HIERARCHY's
    # tactical decision heads (z_tac). The core's legacy aux head keeps its
    # kinematic derivation. Both are trained; they are NOT the same label set,
    # and the launch record says so rather than implying one vocabulary.
    lat_k, lon_k = tac.window_factored_labels(pose_last, fut_ext[:, :20])
    if (out["lat_logits"].shape[-1] != tac.N_LAT
            or out["lon_logits"].shape[-1] != tac.N_LON):
        raise RuntimeError(
            f"CORE head/label mismatch: heads are "
            f"{out['lat_logits'].shape[-1]}x{out['lon_logits'].shape[-1]} vs "
            f"kinematic {tac.N_LAT}x{tac.N_LON}. The core surface is kin3 by "
            f"construction (refc.py N_LAT_MAN); only the v3 z_tac heads follow "
            f"tac_vocab_version.")
    loss_lat = F.cross_entropy(out["lat_logits"], lat_k)
    loss_lon = F.cross_entropy(out["lon_logits"], lon_k)
    # C-REFCV3-EVAL-PRIOR-LEAK (2026-09-02): the in-training eval reuses this function, and an
    # unconditional update EMA'd the HELD-OUT split's label marginals into core.lat/lon_log_prior
    # (buffers that shape decodes via logit_adjust). The v1 trainer gates the same call on
    # model.training (refc_train.py:521); so does this one now.
    # --r8-train-only-map: the class-prior EMA writes a PLANNER buffer, which the map-only fine-tune keeps frozen
    if model.training and getattr(model, _mof.MARKER_ATTR, None) is None:
        model.core.update_tactical_prior(lat_k, lon_k)
    # the z_tac surface's labels: v7.2 when supplied, else the same kin3
    use_v7 = "lat_v7" in batch
    if use_v7:
        lat_t, lon_t = batch["lat_v7"].to(device), batch["lon_v7"].to(device)
        n_lat_expect, n_lon_expect = (len(v7l.HEADS["tac_lat"]),
                                      len(v7l.HEADS["tac_lon"]))
        src = f"v7.2 ({n_lat_expect}x{n_lon_expect})"
    else:
        lat_t, lon_t = lat_k, lon_k
        n_lat_expect = n_lon_expect = tac.N_LAT
        src = f"kin3 ({tac.N_LAT}x{tac.N_LON})"
    # ⛔ -100 marks a window this clip's single record does not describe. CE
    # ignores those rows; an ALL-ignored batch is NaN, not zero, so it is
    # SKIPPED (the same guard refav1 needed -- measured, not assumed).
    lat_ok = int((lat_t != v7l.IGNORE_ID).sum())
    lon_ok = int((lon_t != v7l.IGNORE_ID).sum())
    loss_lat_tac = torch.zeros((), device=device)
    loss_lon_tac = torch.zeros((), device=device)
    if cfg.hier:                       # the H arm's z_tac decision surface
        # the SAME refusal for the v3 heads — the core-only check above let an
        # 8-wide v7.0 build train silently against kin3 labels (2026-09-01).
        if (out["lat_logits_tac"].shape[-1] != n_lat_expect
                or out["lon_logits_tac"].shape[-1] != n_lon_expect):
            raise RuntimeError(
                f"z_tac head/label vocabulary mismatch: lat "
                f"{out['lat_logits_tac'].shape[-1]} / lon "
                f"{out['lon_logits_tac'].shape[-1]} vs {src} -- the model was "
                f"built with tac_vocab_version={model.tac_vocab_version!r}. "
                f"The z_tac heads and the core heads MUST share one source; "
                f"this check mirrors the core one because a v3 build once "
                f"passed the core check and trained 8-wide z_tac heads "
                f"against 3-class labels (2026-09-01).")
        loss_lat_tac = (F.cross_entropy(out["lat_logits_tac"], lat_t) if lat_ok
                        else torch.zeros((), device=device))
        loss_lon_tac = (F.cross_entropy(out["lon_logits_tac"], lon_t) if lon_ok
                        else torch.zeros((), device=device))

    # ---- route aux (v2.1 masked CE — refc_train's convention) --------------
    # ⛔⛔ FIXED 2026-09-02, MEASURED ON THE A40: this masked by `nav_valid`,
    # which is a DIFFERENT VALIDITY FIELD than the target it guards. v2.1's
    # `route_target` is ROUTE_UNKNOWN (= 3, deliberately OUTSIDE the 3-class CE
    # range) exactly where `route_valid` is False — and a window can carry a
    # VALID nav command with an UNKNOWN route. Those rows survived the
    # nav_valid mask and hit the CE, producing
    #   `nll_loss_forward_reduce_cuda_kernel_2d: t >= 0 && t < n_classes`
    # — an async device-side assert that surfaces at the NEXT CUDA call
    # (conv2d), so the traceback blames the wrong line entirely.
    # ⚠️ WHY IT SURVIVED EVERY SMOKE: it is window-frequency dependent. The
    # 2-step batch-2 smoke and the batch-4 run never drew an offending window;
    # batch 20 hit it inside 14 steps. A 30 k launch would have died hours in.
    # ⇒ mask on `route_valid` when the v2.1 labeler supplies it (mirroring
    # `refc_train.py`'s shared path verbatim), and keep the FAIL-LOUD check —
    # an UNKNOWN surviving the mask is a labeler contract violation, never
    # something to clamp to `straight`.
    if "route_valid" in batch:
        mask = batch["route_valid"].to(device)
        if bool(mask.any()):
            tgt_v = route_tgt[mask]
            n_route = out["route_logits"].shape[-1]
            if int(tgt_v.max()) >= n_route:
                raise ValueError(
                    f"ROUTE_UNKNOWN survived the valid mask (max target "
                    f"{int(tgt_v.max())} >= n_route {n_route}) — the v2.1 "
                    f"contract is route<3 <=> valid=True")
            loss_route = F.cross_entropy(out["route_logits"][mask], tgt_v)
        else:                        # no judgeable window in this batch
            loss_route = torch.zeros((), device=device)
    else:
        mask = nav_valid
        loss_route = (F.cross_entropy(out["route_logits"][mask],
                                      route_tgt[mask])
                      if bool(mask.any())
                      else torch.zeros((), device=device))

    # ---- LAW aux (0.5 s pooled-latent target, no_grad encode) --------------
    with torch.no_grad():
        law_tgt = model.core.encode_pooled(fut_frames[:, LAW_AHEAD - 1]
                                           .to(device))
    loss_law = F.mse_loss(out["law_pred"], law_tgt)

    # ⛔⛔ THE ROUTE TERM IS GATED ON THE STRATEGIC BYPASS, FOR THE REASON THIS FILE
    # ALREADY STATES ABOUT ITS NEIGHBOUR. See the `g_str` block below: *"with `--no-strategic`
    # the E4 FiLM is skipped ... supervising it anyway would push gradient through
    # `str_goal_head` -> `StrategicCtx` -> the SHARED ENCODER, i.e. the strategic layer would
    # still shape the trunk that produces the plan. That is a SECOND variable inside a
    # one-variable arm."* The route readout is bypassed by the same flag, so the same argument
    # applies verbatim -- and it had been applied to ONE term and not to its neighbour.
    # ⛔ MEASURED 2026-09-22 with `no_strategic=True`: the route CE put non-zero gradient on
    # **28 of 60 trunk tensors** (Σ|grad| 91.66) against a no-backward control of 0/60 -- the
    # same 28/60 the trajectory loss reaches. So refcv6's "strategic layer OFF" arm was
    # training the shared trunk through a strategic head.
    # ⭐ Same shape as the ADVISORY's class G: *"the file's own rule, six lines above the
    # defect, already said ... the principle had been applied to one term and not to its
    # neighbour."*
    _route_on = not bool(getattr(core, "no_strategic", False))
    loss = (float(getattr(model, "_w_traj", TRAJ_WEIGHT)) * loss_traj + ANCHOR_CLS_WEIGHT * loss_cls     # refcv10 P4 dose: `_w_traj` exists only when `traj` is dosed (OFF: the constant)
            + LAW_WEIGHT * loss_law
            + (ROUTE_WEIGHT * loss_route if _route_on else 0.0)
            + (LAT_WEIGHT / 2.0) * (loss_lat + loss_lat_tac)
            + (LON_WEIGHT / 2.0) * (loss_lon + loss_lon_tac))
    # ⛔ THE /2 IS THE FIX, NOT A TYPO. `refc_train.py:83-91` states in writing
    # that the TOTAL tactical aux pressure is held at EXACTLY MANEUVER_WEIGHT
    # (0.10) so an arm differs from the base run in STRUCTURE, not in loss
    # budget. This trainer supervises TWO tactical surfaces -- the core's pooled
    # kin3 heads (`loss_lat`/`loss_lon`) and the v7.2 z_tac heads
    # (`loss_lat_tac`/`loss_lon_tac`) -- so the unhalved form spends
    # 0.05*2 + 0.05*2 = 0.20, i.e. DOUBLE the documented budget, which refcv3
    # shipped with. Halving restores 0.025*4 = 0.10 = MANEUVER_WEIGHT.

    extra: dict = {}
    # ⭐ WHICH label set trained the tactical decision surface, and how many
    # rows survived the in-band mask, IN EVERY LOG ROW. A run that silently
    # fell back to kin3 (missing --v7-labels, or a corpus whose clips have no
    # record) would otherwise look identical to a v7.2 run in the log.
    extra["tac_label_v7"] = 1.0 if use_v7 else 0.0
    extra["tac_label_rows"] = float(lat_ok)
    if cfg.hier:
        # E8 — masked goal regression (each level trains by its OWN label).
        loss_goal = v3.masked_goal_loss(out["g_tac"], goal_tac, goal_valid)
        loss = loss + GOAL_TAC_WEIGHT * loss_goal
        extra["goal_tac"] = loss_goal
        with torch.no_grad():
            e2 = (out["g_tac"][:, model._tau_slot_2s(), :2]
                  - goal_tac[:, model._tau_slot_2s(), :2]).norm(dim=-1)
            m2 = goal_valid[:, model._tau_slot_2s()]
            extra["goal2s_err_m"] = (e2[m2].mean() if bool(m2.any())
                                     else torch.zeros((), device=device))
        # E3 — strategic goal off the leak-guarded LAN label (train-only, E12).
        # ⭐⭐ STRATEGIC BYPASS: with `--no-strategic` the E4 FiLM is skipped,
        # so `g_str` has NO in-graph consumer at all. Supervising it anyway
        # would push gradient through `str_goal_head` -> `StrategicCtx` -> the
        # SHARED ENCODER, i.e. the strategic layer would still shape the trunk
        # that produces the plan. That is a SECOND variable inside a
        # one-variable arm, so the term is dropped and `config.json` says so
        # (`goal_str_loss_applied`). `--goal-str` may still be passed -- it
        # keeps the LAN LABEL pathway, and with it the dataloader, byte-for-byte
        # identical to refcv4b's, which is what makes the comparison matched.
        if lan is not None and not bool(getattr(core, "no_strategic", False)):
            bearing_t, dist_t, valid_t = refc.RefCModel.goal_targets(
                lan, core.lan.k)
            loss_gstr = v3.strategic_goal_loss(out["g_str"], bearing_t,
                                               dist_t, valid_t)
            loss = loss + GOAL_STR_WEIGHT * loss_gstr
            extra["goal_str"] = loss_gstr
        # E9 — survivor-set CE on the blended score (the gates' ONLY gradient:
        # argmax has none; the goal head is firewalled by detach).
        fan_err = (((out["anchor_traj"] - traj_tgt[:, None]).norm(dim=-1)
                    * sv[:, None]).sum(-1)
                   / sv.sum(-1, keepdim=True).clamp_min(1.0))     # [B, N]
        loss_sel = v3.selection_ce(out["sel_score_v3"], fan_err.detach(),
                                   out.get("reach_keep"))
        # ⭐ refcv8 X1: with `w_listwise > 0` the listwise soft-target term (r8train.r8_losses) REPLACES this
        # single-winner CE -- multiplied by 0, never guarded, so its graph and telemetry stay identical.
        _r8_lw = (_r8_prep is not None and float(cfg.refcv8.w_listwise) > 0.0)
        loss = loss + (0.0 if _r8_lw else SEL_V3_WEIGHT) * loss_sel
        extra["sel_v3"] = loss_sel
        extra["goal_gate"] = model.goal_gate.detach()
        # ⭐ CAVEAT-B (PI 2026-09-02): the gate value alone cannot distinguish
        # "has not opened YET" from "will never open". Emit the score scale it
        # multiplies and its own gradient, so the 30 k read answers the
        # question with data instead of a 14-step glance.
        if "goal_score_absmean" in out:
            extra["goal_score_absmean"] = out["goal_score_absmean"]
        if model.goal_gate.grad is not None:
            extra["goal_gate_grad"] = model.goal_gate.grad.detach().abs()
        # ⭐⭐ E15 (GP-2) — THE METRIC GOAL POINT'S SUPERVISION AND ITS
        # PRE-REGISTERED HEAD READOUTS.
        #
        # ⛔ THE LABEL IS `traj_tgt` AT THE GOAL SLOT — NOT A NEW FIELD, AND
        # NOT A RE-DERIVATION. `traj_tgt = refb_labels.waypoint_targets(
        # pose_last, fut_ext, horizons)` is already the ego-frame future path
        # resampled onto exactly these horizons, and `slot_valid[:, s]` is
        # `fut_valid[:, h - 1]`. `goal_point.goal_point_label_at_time` takes
        # `k = round(t/dt) - 1`, i.e. THE SAME INDEX (t=4.0 s -> tick 40 ->
        # `fut_valid[:, 39]`). Reusing the trainer's own target is what stops
        # a guard/label re-implemented beside its consumer from drifting —
        # the defect the navpred RESULT retracted two published numbers for.
        #
        # ⛔ ADMISSIBILITY, RE-STATED WHERE THE CODE IS: this is a TRAIN-ONLY
        # LABEL built from the ego's own future path, which is sanctioned
        # ("labels may use ego; inference is vision-only"). `out["goal_point"]`
        # is predicted from the STRATEGIC CONTEXT TOKEN alone; `fut_ext` never
        # enters the forward. And the goal sits at t_goal_s = 4.0 s, STRICTLY
        # BEYOND the 2 s scored horizon — enforced by GoalPointConfig, which
        # RAISES rather than warns.
        w_gp = float(getattr(model, "_w_goal_point",
                             GOAL_POINT_WEIGHT_DEFAULT))
        if cfg.goal_point_inject and out.get("goal_point") is not None:
            gcfg = cfg.goal_point_cfg
            gslot = int(model.gp_slot)
            gscale = float(gcfg.range_norm_m)
            gp_tgt = torch.stack([
                (traj_tgt[:, gslot, 0] / gscale).clamp(-gcfg.xy_clip,
                                                       gcfg.xy_clip),
                (traj_tgt[:, gslot, 1] / gscale).clamp(-gcfg.lat_clip,
                                                       gcfg.lat_clip),
            ], dim=-1)
            gp_v = slot_valid[:, gslot]
            loss_gp = gpm.goal_point_loss(out["goal_point"],
                                          gp_tgt.to(out["goal_point"].dtype),
                                          gp_v)
            loss = loss + w_gp * loss_gp
            extra["goal_point"] = loss_gp
            # ⭐ THE HEAD GATE, IN METRES, EVERY EVAL — PREREG §5. Registered
            # bars: lateral <= 1.0 m, range <= 2.0 m. MEASURED basis: at 1.0 m
            # injected lateral error the oracle goal point's recovery of the
            # lateral selection ceiling flips +78.4 % -> -80.7 %; range
            # recovery goes 57.1 % -> 17.2 % at 2 m -> -57.9 % at 4 m
            # (separated WORSE). ⛔ If these fail, the planner comparison is
            # NOT evidence about the goal FORM — stated in advance so it
            # cannot be decided after the data.
            with torch.no_grad():
                extra["gp_lat_rmse_m"] = gpm.lateral_rmse_m(
                    out["goal_point"], gp_tgt, gp_v, gscale)
                extra["gp_range_rmse_m"] = gpm.range_rmse_m(
                    out["goal_point"], gp_tgt, gp_v, gscale)
                # the DENOMINATOR, always: a window whose future ends before
                # t_goal_s has NO label, and an RMSE over a handful of rows is
                # not the same statistic as one over the batch.
                extra["gp_label_rows"] = gp_v.sum().to(loss_gp.dtype)
            # ⭐ CAVEAT-B for the S7 gate, same discipline as `goal_gate`
            # above: the gate value alone cannot tell "not opened YET" from
            # "never will", so the score scale it multiplies rides with it.
            if "gp_point_gate_value" in out:
                extra["gp_point_gate"] = out["gp_point_gate_value"]
            if "gp_point_score_absmean" in out:
                extra["gp_point_score_absmean"] = out["gp_point_score_absmean"]
        # E13 telemetry: nav actually reached the tactical/strategic states on
        # this batch. A conditioning edge that silently no-ops (nav_cmd=None
        # everywhere) is the advertised-but-inert defect; this makes it visible.
        if "nav_injected" in out:
            extra["nav_injected"] = float(bool(out["nav_injected"]))
        # ⭐⭐ THE ANTI-ECHO READOUT (E11'/E14). The model COMPUTES these
        # every forward and the trainer was DROPPING them, so the design's own
        # promise — *"is it echoing? is read off the LOG rather than inferred
        # from an eval three days later"* — was not kept by the code that
        # writes the log. Same class as the `tac_label_v7` drop noted below:
        # a diagnostic that does not survive to the log is not a diagnostic.
        #   echo_ratio = |g_tac_delta| / |echo_base| = how much goal VISION
        #   contributes beyond the ego self-extrapolation. A run that sits at
        #   ~0 has learned nothing the ego state did not already say.
        # ⚠️ It is a RATIO OF MAGNITUDES, not a verdict: a large delta can
        # still be wrong, and a small one can still be right if `ha0_ext` is
        # already near-optimal. The verdict is `tanitad.eval.echo_gate`; this
        # is the live tell that says whether to keep paying for the run.
        for _k in ("echo_ratio", "echo_base_absmean", "g_tac_delta_absmean"):
            if _k in out:
                extra[_k] = out[_k]
        # E11' telemetry, the mirror of `nav_injected`: did the ego block
        # actually reach the goal path on this batch? An edge that silently
        # no-ops reads as "the hypothesis failed".
        if "ego_injected" in out:
            extra["ego_injected"] = float(bool(out["ego_injected"]))
        if "ego_keep_frac" in out:
            extra["ego_keep_frac"] = out["ego_keep_frac"]
    # ⭐ H-EGO-LIT-4 diagnostics: the model's OWN 2 s speed vs the GT 2 s
    # speed, split by the withholding draw. `withheld_speed_mae` is the A0
    # log the pre-registration reads the `pred` warm-up step N from ("the
    # step at which the withheld-row speed MAE first drops below 2.5 m/s").
    # A key is absent (not NaN) on a batch with no rows in that regime.
    if "bank_speed_pred" in out and "ego_keep" in out:
        _slot = model._tau_slot_2s()
        _gv = goal_valid[:, _slot]
        _err = (out["bank_speed_pred"].float()
                - goal_tac[:, _slot, 3].float()).abs()
        _keep = out["ego_keep"].float() > 0.5
        for _tag, _m in (("withheld", (~_keep) & _gv), ("kept", _keep & _gv)):
            _n = int(_m.sum())
            extra[f"{_tag}_rows"] = float(_n)
            if _n:
                extra[f"{_tag}_speed_mae"] = _err[_m].mean().detach()
        extra["bank_speed_pred_mean"] = out["bank_speed_pred"].float().mean()

    # ---- refcv5 WP-4: the x0 loss, in CONTROL space ----------------------
    # ⭐ This is the ONE term that is not expressible in metres, which is why
    # `u0_hat` has to leave the decoder at all. The target is the GT path's own
    # control sequence through the programme's inverse map -- so the sampler is
    # supervised in the space it samples in, not in the space it is read out in.
    w_u0 = float(getattr(model, "_w_u0", 0.0))
    _space = str(getattr(core.decoder, "sampler_space", "control"))
    if w_u0 > 0.0 and "u0_hat" in out and _space == "metre":
        # ⛔⛔ THE DELIBERATE-REGRESSION ARM SAMPLES IN METRES, SO ITS x0
        # TARGET IS THE PATH -- NOT THE CONTROLS. Taking the branch below for
        # this arm would compare METRES against m/s^2 divided by (4.0, 3.0):
        # numerically plausible, silently wrong, and it would corrupt the very
        # arm whose job is to FAIL the flyability gate honestly. A regression
        # that fails for the wrong reason proves nothing, and this is the same
        # units error the branch below exists to prevent, one space over.
        # A metre SCALE for the loss (errors of ~1 m read as ~1). This is the
        # raw published sigma on purpose -- unlike the SAMPLER's normaliser,
        # which must be derived (see `DecoderConfig.metre_sigma_m`).
        m_norm = torch.tensor(tuple(getattr(core.decoder, "metre_sigma_m",
                                            (0.90, 0.73))),
                              device=device, dtype=out["u0_hat"].dtype)
        a_idx = a_star[:, None, None, None].expand(b, 1, traj_tgt.shape[1], 2)
        u_sel = out["u0_hat"].gather(1, a_idx).squeeze(1)           # [B, S, 2]
        loss_u0 = (((u_sel - traj_tgt) / m_norm).abs().sum(-1) * sv).sum() / denom
        loss = loss + w_u0 * loss_u0
        extra["u0"] = loss_u0
    elif w_u0 > 0.0 and "u0_hat" in out:
        u_gt = kin.unicycle_controls_from_path_varstep(
            traj_tgt, kin.slot_dts(core.trajectory.horizons))       # [B, S, 2]
        if core.anchors.control_units == "alat":
            # ⛔ THE TARGET MUST BE IN THE VOCABULARY'S UNITS. The inverse map
            # returns CURVATURE; the bank's controls are LATERAL ACCELERATION
            # when `control_units == "alat"`. Comparing the two directly is the
            # units error `anchor_meta.py` exists to prevent -- a_lat = v^2 k
            # differs from k by a factor of ~1300 at 36 m/s, and BOTH tables
            # look plausible.
            v_ref = v0.clamp_min(core.anchors.alat_v_floor_ms) ** 2
            u_gt = torch.stack([u_gt[..., 0], u_gt[..., 1] * v_ref[:, None]],
                               dim=-1)
        a_idx = a_star[:, None, None, None].expand(b, 1, u_gt.shape[1], 2)
        u_sel = out["u0_hat"].gather(1, a_idx).squeeze(1)           # [B, S, 2]
        norm = torch.tensor(core.decoder.control_norm, device=device,
                            dtype=u_sel.dtype)
        loss_u0 = (((u_sel - u_gt) / norm).abs().sum(-1) * sv).sum() / denom
        loss = loss + w_u0 * loss_u0
        extra["u0"] = loss_u0

    # ---- refcv6 F3: EVERY cascade stage carries the loss ------------------- #
    # ⭐ DD sums `trajectory_loss` over `poses_reg_list` — one term per cascade
    # layer (`transfuser_model_v2.py:492-497`) — and the trajectory handed to
    # the next stage is DETACHED (`:379`). The detach lives in the decoder; the
    # per-stage TERMS live here, because this is where the target is.
    # ⛔ THE LAST STAGE IS EXCLUDED. It is already the emitted fan, already
    # supervised by `loss_traj` + `loss_cls` above; adding it again would
    # double-weight it and the "per-layer loss" arm would be partly a
    # loss-weight arm. Only stages 0..L-2 are new terms.
    # ⛔⛔ A16 2026-09-26: REFUSE, DO NOT SKIP. This block used to read `if f3 and "layer_u0_hat"
    # in out:` -- a silent skip -- and `RefCModel.forward` never passed the key through, so the
    # live refcv6 run trained with F3 STAMPED and F3's loss ABSENT (0/668 rows carried `cascade`).
    if _rv6f.f3_per_layer and "layer_u0_hat" not in out:
        raise SystemExit(
            "[v3] ⛔ this build is --f3-per-layer but the forward carries no `layer_u0_hat`: the "
            "per-stage (cascade) loss would be SILENTLY SKIPPED while config.json stamps F3. "
            "RefCModel.forward must pass the decoder's per-stage outputs through.")
    if _rv6f.f3_per_layer and "layer_u0_hat" in out:
        stages = out["layer_u0_hat"][:-1]
        stage_logits = out["layer_logits"][:-1]
        if stages:
            # ⛔ `v0` is THIS window's measured speed — the same tensor the
            # forward rolled the bank from (`:2311`). Rolling a stage at the
            # reference speed instead would compare a 6 s path against a target
            # generated at a different initial state, and every stage term
            # would be wrong by a horizon-growing offset that still looks like
            # a loss.
            v_cas = v0.reshape(-1).to(torch.float32)
            # refcv7 NEW-1: a residual build rolls every stage from the
            # PRIOR's speed and composes it on the prior -- the fan's own roll.
            _rp_cas = _kp.prior_from_out(out)
            if _rp_cas is not None:
                v_cas = _rp_cas[2]
            l_cas = out["anchor_logits"].new_zeros(())
            for u_i, c_i in zip(stages, stage_logits):
                # geometry: the stage's x0 in control units, rolled by the SAME
                # integrator the fan uses, then matched-anchor L1 in metres.
                p_i = model.core.decoder._state_to_path(
                    u_i, v_cas,
                    str(core.decoder.sampler_space) == "metre",
                    prior=_rp_cas)
                r_i = p_i[ar, a_star]
                l_cas = l_cas + (((r_i - traj_tgt).abs().sum(-1) * sv).sum()
                                 / denom)
                l_cas = l_cas + (
                    _rv6.focal_cls_loss(c_i, a_star,
                                        gamma=float(_rv6f.f5_focal_gamma),
                                        alpha=float(_rv6f.f5_focal_alpha))
                    if _rv6f.f5_focal else F.cross_entropy(c_i, a_star))
            loss = loss + l_cas
            extra["cascade"] = l_cas

    # ---- refcv5 WP-6: the GT-supervised detection set loss ----------------
    # ⛔ `obstacle.offline` is a TRAIN-TIME LABEL. It enters HERE, in the loss,
    # and nowhere in the forward -- which is the vision-only rule enforced by
    # where the tensor is read, not by a comment.
    w_agent = float(getattr(model, "_w_agent", 0.0))
    if w_agent > 0.0 and "agent_box" not in batch:
        # ⛔⛔ REFUSE, DO NOT SKIP. MEASURED on the tiny rig 2026-09-05: with
        # `--agents head --w-agent 1.0` on a dataset that carries no
        # `obstacle.offline` join, this branch was a silent `and "agent_box" in
        # batch` no-op -- the run trained, converged, wrote a checkpoint, and
        # stamped `w_agent: 1.0` in config.json while THE DETECTOR WAS NEVER
        # SUPERVISED. The head would have been shaped only by the planner loss
        # through its token gate, and the arm would have read as "the learned
        # agent head does not help".
        # ⭐ This is the SAME failure the --w-agent 0 guard in
        # `_pin_refcv5_seams` refuses, one level down: there the loss weight is
        # missing, here the LABELS are. A guard on the flag alone is not
        # enough, because the flag was set correctly.
        raise SystemExit(
            "[v3] ⛔ --w-agent > 0 but the batch carries no `agent_box`: this "
            "dataset has no obstacle.offline join wired, so the detection loss "
            "would be SILENTLY SKIPPED and the run would stamp w_agent > 0 "
            "while training no detector. Wire the join into the dataset (see "
            "`train_p8_occupancy.JoinFileReader` + "
            "`agent_slots.targets_from_join`), or run --agents oracle / "
            "--w-agent 0.")
    if w_agent > 0.0 and "agent_slots" in out and "agent_box" in batch:
        tgt_ag = {"box": batch["agent_box"].to(device),
                  "yaw": batch["agent_yaw"].to(device),
                  "cls": batch["agent_cls"].to(device),
                  "valid": batch["agent_valid"].to(device),
                  "occ": batch.get("agent_occ",
                                   torch.full_like(batch["agent_yaw"], -1.0)
                                   ).to(device),
                  "rates": batch.get(
                      "agent_rates",
                      torch.zeros(*batch["agent_yaw"].shape, 3)).to(device),
                  "rates_mask": batch.get(
                      "agent_rates_mask",
                      torch.zeros_like(batch["agent_valid"])).to(device)}
        # ⛔⛔ NO_LABEL IS NOT "LABELLED CLEAR", AND THE DIFFERENCE IS A
        # HALLUCINATION EITHER WAY ROUND. An absent (clip, frame) line means
        # the join says NOTHING about that frame (the label span ends ~20 s
        # in); an EMPTY agents list means the road really was clear. Scoring
        # the first as the second trains the presence head to say "empty" on
        # frames full of cars -- the `"no agents"` defect the join doc names.
        # `agent_label` carries the distinction from the dataset and the rows
        # are SELECTED here, so the DETR set loss never sees a NO_LABEL frame.
        keep_ag = batch.get("agent_label")
        ep_ag = batch.get("agent_ep")
        n_lab = (int(keep_ag.sum()) if keep_ag is not None
                 else int(batch["agent_valid"].shape[0]))
        extra["agent_n_windows"] = float(batch["agent_valid"].shape[0])
        extra["agent_n_labelled"] = float(n_lab)
        if keep_ag is not None and n_lab:
            sel = keep_ag.to(device).nonzero(as_tuple=False).flatten()
            # ⛔ THE EPISODE IDS ARE SELECTED WITH THE SAME MASK. A
            # camera list built from the UNSELECTED ids would be the
            # right length only by accident and would attach clip k's
            # mount pose to clip k+1's row -- silently, and with every
            # count still looking healthy.
            if ep_ag is not None:
                ep_ag = ep_ag.index_select(
                    0, keep_ag.nonzero(as_tuple=False).flatten())
            tgt_ag = {k: v.index_select(0, sel) for k, v in tgt_ag.items()}
            # refcv7 A9 R2: `select_slots` is the comprehension this replaced, plus the
            # per-layer "aux" list (a list passed through unselected would misalign rows).
            slots_ag = _slot_presence.select_slots(out["agent_slots"], sel,
                                                   int(keep_ag.shape[0]))
        else:
            slots_ag = out["agent_slots"]
        # refcv7 A9 R3: the VIS-1 block, selected with the SAME label mask.
        vis_ag = _vis1_batch_block(model, batch, device,
                                   keep_ag if (keep_ag is not None and n_lab) else None)
        if "agent_n_raw" in batch:
            extra["agent_n_raw"] = float(batch["agent_n_raw"].sum())
        if "agent_n_truncated" in batch:
            extra["agent_n_truncated"] = float(
                batch["agent_n_truncated"].sum())
    if w_agent > 0.0 and "agent_slots" in out and "agent_box" in batch \
            and n_lab > 0:
        ag = _refc_agents.agent_losses(
            slots_ag, tgt_ag, core.agents,
            cam=_resolve_rig_cameras(model, ep_ag,
                                     int(tgt_ag["valid"].shape[0])),
            cls_class_weight=getattr(model, "_cls_class_weight", None),
            vis=vis_ag)
        loss = loss + w_agent * ag["total"]
        # ⭐ refcv8 WP-B (P-GRAD, WP-D 2026-10-04): the agent head is the LARGEST trunk driver (50.1 % of the
        # update) and was in neither side of the conflict detector. Its UNWEIGHTED total, attached, BY KEY -- the
        # detector and the grad-share instrument weight it themselves (`_w_agent`), like every other term.
        extra["agent"] = ag["total"]
        for k_ag in ("presence", "cls", "centre", "size", "yaw", "project",
                     "ground"):
            if f"loss_{k_ag}" in ag:
                extra[f"agent_{k_ag}"] = ag[f"loss_{k_ag}"]
        # ⭐ n PER TERM, in the log row. A detection number without its n is
        # inadmissible, and `n_dropped` is how a too-small `n_queries` becomes
        # VISIBLE instead of silently flattering the head on crowded frames.
        extra["agent_n_target"] = float(ag["n"]["target"])
        extra["agent_n_matched"] = float(ag["n"]["matched"])
        extra["agent_n_dropped"] = float(ag["n"]["dropped"])
        # ⭐ the camera scope and the rows it could not cover, IN THE
        # LOG ROW. A monocular term computed over 12 of 32 rows is not
        # the term the config says it trained.
        extra["agent_rows_with_cam"] = float(ag["n"]["rows_with_cam"])
        extra["agent_rows_no_cam"] = float(ag["n"]["rows_no_cam"])
        # ⭐⭐ refcv7 A9: the per-layer terms (R2), the VIS-1 counts (R3), the presence
        # saturation read (G-LIVE) and, in EVAL mode, the P0 detection pack. Emitted only
        # on the refined path, so a pre-A9 arm's log row is unchanged.
        if "_refine" in ag:
            for _kl, _vl in ag.items():
                if _kl.startswith("loss_layer") or _kl.startswith("loss_presence_layer"):
                    extra["agent_" + _kl[5:]] = _vl
            for _kn in ("layers", "presence_exempt", "presence_matched",
                        "vis1_n_positive", "vis1_n_ignore", "vis1_n_in_filter",
                        "vis1_n_in_filter_unknown_vis"):
                if _kn in ag["n"]:
                    extra[f"agent_n_{_kn}"] = float(ag["n"][_kn])
            # G-LIVE-PRES (A10 §15.2): the fraction of slots with sigma >= 0.5, every row.
            extra["agent_presence_frac_confident"] = _slot_presence.presence_sanity(
                slots_ag["presence_logit"])["frac_confident"]
            if vis_ag is not None and (bool(log_metrics) or not model.training):
                # LOGGING_SPEC_BOX §1 (the cheap census) every row; in EVAL mode the pack
                # itself too, POOLED by the eval loop (never a mean of batch ratios).
                _pk_ag = _det_metrics.window_packs(
                    slots_ag, tgt_ag, vis_ag,
                    presence_cost=("focal" if str(core.agents.presence_loss) == "focal"
                                   else "sigmoid"),
                    match=ag.get("match"), episode_ids=ep_ag,
                    cls_weight=getattr(model, "_cls_class_weight", None))
                extra.update(_det_metrics.train_row_keys(_pk_ag, "agent"))
                if not model.training:
                    extra["_det_pack_agent"] = _pk_ag

    # ---- WP-D: the BEV auxiliary loss -------------------------------------
    # ⛔ `obstacle.offline` enters HERE, in the loss, and nowhere in the
    # forward -- the vision-only rule enforced by WHERE the tensor is read.
    w_bev = float(getattr(model, "_w_bev_aux", 0.0))
    if w_bev > 0.0 and "bev_occ" not in batch:
        # ⛔⛔ REFUSE, DO NOT SKIP -- the `--w-agent` guard one level down, and
        # for the same measured reason: a run that trains, converges, writes a
        # checkpoint and stamps `w_bev_aux` while the head was never supervised
        # would read as "the BEV auxiliary does not help".
        raise SystemExit(
            "[v3] ⛔ --w-bev-aux > 0 but the batch carries no `bev_occ`: this "
            "dataset has no BEV target wired (`ds.bev_spec` is None), so the "
            "auxiliary loss would be SILENTLY SKIPPED while config.json "
            "stamps the weight. Pass --agent-join, or --w-bev-aux 0.")
    if w_bev > 0.0 and "bev_logits" in out and "bev_occ" in batch:
        _bo = batch["bev_occ"].to(device)
        _bm = batch["bev_mask"].to(device)
        if bool(getattr(model, "_bev_shuffle", False)):
            # ⭐ THE INFORMATION CONTROL (--bev-aux-shuffle). A DETERMINISTIC
            # roll, not a random permutation, on purpose: `randperm` would
            # consume RNG and desynchronise this arm's every subsequent draw
            # from the real arm's, so the control would differ in the seed as
            # well as in the information — the same one-variable violation the
            # head's construction order exists to avoid. The training loader
            # SHUFFLES (ResumableEpochSampler), so row i-1 is an unrelated window.
            _bo = torch.roll(_bo, shifts=1, dims=0)
            _bm = torch.roll(_bm, shifts=1, dims=0)
        _bv = _refc_bev_aux.bev_aux_loss(
            out["bev_logits"], _bo, _bm,
            pos_weight=float(core.bev_aux.pos_weight))
        loss = loss + w_bev * _bv["loss"]
        extra["bev"] = _bv["loss"]
        # ⭐ n PER TERM, in the log row, always. `bev_n_supervised` is how a
        # batch of NO_LABEL windows becomes VISIBLE as an exact 0.0 with its
        # reason, instead of a term that quietly contributes nothing; and
        # `bev_n_pos` is the base rate the controls must be read against.
        extra["bev_n_supervised"] = float(_bv["n_supervised"])
        extra["bev_n_pos"] = float(_bv["n_pos"])

    # ---- D-TACGOAL: the 22-token tactical goal SET ------------------------
    # ⭐⭐ THIS IS THE SEAM THAT WAS OPEN. Until 2026-09-09 this file contained
    # ZERO occurrences of `tac_goal_loss` and ZERO of `TacGoalEmitter`, so
    # `refc_v3.py:1320` wrote `cache["tac_goal_logits"]` into a dict nothing
    # read: the head was built (`--tac-goal-tok-head`), stamped
    # (`_seams["tac_goal_tok_head"]["built"]`), forward-run, and had NO
    # GRADIENT PATH. refcv5-v2 trained it for 40,284 steps at grad_abs_sum
    # exactly 0.0.
    #
    # ⛔ THE `w <= 0` BRANCH IS AN ABSENCE, NOT A MULTIPLICATION BY ZERO. The
    # term never enters the graph, so a recipe that does not pass
    # `--w-tac-goal` is BIT-IDENTICAL to the pre-wiring trainer at a fixed
    # seed. That identity is the whole reason this may land beside a live
    # recipe without a rebalancing decision (which is the PI's, queue item 10,
    # and explicitly NOT taken here).
    #
    # ⚠️ AND THE AMBIGUITY THAT COSTS -- named, because `tac_goal_head.py`
    # warns about it in the opposite direction. A guarded term makes
    # `p.grad is None`, which reads IDENTICALLY to "never wired". Here that
    # confusion cannot survive, because the head now HAS A WEIGHT and
    # therefore a ROW in `effective_weights_stamp_v3`: `w_tac_goal = 0.0` in
    # config.json is a POSITIVE RECORD that the term was switched off, which
    # is exactly the evidence the 2026-09-07 census did not have. Inside the
    # channel nothing is guarded -- `tac_goal_loss` divides by a clamped
    # denominator on purpose, so an all-ignored batch still returns a real
    # zero WITH `n_supervised`, and the head still receives a gradient tensor.
    _w_tg = float(getattr(model, "_w_tac_goal", 0.0) or 0.0)
    if _w_tg > 0.0:
        # ⛔⛔ REFUSE, DO NOT SKIP -- the `--w-bev-aux` guard immediately above,
        # and the `--w-agent` guard below it, for the one measured reason:
        # a run that trains, converges, writes a checkpoint and STAMPS
        # `w_tac_goal` while the head was never supervised would read as
        # "the tactical goal set does not help". That is the failure this
        # whole package exists to close, re-manufactured one layer up.
        if "tac_goal_logits" not in out:
            raise SystemExit(
                "[v3] ⛔ --w-tac-goal > 0 but `out` carries no "
                "`tac_goal_logits`: the 22-token head was never built. Pass "
                "--tac-goal-tok-head (with --v7-labels, which pins the v7.0 "
                "tactical vocabulary), or --w-tac-goal 0.")
        if "tac_goal_y" not in batch or "tac_goal_w" not in batch:
            raise SystemExit(
                "[v3] ⛔ --w-tac-goal > 0 but the batch carries no "
                "`tac_goal_y`/`tac_goal_w`: this dataset has no goal-set "
                "target wired (`ds.tac_goal_targets` is False), so the loss "
                "would be SILENTLY SKIPPED while config.json stamps the "
                "weight -- the `w_agent` defect verbatim. Pass --v7-labels, "
                "or --w-tac-goal 0.")
        _tg_loss, _tg_n = _tac_goal_head.tac_goal_loss(
            out["tac_goal_logits"],
            batch["tac_goal_y"].to(device), batch["tac_goal_w"].to(device),
            pos_weight=getattr(model, "_tac_goal_pos_weight", None),
            class_mask=getattr(model, "_tac_goal_class_mask", None))
        loss = loss + _w_tg * _tg_loss
        extra["tac_goal"] = _tg_loss
        # ⭐ n PER TERM, IN THE LOG ROW, ALWAYS. `tac_goal_loss` returns
        # `n_supervised` precisely so a 0.0 can be read as "nothing was in
        # band" rather than "the head is broken" -- the route-head trap its
        # own docstring names (an apparent zero gradient that was a validity
        # MASK, 0.0 -> 0.687 when forced). A bare 0.0 without this number
        # reads as "supervised, and perfect".
        extra["tac_goal_n_supervised"] = float(_tg_n)
        extra["tac_goal_n_pos"] = float(
            ((batch["tac_goal_y"] > 0.5) & (batch["tac_goal_w"] > 0)).sum())

    # ======================================================================= #
    # refcv6 §4 — THE TACTICAL BEHAVIOUR DECODER'S OWN LOSSES                  #
    # ======================================================================= #
    # ⭐⭐ THIS IS THE SEAM THAT WAS OPEN, AND IT WAS OPEN 200x WIDER THAN THE
    # ONE ABOVE. MEASURED at tip 837c308: this file contained ZERO occurrences
    # of `tacv6`, `loss_tacv6` and `behaviour_loss`, while `refc_v3.py:1128`
    # BUILT a 2,262,020-parameter decoder (d_bev 256), `:1622` ran it, and
    # `:1627` wrote `cache["tacv6_*"]` into a dict nothing read. Every one of
    # those parameters sat at `grad_abs_sum` EXACTLY 0.
    #
    # ⛔⛔ AND THE LAYER CAN NEVER LEARN THROUGH THE PLANNER, BY DESIGN.
    # `refcv6_tactical.planner_feeds` detaches all four feeds, and that is
    # CORRECT — with the feed attached, the cheapest way to lower the
    # trajectory loss is to reshape the behaviour head into whatever
    # correlates with the trajectory, and its per-class numbers would then
    # stop measuring what the LABELS taught it. ⇒ The detachment is precisely
    # why this block has to exist: these losses are the layer's ONLY gradient.
    #
    # ⛔ THE `w <= 0` BRANCH IS AN ABSENCE, NOT A MULTIPLICATION BY ZERO — the
    # `--w-tac-goal` rule verbatim. The term never enters the graph, so a
    # recipe that does not pass `--w-tac-v6` is BIT-IDENTICAL to the pre-wiring
    # trainer at a fixed seed. INSIDE the channel nothing is guarded:
    # `tactical_behaviour_losses` computes every term unconditionally and
    # applies the weight by MULTIPLICATION, so `p.grad is None` stays a clean
    # discriminator for "never wired" (42 of 138 optimizer tensors read None
    # on 2026-09-06 because objectives were weighted 0.0 AND guarded).
    _w_t6 = float(getattr(model, "_w_tac_v6", 0.0) or 0.0)
    if _w_t6 > 0.0:
        # ⛔⛔ REFUSE, DO NOT SKIP. A run that trains, converges, writes a
        # checkpoint and STAMPS `w_tac_v6` while the decoder was never
        # supervised would read as "the tactical layer does not help" — the
        # exact refutation this package exists to make impossible.
        if "tacv6_goal_logits" not in out:
            raise SystemExit(
                "[v3] ⛔ --w-tac-v6 > 0 but `out` carries no "
                "`tacv6_goal_logits`: the behaviour decoder was never built "
                "or its scene hook never fired. Pass --tac-decoder-v6 (with "
                "--v7-labels and --agents), or --w-tac-v6 0.")
        if "tac_goal_y" not in batch or "tac_goal_w" not in batch:
            raise SystemExit(
                "[v3] ⛔ --w-tac-v6 > 0 but the batch carries no "
                "`tac_goal_y`/`tac_goal_w`: this dataset has no goal-set "
                "target wired (`ds.tac_goal_targets` is False), so the "
                "22-token BCE would be SILENTLY SKIPPED while config.json "
                "stamps the weight. Pass --v7-labels, or --w-tac-v6 0.")
        if "lat_v7" not in batch or "lon_v7" not in batch:
            raise SystemExit(
                "[v3] ⛔ --w-tac-v6 > 0 but the batch carries no "
                "`lat_v7`/`lon_v7`: the 8+8 action queries would receive no "
                "target at all. Pass --v7-labels, or --w-tac-v6 0.")
        _t6_loss, _t6_tele = v6tac.tactical_behaviour_losses(
            {"goal_logits": out["tacv6_goal_logits"],
             "goal_conf": out["tacv6_goal_conf"],
             "lat_logits": out["tacv6_lat_logits"],
             "lon_logits": out["tacv6_lon_logits"]},
            goal_y=batch["tac_goal_y"].to(device),
            goal_w=batch["tac_goal_w"].to(device),
            lat_target=batch["lat_v7"].to(device),
            lon_target=batch["lon_v7"].to(device),
            # ⛔ THE SAME pos_weight AND class_mask AS `--w-tac-goal`, fitted
            # on the TRAIN split and carried on the model. Re-deriving a
            # second copy here is the derived-constant trap; using a literal
            # would be worse.
            goal_pos_weight=getattr(model, "_tac_goal_pos_weight", None),
            goal_class_mask=getattr(model, "_tac_goal_class_mask", None),
            ignore_index=v7l.IGNORE_ID)
        if "lat_allowed_v7" in batch:
            # refcv8 v9: partial labels (-log sum_allowed p). An exact row's mask is its one bit (censused at load),
            # so the combined mean over exact + partial rows REPLACES the exact-only CE inside the same weight.
            _pc8, _pt8 = r8train.v9_partial_correction(
                out["tacv6_lat_logits"], out["tacv6_lon_logits"], batch["lat_v7"].to(device),
                batch["lon_v7"].to(device), batch["lat_allowed_v7"].to(device), batch["lon_allowed_v7"].to(device),
                v6tac.TacticalLossWeights(), ignore_index=v7l.IGNORE_ID)
            _t6_loss = _t6_loss + _pc8
            extra.update(_pt8)
        loss = loss + _w_t6 * _t6_loss
        # ⭐⭐ THE TACTICAL TERM, EXPOSED TO THE GRADIENT-CONFLICT DETECTOR.
        # PI RULING 2026-09-17 R3 names the detector as the mitigation for a
        # trunk optimised FOUR ways — and MEASURED on this patch's own rig, the
        # tactical loss reaches the trunk with `grad_abs_sum` 78,146 even on the
        # AGENT-ONLY arm, while `CONFLICT_PERCEPTION_TERMS` listed only
        # bev / map / box3d. So the detector has been BLIND to this gradient
        # since the term existed; R3 is what makes that blindness load-bearing.
        # ⛔ The UNWEIGHTED tensor, keyed `tac_v6`: `_conflict_terms` multiplies
        # by the arm's own weight, so handing it a pre-weighted tensor would
        # square the weight and silently misreport the ratio.
        extra["tac_v6"] = _t6_loss
        # ⭐ n PER TERM, ALWAYS, AND PER TERM MEANS THREE NUMBERS HERE. A bare
        # 0.0 on the lat/lon heads reads as "supervised, and perfect", when
        # the normal case is that the window is OUTSIDE the record's ±2 s
        # band: MEASURED 1,157 of 4,823 eval windows are in band, so most
        # batches legitimately supervise the action heads on a minority of
        # rows and `n_supervised` is the only thing that says so.
        extra["tacv6_goal_bce"] = _t6_tele["tac_goal_bce"]
        extra["tacv6_goal_conf_bce"] = _t6_tele["tac_goal_conf_bce"]
        extra["tacv6_lat_ce"] = _t6_tele["tac_lat_ce"]
        extra["tacv6_lon_ce"] = _t6_tele["tac_lon_ce"]
        extra["tacv6_total_weighted"] = _t6_tele["tac_total_weighted"]
        extra["tacv6_n_supervised_goal_cells"] = float(
            _t6_tele["n_supervised_goal_cells"])
        if getattr(model, "_r10_redhold", None) is not None:
            # refcv10 P7(b)+(c) R10-REDHOLD: the censored-HOLD rows' own n / NLL, ALWAYS present on every logged row once the lever is on (G-LIVE reads them)
            extra.update(_r10rh.telemetry(batch["lon_v7"].to(device), batch["lon_allowed_v7"].to(device), out["tacv6_lon_logits"]))
        if getattr(model, "_r10_light", None) is not None:
            # refcv10 P7(d) R10-LIGHT: the TL_RED cell's own n_pos / n_sup / BCE, ALWAYS present on every logged row once the lever is on (G-LIVE reads them)
            extra.update(_r10l.telemetry(batch["tac_goal_y"].to(device), batch["tac_goal_w"].to(device),
                                         getattr(model, "_tac_goal_class_mask", None), out["tacv6_goal_logits"]))
        extra["tacv6_n_supervised_lat"] = float(_t6_tele["n_supervised_lat"])
        extra["tacv6_n_supervised_lon"] = float(_t6_tele["n_supervised_lon"])
        # ⚠️ `tacv6_n_scene` is the decoder's ATTENDED key count. A row that
        # attends to ZERO keys is a scene that reached the decoder empty, and
        # it would otherwise be invisible: the losses are all finite and the
        # arm reads as "behaviours cannot be learned from the scene".
        if "tacv6_n_scene" in out:
            extra["tacv6_n_scene_mean"] = out["tacv6_n_scene"].to(
                torch.float32).mean()

    # ======================================================================= #
    # refcv6 §2/§6 — THE PERCEPTION BRANCH: SAM3 BEV MAP + 3-D CUBOIDS        #
    # ======================================================================= #
    # The PI's central refcv6 instruction (2026-09-16): *"train jointly the
    # resnet-trunk, the bev map (based on the sam2 maps as gt) and a head for
    # 3d bounding boxes extracted from the resnet trunk"*.
    #
    # ⛔ BOTH ARE TRAIN-TIME LABELS AND THEY ENTER HERE, IN THE LOSS, AND
    # NOWHERE IN THE FORWARD. The branch's own `forward` takes ONE argument
    # family (`fmap_s16`, and the camera geometry) and there is no parameter
    # through which a label could arrive — the vision-only rule enforced by
    # where the tensor is read, not by a comment.
    #
    # ⛔ SAM3 maps ONLY. LiDAR is NOT a training target (PI); it may be quoted
    # as an INDEPENDENT EVALUATION REFERENCE and nothing here reads it.
    #
    # ⭐ At both weights 0.0 this whole block is skipped, `_perception` was
    # never built, and the returned dict carries no `map`/`box3d` key — the
    # bit-identity condition, enforced by construction rather than asserted.
    _w_map = float(getattr(model, "_w_map", 0.0))
    _w_b3d = float(getattr(model, "_w_box3d", 0.0))
    if _w_map > 0.0 or _w_b3d > 0.0:
        _br = getattr(model, "_perception", None)
        if _br is None:
            raise SystemExit(
                "[v3] ⛔ --w-map/--w-box3d > 0 but no perception branch was "
                "attached to the model. The weights would be stamped into "
                "config.json and multiply nothing — the `--w-agent` defect "
                "verbatim. This is a trainer wiring error, not an argv one.")
        # ⛔ REFUSE, DO NOT SKIP — the same rule as `agent_box` above. A batch
        # without the targets means the loader was never given the labels, and
        # a silent skip would train the trunk on the planner alone while the
        # record claims a jointly-trained perception branch.
        if _w_map > 0.0 and "map_frac" not in batch:
            raise SystemExit(
                "[v3] ⛔ --w-map > 0 but the batch carries no `map_frac`: "
                "this dataset has no SAM3 map GT attached "
                "(`ds.enable_map_gt` was never called). Pass --map-gt-root.")
        if _w_b3d > 0.0 and "agent_box" not in batch:
            raise SystemExit(
                "[v3] ⛔ --w-box3d > 0 but the batch carries no `agent_box`: "
                "the 3-D set loss is the 2-D set loss plus two masked metre "
                "terms, and without the 2-D targets there is nothing to match "
                "against. Pass --agent-join.")
        # ---- ONE branch forward for BOTH heads, on THIS batch's graph ----- #
        # ⚠️ `out["fmap_s16"]` is the stride-16 map of the LAST OBSERVED frame
        # (`refc.py:3869/3883`) — the same instant `t + w - 1` the map target
        # and the agent target are read at.
        # ⭐⭐⭐ PI RULING 2026-09-17 R2 — THE BRANCH ALREADY RAN, INSIDE THE
        # FORWARD. It used to be called HERE, after `model(...)` returned; that
        # ordering is exactly what made §4's map half unreachable (no BEV token
        # existed when the scene hook fired). The branch now runs in
        # `RefCV3Model._bev_hook`, so this reads its outputs off `out`.
        # ⛔ ONE FORWARD, ONE GRAPH — never two. Re-running `_br(...)` here
        # would build a SECOND lift/encoder/map-head graph on the same
        # `fmap_s16`, double the perception gradient into the trunk relative to
        # the planner's, and leave the behaviour decoder reading a DIFFERENT
        # BEV tensor from the one the map loss scores. Both arms would look
        # healthy and the attribution would be silently wrong.
        _pout = out.get("perception")
        if _pout is None:
            raise SystemExit(
                "[v3] ⛔ --w-map/--w-box3d > 0 but `out['perception']` is "
                "None: the model's forward did not run the perception branch. "
                "Either this core predates the `bev_hook` seam, or the model "
                "is the FLAT arm whose forward returns early. The losses below "
                "would have nothing to read while config.json stamped a "
                "jointly-trained perception branch.")
        if _w_map > 0.0:
            _mlab = batch["map_label"].to(device)
            _msel = _mlab.nonzero(as_tuple=False).flatten()
            extra["map_n_windows"] = float(_mlab.shape[0])
            extra["map_n_labelled"] = float(int(_mlab.sum()))
            if int(_mlab.sum()):
                # ⛔⛔ D-3 (MEASURED 2026-09-22): `map_seen` is a CLIP-LIFETIME mask.
                # 90.088 % of the 590 cells outside the rig's ±60° at EVERY instant are
                # labelled `seen`; 2,170,570 of 19,647,460 supervised cells (11.048 %)
                # sit on cells `BEVLift.forward` has zeroed and replaced with a learned
                # `unobserved` constant -- asking the head to name a class from it.
                _mvalid = _pout.get("map_valid")
                if _mvalid is not None and getattr(model, "_map_lift_valid_mask", True):
                    _mvalid = _mvalid.index_select(0, _msel)
                else:
                    _mvalid = None
                _mrow = _perc.map_loss_row(
                    _pout["map_logits"].index_select(0, _msel),
                    batch["map_frac"].to(device).index_select(0, _msel),
                    batch["map_seen"].to(device).index_select(0, _msel),
                    lift_valid=_mvalid)
                loss = loss + _w_map * _mrow["loss"]
                extra["map"] = _mrow["loss"]
                # ⭐ BOTH counts, BEFORE `n_map_cells` ON PURPOSE:
                # `test_map_iou_drivable.py` measures a CHARACTER distance from that
                # line to `map_iou_drivable`; text inserted before it costs no headroom.
                extra["n_map_cells_seen"] = _mrow["n_map_cells_seen"]
                extra["n_map_cells_unobserved"] = _mrow["n_map_cells_unobserved"]
                extra["n_map_cells"] = _mrow["n_map_cells"]
                # ---- occupancy quality, in a form a collision gate can use --- #
                # ⛔ A SOFT CE IS NOT A QUALITY READ. `map` falls monotonically
                # while telling nobody whether the DRIVABLE mask is right, and a
                # collision gate needs exactly that mask. MEASURED 2026-09-18:
                # the no-information floor -- predict drivable everywhere -- is
                # IoU **0.3412** over 10,068,274 seen cells, so an IoU below that
                # is worse than a constant, and one near it is PREVALENCE rather
                # than skill (`…/2026-09-18-occupancy-floor/`).
                # ⭐ Computed from the SAME tensors that feed the loss, so the
                # `map` value in this row is the instrument check: if the loss
                # matches a banked run and the IoU does not, the IoU is wrong.
                # ⭐ Thresholded the SAME way on both sides (>= 0.5 on the GT
                # fraction and on the softmax probability) -- a prediction scored
                # by argmax against a GT scored by threshold is two rules.
                # ⚠️ ALWAYS LOGGED, never behind a flag: the D9 DAC defect hid for
                # 600 steps x 3 arms because its term was not in the key list.
                with torch.no_grad():
                    _dch = _sem_map.CHANNELS.index("drivable")
                    _sn = batch["map_seen"].to(device).index_select(0, _msel)
                    if _mvalid is not None:      # SAME CELL SET AS THE LOSS
                        _sn = _sn & _mvalid
                    _gt = (batch["map_frac"].to(device).index_select(0, _msel)[:, _dch]
                           >= 0.5) & _sn
                    _pr = (_pout["map_logits"].index_select(0, _msel)
                           .softmax(dim=1)[:, _dch] >= 0.5) & _sn
                    _inter = float((_gt & _pr).sum())
                    _union = float((_gt | _pr).sum())
                    extra["map_iou_drivable"] = _inter / _union if _union else 0.0
                    extra["map_pred_drivable_frac"] = (
                        float(_pr.sum()) / float(_sn.sum()) if float(_sn.sum()) else 0.0)
                    extra["map_gt_drivable_frac"] = (
                        float(_gt.sum()) / float(_sn.sum()) if float(_sn.sum()) else 0.0)
                    # ⛔ AND A THRESHOLD-FREE COMPANION, because the IoU above is
                    # BLIND TO AN UNDER-CONFIDENT HEAD. MEASURED 2026-09-18: at
                    # ImageNet init the softmax is ~1/9 everywhere, NOTHING crosses
                    # 0.5, and the IoU reads EXACTLY 0.0 -- correct, but it would
                    # read 0.0 just the same for a head that had learned the shape
                    # and stayed at 0.45. The mean predicted drivable fraction on
                    # seen cells moves continuously from ~0.111 toward the GT's
                    # ~0.355, so it shows progress the IoU cannot.
                    # ⇒ QUOTE THEM TOGETHER. The IoU says "usable by a gate yet?";
                    # this says "is it learning at all?", and they answer
                    # different questions.
                    _prob = (_pout["map_logits"].index_select(0, _msel)
                             .softmax(dim=1)[:, _dch])
                    extra["map_pred_drivable_prob_mean"] = (
                        float((_prob * _sn).sum()) / float(_sn.sum())
                        if float(_sn.sum()) else 0.0)
            else:
                # ⛔ A COUNTED ZERO, never an absent key. `map = 0.0` with
                # `n_map_cells = 0` is "no window in this batch had a label";
                # a missing key would read as "the head is off".
                extra["map"] = out["fmap_s16"].sum() * 0.0
                extra["n_map_cells"] = 0.0
        if _w_b3d > 0.0:
            _b3_keep = batch.get("agent_label")
            _b3_n = (int(_b3_keep.sum()) if _b3_keep is not None
                     else int(batch["agent_valid"].shape[0]))
            extra["box3d_n_windows"] = float(batch["agent_valid"].shape[0])
            extra["box3d_n_labelled"] = float(_b3_n)
            if _b3_n:
                _sel3 = (_b3_keep.to(device).nonzero(as_tuple=False).flatten()
                         if _b3_keep is not None else
                         torch.arange(batch["agent_valid"].shape[0],
                                      device=device))
                _z = batch.get("agent_zh_mask")
                _t3 = {
                    "box": batch["agent_box"].to(device),
                    "yaw": batch["agent_yaw"].to(device),
                    "cls": batch["agent_cls"].to(device),
                    "valid": batch["agent_valid"].to(device),
                    "occ": batch.get("agent_occ",
                                     torch.full_like(batch["agent_yaw"], -1.0)
                                     ).to(device),
                    "rates": batch.get(
                        "agent_rates",
                        torch.zeros(*batch["agent_yaw"].shape, 3)).to(device),
                    "rates_mask": batch.get(
                        "agent_rates_mask",
                        torch.zeros_like(batch["agent_valid"])).to(device),
                    # ⛔ An absent 3-D label is a MASK, never a zero. With no
                    # --join3d this is all-False and `box3d_set_loss` reports
                    # `n["z"] == 0` — the 2-D total EXACTLY, by its own test.
                    "cz": batch.get(
                        "agent_cz",
                        torch.zeros_like(batch["agent_yaw"])).to(device),
                    "h": batch.get(
                        "agent_h",
                        torch.zeros_like(batch["agent_yaw"])).to(device),
                    "zh_mask": (torch.zeros_like(batch["agent_valid"])
                                if _z is None else _z).to(device)}
                _t3 = {k: v.index_select(0, _sel3) for k, v in _t3.items()}
                # refcv7 A9 R2: `select_slots` also narrows the per-layer "aux" list.
                _s3 = _slot_presence.select_slots(_pout["box_slots"], _sel3,
                                                  int(_b3_keep.shape[0])) \
                    if _b3_keep is not None else _pout["box_slots"]
                _vis3 = _vis1_batch_block(model, batch, device, _b3_keep)
                # ⛔⛔ D-1/D-2 (MEASURED 2026-09-22 on v7-B1, 28,958,699 boxes):
                # until 2026-09-23 this path applied NO field cut, so 59.805 % of its
                # targets were outside the camera and 50.038 % were BEHIND THE EGO, and
                # `match_slots`' nearest-N then spent 50.076 % of its query slots there.
                _brow = _bbf.box3d_row(          # refcv9 B3: OFF = `_perc.box3d_loss_row` with exactly these arguments
                    model, _perc, _s3, _t3,
                    cls_class_weight=getattr(model, "_cls_class_weight", None),
                    visible_filter=bool(getattr(model, "_box3d_visible_filter", True)),
                    presence_loss=str(_br.cfg.presence_loss), vis1=bool(_br.cfg.vis1),
                    vis=_vis3, sel=_sel3)
                loss = loss + _w_b3d * _brow["loss"]
                if _vis3 is not None and (bool(log_metrics) or not model.training):
                    # ⭐ refcv7 A9 P0: LOGGING_SPEC_BOX §1 census every row; the pack itself in
                    # EVAL mode (pooled by the eval loop). The Hungarian set is only needed there.
                    _pk_b3 = _det_metrics.window_packs(
                        _s3, _t3, _vis3,
                        presence_cost=("focal" if str(_br.cfg.presence_loss) == "focal"
                                       else "sigmoid"),
                        episode_ids=(batch["agent_ep"].index_select(
                            0, _sel3.to(batch["agent_ep"].device))
                            if "agent_ep" in batch else None),
                        cls_weight=getattr(model, "_cls_class_weight", None),
                        with_match=not model.training,
                        # refcv8 WP-C I2: EVAL packs only, and only with --det-zh-trust (default: the tip's pack)
                        with_zh_range=(bool(getattr(model, "_det_zh_range", False))
                                       and not model.training))
                    extra.update(_det_metrics.train_row_keys(_pk_b3, "box3d"))
                    if not model.training:
                        extra["_det_pack_box3d"] = _pk_b3
                extra["box3d"] = _brow["loss"]
                for _k3, _v3 in _brow.items():
                    if _k3 != "loss":
                        extra[_k3] = _v3
            else:
                extra["box3d"] = out["fmap_s16"].sum() * 0.0
                extra["box3d_n_z"] = 0.0

    # ---- refcv7 NEW-2 (SPEC_REFCV7 §6.2, §11): THE map, at 10 cm ------------ #
    # ⛔ ABSENT from the graph when the branch is not built (`None` -> nothing is
    # added, nothing logged); with it built every missing input REFUSES. Under A6
    # there is no 0.5 m map term to sit beside it (`--w-map 0` is pinned).
    # ⭐ step-cost lever 2: per-class signal on LOGGED train steps (and always in eval)
    _mh_term = _map_hires_loss(model, out, batch, device, extra,
                               with_metrics=bool(log_metrics) or not model.training)
    if _mh_term is not None:
        loss = loss + _mh_term
    # ---- refcv9 AUX-FULL (C3 B1 / C4 B2, B2c): the TRAINING-ONLY aux heads in the FULL model's loss ---------------------------------- #
    # ⭐ The SAME `loss_term` functions, in the SAME order and at the SAME place as `compute_losses_perc_rig` (no second formula): E2 / E3
    # train the head INSIDE the full model when E1 crowns B1 / B2 / B2c. DORMANT: with `--r9-box-depth-aux` / `--r9-box-persp-aux` /
    # `--r9-box-bev2-aux` absent no head is built, `loss_term` returns None, and nothing is added (bit-identical to the tip). ⛔ Both
    # REFUSE rather than skip: a built head whose batch carries no targets, no `fmap_s8` / `fmap_s16` or no pooled BEV is a SystemExit.
    # The launch gate keeps forbidding the flags for refcv9-full until the MM flips the profile (`launch_gate._R9F_AUX_ALL`).
    _bd_term = _bda.loss_term(model, out, batch, device, extra)
    if _bd_term is not None:
        loss = loss + _bd_term
    _p3_term = _p3f.loss_term(model, out, batch, device, extra)
    if _p3_term is not None:
        loss = loss + _p3_term
    # ---- refcv10 R10-BEV: the BEV semantic head on the pooled planner BEV (TRAINING forward only; OFF / eval mode: returns None, nothing is added) ---- #
    # ⛔ REFUSES rather than skips: a built head whose forward carried no `bev_feats`, or whose batch carries no `r10_bev_sem` / `r10_bev_label`, is a SystemExit.
    _r10b_term = _r10b.loss_term(model, out, batch, device, extra)
    if _r10b_term is not None:
        loss = loss + _r10b_term
    # ---- refcv10 P1 R10-WPS: the waypoint scene heads on the `bev_wp` samples (TRAINING forward only; OFF / eval mode: returns None). REFUSES rather than skips: no tapped sample, or a batch without the four keys, is a SystemExit. ---- #
    _r10w_term = _r10w.loss_term(model, out, batch, device, extra)
    if _r10w_term is not None:
        loss = loss + _r10w_term

    # ---- refcv7 (PI 2026-09-19): WTA proposals + the disentangled scorer ----
    # ⛔ Both terms are ABSENT from the graph at weight 0 (not multiplied by 0),
    # so a refcv6 run is bit-identical. With a weight they REFUSE rather than
    # skip when their inputs are missing (the WP-6 rule).
    _w_r7w = float(getattr(model, "_w_r7_wta", 0.0) or 0.0)
    _w_r7s = float(getattr(model, "_w_r7_scorer", 0.0) or 0.0)
    if _w_r7w > 0.0 or _w_r7s > 0.0:
        if "r7_wta" not in out:
            raise SystemExit("[refcv7] ⛔ a refcv7 weight is set but `out` has "
                             "no `r7_wta`: the heads were not built or their "
                             "forward never ran.")
        _gt7 = traj_tgt.float()
        if _w_r7w > 0.0:
            _l7w, _best7 = r7h.wta_loss(out["r7_wta"].float(), _gt7, slot_valid)
            loss = loss + _w_r7w * _l7w
            extra["r7_wta"] = _l7w
            extra["r7_wta_best_l1"] = _l7w.detach()
        if _w_r7s > 0.0:
            for _k in ("r7_agent_fut", "r7_agent_fut_valid", "r7_agent_fut_label",
                       "map_frac", "map_seen"):
                if _k not in batch:
                    raise SystemExit(
                        f"[refcv7] ⛔ --w-r7-scorer > 0 but the batch has no "
                        f"`{_k}`: that oracle input is not wired "
                        f"(`ds.r7_agent_future` / the map store), so a scorer "
                        f"head would be trained on abstentions only.")
            _slot_t = torch.tensor([h * 0.1 for h in v3.V3_HORIZONS],
                                   device=device, dtype=torch.float32)
            _cand = out["r7_candidates"].float()                 # detached
            model._r7_calls = int(getattr(model, "_r7_calls", 0)) + 1
            _np7 = int(getattr(model, "_r7_n_perturb", 0) or 0)
            _extra_c = [_gt7[:, None]]                           # the human path
            if _np7 > 0:
                _extra_c.append(r7o.smooth_perturbations(
                    torch.cat([_cand, _gt7[:, None]], dim=1), _slot_t, _np7,
                    seed=model._r7_calls))
            _xc = torch.cat(_extra_c, dim=1).detach()
            _allc = torch.cat([_cand, _xc], dim=1)
            _ag = batch["r7_agent_fut"].to(device).permute(0, 2, 1, 3).float()
            _agv = batch["r7_agent_fut_valid"].to(device).permute(0, 2, 1)
            _lab_ok = batch["r7_agent_fut_label"].to(device).all(dim=1)  # [B]
            _mf = batch["map_frac"].to(device).float()
            _ms = batch["map_seen"].to(device).to(torch.bool)
            _v_lim = out.get("r7_v_lim")
            _vl = None
            if _v_lim is not None and bool(torch.isfinite(_v_lim).any()):
                _vl = torch.where(torch.isfinite(_v_lim), _v_lim.float(),
                                  torch.full_like(_v_lim.float(), 1e6))
            _orc = r7o.oracle_subscores(
                _allc, _slot_t, v0.float(), _gt7, slot_valid,
                agents=_ag, agents_valid=_agv,
                drivable=_mf[:, 1], seen=_ms, max_speed_ms=_vl,
                nav_cmd=nav_cmd, nav_tau_rad=model._r7_nav_tau_rad)
            # NC/TTC abstain unless EVERY slot's agent set is labelled
            for _k in ("nc", "ttc"):
                _orc[_k + "_mask"] = _orc[_k + "_mask"] & _lab_ok[:, None]
            # ⛔⛔ A TRUNCATED GT IS NOT A GOOD TRAJECTORY. MEASURED 2026-09-19 on
            # eval-139: `waypoint_targets` CLAMPS past the clip end, so a window
            # whose 6 s horizon runs off the clip has a GT that stalls — it reads
            # as a violent stop and scores comfort 0 (on COMPLETE GT the human
            # fails comfort 0/161 times). Feeding that as the scorer's positive
            # example, and deriving EP / nav from its length and heading, would
            # teach the scorer that stopping dead is what the human does.
            # ⇒ rows without a complete GT: the GT CANDIDATE is masked out of
            # every sub-score, and the two GT-DERIVED sub-scores abstain.
            _gt_full = slot_valid.all(dim=1)                       # [B]
            _gt_col = _cand.shape[1]                               # the GT column
            for _k in r7o.SUBSCORES:
                _mk = _orc[_k + "_mask"].clone()
                _mk[:, _gt_col] = _mk[:, _gt_col] & _gt_full
                if _k in ("ep", "nav"):
                    _mk = _mk & _gt_full[:, None]
                _orc[_k + "_mask"] = _mk
            extra["r7_gt_full_frac"] = float(_gt_full.float().mean())
            if "map_label" in batch:
                _orc["dac_mask"] = (_orc["dac_mask"]
                                    & batch["map_label"].to(device).bool()[:, None])
            if _vl is not None:
                _orc["spd_mask"] = (_orc["spd_mask"]
                                    & torch.isfinite(_v_lim).to(device)[:, None])
            _lx = model.refcv7_scorer.score(out["r7_mem"], _xc, out["r7_v0"],
                                            out["r7_cond"])
            _lall = {k: torch.cat([out["r7_logits"][k], _lx[k]], dim=1)
                     for k in out["r7_logits"]}
            _l7s, _log7 = r7h.scorer_loss(_lall, _orc)
            loss = loss + _w_r7s * _l7s
            extra["r7_scorer"] = _l7s
            for _k, _v in _log7.items():
                extra[f"r7_bce_{_k}"] = _v
            with torch.no_grad():
                for _k in r7o.SUBSCORES:
                    _m = _orc[_k + "_mask"]
                    extra[f"r7_orc_{_k}_rate"] = (
                        float(_orc[_k][_m].mean()) if bool(_m.any()) else float("nan"))
                    extra[f"r7_orc_{_k}_cov"] = float(_m.float().mean())
                # ⭐ selection quality ON THE ORACLE, with its RANDOM control
                # (memory: an oracle gap without a random control is not a claim)
                _n = _cand.shape[1]
                _agg = r7o.aggregate({k: _orc[k][:, :_n] for k in r7o.SUBSCORES})
                _b = torch.arange(_agg.shape[0], device=device)
                extra["r7_sel_oracle_pick"] = float(_agg[_b, out["r7_sel_idx"]].mean())
                extra["r7_sel_oracle_best"] = float(_agg.max(dim=1).values.mean())
                extra["r7_sel_oracle_random"] = float(_agg.mean())

    # ---- refcv8 WP-B losses (constraint heads, allocated matched L1, L_sat, listwise, sub-scores) --------------- #
    if _r8_prep is not None and "v_max_ms" in _r8_prep["fwd"] and log_metrics:
        # X3: the FED speed channel's bytes, per logged step -- two arms' channels are compared off their logs
        extra["r8_spd_crc"] = float(r8train.speed_crc(_r8_prep["fwd"]["v_max_ms"], _r8_prep["fwd"]["v_max_valid"]))
    if log_metrics and "vis1_rekeyed" in batch:
        extra["vis1_rekeyed"] = float(batch["vis1_rekeyed"].sum())
    if _r8_prep is not None and not _r8_prep.get("speed_only"):
        _l8, _t8 = r8train.r8_losses(model, out, _r8_prep, traj_tgt, slot_valid)
        loss = loss + _l8
        extra["r8_total"] = _l8.detach()
        extra["r8"] = _l8                       # attached, ALREADY weighted (grad_share enters it at 1.0)
        extra.update(_t8)
    # ---- refcv9 R9-PF: the progress + decision loss (calibration rows; in the calibration stage it IS the loss) ---- #
    if getattr(model, "r9_prog", None) is not None:
        if "r9_profiles" not in out:
            raise SystemExit("[refcv9] the progress head is built but the forward emitted no r9_profiles")
        _l9, _t9 = _r9p.r9_losses(cfg.refcv9, out, traj_tgt, slot_valid, v0, core.trajectory.horizons)
        extra.update(_t9)
        extra["r9_total"] = _l9.detach()
        if _r9p.calib_stage_active(model):
            loss = _l9
        elif cfg.refcv9.joint:                  # refcv9 PR (BUILD_SPEC B2b): the joint residual reaches backward(); T3 mutates THIS line
            loss = loss + _l9
            extra["r9"] = _l9                   # attached, ALREADY weighted (w_prog is inside `_l9`)
    # ---- refcv10 R10-SCR: the joint online per-term PDM scorer (TRAINING forward only; heads absent: nothing is added) ---- #
    if model.training and getattr(model, "_r10_labeller", None) is not None:
        _l10, _t10 = _r10s.scorer_loss(model, out, batch, model._r10_labeller, model._r10_resolver)
        loss = loss + float(model._w_r10) * _l10
        extra["r10_total"] = (float(model._w_r10) * _l10).detach()
        extra["r10"] = float(model._w_r10) * _l10         # attached, ALREADY weighted
        extra.update(_t10)
    # ---- FAM-1 FL2: the trunk L2-SP anchor (`--w-trunk-l2sp`; absent attribute / weight 0 / an eval forward: returns None, nothing is added) ---- #
    _l2sp_term = _fam1.loss_term(model, extra)
    if _l2sp_term is not None:
        loss = loss + _l2sp_term
    return {"loss": loss, "traj": loss_traj, "cls": loss_cls, "law": loss_law,
            "route": loss_route, "lat": loss_lat, "lon": loss_lon,
            "lat_tac": loss_lat_tac, "lon_tac": loss_lon_tac,
            "anchor_acc": (out["anchor_logits"].argmax(1) == a_star)
            .float().mean(), "slot_valid_frac": sv.mean(), **extra}


def compute_losses_perc_rig(model, batch: dict, device: str, mode: str = "diffusion",
                           ablate_frames: bool = False, log_metrics: bool = True) -> dict:
    """refcv9 C7 -- the E1 perception-only rig's loss: the agent / box3d / map / 10 cm-map terms, GENERATED VERBATIM from
    compute_losses_v3's own blocks (lines 6075-6208, 6439-6659 of the tip), so a weight means what it means in refcv8.
    The newest window row only; no planner term exists to be summed. ``mode`` is accepted for signature parity."""
    if ablate_frames:
        raise SystemExit("[r9-perc-rig] --ablate-frames is a planner-rig lever and is refused here")
    cfg = model.cfg
    core = cfg.core
    frames = frames_to_device(batch["frames"][:, -1:], device)       # K = 3 stacked frames of the NEWEST row
    _r9ph.maybe_apply_(model, frames)                                # refcv9 C10 --r9-photometric: IN PLACE, one draw per sample, TRAINING forward only (OFF / eval: nothing)
    # ⛔ RESOLVED BEFORE THE FORWARD, because the BEV encoder now runs INSIDE
    # it. Until tonight the branch ran after `model(...)` returned and could
    # look the geometry up itself; that ordering is precisely what kept the
    # behaviour decoder from ever seeing a map. ⚠️ An EXPLICIT argument, not a
    # one-shot setter: `set_ego_window`'s POP idiom exists only because
    # `RefCV3Model.forward` could not be edited, and it can be here.
    _pgrid = _pvalid = None
    _pbr = getattr(model, "_perception", None)
    if _pbr is not None and _pbr.lift is not None:
        _bank = getattr(model, "_lift_bank", None)
        if _bank is None:
            raise SystemExit(
                "[v3] ⛔ the BEV lift is built but no per-clip geometry bank "
                "is attached. One mount pose for a corpus whose MEASURED "
                "height spans 1.2131-1.6672 m (554 distinct values in 2,400 "
                "clips) biases every cell the lift fills.")
        if "map_ep" not in batch:
            raise SystemExit(
                "[v3] ⛔ the BEV lift needs `map_ep` and the batch carries "
                "none — a camera would attach to the wrong clip, silently, "
                "with every count still looking healthy.")
        _pgrid, _pvalid = _bank.for_episodes(batch["map_ep"], device=device)
    elif getattr(model, "_map_hires", None) is not None:
        # ⭐ refcv7 A6: the forward's ONE lift is the 10 cm branch's (stride 8 at
        # 0.25 m over the declared extent); its per-clip geometry is THE perception
        # geometry, and the perception branch (the planner pool) takes none.
        _hbank = getattr(model, "_lift_bank_hires", None)
        if _hbank is None or "map_ep" not in batch:
            raise SystemExit(
                "[v3] ⛔ --map-hires on without a 0.25 m lift bank or `map_ep`: the "
                "one lift would sample the trunk at no camera.")
        _pgrid, _pvalid = _hbank.for_episodes(batch["map_ep"], device=device)
    # ⭐ refcv8 WP-B: the GT hypothesis + constraint targets + the scheduled-sampling teacher (one-shot on the model)
    _bw.stage(model, batch, device)               # refcv9 T1: the past frames s8 maps + the PAST-pose transforms, staged for the lift hook BEFORE the forward (OFF: nothing)
    _bbf.prepare(model, batch, device)            # refcv9 B3 --r9-box-dn: the DN pack BEFORE the forward (training only; OFF: nothing)
    _bc5.stage(model, batch, device)              # refcv9 C5 lever 4 --r9-box-perframe-queries: the per-row rig camera for the seed lift, BEFORE the forward (OFF: nothing)
    out = model(frames, perception_grid=_pgrid, perception_valid=_pvalid)
    loss = torch.zeros((), device=device)
    extra: dict = {}
    w_agent = float(getattr(model, "_w_agent", 0.0))
    if w_agent > 0.0 and "agent_box" not in batch:
        # ⛔⛔ REFUSE, DO NOT SKIP. MEASURED on the tiny rig 2026-09-05: with
        # `--agents head --w-agent 1.0` on a dataset that carries no
        # `obstacle.offline` join, this branch was a silent `and "agent_box" in
        # batch` no-op -- the run trained, converged, wrote a checkpoint, and
        # stamped `w_agent: 1.0` in config.json while THE DETECTOR WAS NEVER
        # SUPERVISED. The head would have been shaped only by the planner loss
        # through its token gate, and the arm would have read as "the learned
        # agent head does not help".
        # ⭐ This is the SAME failure the --w-agent 0 guard in
        # `_pin_refcv5_seams` refuses, one level down: there the loss weight is
        # missing, here the LABELS are. A guard on the flag alone is not
        # enough, because the flag was set correctly.
        raise SystemExit(
            "[v3] ⛔ --w-agent > 0 but the batch carries no `agent_box`: this "
            "dataset has no obstacle.offline join wired, so the detection loss "
            "would be SILENTLY SKIPPED and the run would stamp w_agent > 0 "
            "while training no detector. Wire the join into the dataset (see "
            "`train_p8_occupancy.JoinFileReader` + "
            "`agent_slots.targets_from_join`), or run --agents oracle / "
            "--w-agent 0.")
    if w_agent > 0.0 and "agent_slots" in out and "agent_box" in batch:
        tgt_ag = {"box": batch["agent_box"].to(device),
                  "yaw": batch["agent_yaw"].to(device),
                  "cls": batch["agent_cls"].to(device),
                  "valid": batch["agent_valid"].to(device),
                  "occ": batch.get("agent_occ",
                                   torch.full_like(batch["agent_yaw"], -1.0)
                                   ).to(device),
                  "rates": batch.get(
                      "agent_rates",
                      torch.zeros(*batch["agent_yaw"].shape, 3)).to(device),
                  "rates_mask": batch.get(
                      "agent_rates_mask",
                      torch.zeros_like(batch["agent_valid"])).to(device)}
        # ⛔⛔ NO_LABEL IS NOT "LABELLED CLEAR", AND THE DIFFERENCE IS A
        # HALLUCINATION EITHER WAY ROUND. An absent (clip, frame) line means
        # the join says NOTHING about that frame (the label span ends ~20 s
        # in); an EMPTY agents list means the road really was clear. Scoring
        # the first as the second trains the presence head to say "empty" on
        # frames full of cars -- the `"no agents"` defect the join doc names.
        # `agent_label` carries the distinction from the dataset and the rows
        # are SELECTED here, so the DETR set loss never sees a NO_LABEL frame.
        keep_ag = batch.get("agent_label")
        ep_ag = batch.get("agent_ep")
        n_lab = (int(keep_ag.sum()) if keep_ag is not None
                 else int(batch["agent_valid"].shape[0]))
        extra["agent_n_windows"] = float(batch["agent_valid"].shape[0])
        extra["agent_n_labelled"] = float(n_lab)
        if keep_ag is not None and n_lab:
            sel = keep_ag.to(device).nonzero(as_tuple=False).flatten()
            # ⛔ THE EPISODE IDS ARE SELECTED WITH THE SAME MASK. A
            # camera list built from the UNSELECTED ids would be the
            # right length only by accident and would attach clip k's
            # mount pose to clip k+1's row -- silently, and with every
            # count still looking healthy.
            if ep_ag is not None:
                ep_ag = ep_ag.index_select(
                    0, keep_ag.nonzero(as_tuple=False).flatten())
            tgt_ag = {k: v.index_select(0, sel) for k, v in tgt_ag.items()}
            # refcv7 A9 R2: `select_slots` is the comprehension this replaced, plus the
            # per-layer "aux" list (a list passed through unselected would misalign rows).
            slots_ag = _slot_presence.select_slots(out["agent_slots"], sel,
                                                   int(keep_ag.shape[0]))
        else:
            slots_ag = out["agent_slots"]
        # refcv7 A9 R3: the VIS-1 block, selected with the SAME label mask.
        vis_ag = _vis1_batch_block(model, batch, device,
                                   keep_ag if (keep_ag is not None and n_lab) else None)
        if "agent_n_raw" in batch:
            extra["agent_n_raw"] = float(batch["agent_n_raw"].sum())
        if "agent_n_truncated" in batch:
            extra["agent_n_truncated"] = float(
                batch["agent_n_truncated"].sum())
    if w_agent > 0.0 and "agent_slots" in out and "agent_box" in batch \
            and n_lab > 0:
        ag = _refc_agents.agent_losses(
            slots_ag, tgt_ag, core.agents,
            cam=_resolve_rig_cameras(model, ep_ag,
                                     int(tgt_ag["valid"].shape[0])),
            cls_class_weight=getattr(model, "_cls_class_weight", None),
            vis=vis_ag)
        loss = loss + w_agent * ag["total"]
        # ⭐ refcv8 WP-B (P-GRAD, WP-D 2026-10-04): the agent head is the LARGEST trunk driver (50.1 % of the
        # update) and was in neither side of the conflict detector. Its UNWEIGHTED total, attached, BY KEY -- the
        # detector and the grad-share instrument weight it themselves (`_w_agent`), like every other term.
        extra["agent"] = ag["total"]
        for k_ag in ("presence", "cls", "centre", "size", "yaw", "project",
                     "ground"):
            if f"loss_{k_ag}" in ag:
                extra[f"agent_{k_ag}"] = ag[f"loss_{k_ag}"]
        # ⭐ n PER TERM, in the log row. A detection number without its n is
        # inadmissible, and `n_dropped` is how a too-small `n_queries` becomes
        # VISIBLE instead of silently flattering the head on crowded frames.
        extra["agent_n_target"] = float(ag["n"]["target"])
        extra["agent_n_matched"] = float(ag["n"]["matched"])
        extra["agent_n_dropped"] = float(ag["n"]["dropped"])
        # ⭐ the camera scope and the rows it could not cover, IN THE
        # LOG ROW. A monocular term computed over 12 of 32 rows is not
        # the term the config says it trained.
        extra["agent_rows_with_cam"] = float(ag["n"]["rows_with_cam"])
        extra["agent_rows_no_cam"] = float(ag["n"]["rows_no_cam"])
        # ⭐⭐ refcv7 A9: the per-layer terms (R2), the VIS-1 counts (R3), the presence
        # saturation read (G-LIVE) and, in EVAL mode, the P0 detection pack. Emitted only
        # on the refined path, so a pre-A9 arm's log row is unchanged.
        if "_refine" in ag:
            for _kl, _vl in ag.items():
                if _kl.startswith("loss_layer") or _kl.startswith("loss_presence_layer"):
                    extra["agent_" + _kl[5:]] = _vl
            for _kn in ("layers", "presence_exempt", "presence_matched",
                        "vis1_n_positive", "vis1_n_ignore", "vis1_n_in_filter",
                        "vis1_n_in_filter_unknown_vis"):
                if _kn in ag["n"]:
                    extra[f"agent_n_{_kn}"] = float(ag["n"][_kn])
            # G-LIVE-PRES (A10 §15.2): the fraction of slots with sigma >= 0.5, every row.
            extra["agent_presence_frac_confident"] = _slot_presence.presence_sanity(
                slots_ag["presence_logit"])["frac_confident"]
            if vis_ag is not None and (bool(log_metrics) or not model.training):
                # LOGGING_SPEC_BOX §1 (the cheap census) every row; in EVAL mode the pack
                # itself too, POOLED by the eval loop (never a mean of batch ratios).
                _pk_ag = _det_metrics.window_packs(
                    slots_ag, tgt_ag, vis_ag,
                    presence_cost=("focal" if str(core.agents.presence_loss) == "focal"
                                   else "sigmoid"),
                    match=ag.get("match"), episode_ids=ep_ag,
                    cls_weight=getattr(model, "_cls_class_weight", None))
                extra.update(_det_metrics.train_row_keys(_pk_ag, "agent"))
                if not model.training:
                    extra["_det_pack_agent"] = _pk_ag

    # ---- WP-D: the BEV auxiliary loss -------------------------------------
    # ⛔ `obstacle.offline` enters HERE, in the loss, and nowhere in the
    # forward -- the vision-only rule enforced by WHERE the tensor is read.
    _w_map = float(getattr(model, "_w_map", 0.0))
    _w_b3d = float(getattr(model, "_w_box3d", 0.0))
    if _w_map > 0.0 or _w_b3d > 0.0:
        _br = getattr(model, "_perception", None)
        if _br is None:
            raise SystemExit(
                "[v3] ⛔ --w-map/--w-box3d > 0 but no perception branch was "
                "attached to the model. The weights would be stamped into "
                "config.json and multiply nothing — the `--w-agent` defect "
                "verbatim. This is a trainer wiring error, not an argv one.")
        # ⛔ REFUSE, DO NOT SKIP — the same rule as `agent_box` above. A batch
        # without the targets means the loader was never given the labels, and
        # a silent skip would train the trunk on the planner alone while the
        # record claims a jointly-trained perception branch.
        if _w_map > 0.0 and "map_frac" not in batch:
            raise SystemExit(
                "[v3] ⛔ --w-map > 0 but the batch carries no `map_frac`: "
                "this dataset has no SAM3 map GT attached "
                "(`ds.enable_map_gt` was never called). Pass --map-gt-root.")
        if _w_b3d > 0.0 and "agent_box" not in batch:
            raise SystemExit(
                "[v3] ⛔ --w-box3d > 0 but the batch carries no `agent_box`: "
                "the 3-D set loss is the 2-D set loss plus two masked metre "
                "terms, and without the 2-D targets there is nothing to match "
                "against. Pass --agent-join.")
        # ---- ONE branch forward for BOTH heads, on THIS batch's graph ----- #
        # ⚠️ `out["fmap_s16"]` is the stride-16 map of the LAST OBSERVED frame
        # (`refc.py:3869/3883`) — the same instant `t + w - 1` the map target
        # and the agent target are read at.
        # ⭐⭐⭐ PI RULING 2026-09-17 R2 — THE BRANCH ALREADY RAN, INSIDE THE
        # FORWARD. It used to be called HERE, after `model(...)` returned; that
        # ordering is exactly what made §4's map half unreachable (no BEV token
        # existed when the scene hook fired). The branch now runs in
        # `RefCV3Model._bev_hook`, so this reads its outputs off `out`.
        # ⛔ ONE FORWARD, ONE GRAPH — never two. Re-running `_br(...)` here
        # would build a SECOND lift/encoder/map-head graph on the same
        # `fmap_s16`, double the perception gradient into the trunk relative to
        # the planner's, and leave the behaviour decoder reading a DIFFERENT
        # BEV tensor from the one the map loss scores. Both arms would look
        # healthy and the attribution would be silently wrong.
        _pout = out.get("perception")
        if _pout is None:
            raise SystemExit(
                "[v3] ⛔ --w-map/--w-box3d > 0 but `out['perception']` is "
                "None: the model's forward did not run the perception branch. "
                "Either this core predates the `bev_hook` seam, or the model "
                "is the FLAT arm whose forward returns early. The losses below "
                "would have nothing to read while config.json stamped a "
                "jointly-trained perception branch.")
        if _w_map > 0.0:
            _mlab = batch["map_label"].to(device)
            _msel = _mlab.nonzero(as_tuple=False).flatten()
            extra["map_n_windows"] = float(_mlab.shape[0])
            extra["map_n_labelled"] = float(int(_mlab.sum()))
            if int(_mlab.sum()):
                # ⛔⛔ D-3 (MEASURED 2026-09-22): `map_seen` is a CLIP-LIFETIME mask.
                # 90.088 % of the 590 cells outside the rig's ±60° at EVERY instant are
                # labelled `seen`; 2,170,570 of 19,647,460 supervised cells (11.048 %)
                # sit on cells `BEVLift.forward` has zeroed and replaced with a learned
                # `unobserved` constant -- asking the head to name a class from it.
                _mvalid = _pout.get("map_valid")
                if _mvalid is not None and getattr(model, "_map_lift_valid_mask", True):
                    _mvalid = _mvalid.index_select(0, _msel)
                else:
                    _mvalid = None
                _mrow = _perc.map_loss_row(
                    _pout["map_logits"].index_select(0, _msel),
                    batch["map_frac"].to(device).index_select(0, _msel),
                    batch["map_seen"].to(device).index_select(0, _msel),
                    lift_valid=_mvalid)
                loss = loss + _w_map * _mrow["loss"]
                extra["map"] = _mrow["loss"]
                # ⭐ BOTH counts, BEFORE `n_map_cells` ON PURPOSE:
                # `test_map_iou_drivable.py` measures a CHARACTER distance from that
                # line to `map_iou_drivable`; text inserted before it costs no headroom.
                extra["n_map_cells_seen"] = _mrow["n_map_cells_seen"]
                extra["n_map_cells_unobserved"] = _mrow["n_map_cells_unobserved"]
                extra["n_map_cells"] = _mrow["n_map_cells"]
                # ---- occupancy quality, in a form a collision gate can use --- #
                # ⛔ A SOFT CE IS NOT A QUALITY READ. `map` falls monotonically
                # while telling nobody whether the DRIVABLE mask is right, and a
                # collision gate needs exactly that mask. MEASURED 2026-09-18:
                # the no-information floor -- predict drivable everywhere -- is
                # IoU **0.3412** over 10,068,274 seen cells, so an IoU below that
                # is worse than a constant, and one near it is PREVALENCE rather
                # than skill (`…/2026-09-18-occupancy-floor/`).
                # ⭐ Computed from the SAME tensors that feed the loss, so the
                # `map` value in this row is the instrument check: if the loss
                # matches a banked run and the IoU does not, the IoU is wrong.
                # ⭐ Thresholded the SAME way on both sides (>= 0.5 on the GT
                # fraction and on the softmax probability) -- a prediction scored
                # by argmax against a GT scored by threshold is two rules.
                # ⚠️ ALWAYS LOGGED, never behind a flag: the D9 DAC defect hid for
                # 600 steps x 3 arms because its term was not in the key list.
                with torch.no_grad():
                    _dch = _sem_map.CHANNELS.index("drivable")
                    _sn = batch["map_seen"].to(device).index_select(0, _msel)
                    if _mvalid is not None:      # SAME CELL SET AS THE LOSS
                        _sn = _sn & _mvalid
                    _gt = (batch["map_frac"].to(device).index_select(0, _msel)[:, _dch]
                           >= 0.5) & _sn
                    _pr = (_pout["map_logits"].index_select(0, _msel)
                           .softmax(dim=1)[:, _dch] >= 0.5) & _sn
                    _inter = float((_gt & _pr).sum())
                    _union = float((_gt | _pr).sum())
                    extra["map_iou_drivable"] = _inter / _union if _union else 0.0
                    extra["map_pred_drivable_frac"] = (
                        float(_pr.sum()) / float(_sn.sum()) if float(_sn.sum()) else 0.0)
                    extra["map_gt_drivable_frac"] = (
                        float(_gt.sum()) / float(_sn.sum()) if float(_sn.sum()) else 0.0)
                    # ⛔ AND A THRESHOLD-FREE COMPANION, because the IoU above is
                    # BLIND TO AN UNDER-CONFIDENT HEAD. MEASURED 2026-09-18: at
                    # ImageNet init the softmax is ~1/9 everywhere, NOTHING crosses
                    # 0.5, and the IoU reads EXACTLY 0.0 -- correct, but it would
                    # read 0.0 just the same for a head that had learned the shape
                    # and stayed at 0.45. The mean predicted drivable fraction on
                    # seen cells moves continuously from ~0.111 toward the GT's
                    # ~0.355, so it shows progress the IoU cannot.
                    # ⇒ QUOTE THEM TOGETHER. The IoU says "usable by a gate yet?";
                    # this says "is it learning at all?", and they answer
                    # different questions.
                    _prob = (_pout["map_logits"].index_select(0, _msel)
                             .softmax(dim=1)[:, _dch])
                    extra["map_pred_drivable_prob_mean"] = (
                        float((_prob * _sn).sum()) / float(_sn.sum())
                        if float(_sn.sum()) else 0.0)
            else:
                # ⛔ A COUNTED ZERO, never an absent key. `map = 0.0` with
                # `n_map_cells = 0` is "no window in this batch had a label";
                # a missing key would read as "the head is off".
                extra["map"] = out["fmap_s16"].sum() * 0.0
                extra["n_map_cells"] = 0.0
        if _w_b3d > 0.0:
            _b3_keep = batch.get("agent_label")
            _b3_n = (int(_b3_keep.sum()) if _b3_keep is not None
                     else int(batch["agent_valid"].shape[0]))
            extra["box3d_n_windows"] = float(batch["agent_valid"].shape[0])
            extra["box3d_n_labelled"] = float(_b3_n)
            if _b3_n:
                _sel3 = (_b3_keep.to(device).nonzero(as_tuple=False).flatten()
                         if _b3_keep is not None else
                         torch.arange(batch["agent_valid"].shape[0],
                                      device=device))
                _z = batch.get("agent_zh_mask")
                _t3 = {
                    "box": batch["agent_box"].to(device),
                    "yaw": batch["agent_yaw"].to(device),
                    "cls": batch["agent_cls"].to(device),
                    "valid": batch["agent_valid"].to(device),
                    "occ": batch.get("agent_occ",
                                     torch.full_like(batch["agent_yaw"], -1.0)
                                     ).to(device),
                    "rates": batch.get(
                        "agent_rates",
                        torch.zeros(*batch["agent_yaw"].shape, 3)).to(device),
                    "rates_mask": batch.get(
                        "agent_rates_mask",
                        torch.zeros_like(batch["agent_valid"])).to(device),
                    # ⛔ An absent 3-D label is a MASK, never a zero. With no
                    # --join3d this is all-False and `box3d_set_loss` reports
                    # `n["z"] == 0` — the 2-D total EXACTLY, by its own test.
                    "cz": batch.get(
                        "agent_cz",
                        torch.zeros_like(batch["agent_yaw"])).to(device),
                    "h": batch.get(
                        "agent_h",
                        torch.zeros_like(batch["agent_yaw"])).to(device),
                    "zh_mask": (torch.zeros_like(batch["agent_valid"])
                                if _z is None else _z).to(device)}
                _t3 = {k: v.index_select(0, _sel3) for k, v in _t3.items()}
                # refcv7 A9 R2: `select_slots` also narrows the per-layer "aux" list.
                _s3 = _slot_presence.select_slots(_pout["box_slots"], _sel3,
                                                  int(_b3_keep.shape[0])) \
                    if _b3_keep is not None else _pout["box_slots"]
                _vis3 = _vis1_batch_block(model, batch, device, _b3_keep)
                # ⛔⛔ D-1/D-2 (MEASURED 2026-09-22 on v7-B1, 28,958,699 boxes):
                # until 2026-09-23 this path applied NO field cut, so 59.805 % of its
                # targets were outside the camera and 50.038 % were BEHIND THE EGO, and
                # `match_slots`' nearest-N then spent 50.076 % of its query slots there.
                _brow = _bbf.box3d_row(          # refcv9 B3: OFF = `_perc.box3d_loss_row` with exactly these arguments
                    model, _perc, _s3, _t3,
                    cls_class_weight=getattr(model, "_cls_class_weight", None),
                    visible_filter=bool(getattr(model, "_box3d_visible_filter", True)),
                    presence_loss=str(_br.cfg.presence_loss), vis1=bool(_br.cfg.vis1),
                    vis=_vis3, sel=_sel3)
                loss = loss + _w_b3d * _brow["loss"]
                if _vis3 is not None and (bool(log_metrics) or not model.training):
                    # ⭐ refcv7 A9 P0: LOGGING_SPEC_BOX §1 census every row; the pack itself in
                    # EVAL mode (pooled by the eval loop). The Hungarian set is only needed there.
                    _pk_b3 = _det_metrics.window_packs(
                        _s3, _t3, _vis3,
                        presence_cost=("focal" if str(_br.cfg.presence_loss) == "focal"
                                       else "sigmoid"),
                        episode_ids=(batch["agent_ep"].index_select(
                            0, _sel3.to(batch["agent_ep"].device))
                            if "agent_ep" in batch else None),
                        cls_weight=getattr(model, "_cls_class_weight", None),
                        with_match=not model.training,
                        # refcv8 WP-C I2: EVAL packs only, and only with --det-zh-trust (default: the tip's pack)
                        with_zh_range=(bool(getattr(model, "_det_zh_range", False))
                                       and not model.training))
                    extra.update(_det_metrics.train_row_keys(_pk_b3, "box3d"))
                    if not model.training:
                        extra["_det_pack_box3d"] = _pk_b3
                extra["box3d"] = _brow["loss"]
                for _k3, _v3 in _brow.items():
                    if _k3 != "loss":
                        extra[_k3] = _v3
            else:
                extra["box3d"] = out["fmap_s16"].sum() * 0.0
                extra["box3d_n_z"] = 0.0

    # ---- refcv7 NEW-2 (SPEC_REFCV7 §6.2, §11): THE map, at 10 cm ------------ #
    # ⛔ ABSENT from the graph when the branch is not built (`None` -> nothing is
    # added, nothing logged); with it built every missing input REFUSES. Under A6
    # there is no 0.5 m map term to sit beside it (`--w-map 0` is pinned).
    # ⭐ step-cost lever 2: per-class signal on LOGGED train steps (and always in eval)
    _mh_term = _map_hires_loss(model, out, batch, device, extra,
                               with_metrics=bool(log_metrics) or not model.training)
    if _mh_term is not None:
        loss = loss + _mh_term
    # ---- refcv9 C3 (B1): the TRAINING-ONLY box-derived depth head on s8 + s16 (OFF / eval mode: returns None, nothing is added) ----- #
    _bd_term = _bda.loss_term(model, out, batch, device, extra)
    if _bd_term is not None:
        loss = loss + _bd_term
    # ---- refcv9 C4 (B2 / B2c): the TRAINING-ONLY perspective-3D head (or its parameter-matched BEV control); OFF / eval mode: returns None ----- #
    _p3_term = _p3f.loss_term(model, out, batch, device, extra)
    if _p3_term is not None:
        loss = loss + _p3_term
    return {"loss": loss, **extra}


# ============================================================================
# Preflight — everything that must be true BEFORE a GPU day
# ============================================================================

def _lan_arm_preflight(cfg, args) -> int:
    """Exercise the LAN → ``goal_str`` pathway BEFORE a GPU day.

    ⚠️ THIS ARM EXISTS BECAUSE THE PREFLIGHT COULD NOT SEE THE THING IT WAS
    BEING CITED FOR. MEASURED (D-LAN-PF, this package): ``preflight()`` builds
    a bare ``V3Dataset``, which emits no ``lan`` key, so ``compute_losses_v3``
    skips ``loss_gstr`` BY DESIGN and ``goal_str`` never appears in the loss
    dict at all — with or without ``--goal-str``. The quantity people read
    instead, ``route``, is the v2.1 NAV-derived CE masked by ``nav_valid``; it
    is bit-identical with and without every LAN flag and can never testify
    about LAN. Same class as C9/C13/C14: an instrument structurally unable to
    report the answer it is quoted for.

    Three checks, in the order that makes a failure diagnosable:
      1. the dataset actually emits ``lan`` at the pinned width;
      2. the LABEL is live — ``any_valid_frac`` > 0. A ``goal_str`` computed
         over an all-invalid label is 0.0 and looks like a pass;
      3. ``goal_str`` is PRESENT, FINITE and NON-ZERO.
    Then a DELIBERATE-REGRESSION control (programme 6.2): with the leak guard
    pushed to +inf the label must go dead and ``goal_str`` must collapse to
    0.0. A check that cannot fail is not evidence, so the control runs every
    time and its own failure fails the preflight.
    """
    k = len(args.lan_arclengths)
    lan_cfg = DataLanConfig(arclengths_m=tuple(args.lan_arclengths),
                            min_lead_m=args.lan_min_lead_m)
    cfg.core.lan = refc.LanConfig(k=k)
    torch.manual_seed(0)
    model = v3.RefCV3Model(cfg)

    # Long enough that the leak guard is a GUARD and not a wall — see
    # _synth_episodes.__doc__ for the arithmetic that sets this floor.
    # ⚠️ Derived from the ARC-LENGTHS ONLY, deliberately NOT from min_lead_m:
    # the regression control below cranks min_lead_m to +inf, and a corpus that
    # grew with it would change TWO things at once — the control would compare
    # a different corpus rather than isolate the guard. The cap keeps a
    # pathological --lan-arclengths from asking for an unallocatable corpus
    # (at 4000 frames the reachable path is ~800 m, so anchors beyond that
    # still read dead, which is the correct verdict and not an evasion).
    need_m = max(args.lan_arclengths) + 50.0
    min_frames = min(int(need_m / (2.0 * 0.1)) + 4 * cfg.core.window, 4000)
    eps = _synth_episodes(2, cfg.core, seed=0, min_frames=min_frames)

    def _batch(lc):
        ds = lan_dataset_class(V3Dataset)(
            eps, window=cfg.core.window, max_horizon=20,
            channels=cfg.core.encoder.in_channels, lan_cfg=lc)
        return (torch.utils.data.default_collate([ds[0], ds[1]]),
                ds.lan_stats(n=512, seed=0))

    batch, stats = _batch(lan_cfg)
    if "lan" not in batch:
        print("[v3-preflight] ⛔ FAIL: lan dataset emitted no `lan` key")
        return 6
    if tuple(batch["lan"].shape[1:]) != (k * 4,):
        print(f"[v3-preflight] ⛔ FAIL: lan width {tuple(batch['lan'].shape)} "
              f"!= pinned {k * 4}")
        return 6
    print(f"[v3-preflight] lan label coverage: {json.dumps(stats)}")
    if stats["any_valid_frac"] <= 0.0:
        print("[v3-preflight] ⛔ FAIL: every LAN anchor is masked — `goal_str` "
              "would be 0.0 over an ALL-INVALID label and read as a pass. The "
              "strategic goal head would train on nothing (C9 class).")
        return 6

    losses = compute_losses_v3(model, batch, "cpu", mode="diffusion")
    gs = losses.get("goal_str")
    if gs is None:
        print("[v3-preflight] ⛔ FAIL: `goal_str` absent from the loss dict — "
              "the LAN pathway did not fire even though `lan` was present.")
        return 6
    gs = float(gs.detach())
    if not (gs == gs and abs(gs) != float("inf")):
        print(f"[v3-preflight] ⛔ FAIL: goal_str non-finite ({gs})")
        return 6
    if gs == 0.0:
        print("[v3-preflight] ⛔ FAIL: goal_str is exactly 0.0 on a LIVE label "
              "— the strategic head carries no gradient.")
        return 6

    # ---- deliberate-regression control: the check must be ABLE to fail ------
    dead_cfg = DataLanConfig(arclengths_m=tuple(args.lan_arclengths),
                             min_lead_m=1e9)
    dead_batch, dead_stats = _batch(dead_cfg)
    dead_gs = float(compute_losses_v3(model, dead_batch, "cpu",
                                      mode="diffusion")["goal_str"].detach())
    if dead_stats["any_valid_frac"] != 0.0 or dead_gs != 0.0:
        print(f"[v3-preflight] ⛔ FAIL: the regression control did NOT go dead "
              f"(valid_frac={dead_stats['any_valid_frac']}, "
              f"goal_str={dead_gs}) — this preflight cannot detect a dead LAN "
              f"label, so its PASS means nothing.")
        return 6
    print(f"[v3-preflight] lan arm OK: goal_str={gs:.4f} live / "
          f"{dead_gs:.4f} under the +inf-guard control "
          f"(control able to fail: True)")
    return 0



def _read_anchor_artifact(args):
    """Read ``--anchors`` through :mod:`tanitad.refs.anchor_meta` and RESOLVE
    its control units against the explicit ``--anchor-control-units`` override.

    Returns ``None`` without ``--anchors``. Otherwise it (i) refuses -- before
    any data or GPU work -- a ``controls``-carrying file that declares no
    ``control_units`` unless the override is given (the LIVE refcv4b file is
    exactly that case and keeps loading through ``--anchor-control-units
    alat``), (ii) writes the resolved units back into
    ``args.anchor_control_units`` so ``_pin_trainer_cfg`` sees ONE value, and
    (iii) stashes the file's declared derivation constants in
    ``args._anchor_artifact_meta`` for the pin to adopt.
    """
    if not getattr(args, "anchors", None):
        return None
    from tanitad.refs import anchor_meta
    try:
        art = anchor_meta.read_anchor_artifact(
            args.anchors,
            cli_control_units=getattr(args, "anchor_control_units", None))
    except anchor_meta.AnchorUnitsError as e:
        raise SystemExit(f"[v3] ⛔ anchors: {e}")
    if art.controls is not None:
        args.anchor_control_units = art.control_units
    args._anchor_artifact_meta = dict(art.declared)
    print(f"[v3] anchors: artifact {anchor_meta.describe(art)}", flush=True)
    return art


def _check_anchor_artifact_against_cfg(art, cfg, args) -> None:
    """Refuse a file whose DECLARED horizon / dt / reference speed differ from
    what the decoder built from ``cfg`` will use. Undeclared fields (a legacy
    file) never fire; a declared one that differs is a second vocabulary
    wearing the first one's name, so it is refused rather than reconciled."""
    if art is None:
        return
    from tanitad.refs import anchor_meta
    hz = tuple(cfg.core.trajectory.horizons)
    bad = anchor_meta.mismatches(
        art, horizon_s=max(hz) * 0.1, dt=0.1,
        ref_speed_ms=(float(cfg.core.anchors.ref_speed_ms)
                      if art.controls is not None else None),
        kappa_cap=(float(cfg.core.anchors.kappa_cap)
                   if art.controls is not None else None),
        alat_v_floor=(float(cfg.core.anchors.alat_v_floor_ms)
                      if art.controls is not None else None))
    if bad:
        raise SystemExit(
            "[v3] ⛔ anchors: the artifact was built for different constants "
            "than this decoder would re-roll it under -- " + "; ".join(bad)
            + ". Rebuild the vocabulary for this trainer, or launch with the "
              "matching flags (--anchor-ref-speed for ref_speed_ms; kappa_cap "
              "and alat_v_floor are adopted from the file).")


def _refcv6_tactical_block(args, model, tac_goal_stats) -> dict | None:
    """``config.json['refcv6_tactical']`` -- READ OFF THE BUILT MODEL.

    ⛔⛔ WHY THIS IS A FUNCTION. Until 2026-09-23 the block was written inline
    in :func:`train` with ``scene_sources_live: ["agent"]``,
    ``scene_sources_blocked: ["bev"]`` and an AGENT-ONLY warning as LITERALS.
    That was true while PI ruling R2's seam was structurally blocked, and it
    was left behind when R2 was implemented (``RefCV3Model._bev_hook``).
    MEASURED by reading the two stamps side by side: ``_seam_stamp``'s
    ``bev_tokens_reach_decoder`` is derived from the decoder's width, this
    block was not -- so a BEV arm's own record would have declared the arm
    agent-only while its behaviour decoder read the map. The one arm the PI
    asked for (*"the agent and the map"*) would have been indistinguishable,
    in its own artifact, from the one R2 ruled out.

    ⇒ ``bev`` is live only when the forward can actually deliver a BEV token:
    the CONSTRUCTED decoder declares it (``cfg.sources`` and ``d_bev > 0``)
    AND a perception branch is attached. Those are the two facts
    ``_bev_hook`` itself gates the feed on, read off the same objects.
    ``None`` when the tactical weight is 0.0 (absent-as-null, as before).
    """
    if float(getattr(args, "w_tac_v6", 0.0) or 0.0) <= 0.0:
        return None
    dcfg = getattr(getattr(model, "tac_decoder_v6", None), "cfg", None)
    sources = [str(s) for s in (getattr(dcfg, "sources", ()) or ())]
    d_bev = int(getattr(dcfg, "d_bev", 0) or 0)
    branch = getattr(model, "_perception", None)
    bev_live = "bev" in sources and d_bev > 0 and branch is not None
    block = {
        "w_tac_v6": float(args.w_tac_v6),
        "loss_weights": v6tac.TacticalLossWeights().to_dict(),
        "valid_threshold": float(
            getattr(args, "tac_decoder_valid_threshold", 0.5)),
        "graft_behaviour_sel": bool(getattr(args, "graft_behaviour_sel", False)),
        "label_limits": tac_goal_stats,
        "scene_sources_live": [s for s in sources if s != "bev" or bev_live],
        "scene_sources_blocked": [] if bev_live else ["bev"],
        "d_bev_built": d_bev,
    }
    if not bev_live:
        block["⛔"] = (
            "AGENT-ONLY. The PI asked for 'the agent and the map' (ruling R2); "
            "this arm's behaviour decoder was built with d_bev %d%s, so no BEV "
            "token reaches it. Any result from this arm is about the AGENT half "
            "and must say so."
            % (d_bev, "" if branch is not None
               else " and no perception branch is attached"))
    return block


def _trunk_levers_built(model):
    """The backbone levers as the BUILT trunk reports them, for `config.json`.

    `seams.trunk_fold_bn` (and its siblings) record the CONFIG -- what was asked for. This
    records what the constructed trunk DID: how many BatchNorms it pinned (`bn_pinned`), how
    many conv/BN pairs it folded (`bn_folded`), its checkpoint chunk, bf16, NHWC. A flag that
    parsed and was stamped but never reached the modules reads `true` above and shows up
    here as a missing count. `None` for a trunk that has no levers (the in-repo `refc` one).
    """
    enc = getattr(getattr(model, "core", None), "encoder", None)
    lv = getattr(enc, "memory_levers", None)
    if not isinstance(lv, dict):
        return None
    return {str(k): (v if isinstance(v, (bool, int, float, str)) or v is None else repr(v))
            for k, v in lv.items()}


def _seam_stamp(cfg, args) -> dict:
    """The hierarchy-seam booleans, serialised so a finished run can rebuild
    its own model config from its own record.

    MEASURED 2026-09-04 (`…/2026-09-04-refcv4b-seam-state/SEAM_STATE.md`):
    `hierarchy`, `graft_maneuver`, `factored_maneuver`, `graft_prior_center`,
    `lan_enable`, `goal_str` were absent from config.json at EVERY nesting
    level; the live arm was reconstructible only by knowing that refc_v3.py
    forces them. A run record that cannot rebuild its own model config is not
    a run record. `lan_enable` is the LAN LABEL pathway (`--goal-str` or
    `--graft-lan` builds it); `graft_lan` is the corridor as a MODEL INPUT,
    refused by E12 for every registered arm and stamped separately so the two
    can never be confused.
    """
    core = cfg.core
    return {
        "hier": bool(cfg.hier),
        "hierarchy": bool(core.hierarchy),
        # ⭐⭐ THE STRATEGIC BYPASS, AND ITS ENTAILED LOSS CHANGE, IN THE
        # RECORD. `hierarchy` alone can no longer say which arm this was: a
        # bypassed run STILL reads `hierarchy: true` (that is the whole
        # bypass-never-delete design), so without this key a finished run
        # cannot answer "did the strategic layer reach the plan?" from its own
        # record -- the exact failure SEAM_STATE.md MEASURED for six seams.
        "no_strategic": bool(getattr(core, "no_strategic", False)),
        # ...and the loss it implies, stamped separately so the two can never
        # be confused: with the bypass on, NOTHING consumes `g_str`, so
        # supervising it would train a head that cannot affect the plan while
        # still shaping the SHARED ENCODER -- a second variable hiding inside
        # a one-variable arm.
        "goal_str_loss_applied": bool(
            getattr(args, "goal_str", False)
            and not getattr(core, "no_strategic", False)),
        # ⛔ THE SAME THREE-FACT DISCIPLINE FOR THE ROUTE TERM. Before 2026-09-22 this term
        # was applied unconditionally, so a `--no-strategic` arm's `config.json` could not be
        # distinguished from one that trained the route head into the shared trunk.
        "route_loss_applied": bool(not getattr(core, "no_strategic", False)),
        "graft_maneuver": bool(core.graft_maneuver),
        "factored_maneuver": bool(core.factored_maneuver),
        "graft_prior_center": bool(core.graft_prior_center),
        "graft_target_latent": bool(core.graft_target_latent),
        "grounded_selector": bool(core.grounded_selector),
        "graft_imagination": bool(core.graft_imagination),
        # ⭐⭐ WP-D: the BEV auxiliary head, STRUCTURALLY and not only inside
        # `agent_knobs`. ⛔ `bev_aux_occlusion` in particular is what
        # distinguishes the pre-registered arm from its DELIBERATE-REGRESSION
        # twin (`none` supervises occluded space as free, mislabelling a
        # MEASURED 27.958 % of occupied cells), and a run record that cannot
        # say which of the two it was makes the panel unfalsifiable — the M18
        # finding with a different knob in it.
        "bev_aux": (None if getattr(core, "bev_aux", None) is None
                    else dict(core.bev_aux.to_dict(),
                              shuffled_target=bool(
                                  getattr(args, "bev_aux_shuffle", False)))),
        "tactical_speed_input": bool(core.tactical_speed_input),
        "lan_enable": bool(getattr(args, "goal_str", False)
                           or getattr(args, "graft_lan", False)),
        "graft_lan": bool(core.graft_lan or getattr(args, "graft_lan", False)),
        "goal_str": bool(getattr(args, "goal_str", False)),
        # ⭐ H-EGO-LIT-4 (2026-09-05): the withheld-row bank policy. A run that
        # does not stamp it cannot say which of the four arms it was.
        "withheld_bank": str(getattr(args, "withheld_bank", "fixed")),
        "withheld_bank_warmup": int(getattr(args, "withheld_bank_warmup", 0)),
        "withheld_speed_max_ms": float(getattr(args, "withheld_speed_max",
                                               35.0)),
        # ⭐ refcv5 (2026-09-05). A run that does not stamp these cannot say
        # which arm it was -- the exact failure `SEAM_STATE.md` MEASURED for
        # six pre-existing seams, where the live arm was reconstructible only
        # by knowing what refc_v3.py forces.
        "agents": (core.agents.as_dict()
                   if getattr(core, "agents", None) is not None else None),
        # refcv9 C7 (A3): `--agents head` sets `cfg.core.decoder.cross_agent = True` (`_pin_refcv5_seams`), which is the
        # CONFIG's intent for a decoder the rig does not build -- the stamp then names a planner seam and
        # `assert_seams_built_perc_rig` refuses the record (MEASURED: smoke3 died here after 336 s). The record states
        # what the BUILT rig holds: no decoder, hence no cross-agent attention. A planner flag that really is on
        # (`--sampler ddim`, `--w-u0`) is NOT rewritten: it stays stamped and the checker still refuses it.
        "cross_agent": (False if getattr(args, "r9_perc_rig", False)
                        else bool(getattr(core.decoder, "cross_agent", False))),
        # ⭐⭐ WP-B: the waypoint index, STRUCTURALLY. ⛔ `mode` in particular
        # is what a reader needs to tell the TREATMENT from the three CONTROLS
        # (`shuffle` / `const` / `detach`), and a panel that cannot say which
        # of them ran is unfalsifiable. `None` when the seam is off, so the two
        # states are distinguishable in the record and not merely by absence.
        "wp_index": (core.decoder.wp_index.as_dict()
                     if getattr(core.decoder, "wp_index", None) is not None
                     else None),
        # ⭐ refcv6 coupling (1), STRUCTURALLY -- and `provenance` in
        # particular, because an arm with `learned_offsets` on that reports
        # itself as "DiffusionDrive's coupling" is a MISLABELLED arm, not a
        # better one. `enabled: false` when the seam is off, so the two states
        # are distinguishable in the record and not merely by absence.
        # ⛔ INTENT ONLY, from the CONFIG. `_seam_stamp` runs on `cfg`, where
        # `core.decoder` is a `DecoderConfig` -- the provenance METHOD lives on the
        # decoder MODULE (`AnchoredDiffusionDecoder.bev_coupling_provenance`). The first
        # integration of this patch called the method here and broke EVERY config stamp
        # with `AttributeError`; `train` fills `built` from the module instead, the same
        # three-fact idiom as `tac_goal_tok_head` and `agent_cls_weight`.
        "bev_coupling": _bev_coupling_intent(core),
        "sampler": str(getattr(core.decoder, "sampler", "none")),
        "sampler_space": str(getattr(core.decoder, "sampler_space", "control")),
        "sampler_infer_t": int(getattr(core.decoder, "sampler_infer_t", 8)),
        "sampler_steps": int(getattr(core.decoder, "sampler_steps", 2)),
        "sampler_groups": int(getattr(core.decoder, "sampler_groups", 1)),
        "control_norm": list(getattr(core.decoder, "control_norm", (4.0, 3.0))),
        # ⭐⭐ refcv6 §2 + §3. A run that does not stamp these cannot say which
        # trunk it trained or which of F1..F9 were live — the same
        # unfalsifiability `SEAM_STATE.md` measured for six earlier seams.
        # `refcv6: null` is the BASELINE and is distinguishable from absence.
        "trunk": str(getattr(core.encoder, "trunk", "refc")),
        "trunk_name": str(getattr(core.encoder, "trunk_name",
                                  "resnet34.a1_in1k")),
        "trunk_mode": str(getattr(core.encoder, "trunk_mode", "shared")),
        # ⚠️ `trunk_frozen_bn` is NOT a performance note -- it changes the ARM. An
        # arm trained with BN pinned to ImageNet statistics is not comparable with one
        # that trained BN on the batch, so this row is what keeps a later panel honest.
        "trunk_chunk_ckpt": int(getattr(core.encoder, "trunk_chunk_ckpt", 0) or 0),
        "trunk_frozen_bn": bool(getattr(core.encoder, "trunk_frozen_bn", False)),
        "trunk_bf16": bool(getattr(core.encoder, "trunk_bf16", False)),
        "trunk_channels_last": bool(getattr(core.encoder, "trunk_channels_last", False)),
        "trunk_fold_bn": bool(getattr(core.encoder, "trunk_fold_bn", False)),
        "trunk_dedup_frames": bool(getattr(core.encoder, "trunk_dedup_frames", False)),
        "trunk_compile": bool(getattr(core.encoder, "trunk_compile", False)),
        # ⛔⛔ FIX-3: C26 in the RECORD. Absent from every config.json before 2026-09-26, which
        # is also how `trunk_equalize_rows_as_trained` tells a pre-fix record from a new one.
        "trunk_equalize_bottom_rows": int(core.encoder.trunk_equalize_bottom_rows),
        "trunk_fuse": str(getattr(core.encoder, "trunk_fuse", "concat1x1")),
        "trunk_fuse_identity": bool(getattr(core.encoder,
                                            "trunk_fuse_identity", True)),
        "trunk_frames": int(core.encoder.in_channels) // 3,
        "trunk_pretrained": bool(getattr(core.encoder, "trunk_pretrained",
                                         True)),
        "trunk_imagenet_norm": bool(getattr(core.encoder,
                                            "trunk_imagenet_norm", True)),
        "trunk_in_channels": int(core.encoder.in_channels),
        # ⭐ refcv6 §2b. `null` is the baseline and is distinguishable from
        # absence — the `wp_index` convention, for the same reason.
        "ego_history": (core.ego_history.as_dict()
                        if getattr(core, "ego_history", None) is not None
                        else None),
        "opt": str(getattr(args, "opt", "adam")),
        "weight_decay": float(getattr(args, "weight_decay", 1e-4)),
        "encoder_lr_mult": float(getattr(args, "encoder_lr_mult", 0.5)),
        "refcv6": (_rv6.flag_stamp(core.decoder.refcv6)
                   if getattr(core.decoder, "refcv6", None) is not None
                   else None),
        # refcv7 NEW-1 -- the full definition, not just the mode, so the run
        # record says WHICH prior (and whether it IS the battery's echo).
        "residual_prior": _kp.prior_stamp(str(getattr(
            core.decoder, "residual_prior", _kp.RESIDUAL_PRIOR_OFF)),
            p10=_p10_identity(core.decoder)),
        # ⭐ STAGE 0. A run that does not stamp these cannot say whether its
        # fan was projected -- and a projected fan reads `envelope 0.0000` as
        # an IDENTITY, which is indistinguishable in a metrics table from a
        # model that learned to be safe. The record must carry which one it is.
        "feasible_decode": bool(getattr(core.decoder, "feasible_decode",
                                        False)),
        "feasible_mu": float(getattr(core.decoder, "feasible_mu", 0.7)),
        "feasible_entry": bool(getattr(core.decoder, "feasible_entry", False)),
        "feasible_a_max": float(getattr(core.decoder, "feasible_a_max", 4.0)),
        "feasible_kappa_max": float(getattr(core.decoder, "feasible_kappa_max",
                                            0.2)),
        "feasible_prefix_slots": int(getattr(core.decoder,
                                             "feasible_prefix_slots", 4)),
        "w_agent": float(getattr(args, "w_agent", AGENT_WEIGHT_DEFAULT)),
        "w_u0": float(getattr(args, "w_u0", U0_WEIGHT_DEFAULT)),
        # ⭐ `--ack-ddim-no-u0` promised this stamp; before G-HYG it lived only as an ad-hoc
        # attribute nothing read (the refcv6-r101-s0 config.json carries no such key).
        "u0_absent_under_ddim": getattr(cfg, "u0_absent_under_ddim", None),
        # ⭐ FIX-4: the four refcv6 selection levers, as the CONFIG carries them (the built
        # facts are `provenance_roles.selection_mechanisms_built`, checked by G-DVB).
        "graft_tac8_prior": bool(getattr(core, "graft_tac8_prior", False)),
        "graft_behaviour_sel": bool(getattr(core, "graft_behaviour_sel", False)),
        "graft_nav_compliance": bool(getattr(core, "graft_nav_compliance", False)),
        "nav_compliance_tau_rad": float(getattr(core, "nav_compliance_tau_rad", 0.0)),
        # ⭐ SPEC_REFCV7 §7 (A2): the banked τ file behind it -- `None` without the flag
        "nav_compliance_tau_file": (
            {"path": cfg.nav_compliance_tau_file,
             "sha256": getattr(cfg, "nav_compliance_tau_sha256", None),
             "tau": float(getattr(core, "nav_compliance_tau_rad", 0.0))}
            if getattr(cfg, "nav_compliance_tau_file", None) else None),
        "speed_ceiling_filter": bool(getattr(core, "speed_ceiling_filter", False)),
        "plan_vmax_clamp": bool(getattr(cfg, "plan_vmax_clamp", False)),
        # ⭐⭐ E15 (GP-2, 2026-09-06) — THE GOAL-POINT STAMP, INCLUDING THE
        # MACHINE-READABLE ADMISSIBILITY DECLARATION.
        #
        # ⛔ `goal_point_provenance()` is written into the RUN RECORD rather
        # than left in a docstring, because the PI's ruling asks a question
        # ("could this goal have been computed from the situation classifier's
        # output?") that a reader must be able to answer from the artifact
        # alone, months later, without the source tree. It is the same reason
        # the ego block, the nav source and the anchor units are stamped.
        #
        # `replaces_nav_inject` is the one a reader would otherwise have to
        # know a trainer line for: `--goal-point-inject` turns E13's
        # categorical nav OFF, by pre-registration (PREREG §2, ONE VARIABLE).
        "goal_point": {
            "goal_point_inject": bool(getattr(cfg, "goal_point_inject",
                                              False)),
            "graft_gp_point": bool(getattr(core, "graft_gp_point", False)),
            "t_goal_s": float(cfg.goal_point_cfg.t_goal_s),
            "t_pred_s": float(cfg.goal_point_cfg.t_pred_s),
            "range_norm_m": float(cfg.goal_point_cfg.range_norm_m),
            "gp_slot": int(getattr(core, "gp_slot", -1)),
            "gp_scale_m": float(getattr(core, "gp_scale_m", 0.0)),
            "w_goal_point": float(getattr(args, "goal_point_w",
                                          GOAL_POINT_WEIGHT_DEFAULT)),
            "replaces_nav_inject": bool(getattr(cfg, "goal_point_inject",
                                                False)),
            "nav_inject": bool(getattr(cfg, "nav_inject", True)),
            "label_index_note": (
                "label = waypoint_targets(pose_last, future_poses_ext, "
                "horizons)[:, gp_slot]; validity = future_valid_ext[:, h-1]. "
                "Identical index to goal_point.goal_point_label_at_time "
                "(k = round(t/dt) - 1). TRAIN ONLY."),
            "provenance": gpm.goal_point_provenance(cfg.goal_point_cfg),
        } if getattr(cfg, "goal_point_inject", False) else None,
        # ⭐⭐ D-TACGOAL-1 / D-ROLL-1h (2026-09-06) — THE TACTICAL-GOAL
        # SET HEAD, STAMPED AS THREE SEPARATE FACTS.
        #
        # ⛔ `requested` is what ARGV ASKED FOR, `cfg` is what the pin
        # PUT ON THE CONFIG, and `built` is what the MODEL HAS. They are
        # deliberately NOT one re-derived key: a second copy of the build
        # condition (`_vv != "kin3" and cfg.tac_goal_tok_head`) is exactly
        # how `refcv3_arm`'s `a_star` comment drifted from the trainer and
        # cost a contaminated metric family. `param_breakdown_v3` already
        # reports its ledger line by reading the BUILT OBJECT for the same
        # reason; this stamp follows it rather than inventing a rival
        # convention.
        #
        # `built` is filled in from the constructed model at the call site
        # (the `agent_rig_camera` idiom), and `assert_seams_are_built`
        # REFUSES if the record and the weights disagree -- the D-ROLL-1
        # regression is precisely a 11,286-parameter disagreement between
        # a recorded ledger and a rebuilt model.
        "tac_goal_tok_head": {
            "requested": bool(getattr(args, "tac_goal_tok_head", False)),
            "cfg": bool(getattr(cfg, "tac_goal_tok_head", False)),
            "tac_vocab_version": str(getattr(cfg, "tac_vocab_version",
                                             "")),
            "built": None,      # ← the MODEL fills this; see `train`
        },
        # ⭐⭐ refcv6 §4 — THE BEHAVIOUR DECODER, STAMPED AS THE SAME THREE
        # SEPARATE FACTS, plus the one that would have caught this defect in
        # the run record: the WEIGHT. `tac_goal_tok_head` was `requested`,
        # `cfg` and `built` all true for 40,284 steps and still learned
        # nothing, because nothing in the record said whether a loss could
        # reach it. `w` is that missing fact.
        # ⛔ `sources` is stamped because the PI asked for "the agent and the
        # map": an arm that ran agent-only must say so in its own artifact,
        # or a later reader will credit it with a map it never had.
        "tac_decoder_v6": {
            "requested": bool(getattr(args, "tac_decoder_v6", False)),
            "cfg": bool(getattr(cfg, "tac_decoder_v6", False)),
            "w": float(getattr(args, "w_tac_v6", 0.0) or 0.0),
            "valid_threshold": float(
                getattr(cfg, "tac_decoder_valid_threshold", 0.5)),
            "graft_behaviour_sel": bool(
                getattr(cfg.core, "graft_behaviour_sel", False)),
            "decoder_cfg": (cfg.tac_decoder_cfg.to_dict()
                            if getattr(cfg, "tac_decoder_v6", False) else None),
            "sources": (list(getattr(cfg.tac_decoder_cfg, "sources", ()))
                        if getattr(cfg, "tac_decoder_v6", False) else None),
            # ⭐⭐ PI RULING 2026-09-17 R2 — THE FACT, NOT A CONSTANT. This
            # read `False` unconditionally while the seam was structurally
            # blocked; it is now the ARM's own answer, and an agent-only arm
            # still stamps `false` and must still be reported as agent-only.
            # ⛔ Derived from the width the decoder was BUILT with, never from
            # the flag alone: `--tac-decoder-d-bev` can be refused above, and a
            # stamp that believed argv would then out-claim the weights.
            "bev_tokens_reach_decoder": bool(
                getattr(cfg, "tac_decoder_v6", False)
                and int(getattr(cfg.tac_decoder_cfg, "d_bev", 0) or 0) > 0),
            # ⛔ PI RULING R3: the tactical loss MAY shape the shared trunk, and
            # attached is the ruling. A run that took the ablation says so here
            # rather than in a report nobody re-reads.
            "bev_grad_reaches_trunk": bool(
                getattr(cfg, "tac_decoder_v6", False)
                and int(getattr(cfg.tac_decoder_cfg, "d_bev", 0) or 0) > 0
                and not bool(getattr(cfg, "tac_decoder_bev_detach", False))),
            "bev_detached": bool(getattr(cfg, "tac_decoder_bev_detach", False)),
            "bev_unblocked_by": (
                "PI RULING 2026-09-17 (SPEC_REFCV6_V2.md, items 15/18 CLOSED): "
                "the BEV encoder moved INTO the model forward "
                "(refc_v3.RefCV3Model._bev_hook -> refc.py's `bev_hook` seam), "
                "so a BEV token exists where the scene hook fires. An arm with "
                "d_bev 0 is still AGENT-ONLY and must be reported as such."),
            "built": None,      # ← the MODEL fills this; see `train`
        },
        # ⭐⭐ refcv6 §5 — the 4-way one-hot set-speed. ⛔ `derivation` is the
        # module's own constant, never retyped here, and
        # `assert_speed_max_stamp_v6` refuses a run whose config.json would
        # not carry it — AND refuses the mirror (a control stamped as
        # conditioned).
        "max_speed_onehot_v6": {
            "requested": bool(getattr(args, "max_speed_input_v6", False)),
            "cfg": bool(getattr(cfg, "max_speed_onehot_v6", False)),
            "sidecar": (str(getattr(args, "speed_max_sidecar_v6", None) or "")
                        or None),
            "ladder_kmh": list(v6ms.SPEED_MAX_STEPS_KMH_V6),
            "provenance": ("ego-future (oracle INPUT, ~1.7555 bits)" if not getattr(args, "r8_speed_input", None)
                           else "ego-future ROAD-TYPE quantized {30, 50, 100, 120} km/h (PI 2026-10-11 label source; "
                                "the exact v_hi_ms is never fed; config.json[r8_speed_derivation])"
                           if str(args.r8_speed_input) == r8train.R8_SPEED_LABEL
                           else "ego-PAST (refcv8 X3 %s, v9 release; config.json[r8_speed_derivation])"
                           % str(args.r8_speed_input).upper()),
            "built": None,      # ← the MODEL fills this; see `train`
        },
        # ⭐⭐ E16 — THE MAX-SPEED CEILING, STAMPED AS INTENT + FACT.
        # Same three-fact shape as `tac_goal_tok_head` above and for the
        # same reason: `requested` is what ARGV asked for, `cfg` is what the
        # pin put on the config, `built` is what the MODEL has, and
        # `assert_seams_are_built` refuses when the record and the weights
        # disagree. ⛔ `provenance` is written into the RUN RECORD rather
        # than left in a docstring, because a reader months later must be
        # able to answer "what was this channel actually trained on?" from
        # the artifact alone — and the answer is `ego-future`, a
        # TRAIN/DEPLOY MISMATCH that any result must be read against.
        "max_speed_input": {
            "requested": bool(getattr(args, "max_speed_input", False)),
            "cfg": bool(getattr(cfg, "max_speed_input", False)),
            "mode": str(getattr(getattr(cfg, "max_speed_cfg", None),
                                "mode", msi.DEFAULT_MODE)),
            "d_speed": int(getattr(getattr(cfg, "max_speed_cfg", None),
                                   "d_speed", 0)),
            "meta": (msi.artifact_meta(
                str(getattr(getattr(cfg, "max_speed_cfg", None), "mode",
                            msi.DEFAULT_MODE)))
                if getattr(cfg, "max_speed_input", False) else None),
            "required_controls": ["shuffled", "withheld"],
            "controls_note": (
                "⛔ EVAL OBLIGATION, inseparable from this edge and "
                "identical to E13's: a max-speed-conditioned result carries "
                "a SHUFFLE control (serve another clip's ceiling) and a "
                "WITHHOLD control (valid = 0), or 'the arm improved' cannot "
                "be separated from 'the arm gained a parameter'."),
            "built": None,      # ← the MODEL fills this; see `train`
        },
        # ⛔ M18: the camera the two monocular weights are computed against —
        # or the reason there is none. Without this a reader cannot tell a run
        # that trained `loss_project` from one that stamped its weight and
        # computed nothing, which is the defect this stamp exists to close.
        "agent_rig_camera": _build_rig_camera(cfg, args)[1],
        # ⭐⭐ EVERY `--agent-*` / `--w-*` KNOB, DERIVED FROM THE PARSER
        # ITSELF. See `agent_knob_dests`: a knob added to `build_parser`
        # tomorrow is stamped tomorrow, with no list here to rot.
        "agent_knobs": agent_knob_stamp(args),
        # ⭐⭐ H-BOXCLS-1 — THE CLASS WEIGHT, IN THE SAME THREE-FACT SHAPE AS
        # `tac_goal_tok_head` AND `max_speed_input` ABOVE, AND FOR THE SAME REASON.
        # `requested` is what ARGV asked for; the artifact block is what the banked
        # FILE says; `built` is the DIGEST OF THE TENSOR THE MODEL ACTUALLY CARRIES,
        # filled by `train` and checked by `assert_seams_are_built`.
        # ⛔ ALL TEN VALUES, not the flag name. A flag name alone does not reconstruct
        # the arm, and a vector recomputed later is only as stable as whatever corpus
        # was mounted then — the `anchors.pt` units post-mortem in one more costume.
        # ⛔ AND `requested` ALONE WOULD BE THE DEFECT THIS BLOCK EXISTS TO CLOSE:
        # a stamped field that never reaches the module is exactly what `305debd`
        # fixed for `occ_from_geometry`. Only `built` is evidence.
        "agent_cls_weight": _cls_weight_stamp(args),
    }


# ---------------------------------------------------------------------------
# ⭐ THE PROVENANCE CLOSURE — every knob reaches the record, BY CONSTRUCTION
# ---------------------------------------------------------------------------

#: ⛔⛔ ONE TABLE, PAIRING EACH CHOICE WITH THE CORPUS LINE ITS ARTIFACT MUST DECLARE.
#: MEASURED 2026-09-22: the parity join covers **193 / 4,719 = 4.09 %** of the v7/B1 corpus refcv6
#: trains on, and the two frequency vectors differ by up to **1.857x** (`rider`) -- inside the
#: range that made a held-out EVAL proxy inadmissible in `e172c65`. Pairing the choice with the
#: line here means a mismatch cannot be expressed: `load_cls_class_weight` REFUSES it.
#: ⭐ `b1` is the one refcv6 uses. `train2400` remains correct for a PARITY-line arm.
CLS_WEIGHT_CHOICES = {
    "train2400": (_agent_slots.CLS_WEIGHTS_TRAIN2400, _agent_slots.CORPUS_LINE_PARITY),
    "b1": (_agent_slots.CLS_WEIGHTS_B1, _agent_slots.CORPUS_LINE_B1),
}


def refuse_eval_clips_in_train(cache_dirs, args) -> list[str]:
    """REFUSE a training cache that contains v7.2 EVAL clips. Returns the hits it allowed.

    ⛔ A NAMED FUNCTION SO A TEST CAN CALL THE REAL REFUSAL. Inline in `train()`, the
    `if` could be disabled while every test stayed green -- the helper would still classify,
    the source order would still read right -- which is the `apply_lr_schedule` lesson
    from the same night, one guard over.
    """
    hits = _eval_clips_in_v2_cache(cache_dirs)
    if hits and not bool(getattr(args, "allow_eval_clips_in_train", False)):
        raise SystemExit(
            "[v3] ⛔ --v2-cache contains %d v7.2 EVAL clip(s). Training on them "
            "voids every eval-139 number this arm will ever report. Point --v2-cache "
            "at a TRAIN-ONLY view (the programme's pattern: a symlink view like "
            "`refav1-fp8-train`), or pass --allow-eval-clips-in-train BY NAME for a "
            "run that is never scored on that split (it is stamped into config.json)."
            % len(hits))
    return hits


def parse_snapshot_steps(spec, steps: int) -> frozenset:
    """``--snapshot-steps "0,1560,3120"`` -> the frozenset of steps that get a model-only RAW + EMA snapshot
    (H-NT-DECIDE-1). ``None`` -> empty. REFUSES a non-integer, a negative step, a step beyond ``--steps`` and a
    duplicate: a snapshot that can never be written is a selection read that silently does not exist."""
    if spec in (None, ""):
        return frozenset()
    try:
        vals = [int(x) for x in str(spec).split(",") if x.strip() != ""]
    except ValueError:
        raise SystemExit(f"[v3] ⛔ --snapshot-steps {spec!r}: not a comma list of integers") from None
    if len(set(vals)) != len(vals):
        raise SystemExit(f"[v3] ⛔ --snapshot-steps {spec!r}: duplicate step")
    bad = [v for v in vals if v < 0 or v > int(steps)]
    if bad:
        raise SystemExit(f"[v3] ⛔ --snapshot-steps {bad}: outside [0, --steps {steps}] -- never written")
    return frozenset(vals)


def restrict_window_starts(ds, mode: str) -> dict:
    """H-NT-DECIDE-1 R2 (``--window-starts``): ``'all'`` returns ``{}`` and touches nothing; ``'first'`` keeps
    exactly ONE window per episode, ``t = 0``, and ASSERTS one per episode.

    ⛔ A NAMED FUNCTION SO A TEST CALLS THE REAL FILTER (the ``refuse_eval_clips_in_train`` pattern). Called
    right after the TRAIN dataset is constructed and BEFORE any ``enable_*`` join walks ``ds.index``: every
    census downstream (agent coverage, speed histogram, v9 join rows) then counts the windows that train.
    A NavSim token-episode stores frames for raw rows 0..29 only (``frame_index`` [30], INTERFACE.md sec. 4),
    so a window ``t >= 1`` would raise on its first decode -- the backstop, not the guard."""
    if mode in (None, "all"):
        return {}
    if mode != "first":
        raise SystemExit(f"[v3] ⛔ --window-starts {mode!r} (choices: all, first)")
    before = len(ds.index)
    n_eps = len(ds.episodes)
    keep = [(e_i, t) for (e_i, t) in ds.index if int(t) == 0]
    have = sorted({int(e_i) for (e_i, _t) in keep})
    if len(keep) != n_eps or have != list(range(n_eps)):
        miss = sorted(set(range(n_eps)) - set(have))
        raise SystemExit(f"[v3] ⛔ --window-starts first: {len(keep)} t=0 windows for {n_eps} episodes "
                         f"(missing episodes {miss[:5]}): every token-episode must contribute exactly ONE window")
    ds.index = keep
    return {"mode": "first", "n_windows_before": int(before), "n_windows": int(len(keep)), "n_episodes": int(n_eps)}


def _eval_clips_in_v2_cache(cache_dirs) -> list[str]:
    """-> the v7.2 EVAL clip ids present in the given ``*.v2ep.pt`` cache dir(s).

    Reads the DIRECTORY LISTING only (filenames are ``<clip_id>.v2ep.pt``) and classifies
    by membership in the banked eval digest set (``parity.clips_in_v72_eval``), so it opens
    no episode and costs one ``listdir`` per directory. ⚠️ Symlink views are listed
    by the LINK name, which is the clip id -- the refav1 train view relies on exactly that.
    """
    from tanitad.data import parity as _par
    dirs = [cache_dirs] if isinstance(cache_dirs, (str, Path)) else list(cache_dirs)
    ids = []
    for d in dirs:
        for f in Path(d).glob("*.v2ep.pt"):
            ids.append(f.name[: -len(".v2ep.pt")])
    return _par.clips_in_v72_eval(ids)


def _bev_coupling_intent(core) -> dict:
    """What the CONFIG asks of coupling (1). `built` is None here on purpose: this runs
    before the model exists, and only the constructed decoder can state what was built."""
    bc = getattr(core.decoder, "bev_coupling", None)
    if bc is None or not bool(getattr(bc, "enable", False)):
        return {"requested": False, "built": None}
    return {"requested": True,
            "learned_offsets": bool(getattr(bc, "learned_offsets", False)),
            "offset_max_m": float(getattr(bc, "offset_max_m", 2.0)),
            "built": None}


def _cls_weight_expectation(args, key_line: str) -> tuple[str, str, str]:
    """-> (expected corpus line, target population, where the line came from).

    ⛔⛔ D-4 (MEASURED 2026-09-22): with the expectation and the artifact selected
    by the SAME key, the guard **cannot go red on the operator error it names** -- a B1
    arm launched with `--agent-cls-weight train2400` loaded the PARITY vector and
    nothing refused. The arm's ACTUAL corpus was never an input. Two independent
    sources is the whole fix: `CLS_WEIGHT_CHOICES` says what the FILE claims,
    `corpus_line_for_join` says what the ARM trains, and they must agree.

    ⛔ The POPULATION comes from the box loss's own filter flag, so a filtered loss
    cannot silently run raw-join frequencies (1.746x `other_vehicle`, 0.663x
    `stroller`, 2.63x end to end).
    """
    _arm = _agent_slots.corpus_line_for_join(getattr(args, "agent_join", None))
    if _arm is None:
        src = "weight-key-only (the join is not a line this table names)"
        print("[v3] ⚠️ agent cls weight: the corpus line could not be DERIVED "
              "from --agent-join %r, so the only source is the --agent-cls-weight "
              "key. The guard is single-sourced on this arm and cannot catch an "
              "artifact/corpus mismatch." % (getattr(args, "agent_join", None),),
              flush=True)
        line = key_line
    elif str(_arm) != str(key_line):
        raise SystemExit(
            "[v3] ⛔ --agent-cls-weight %r declares corpus line %r but "
            "--agent-join is the %r line. MEASURED 2026-09-22: the two lines share "
            "4.09 %% of their clips and their vectors differ by up to 1.857x. "
            "Refusing." % (str(getattr(args, "agent_cls_weight", "off")),
                           key_line, _arm))
    else:
        src = "derived-from-join (agrees with the weight key)"
        line = _arm
    pop = (_agent_slots.TARGET_POPULATION_VISIBLE
           if bool(getattr(args, "box3d_visible_filter", True))
           else _agent_slots.TARGET_POPULATION_RAW)
    return line, pop, src


def _cls_weight_stamp(args) -> dict:
    """The `agent_cls_weight` seam block — intent, artifact, and a `built` slot.

    ⛔ `built` is **None here on purpose**: this function runs before the model
    exists, so it can only state INTENT and what the FILE says. `train` fills
    `built` with the digest of the tensor actually attached to the model, and
    `assert_seams_are_built` refuses when the two disagree. A block that
    reported its own request as the fact would be green forever.
    """
    mode = str(getattr(args, "agent_cls_weight", "off"))
    if mode == "off":
        return {"requested": "off", "mode": "off", "built": None}
    _name, _line = CLS_WEIGHT_CHOICES[mode]
    _line, _pop, _src = _cls_weight_expectation(args, _line)
    _, st = _agent_slots.load_cls_class_weight(_name, expect_corpus_line=_line,
                                               target_population=_pop)
    return dict(st, requested=mode, mode=mode, built=None,
                corpus_line_source=_src)


def agent_knob_dests(parser: argparse.ArgumentParser | None = None
                     ) -> tuple[str, ...]:
    """Every ``--agent-*`` / ``--w-*`` / ``--bev-aux*`` option's ``dest``,
    **read off the parser**, sorted.

    ⛔ **DERIVED, NEVER LISTED.** MEASURED 2026-09-05 (mm-decisions M18,
    escalation #3): ``w_agent`` and ``w_u0`` were reported absent from
    ``config.json`` — a run that could not say what weight its detector
    trained at, which makes any later comparison between arms unfalsifiable.
    A hand-written list of knobs to stamp is the same defect deferred: it is
    correct the day it is written and wrong the day a knob is added. This
    function asks argparse, so the stamp cannot fall behind the CLI.

    ⭐ **WIDENED 2026-09-07 to ``--bev-aux*`` (WP-D), and the reason is the M18
    finding with a different knob in it.** Only ``--w-bev-aux`` starts with
    ``--w-``, so the WP-D family would otherwise have reached ``config.json``
    with its WEIGHT recorded and its POLICY absent — and
    ``--bev-aux-occlusion`` is precisely what separates the pre-registered arm
    from its DELIBERATE-REGRESSION twin (``none`` supervises occluded space as
    free, mislabelling a MEASURED 27.958 % of occupied cells). A record that
    cannot say which of the two ran makes the panel unfalsifiable. Same for
    ``--bev-aux-detach`` and ``--bev-aux-shuffle``, which are the other two
    control arms.
    """
    ap = parser if parser is not None else build_parser()
    return tuple(sorted({
        a.dest for a in ap._actions
        if a.dest and a.dest != argparse.SUPPRESS
        and any(o.startswith("--agent") or o.startswith("--w-")
                or o.startswith("--bev-aux") or o.startswith("--wp-index")
                for o in a.option_strings)}))


def agent_knob_stamp(args, parser: argparse.ArgumentParser | None = None
                     ) -> dict:
    """``{dest: value}`` for every knob :func:`agent_knob_dests` names.

    A dest the namespace does not carry is recorded as ``"<UNSET>"`` rather
    than dropped — an absent knob must be visible in the record, not silently
    equal to a default.
    """
    out = {}
    for d in agent_knob_dests(parser):
        v = getattr(args, d, "<UNSET>")
        out[d] = v if isinstance(v, (int, float, str, bool, type(None))) \
            else (list(v) if isinstance(v, (list, tuple)) else repr(v))
    return out


def assert_ground_prior_is_supervised(model, args) -> dict:
    """\u26d4\u26d4 MEASURE, at startup, that ``--agent-w-ground`` trains anything.

    **MEASURED 2026-09-05 (this stream): IT DOES NOT.**
    ``refc_agents.ground_range_prior`` projects a slot's foot at rig ``z = 0``
    and back-projects the resulting pixel onto the plane
    ``z = ROAD_PLANE_Z_M``, and ``ROAD_PLANE_Z_M`` **is 0.0** --
    ``RigCamera.project`` and ``RigCamera.ground_intersection`` are exact
    inverses, so ``r_back == r_pred`` **by construction**. Over 128 random
    boxes across the decode box the term reads **2.61e-08** with a parameter
    gradient of **8.73e-11**: a constant zero. An arm passing
    ``--agent-w-ground 0.5`` therefore stamps the weight into ``config.json``,
    adds ``w_ground * 0`` to the total, and would read afterwards as *"the
    ground prior does not help"*.

    \u2b50 **This is the SAME defect M18 closed, one level in.** M18 fixed
    *"the camera is None so the term never runs"*; the term now runs and is
    identically zero. A guard on the flag cannot see that, and neither can a
    guard on the camera -- only a guard on the **gradient** can.

    \u26d4 **The refusal is MEASURED, not hardcoded**, so it lifts itself the day
    the term becomes real (the decoder would need an image-plane output --
    ``AgentSlotDecoder`` emits no pixel today, which is why the term has
    nothing independent to constrain).

    \u26a0\ufe0f **The probe carries its own POSITIVE CONTROL.** A reading of
    "gradient ~ 0" is indistinguishable from a probe that never ran, so
    ``monocular_projection_loss`` is driven through the same tensors in the
    same breath and MUST read non-zero. If the control is also flat the result
    is **INCONCLUSIVE, which is a refusal** -- never a pass.
    """
    w_gr = float(getattr(args, "agent_w_ground", 0.0))
    cam = getattr(model, "_rig_camera", None)
    if w_gr <= 0.0 or cam is None:
        return {"checked": False, "reason": "w_ground == 0 or no camera"}
    if isinstance(cam, _refc_agents.RigCameraBank):
        cam = next(iter(cam.by_episode.values()), None)
        if cam is None:
            return {"checked": False, "reason": "empty bank"}
    g = torch.Generator().manual_seed(0)
    B, N = 4, 32
    cx = torch.rand(B, N, generator=g) * 50.0 + 5.0
    cy = (torch.rand(B, N, generator=g) * 2.0 - 1.0) * 14.0
    box = torch.stack([cx, cy, torch.full_like(cx, 4.5),
                       torch.full_like(cx, 1.9)], dim=-1).requires_grad_(True)
    gp = _refc_agents.ground_range_prior(box, cam)
    grad_ground = 0.0
    if gp["n"] and gp["loss"].requires_grad:
        grad_ground = float(torch.autograd.grad(gp["loss"], box,
                                                retain_graph=False)[0]
                            .abs().max())
    # -- the same-breath POSITIVE CONTROL: a term known to be alive ---------
    box2 = box.detach().clone().requires_grad_(True)
    tgt = box2.detach() + 1.0
    idx = torch.arange(N)
    match = {"rows": [idx] * B, "cols": [idx] * B,
             "n_dropped": [0] * B, "n_target": [N] * B}
    pj = _refc_agents.monocular_projection_loss(box2, tgt, cam, match)
    grad_ctrl = 0.0
    if pj["n"] and pj["loss"].requires_grad:
        grad_ctrl = float(torch.autograd.grad(pj["loss"], box2)[0].abs().max())
    out = {"checked": True, "loss_ground": float(gp["loss"].detach()),
           "n_ground": int(gp["n"]), "grad_absmax_ground": grad_ground,
           "control_grad_absmax_project": grad_ctrl,
           "control_n_project": int(pj["n"]),
           "floor": _GROUND_GRAD_FLOOR}
    print("[v3] ground-prior probe: loss %.3e grad %.3e (n %d) | CONTROL "
          "project grad %.3e (n %d)"
          % (out["loss_ground"], grad_ground, out["n_ground"], grad_ctrl,
             out["control_n_project"]), flush=True)
    if grad_ctrl <= _GROUND_GRAD_FLOOR or pj["n"] == 0:
        raise SystemExit(
            "[v3] \u26d4 INCONCLUSIVE (= a refusal): the ground-prior probe's "
            "own POSITIVE CONTROL read a flat gradient (%.3e over n=%d). A "
            "zero reading from the ground term cannot be distinguished from a "
            "probe that never ran, so the run stops rather than reporting a "
            "pass it did not earn." % (grad_ctrl, pj["n"]))
    if grad_ground <= _GROUND_GRAD_FLOOR:
        raise SystemExit(
            "[v3] \u26d4 REFUSING --agent-w-ground %g: `ground_range_prior` is a "
            "TAUTOLOGY on this geometry and trains NOTHING. MEASURED right "
            "now on this run's own camera: loss %.3e, parameter gradient "
            "%.3e over n=%d (floor %.0e), while the same-breath control term "
            "reads gradient %.3e. The term projects the box foot at rig z=0 "
            "and back-projects that pixel onto z=ROAD_PLANE_Z_M=0.0 -- "
            "`project` and `ground_intersection` are exact inverses, so "
            "r_back == r_pred BY CONSTRUCTION and there is no independent "
            "image-plane quantity for it to constrain (AgentSlotDecoder emits "
            "no pixel). Running anyway would stamp w_ground into config.json, "
            "add exactly 0 to the total, and read afterwards as 'the ground "
            "prior does not help' -- the M18 dead-flag defect one level in. "
            "Set --agent-w-ground 0, or give the head an image-plane output "
            "first (escalated: refcv5 needs a per-slot foot-row so the prior "
            "has something to constrain)."
            % (w_gr, out["loss_ground"], grad_ground, out["n_ground"],
               _GROUND_GRAD_FLOOR, grad_ctrl))
    return out


def assert_rig_camera_covers(model, ds, args) -> dict:
    """MEASURE a per-clip camera bank against the run's OWN episodes, and
    REFUSE a gap unless it was accepted by name. Returns the stamp block.

    \u26d4\u26d4 **WHY THIS IS A REFUSAL AND NOT A WARNING.** A bank keyed by
    ``stable_episode_id(clip_id)`` and built from a table that predates the
    corpus (or names a different split) can cover a fraction of the episodes
    and nothing downstream notices: the uncovered rows simply get no camera,
    both monocular terms skip them -- COUNTED, but only in the log row -- and
    ``config.json`` still reads ``mount_pose_scope: PER-CLIP``. A later
    comparison between a "projection arm" and a "BEV-only arm" would then be
    a comparison between two fractions nobody recorded. That is exactly the
    M18 defect (a stamped knob that computes nothing) with a camera in place
    of a weight, so it is measured here, before the first step, against the
    episode list the run actually loaded.

    \u26a0\ufe0f The measurement is over EPISODES, not windows: an episode with
    no camera contributes every one of its windows to the gap.
    """
    cam = getattr(model, "_rig_camera", None)
    if not isinstance(cam, _refc_agents.RigCameraBank):
        return {}
    eps = getattr(ds, "episodes", None) or []
    ids = []
    for e in eps:
        try:
            ids.append(int(e.episode_id))
        except (TypeError, ValueError):
            continue
    cov = cam.coverage(ids)
    cov["bank_n_clips"] = len(cam)
    cov["allow_partial"] = bool(
        getattr(args, "agent_rig_extrinsics_allow_partial", False))
    print("[v3] rig camera coverage: %d/%d episodes (%.4f) from a %d-clip "
          "bank" % (cov["n_covered"], cov["n"], cov["frac"],
                    cov["bank_n_clips"]), flush=True)
    if cov["n_missing"] and not cov["allow_partial"]:
        raise SystemExit(
            "[v3] \u26d4 REFUSING: the PER-CLIP extrinsics table covers "
            "%d/%d episodes of this run (%d missing, e.g. %s). The "
            "uncovered rows would get NO camera, both monocular terms "
            "would skip them, and config.json would still read "
            "mount_pose_scope PER-CLIP -- a run record stating a "
            "configuration that did not happen. Extend the table "
            "(taniteval/tools/pai_extrinsics_table.py builds it from the "
            "dataset's own calibration/sensor_extrinsics), or pass "
            "--agent-rig-extrinsics-allow-partial to accept the gap BY "
            "NAME (it is stamped into config.json)."
            % (cov["n_covered"], cov["n"], cov["n_missing"],
               cov["missing_sample"][:4]))
    return {"coverage": cov}


def assert_seams_are_built(model, stamp: dict) -> None:
    """REFUSE to write a run record that claims a seam THE WEIGHTS DO NOT HAVE.

    ⛔⛔ **THE DEFECT THIS CLOSES, MEASURED 2026-09-06.** ``DecoderConfig`` had
    no ``sampler`` field, so ``_pin_refcv5_seams``'s ``core.decoder.sampler =
    "ddim"`` created an AD-HOC ATTRIBUTE on an unfrozen dataclass. Python
    accepted it; the two guards in ``_pin_refcv5_seams`` read it back and
    PASSED; ``_seam_stamp`` copied it into ``config.json``. The model contained
    no denoiser at all -- ``refc.py`` had zero occurrences of ``control_head``.
    A run would have trained, converged, written a checkpoint and STATED IN ITS
    OWN RECORD that it used a sampler it did not have. That is not a missing
    feature, it is FALSE PROVENANCE: every later comparison against that arm
    would have been unfalsifiable.

    ⭐ **Why the field alone is not the fix.** Declaring ``sampler`` on the
    dataclass removes THIS instance and none of the class. The stamp is built
    from the CONFIG, and a config is a statement of intent; only the MODEL is a
    statement of fact. So the record is checked against the built modules, here,
    immediately before ``config.json`` is written -- the same discipline as
    :func:`assert_knobs_stamped` one level down, and it runs at startup rather
    than becoming an unanswerable question in an audit months later.

    ⚠ **The check is BIDIRECTIONAL.** A seam that is BUILT but NOT STAMPED is
    equally unfalsifiable -- it is the `SEAM_STATE.md` failure, where six live
    seams were absent from ``config.json`` and the arm was reconstructible only
    by knowing what ``refc_v3.py`` forces.
    """
    core = getattr(model, "core", model)
    if getattr(core, "_perc_rig", False):         # refcv9 C7: no decoder / agent_embed / ego_hist is built
        _r9rig_mod.assert_seams_built_perc_rig(model, stamp)
        return
    dec = core.decoder
    bad: list[str] = []

    def _mod(obj, name):
        return getattr(obj, name, None)

    # --- WP-4: the sampler ------------------------------------------------ #
    if str(stamp.get("sampler", "none")) != "none":
        for name in ("control_head", "time_mlp", "sched"):
            if _mod(dec, name) is None:
                bad.append(
                    f"stamp says sampler={stamp['sampler']!r} but "
                    f"decoder.{name} is None -- the record would claim a "
                    f"denoiser the weights do not contain")
    elif _mod(dec, "control_head") is not None:
        bad.append(
            "stamp says sampler='none' but decoder.control_head WAS BUILT -- "
            "a live sampler absent from the run record")
    if float(stamp.get("w_u0", 0.0)) > 0.0 and _mod(dec, "control_head") is None:
        bad.append(
            f"stamp says w_u0={stamp['w_u0']} but there is no control_head "
            f"for that loss to supervise: the term would be silently skipped "
            f"while the weight is stamped")

    # --- refcv6 §2/§3: the trunk and the F-flags, BOTH DIRECTIONS ---------- #
    # ⛔ A stamped `trunk: timm` on a model whose encoder is the in-repo
    # ResNet would claim an ImageNet prior the weights do not have — the same
    # false provenance as a stamped sampler with no denoiser. And an F3/F4 arm
    # whose heads were not built would train the BASELINE under refcv6's name.
    _enc = _mod(core, "encoder")
    _is_timm = type(_enc).__name__ == "TimmResNetTrunk"
    if str(stamp.get("trunk", "refc")) == "timm" and not _is_timm:
        bad.append(
            "stamp says trunk='timm' but core.encoder is a "
            f"{type(_enc).__name__} -- the record would claim an ImageNet "
            "prior the weights do not have")
    if str(stamp.get("trunk", "refc")) != "timm" and _is_timm:
        bad.append(
            "stamp says trunk='refc' but core.encoder IS the timm ImageNet "
            "trunk -- a live prior absent from the run record")
    _eh = stamp.get("ego_history")
    _eh_built = _mod(core, "ego_hist") is not None
    if _eh is not None and bool(_eh.get("enable")) and not _eh_built:
        bad.append("stamp carries an `ego_history` block but core.ego_hist is "
                   "None -- the record would claim an input the model never "
                   "reads")
    if (_eh is None or not bool(_eh.get("enable"))) and _eh_built:
        bad.append("core.ego_hist IS built but the stamp says ego_history is "
                   "off -- a live input absent from the run record")
    _r6 = stamp.get("refcv6")
    _built = _mod(dec, "rv6")
    if _r6 is not None:
        if _mod(dec, "cascade") is None and bool(_r6.get("f3_per_layer")):
            bad.append("stamp says F3 but decoder.cascade is None -- the "
                       "per-layer heads were never built")
        if _mod(dec, "adaln") is None and bool(_r6.get("f4_adaln")):
            bad.append("stamp says F4 but decoder.adaln is None -- the "
                       "AdaLN modulation was never built")
        if _built is not None and _rv6.flag_stamp(_built) != _r6:
            bad.append("the stamped refcv6 block differs from the one the "
                       "decoder was BUILT with -- the record would name a "
                       "different arm than the one that trains")
    elif _built is not None and _built.any_on:
        bad.append("decoder carries live refcv6 flags but the stamp says "
                   "refcv6=null -- a live arm absent from the run record")

    # --- refcv7 NEW-1: the residual prior, BOTH directions ---------------- #
    _rp_st = (stamp.get("residual_prior") or {}).get("residual_prior",
                                                     _kp.RESIDUAL_PRIOR_OFF)
    _rp_built = str(getattr(dec, "residual_prior", _kp.RESIDUAL_PRIOR_OFF))
    if _rp_st != _rp_built:
        bad.append(f"stamp says residual_prior={_rp_st!r} but the decoder "
                   f"was BUILT with {_rp_built!r} -- the record would name a "
                   f"different plan space than the one that trains")
    # v8F alpha-1: the P10 the record names must be the P10 that is built (file bytes AND live buffers)
    _p10_st = (stamp.get("residual_prior") or {}).get("p10")
    _p10_b = _p10_identity(dec)
    if (_p10_st is None) != (_p10_b is None):
        bad.append(f"stamp P10 identity {None if _p10_st is None else 'present'} but the decoder was built "
                   f"{'with' if _p10_b is not None else 'without'} a P10 -- a prior absent from / invented in the "
                   f"run record")
    elif _p10_b is not None:
        for _k in ("file_sha256", "content_sha256", "variant"):
            if str(_p10_st.get(_k)) != str(_p10_b[_k]):
                bad.append(f"stamp P10 {_k} {str(_p10_st.get(_k))[:16]} != the built P10's {str(_p10_b[_k])[:16]} -- "
                           f"the record names a different P10 than the one that trains")
    # --- WP-6: the agent seam --------------------------------------------- #
    layers = list(getattr(dec, "layers", []))
    if bool(stamp.get("cross_agent", False)):
        dead = [i for i, ly in enumerate(layers)
                if _mod(ly, "cross_agent") is None]
        if dead:
            bad.append(
                f"stamp says cross_agent=True but decoder layers {dead} have "
                f"no agent attention -- the tokens would reach nothing")
    else:
        live = [i for i, ly in enumerate(layers)
                if _mod(ly, "cross_agent") is not None]
        if live:
            bad.append(
                f"stamp says cross_agent=False but decoder layers {live} DO "
                f"cross-attend agents -- a live seam absent from the record")
    # --- WP-B: the waypoint index ----------------------------------------- #
    # ⛔ BIDIRECTIONAL, exactly like the WP-4 and WP-6 checks above. A stamped
    # index with no bias heads is FALSE PROVENANCE; attached heads absent from
    # the record are the `SEAM_STATE.md` failure. And a stamped MODE that the
    # attached config does not carry would let a CONTROL arm be reported as the
    # treatment, which is worse than either.
    _wps = stamp.get("wp_index")
    _wp_live = [i for i, ly in enumerate(layers)
                if _mod(ly, "wp_index") is not None]
    if _wps is not None and bool(_wps.get("enable", False)):
        _dead = [i for i, _ in enumerate(layers) if i not in set(_wp_live)]
        if _dead:
            bad.append(
                f"stamp says wp_index.enable=True but decoder layers {_dead} "
                f"have no bias head -- the record would claim a waypoint "
                f"index the weights do not contain")
        _cfg_mode = str(getattr(_mod(dec, "wp_index_cfg"), "mode", "<none>"))
        if _wp_live and _cfg_mode != str(_wps.get("mode")):
            bad.append(
                f"stamp says wp_index.mode={_wps.get('mode')!r} but the "
                f"attached config carries {_cfg_mode!r} -- a CONTROL arm "
                f"would be reported as the treatment, or the reverse")
    elif _wp_live:
        bad.append(
            f"stamp carries no live wp_index but decoder layers {_wp_live} DO "
            f"index the agent attention by waypoint -- a live seam absent "
            f"from the run record")
    if stamp.get("agents") is not None:
        for name in ("agent_head", "agent_embed"):
            if _mod(core, name) is None:
                bad.append(
                    f"stamp carries an `agents` block but core.{name} is "
                    f"None -- the record would claim a detector that was "
                    f"never built")
    else:
        for name in ("agent_head", "agent_embed"):
            if _mod(core, name) is not None:
                bad.append(
                    f"stamp says agents=None but core.{name} WAS BUILT -- a "
                    f"live agent seam absent from the run record")

    # --- E15 (GP-2): the goal-point edge and its ranking seam ------------- #
    # ⛔ BIDIRECTIONAL, exactly like the two above. A stamped goal point with
    # no head is FALSE PROVENANCE; a built head absent from the record is the
    # `SEAM_STATE.md` failure. And a stamped `graft_gp_point` with no gate on
    # the decoder would be a run claiming a selection seam that ranks nothing.
    gpst = stamp.get("goal_point")
    head_built = _mod(model, "gp_head") is not None
    gate_built = _mod(dec, "gp_point_gate") is not None
    if gpst is not None and bool(gpst.get("goal_point_inject", False)):
        if not head_built:
            bad.append(
                "stamp says goal_point_inject=True but model.gp_head is None "
                "-- the record would claim an E15 head the weights do not "
                "contain")
        if bool(gpst.get("graft_gp_point", False)) and not gate_built:
            bad.append(
                "stamp says graft_gp_point=True but decoder.gp_point_gate is "
                "None -- the record would claim a ranking seam that ranks "
                "nothing")
        if not bool(gpst.get("graft_gp_point", False)) and gate_built:
            bad.append(
                "stamp says graft_gp_point=False but decoder.gp_point_gate "
                "WAS BUILT -- a live selection seam absent from the record")
        if float(gpst.get("w_goal_point", 0.0)) <= 0.0:
            bad.append(
                "stamp says w_goal_point=%s with an E15 head built: the head "
                "would be supervised by nothing and the PREREG section 5 head "
                "gate would fail for a reason that is not about the goal form"
                % (gpst.get("w_goal_point"),))
        if (int(gpst.get("gp_slot", -1)) < 0
                and bool(gpst.get("graft_gp_point", False))):
            bad.append(
                "stamp carries graft_gp_point=True with gp_slot < 0 -- the "
                "goal and the anchor would be compared at different times")
    else:
        if head_built:
            bad.append(
                "stamp carries no goal_point block but model.gp_head WAS "
                "BUILT -- a live E15 edge absent from the run record")
        if gate_built:
            bad.append(
                "stamp carries no goal_point block but decoder.gp_point_gate "
                "WAS BUILT -- a live S7 selection seam absent from the record")

    # --- D-TACGOAL-1 / D-ROLL-1h: the tactical-goal SET head ------------- #
    # ⛔ BIDIRECTIONAL, like the three above, and it is the check whose
    # ABSENCE was the D-ROLL-1 regression: 11,286 params in the model that
    # no recorded `param_breakdown` names makes the checkpoint unloadable,
    # and 11,286 params in the record that the weights lack is the mirror
    # image. The stamp's `built` is read off the module; `cfg` is intent.
    tg = stamp.get("tac_goal_tok_head")
    tg_built = _mod(model, "tac_goal_tok_head") is not None
    if isinstance(tg, dict):
        if tg.get("built") is not None and bool(tg["built"]) != tg_built:
            bad.append(
                f"stamp says tac_goal_tok_head.built={tg['built']!r} but "
                f"model.tac_goal_tok_head is "
                f"{'BUILT' if tg_built else 'None'} -- the record and the "
                f"weights disagree about 11,286 parameters, which is the "
                f"D-ROLL-1 rollability defect exactly")
        if bool(tg.get("cfg", False)) and not tg_built:
            bad.append(
                "stamp says tac_goal_tok_head was pinned onto the config "
                "but model.tac_goal_tok_head is None -- the record would "
                "claim a supervised head the weights do not contain")
        if not bool(tg.get("cfg", False)) and tg_built:
            bad.append(
                "model.tac_goal_tok_head WAS BUILT but the run record does "
                "not ask for it -- 11,286 parameters absent from the "
                "record, which is what makes a checkpoint unrollable")
    elif tg_built:
        bad.append(
            "the seam stamp carries no `tac_goal_tok_head` block but the "
            "head WAS BUILT -- a live seam absent from the run record")

    # --- refcv6 coupling (1) ------------------------------------------------ #
    # ⛔ BIDIRECTIONAL. MEASURED 2026-09-22: a forward hook on the BEV sampler fired
    # 0 times on the default path -- the coupling was built into the SPEC's diagram and
    # never called. A record claiming it without the module (or the reverse) is the same
    # false-provenance class this function exists for.
    bcp = stamp.get("bev_coupling")
    if isinstance(bcp, dict) and isinstance(bcp.get("built"), dict):
        _bc_req = bool(bcp.get("requested", False))
        _bc_on = bool(bcp["built"].get("enabled", False))
        if _bc_req and not _bc_on:
            bad.append("stamp requests bev_coupling but the decoder built NO BEV "
                       "sampler -- the record would claim DiffusionDrive coupling (1) "
                       "on a model that cannot read the map at its waypoints")
        if _bc_on and not _bc_req:
            bad.append("the decoder built a BEV sampler but the record says "
                       "bev_coupling was not requested -- unreproducible from config.json")

    # --- H-BOXCLS-1: the agent/box class weight -------------------------- #
    # ⛔ BIDIRECTIONAL, like the two blocks below, and the reason is the same one twice over.
    # A record that ASKS for `train2400` while the model carries no weight is an arm reported as
    # re-weighted that trained unweighted -- the `--agent-cls-weight` flag parsing and going
    # nowhere. The mirror image, a weight on the model that the record calls `off`, makes the
    # arm unreproducible from its own config. And because `built` is a DIGEST rather than a
    # boolean, a THIRD failure is reachable here that a bool could not see: the right flag
    # loading the WRONG VECTOR.
    cw = stamp.get("agent_cls_weight")
    cw_built = getattr(model, "_cls_class_weight", None) is not None
    if isinstance(cw, dict):
        wants = str(cw.get("requested", cw.get("mode", "off"))) != "off"
        if wants and not cw_built:
            bad.append(
                "stamp requests agent_cls_weight=" + str(cw.get("requested")) +
                " but model._cls_class_weight is None -- the record would claim a re-weighted "
                "cls term the run did not train; the flag parsed and reached nothing")
        if cw_built and not wants:
            bad.append(
                "model carries a cls class weight but the run record says agent_cls_weight is "
                "off -- the arm cannot be reproduced from its own config.json")
        if cw_built and cw.get("built") is not None:
            _live = _agent_slots.cls_weight_digest(model._cls_class_weight)
            if str(cw["built"]) != _live:
                bad.append(
                    f"stamp says agent_cls_weight.built={cw['built']!r} but the weight on the "
                    f"model digests to {_live!r} -- the record and the weights disagree about "
                    f"WHICH vector the cls term is running")
        if wants and cw.get("digest") and cw.get("built") and cw["digest"] != cw["built"]:
            bad.append(
                f"the banked artifact digests to {cw['digest']!r} but the model carries "
                f"{cw['built']!r} -- the loaded vector is not the banked one")
    elif cw_built:
        bad.append(
            "model carries a cls class weight but the seam stamp has no `agent_cls_weight` "
            "block -- a live re-weighting absent from the run record")

    # --- E16: the max-speed conditioner ---------------------------------- #
    # ⛔ BIDIRECTIONAL, exactly like the block above. A conditioner in the
    # weights that no recorded `param_breakdown` names is the D-ROLL-1
    # rollability defect; a conditioner in the record that the weights lack
    # is its mirror image, and both make the checkpoint unloadable through
    # `refcv3_arm.cross_check_config`.
    ms = stamp.get("max_speed_input")
    ms_built = _mod(model, "max_speed_cond") is not None
    if isinstance(ms, dict):
        if ms.get("built") is not None and bool(ms["built"]) != ms_built:
            bad.append(
                f"stamp says max_speed_input.built={ms['built']!r} but "
                f"model.max_speed_cond is "
                f"{'BUILT' if ms_built else 'None'} -- the record and the "
                f"weights disagree about the E16 conditioner")
        if bool(ms.get("cfg", False)) and not ms_built:
            bad.append(
                "stamp says max_speed_input was pinned onto the config but "
                "model.max_speed_cond is None -- the record would claim a "
                "ceiling channel the weights do not contain")
        if not bool(ms.get("cfg", False)) and ms_built:
            bad.append(
                "model.max_speed_cond WAS BUILT but the run record does not "
                "ask for it -- parameters absent from the record, which is "
                "what makes a checkpoint unrollable")
    elif ms_built:
        bad.append(
            "the seam stamp carries no `max_speed_input` block but the "
            "conditioner WAS BUILT -- a live seam absent from the record")

    # --- FIX-3: C26 -- the stamped equalisation vs the rows the BUILT trunk zeroes --------- #
    if "trunk_equalize_bottom_rows" in stamp and _is_timm:
        _eq_b = int(getattr(getattr(_enc, "cfg", None), "equalize_bottom_rows", -1))
        if int(stamp["trunk_equalize_bottom_rows"]) != _eq_b:
            bad.append(
                f"stamp says trunk_equalize_bottom_rows="
                f"{stamp['trunk_equalize_bottom_rows']} but the BUILT trunk zeroes {_eq_b} "
                f"rows -- D-REFCV6-EQUALIZE-DROPPED")

    if bad:
        raise SystemExit(
            "[v3] ⛔⛔ THE RUN RECORD DOES NOT MATCH THE MODEL. Refusing to "
            "write config.json rather than stamping a configuration that did "
            "not happen:\n  - " + "\n  - ".join(bad))


def assert_knobs_stamped(args, stamp: dict,
                         parser: argparse.ArgumentParser | None = None) -> None:
    """REFUSE to start a run whose own record cannot state its knobs.

    Checked against the VALUE, not the key name: every knob's value must be
    recoverable from ``stamp``. Called from :func:`train` immediately before
    ``config.json`` is written, so the failure is a refusal at startup rather
    than an unanswerable question months later.
    """
    want = agent_knob_stamp(args, parser)
    got = (stamp or {}).get("agent_knobs")
    if not isinstance(got, dict):
        raise SystemExit(
            "[v3] ⛔ the seam stamp carries no `agent_knobs` block, so this "
            "run's config.json could not state the weights it trained at "
            "(mm-decisions M18). This is a code defect, not an argv one.")
    missing = {k: v for k, v in want.items() if k not in got or got[k] != v}
    if missing:
        raise SystemExit(
            f"[v3] ⛔ {len(missing)} --agent-*/--w-*/--bev-aux* knob(s) do NOT "
            f"reach "
            f"config.json: {sorted(missing)}. A run that cannot state its own "
            "weights makes every later comparison between arms unfalsifiable "
            "(mm-decisions M18).")


def _clip_table_for_caches(cache_dirs) -> tuple[dict, int]:
    """``({stable_episode_id: clip_id}, n_stack)`` from the v2 MANIFESTS.

    ⛔ **The clip id cannot be recovered from the episode id.**
    ``stable_episode_id`` is a blake2b digest, so this table is the ONLY route
    from what ``LazyV2Episode`` carries to what :class:`MapGTStore` and
    :class:`AgentJoin3D` resolve by. Reading it from the manifest (rather than
    from the agent join's ``_clip_of_uid``) keeps the map path independent of
    whether a join was loaded at all.

    ⛔ ``n_stack`` is READ, never assumed. It converts a stacked-row index into
    the RAW v2ep frame the SAM3 labels and the 3-D join are indexed by, and a
    literal 3 against a cache built with another value shifts every label by
    the difference -- 1.7 m at 30 km/h, and visible in no metric. Caches with
    DISAGREEING ``n_stack`` are refused rather than silently reduced to one.
    """
    from tanitad.data.v2_dataset import load_or_build_manifest
    dirs = ([cache_dirs] if isinstance(cache_dirs, (str, Path))
            else list(cache_dirs))
    table: dict[int, str] = {}
    n_stacks: set[int] = set()
    for cd in dirs:
        man = load_or_build_manifest(cd, verbose=False)
        cids = list(man.get("clip_id") or [])
        uids = list(man.get("episode_uid") or [])
        if len(uids) != len(cids):
            raise SystemExit(
                f"[v3] ⛔ {cd}: the v2 manifest has {len(cids)} clip_ids and "
                f"{len(uids)} episode_uids. Refusing rather than zipping two "
                f"lists of different length into a label join.")
        for u, c in zip(uids, cids):
            table[int(u)] = str(c)
        n_stacks.update(int(x) for x in (man.get("n_stack") or []))
    if len(n_stacks) > 1:
        raise SystemExit(
            f"[v3] ⛔ the caches disagree on n_stack {sorted(n_stacks)}. One "
            f"stacked-row -> raw-frame conversion cannot serve both, and the "
            f"wrong one shifts every map label by the difference.")
    return table, (n_stacks.pop() if n_stacks else 0)


def require_join3d(join3d, path, n_clips: int, *, split: str = "train"):
    """⛔ ``--join3d`` was ASKED FOR: refuse the two states that silently train the 2-D rung.

    MEASURED 2026-09-23 by reading the call site: ``open_join3d`` returns ``None`` for a path
    that does not exist -- correct for its DEFAULT caller, which may run masked -- and the
    trainer handed that ``None`` straight to ``enable_join3d``. A mistyped path, or a build that
    had not finished, therefore trained with ``zh_mask`` all-False and ``box3d_n_z 0`` for the
    whole run while ``argv`` named a 3-D join. The same outcome follows from a join that
    exists but covers none of this corpus's clips (the wrong file).

    ``split="eval"`` WARNS on zero coverage instead of refusing: the eval side's z/h terms
    then read ``n = 0``, which is the documented control -- and it says so in the log.
    """
    if join3d is None:
        raise SystemExit(
            f"[v3] ⛔ --join3d {path!r} does not exist. A path that was ASKED FOR and is "
            f"absent would train the 2-D rung (zh_mask all-False, box3d_n_z 0) while "
            f"config.json names a 3-D join. Fix the path, or wait for the build to finish.")
    n = int(getattr(join3d, "n_lines", 0) or 0)
    if n == 0:
        msg = (f"--join3d {path!r} covers ZERO lines for this {split} split's {n_clips} "
               f"clips")
        if split == "train":
            raise SystemExit(
                f"[v3] ⛔ {msg} -- the wrong join for this corpus; the arm would train the "
                f"2-D rung while config.json names a 3-D join.")
        print(f"[v3] ⚠️ {msg}: its z/h terms read n = 0 on this split (the documented "
              f"control) -- no {split}-side z or h number from this run is quotable.",
              flush=True)
    return join3d


def _verify_agent_join(args) -> dict | None:
    """Check ``--agent-join`` against its sidecar's **declared** digest scope.

    ⛔⛔ **WHY (mm-decisions M18, MEASURED 2026-09-05).** The two joins'
    sidecars record ``summary.md5`` over DIFFERENT artifacts — train2400's
    over the compressed ``.xz`` (re-verified here:
    ``24cbdca8c3b23aafc2fb17e6bf99cf76``), val40's over the decompressed
    ``.jsonl`` — and neither says so. A checker inherited from one REFUSES the
    other's perfectly good file, and the same ambiguity in the other direction
    would **accept the wrong file and report success**.

    ⛔ **A sidecar that declares no scope REFUSES, it does not guess.** The
    guess everyone reaches for — read the extension off ``summary.out`` — is
    MEASURED wrong: val40's ``.xz``-side sidecar names the ``.jsonl`` there.
    :func:`tanitad.data.join_meta.backfill` is the migration: it MEASURES
    which artifact the recorded digest covers by hashing both.

    ⚠️ A join with NO sidecar at all warns rather than refuses — an absent
    sidecar is a missing check, not a lying one — and the run records which
    of the two it was, so no reader has to assume.
    """
    path = getattr(args, "agent_join", None)
    if not path:
        return None
    mode = str(getattr(args, "agent_join_verify", "auto"))
    if mode == "off":
        print("[v3] ⚠️ --agent-join-verify off: the join's digest is NOT "
              "checked; config.json records that the operator turned it off.",
              flush=True)
        return {"verified": False, "mode": "off",
                "reason": "operator passed --agent-join-verify off"}
    from tanitad.data import join_meta as _jm
    side = _jm.sidecar_path(path)
    if side is None:
        print(f"[v3] ⚠️ no sidecar beside {path} (probed <file>.meta.json, "
              "the .xz-stripped form and <stem>.meta.json): the join's "
              "digest is UNVERIFIED and config.json says so.", flush=True)
        return {"verified": False, "mode": mode, "sidecar": None,
                "reason": "no sidecar found beside the join"}
    try:
        with open(side, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except Exception as e:                     # a broken sidecar is not a pass
        raise SystemExit(f"[v3] ⛔ {side} could not be read as JSON ({e}). An "
                         "unreadable sidecar is not an absent one.")
    try:
        ev = _jm.verify(path, meta, where=str(side))
    except _jm.JoinDigestScopeMissing as e:
        raise SystemExit(
            f"[v3] ⛔ {e}"
            "  ||  MIGRATION (one command): python -m "
            f"tanitad.data.join_meta {path!r} --write  ||  or pass "
            "--agent-join-verify off to record that this run checked "
            "nothing.")
    except _jm.JoinDigestMismatch as e:
        raise SystemExit(f"[v3] ⛔ agent join integrity: {e}")
    print(f"[v3] agent join verified: {ev['algo']}({ev['scope']} of "
          f"{ev['filename']}) = {ev['digest']}", flush=True)
    ev.update({"mode": mode, "sidecar": str(side)})
    return ev


def _refcv6_flags_of(model) -> "_rv6.DiffusionFlags":
    """The F1..F9 block the MODEL was built with. -> ``DiffusionFlags``.

    ⛔ Read off the built decoder, never off ``args``. A flag that lives only
    on the Namespace is the refcv5 false-provenance defect: the loss would take
    the F3/F5 branch for a model whose decoder built no cascade heads, and the
    run would stamp an arm it did not train.
    """
    dec = getattr(getattr(model, "core", model), "decoder", None)
    flags = getattr(dec, "rv6", None)
    return flags if isinstance(flags, _rv6.DiffusionFlags) else _rv6.DiffusionFlags()


def refcv6_flags_from_args(args) -> "_rv6.DiffusionFlags | None":
    """``--f1-…`` .. ``--f9-…`` -> a :class:`DiffusionFlags`, or ``None``.

    ⭐ ``None`` when EVERY flag is at its default, so ``DecoderConfig.refcv6``
    stays ``None`` on a baseline run and the decoder constructs nothing. That
    is what makes "all nine off == bit-identical" true of the BUILD and not
    only of the forward.
    """
    flags = _rv6.DiffusionFlags(
        f1_random_t=bool(getattr(args, "f1_random_t", False)),
        f1_t_max=int(getattr(args, "f1_t_max", 50)),
        f2_dd_step=bool(getattr(args, "f2_dd_step", False)),
        f3_per_layer=bool(getattr(args, "f3_per_layer", False)),
        f4_adaln=bool(getattr(args, "f4_adaln", False)),
        f4_zero_init=bool(getattr(args, "f4_zero_init", False)),
        f5_emitting_conf=bool(getattr(args, "f5_emitting_conf", False)),
        f5_refuse_blind_rank=bool(getattr(args, "f5_refuse_blind_rank",
                                          False)),
        f5_focal=bool(getattr(args, "f5_focal", False)),
        f6_w_u0_zero=bool(getattr(args, "f6_w_u0_zero", False)),
        f7_samples_per_anchor=int(getattr(args, "f7_samples_per_anchor", 1)),
        f7_ack_eval_join=bool(getattr(args, "f7_ack_eval_join", False)),
        f8_flat_waypoint_noise=bool(getattr(args, "f8_flat_noise", False)),
        f9_assert_vocab=bool(getattr(args, "f9_assert_vocab", False)))
    return flags if flags.any_on else None


def assert_optimizer_matches_recipe(opt, args, model=None) -> dict:
    """REFUSE to start if the optimizer that will RUN is not the recipe the run claims.

    ⛔⛔ WHY. MEASURED 2026-09-22: `build_optimizer` produced the DiffusionDrive recipe
    correctly -- AdamW, weight decay 1e-4, encoder at 0.5x the heads -- and the loop then
    overwrote the multiplier on step one, while `config.json` stamped `encoder_lr_mult: 0.5`.
    `assert_seams_are_built` checks modules, not the optimizer, so the one place the recipe
    lives was never compared against the record. This runs AFTER `build_optimizer` and
    AFTER one application of the schedule, so it tests the state a real step would see.

    Only the `dd` optimizer carries a recipe to check; `adam` (the single-group default)
    is reported and passed through.

    ``--r8-train-only-map`` (PI D-R9-MAPHEAD-PRECISION): the recipe is ONE AdamW group `map_only`
    holding exactly the map-only parameters (`map_only_ft.optimizer_problems`); it needs ``model``.
    """
    if _mof.is_on(args):
        if model is None:
            raise SystemExit("[v3] ⛔ %s: the optimizer recipe check needs the model"
                             % ("--r9-train-only" if _mof.is_r9(args) else "--r8-train-only-map"))
        _bad = _mof.optimizer_problems(opt, model, args)
        if _bad:
            raise SystemExit("[v3] ⛔ THE OPTIMIZER THAT WILL RUN IS NOT THE %s RECIPE:\n  - "
                             % ("TRAIN-ONLY" if _mof.is_r9(args) else "MAP-ONLY") + "\n  - ".join(_bad))
        if _mof.is_r9(args):
            return {"opt": "dd", "type": type(opt).__name__, "train_only": list(_mof.r9_sets(args)),
                    "groups": [{"name": g.get("name", "?"), "lr": float(g["lr"]),
                                "weight_decay": float(g.get("weight_decay", 0.0)),
                                "n_tensors": len(g["params"])} for g in opt.param_groups]}
        return {"opt": "dd", "type": type(opt).__name__, "map_only": True,
                "groups": [{"name": g.get("name", "?"), "lr": float(g["lr"]),
                            "weight_decay": float(g.get("weight_decay", 0.0)),
                            "n_tensors": len(g["params"])} for g in opt.param_groups]}
    opt_name = str(getattr(args, "opt", "adam"))
    info = {"opt": opt_name, "type": type(opt).__name__,
            "groups": [{"name": g.get("name", "?"), "lr": float(g["lr"]),
                        "weight_decay": float(g.get("weight_decay", 0.0))}
                       for g in opt.param_groups]}
    if opt_name != "dd":
        return info
    bad = []
    if type(opt).__name__ != "AdamW":
        bad.append(f"optimizer is {type(opt).__name__}, the recipe is AdamW")
    names = {g.get("name") for g in opt.param_groups}
    if _r9p.joint_on(args):                      # refcv9 PR: the head's own group exists, is LAST, and carries the module's wd (checked on the object that runs)
        _hg = opt.param_groups[-1]
        if _hg.get("name") != _r9p.JOINT_GROUP_NAME or not _hg["params"]:
            bad.append(f"--r9-prog-joint: the last optimiser group is {_hg.get('name')!r}, not a non-empty `{_r9p.JOINT_GROUP_NAME}` group")
        elif abs(float(_hg.get("weight_decay", 0.0)) - _r9p.JOINT_HEAD_WD) > 1e-12:
            bad.append(f"group {_r9p.JOINT_GROUP_NAME!r} weight_decay {float(_hg.get('weight_decay', 0.0))} != {_r9p.JOINT_HEAD_WD}")
        names = names - {_r9p.JOINT_GROUP_NAME}
    if names != _bc5.expected_groups(args):
        bad.append(f"param groups are {sorted(map(str, names))}, the recipe needs "
                   f"exactly {sorted(_bc5.expected_groups(args))} (an 'encoder' and a 'head' group, plus 'box_anchor' under --r9-box-perframe-queries)")
    want_wd = float(getattr(args, "weight_decay", 1e-4))
    for g in opt.param_groups:
        if g.get("name") == _r9p.JOINT_GROUP_NAME and _r9p.joint_on(args):
            continue                                                       # checked above against JOINT_HEAD_WD
        if abs(float(g.get("weight_decay", 0.0)) - want_wd) > 1e-12:
            bad.append(f"group {g.get('name')!r} weight_decay "
                       f"{float(g.get('weight_decay', 0.0))} != {want_wd}")
    # the MULTIPLIER, after one application of the schedule -- the failure was a step-1
    # overwrite, so a build-time ratio alone is not the test
    by = {g.get("name"): g for g in opt.param_groups}
    if "encoder" in by and "head" in by:
        _probe = [dict(lr=float(g["lr"]), initial_lr=g.get("initial_lr"))
                  for g in opt.param_groups]
        apply_lr_schedule(opt, args, lambda _s: 0.5, 0)
        want = float(getattr(args, "encoder_lr_mult", 0.5))
        got = float(by["encoder"]["lr"]) / max(float(by["head"]["lr"]), 1e-30)
        got_a = (float(by["box_anchor"]["lr"]) / max(float(by["head"]["lr"]), 1e-30)) if "box_anchor" in by else None     # refcv9 C5 lever 4: read in the SAME probe, before the restore
        for g, pr in zip(opt.param_groups, _probe):          # restore exactly
            g["lr"] = pr["lr"]
            if pr["initial_lr"] is None:
                g.pop("initial_lr", None)
            else:
                g["initial_lr"] = pr["initial_lr"]
        if abs(got - want) > 1e-9:
            bad.append(f"encoder/head lr ratio after one schedule step is {got:.6f}, the "
                       f"recipe is {want} -- the schedule is overwriting the multiplier")
        info["encoder_head_ratio_after_step"] = got
        if got_a is not None or _bc5.pfq_named(args):       # refcv9 C5 lever 4: the anchors' LR x10 after one schedule step (a declared lever with no group is a defect)
            from tanitad.models.slot_query_select import PFQ_ANCHOR_LR_MULT
            if got_a is None or abs(got_a - PFQ_ANCHOR_LR_MULT) > 1e-9:
                bad.append(f"box_anchor/head lr ratio after one schedule step is {got_a}, the recipe is {PFQ_ANCHOR_LR_MULT} -- the anchors' multiplier is absent or overwritten")
            info["box_anchor_head_ratio_after_step"] = got_a
    if bad:
        raise SystemExit("[v3] ⛔ THE OPTIMIZER THAT WILL RUN IS NOT THE RECIPE THE RUN "
                         "CLAIMS:\n  - " + "\n  - ".join(bad))
    return info


def apply_lr_schedule(opt, args, sched, step) -> None:
    """Scale EACH group from its OWN ``initial_lr``. One step's worth of the schedule.

    ⛔⛔ THIS IS A NAMED FUNCTION SO A TEST CAN CALL THE REAL THING.
    MEASURED 2026-09-22: the loop body used to write ``args.lr * sched(step)`` into
    **every** group, overwriting ``build_optimizer``'s encoder group -- correctly built at
    5.0e-05 against the heads' 1.0e-04, ratio 0.5000 -- with the HEAD rate on the first
    step. The ratio read **1.0000 at steps 0/1/1999/2000/15000/29999**, so 21.28 M encoder
    parameters (99.3 % of the trainable weight) trained at the head rate for the whole run
    while ``config.json`` stamped ``encoder_lr_mult: 0.5``. SPEC §2's *"encoder lr x0.5"*
    (DiffusionDrive ``rl_config.py:124-128``) had never been applied by any run.

    ⭐ AND IT IS A FUNCTION FOR A SECOND REASON, WHICH THE MUTATION PROOF FORCED. The
    first guard for this defect ran a TRANSCRIPTION of the loop body in the test file, so
    restoring the defect in the trainer left it GREEN -- the advisory's *"the test STUBS the
    method under test"* shape exactly. A test that imports and calls THIS cannot drift from
    what the trainer runs.

    ⚠️ ``initial_lr`` is latched ONCE, from whatever ``build_optimizer`` decided, so the
    multiplier lives in exactly one place and the schedule is a pure scalar on top of it.
    """
    for g in opt.param_groups:
        if "initial_lr" not in g:
            g["initial_lr"] = float(g.get("lr", args.lr))
        g["lr"] = g["initial_lr"] * sched(step)


class ResumableEpochSampler(torch.utils.data.Sampler):
    """Shuffle like ``shuffle=True`` -- but with a data ORDER a checkpoint can resume.

    ⛔⛔ THE DEFECT, MEASURED 2026-09-23 BY READING THE LOOP. ``train()`` resumes from
    ``<out>/ckpt.pt`` (model, optimiser, step), and its loader was
    ``DataLoader(shuffle=True)``, whose permutation is drawn from the GLOBAL torch RNG at
    ``iter(dl)``. That RNG is re-seeded from ``--seed`` at startup, so a relaunch drew the
    SAME permutation as step 0 and trained its first batches again. A run resumed at
    step k re-trained ``perm[0 : k*B]`` and never reached ``perm[(steps - k)*B : steps*B]``:
    on a one-epoch budget resumed at its midpoint, HALF the corpus is seen twice and the
    other half never -- with a healthy loss curve and nothing in any log.

    ⇒ The permutation of epoch ``e`` is a pure function of ``(seed, e)``, and the position
    inside it is STATE that the checkpoint carries (``ckpt.pt['data_pos']``). A resumed run
    therefore continues the SAME permutation at the SAME batch. ``skip_batches`` applies to
    ONE pass and is then spent, so a later epoch starts at its beginning.

    ⚠️ Scope, stated so nobody over-reads it: this makes the data ORDER exact across a
    resume. Stochastic draws (diffusion noise, dropout, worker-side randomness) are NOT
    replayed bit-exactly -- they need no replay to be unbiased; the order did.
    """

    SCHEME = "resumable-epoch-sampler/1"

    def __init__(self, n: int, seed: int, batch: int):
        self.n, self.seed, self.batch = int(n), int(seed), int(batch)
        self.epoch = 0
        self.skip_batches = 0

    def permutation(self, epoch: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + int(epoch))
        return torch.randperm(self.n, generator=g)

    def __iter__(self):
        p = self.permutation(self.epoch)[self.skip_batches * self.batch:]
        self.skip_batches = 0
        return iter(p.tolist())

    def __len__(self) -> int:
        return self.n - self.skip_batches * self.batch


def next_train_batch(it, dl, sampler, dpos: dict):
    """One training batch, with the data POSITION kept in ``dpos`` -> ``(it, batch)``.

    ⛔ A NAMED FUNCTION SO A TEST CAN CALL THE REAL THING (the ``apply_lr_schedule``
    precedent). ``dpos`` is ``{"epoch": e, "batch": k}`` = the ``k`` batches of epoch ``e``
    consumed so far, which is exactly what ``ckpt.pt['data_pos']`` stores and what a resumed
    ``ResumableEpochSampler`` skips.
    """
    try:
        batch = next(it)
    except StopIteration:
        sampler.epoch += 1
        dpos["epoch"], dpos["batch"] = sampler.epoch, 0
        it = iter(dl)
        batch = next(it)
    dpos["batch"] += 1
    return it, batch


def resume_data_position(state: dict, sampler, n: int, batch: int) -> dict:
    """Restore the sampler from ``ckpt.pt['data_pos']`` -> the resume stamp.

    ⛔ REFUSES a changed ``--batch`` or corpus size: the position is counted in batches
    of the size it was written with, over a permutation of THAT many windows, so either
    change would land the run at a different point of a different permutation while
    ``config.json`` called it a resume. A LEGACY checkpoint (no ``data_pos``) resumes
    with the order restarting at epoch 0 and says so, loudly, in the stamp.
    """
    dp = state.get("data_pos")
    if dp is None:
        print("[v3] ⚠️ RESUMED FROM A LEGACY ckpt.pt (no data_pos): the data order "
              "restarts at epoch 0, batch 0 -- the replay defect "
              "`ResumableEpochSampler` exists to close.", flush=True)
        return {"scheme": ResumableEpochSampler.SCHEME, "resumed_from": None,
                "legacy_checkpoint": True}
    bad = [f"{k} {dp.get(k)!r} -> {v!r}"
           for k, v in (("batch_size", int(batch)), ("n", int(n)),
                        ("seed", int(sampler.seed)),
                        ("scheme", ResumableEpochSampler.SCHEME))
           if dp.get(k) != v]
    if bad:
        raise SystemExit(
            "[v3] ⛔ resume REFUSED: the checkpoint's data position was written for a "
            "different run -- " + "; ".join(bad) + ". Resuming would continue a "
            "different permutation at a different point while calling it a resume. "
            "Start a fresh --out, or restore the original flags.")
    sampler.epoch = int(dp["epoch"])
    sampler.skip_batches = int(dp["batch"])
    print(f"[v3] resumed data order: epoch {sampler.epoch}, "
          f"{sampler.skip_batches} batches in", flush=True)
    return {"scheme": ResumableEpochSampler.SCHEME,
            "resumed_from": {"epoch": sampler.epoch, "batch": sampler.skip_batches},
            "legacy_checkpoint": False}


def build_optimizer(model, args):
    """refcv6 §2 — the optimiser, behind ``--opt``. -> ``torch.optim.Optimizer``.

    ``--opt adam`` (DEFAULT) returns **exactly** ``torch.optim.Adam(
    model.parameters(), lr=args.lr)``: one parameter group, one learning rate,
    no weight decay. That is the line this function replaced, and
    ``tests/test_refcv6_trunk.py::test_default_optimiser_is_bit_identical``
    pins it against a freshly-constructed ``Adam`` group-for-group so the
    refcv6 flags cannot change a banked arm by accident.

    ``--opt dd`` returns DiffusionDrive's optimiser, from the released config
    (``…/ddv2_src/diffusiondrivev2_rl_config.py:119-131``, paper §4.2):

    * ``AdamW`` (``optimizer_type = "AdamW"``, line 122);
    * ``weight_decay = 1e-4`` (line 120) — NOT torch's 1e-2 AdamW default;
    * ``opt_paramwise_cfg`` (lines 125-131) puts the **image encoder** on
      ``lr_mult = cfg_lr_mult = 0.5`` (line 124), i.e. the encoder group runs
      at HALF the head learning rate.

    ⛔ Warm-up + cosine is unchanged and lives in the ``sched`` lambda at the
    call site. It is a MULTIPLIER on each group's own ``lr``, so the 0.5x
    survives the schedule instead of being overwritten by it — which is the
    silent way a paramwise config stops meaning anything.
    """
    if _mof.is_on(args):
        # PI D-R9-MAPHEAD-PRECISION: ONE AdamW group `map_only` = exactly the parameters `apply_freeze` left trainable
        return _mof.build_optimizer(model, args)
    kind = str(getattr(args, "opt", "adam"))
    if kind == "adam":
        return torch.optim.Adam(model.parameters(), lr=args.lr)
    if kind == "dd":
        from tanitad.models.timm_trunk import param_groups_dd
        # ⛔ The prefix is READ OFF THE MODEL, never assumed. `refc_v3`'s
        # wrapper nests the trunk at `core.encoder`; a bare `RefCModel` has it
        # at `encoder`. Guessing wrong does not crash — it puts EVERY tensor in
        # the head group and the 0.5x applies to nothing, which is the DD
        # recipe in name only. `param_groups_dd` raises on an empty encoder
        # group, and this picks the prefix that exists.
        _enc_attr = ("core.encoder" if hasattr(getattr(model, "core", None),
                                               "encoder") else "encoder")
        groups = param_groups_dd(
            model, float(args.lr), encoder_attr=_enc_attr,
            encoder_lr_mult=float(getattr(args, "encoder_lr_mult", 0.5)),
            weight_decay=float(getattr(args, "weight_decay", 1e-4)))
        groups = _bc5.split_anchor_group(model, groups, args, float(args.lr))     # refcv9 C5 lever 4: the global anchors leave `head` for `box_anchor` (LR x10); OFF: unchanged
        if _r9p.joint_on(args):                                                   # refcv9 PR: the head leaves `head` for its own LAST group `r9_prog` (wd 0.1); OFF: unchanged
            groups = _r9p.split_head_group(groups, model)
        opt = torch.optim.AdamW(groups, lr=float(args.lr))
        print(f"[v3] opt=dd AdamW wd={getattr(args, 'weight_decay', 1e-4)} "
              f"encoder_lr={groups[0]['lr']:.3e} ({len(groups[0]['params'])} "
              f"tensors) head_lr={groups[1]['lr']:.3e} "
              f"({len(groups[1]['params'])} tensors)", flush=True)
        return opt
    raise SystemExit(f"[v3] ⛔ --opt {kind!r} not in ('adam', 'dd')")


def _apply_withheld_bank(model, args, eps, device) -> dict:
    """Install ``--withheld-bank`` on the decoder and return its config stamp.

    ``pred``/``random``/``none`` need a v0-CONDITIONED vocabulary (there is
    nothing to roll otherwise) and are refused without one; ``pred`` also
    needs the hierarchy (the goal head is the speed source). ``random`` draws
    from the TRAINING marginal of v0 — every frame's speed over the training
    episodes, sub-sampled to <= 200k values — which is stamped by n / mean /
    std so the control's distribution is on record. The mode itself goes live
    in the train loop (warm-up), never here.
    """
    mode = str(getattr(args, "withheld_bank", "fixed"))
    if getattr(model.core, "_perc_rig", False):      # refcv9 C7: no decoder is built -- only the default `fixed` is meaningful
        if mode != "fixed":
            raise SystemExit("[r9-perc-rig] --withheld-bank %s needs the planner decoder, which the rig does not build" % mode)
        return {"mode": mode, "warmup_steps": 0, "speed_max_ms": float(getattr(args, "withheld_speed_max", 35.0)),
                "random_pool": None, "rig": "r9-perc-rig: no decoder built"}
    dec = model.core.decoder
    stamp = {"mode": mode,
             "warmup_steps": int(getattr(args, "withheld_bank_warmup", 0)),
             "speed_max_ms": float(getattr(args, "withheld_speed_max", 35.0)),
             "random_pool": None}
    if mode != "fixed" and not getattr(dec, "anchor_v0_cond", False):
        raise SystemExit(
            f"[v3] ⛔ --withheld-bank {mode} needs a v0-CONDITIONED vocabulary "
            f"(--anchor-v0-conditioned with a controls-carrying --anchors); a "
            f"fixed-path vocabulary has no per-row roll to redirect.")
    if mode == "pred" and not model.cfg.hier:
        raise SystemExit("[v3] ⛔ --withheld-bank pred needs --arm hier: the "
                         "goal head (g_tac) is the speed source.")
    dec.anchor_withheld_speed_max = float(stamp["speed_max_ms"])
    if mode == "random":
        vals = []
        for ep in eps:
            po = getattr(ep, "poses", None)
            if po is None:
                continue
            vals.append(torch.as_tensor(po)[:, 3].to(torch.float32)
                        .reshape(-1).clone())
        pool = torch.cat(vals) if vals else torch.zeros(0)
        pool = pool[torch.isfinite(pool)].clamp_min(0.0)
        if pool.numel() == 0:
            raise SystemExit("[v3] ⛔ --withheld-bank random: no v0 values in "
                             "the training episodes to draw from")
        if pool.numel() > 200_000:
            g = torch.Generator().manual_seed(int(args.seed))
            pool = pool[torch.randperm(pool.numel(), generator=g)[:200_000]]
        dec.anchor_random_speed_pool = pool.to(device)
        stamp["random_pool"] = {
            "n": int(pool.numel()), "mean_ms": round(float(pool.mean()), 4),
            "std_ms": round(float(pool.std()), 4),
            "p10_p50_p90_ms": [round(float(q), 3) for q in
                               torch.quantile(pool, torch.tensor(
                                   [0.1, 0.5, 0.9]))],
            "source": "poses[:, 3] over every frame of the TRAINING episodes "
                      "(the marginal the withheld row's bank is drawn from; "
                      "independent of the row)"}
    # the decoder starts on the FIXED roll; the train loop flips it at
    # `warmup_steps` and logs `withheld_bank_active`.
    dec.anchor_withheld_bank = "fixed" if stamp["warmup_steps"] > 0 else mode
    print(f"[v3] withheld bank: mode={mode} warmup={stamp['warmup_steps']} "
          f"speed_max={stamp['speed_max_ms']} m/s "
          f"pool={stamp['random_pool']}", flush=True)
    return stamp


def _anchor_stamp(path, anchors, controls=None, units="kappa",
                  art=None) -> dict:
    """Record the anchor vocabulary BY CONTENT, not by the presence of a path.

    A run that was launched without ``--anchors`` silently carries
    ``refc.default_anchors`` (the SYNTHETIC bootstrap set), and that is
    indistinguishable from a data-driven run in every artifact refcv3 left
    behind.  The sha256 of the tensor actually installed in the decoder is what
    settles it, so `source` is derived from the tensor, never from the flag.
    """
    import hashlib
    a = anchors.detach().to("cpu", torch.float32).contiguous()
    h = hashlib.sha256(a.numpy().tobytes()).hexdigest()
    stamp = {"path": str(path) if path else None,
             "shape": list(a.shape),
             "sha256_installed": h,
             "source": "file" if path else "refc.default_anchors (SYNTHETIC)"}
    if controls is not None:
        c = controls.detach().to("cpu", torch.float32).contiguous()
        stamp["controls_shape"] = list(c.shape)
        stamp["controls_sha256_installed"] = hashlib.sha256(
            c.numpy().tobytes()).hexdigest()
        stamp["v0_conditioned"] = True
        stamp["control_units"] = units
        stamp["straight_ahead_control_present"] = bool(
            ((c[:, 0] == 0) & (c[:, 1] == 0)).any())
    else:
        stamp["v0_conditioned"] = False
    # ⭐ where the units CAME FROM, and what the file itself declares. For the
    # live refcv4b file this reads `cli-override-legacy-file` with every
    # declared field None -- the record says the operator supplied the units.
    if art is not None:
        stamp["control_units_source"] = art.control_units_source
        stamp["artifact_schema"] = art.meta.get("schema")
        stamp["artifact_declared"] = dict(art.declared)
        stamp["artifact_provenance"] = art.meta.get("provenance")
    if path:
        try:
            stamp["file_sha256"] = hashlib.sha256(
                open(path, "rb").read()).hexdigest()
        except OSError as e:
            stamp["file_sha256"] = f"unreadable: {e}"
    return stamp


def preflight(args) -> int:
    _check_nav_from_v7_args(args)          # no-op unless --nav-from-v7
    _check_max_speed_args(args)            # no-op unless --max-speed-input
    _check_goal_point_args(args)           # no-op unless --goal-point-*
    check_effective_weights(args)          # a weight whose gate is shut
    art = _read_anchor_artifact(args)      # None without --anchors
    print("[v3-preflight] building both arms + pinning the delta …")
    cfg_h = v3.refc_v3_sized_config(args.size, hier=True)
    cfg_f = v3.refc_v3_sized_config(args.size, hier=False)
    if args.smoke:
        cfg_h, cfg_f = (v3.refc_v3_smoke_config(True),
                        v3.refc_v3_smoke_config(False))
    cfg_h, cfg_f = _pin_trainer_cfg(cfg_h, args), _pin_trainer_cfg(cfg_f, args)
    delta = v3.config_delta(cfg_h, cfg_f)
    if set(delta) != REGISTERED_DELTA_KEYS:
        print(f"[v3-preflight] ⛔ FAIL: config delta {sorted(delta)} != "
              f"registered {sorted(REGISTERED_DELTA_KEYS)} — amend "
              f"PREREG_REFC_V3.md BEFORE launch.")
        return 2
    cfg = cfg_h if args.arm == "hier" else cfg_f
    _check_anchor_artifact_against_cfg(art, cfg, args)
    model = v3.RefCV3Model(cfg)
    # E15 (GP-2): the preflight's synthetic loss step must exercise the
    # SAME terms the run will. Without this the goal-point loss reads
    # `getattr(model, '_w_goal_point', 0.0)` -> 0 and the preflight would
    # pass a term it never ran — a green light for an untested path.
    model._w_goal_point = float(getattr(args, "goal_point_w",
                                        GOAL_POINT_WEIGHT_DEFAULT))
    bd = v3.param_breakdown_v3(model)
    print(f"[v3-preflight] arm={args.arm} params={bd}")
    # ⭐ A GATE ROW CARRIES ITS ARM. `arm=hier` is no longer sufficient to
    # name the arm once the bypass exists, so the preflight prints the bypass
    # state on its own line, in the same breath as the params.
    _bp = bool(getattr(cfg.core, "no_strategic", False))
    print(f"[v3-preflight] strategic_layer="
          f"{'BYPASSED (--no-strategic)' if _bp else 'ACTIVE'} "
          f"| ctx->decoder={'OFF' if _bp else 'ON'} "
          f"| g_str->tactical_FiLM={'OFF' if _bp else 'ON'} "
          f"| route_readout->selection="
          f"{'OFF' if (_bp or not cfg.core.graft_route) else 'ON'} "
          f"| goal_str_loss="
          f"{'NOT APPLIED' if _bp else ('APPLIED' if getattr(args, 'goal_str', False) else 'n/a')} "
          f"| nav->operative=ON(measurement) "
          f"| nav->tactical={'ON(E13)' if cfg.nav_inject else 'OFF'}")
    torch.manual_seed(0)
    h, wpx = cfg.core.encoder.image_hw()
    frames = torch.rand(2, cfg.core.window, cfg.core.encoder.in_channels,
                        h, wpx)
    if cfg.hier:
        rep = v3.freeze_history_report(model, frames,
                                       v0=torch.tensor([3.0, 7.0]))
        print(f"[v3-preflight] freeze-history gate: {rep}")
        if not rep["pass"]:
            print("[v3-preflight] ⛔ FAIL: the C115 gate — the H arm is "
                  "flat-in-disguise; the experiment would be VOID (OUTCOME V).")
            return 3
        model.eval()
        if getattr(cfg, "ego_state_inject", False):
            # ================= REF-C v4 (E11') =================
            # ⭐⭐ THE REFUSED EDGE MOVED, SO THE PREFLIGHT MOVES WITH IT.
            # Under v3 this block pinned `v0 -> goal` as a REFUSED edge. E11'
            # admits it, so the v4 checks are: ego MUST reach the goal path
            # (else the arm is v3 wearing a v4 config, and a null result would
            # be about the wiring), frames MUST still reach the vision-borne
            # nodes, and the E14 base MUST be exactly the extrapolation.
            e_lo = v3.ego_state_at_t0(
                torch.zeros(2, cfg.core.window, 4),
                torch.zeros(2, cfg.core.window, 2))
            e_hi = torch.tensor([[9.0, 2.5, 0.45, 0.05, 1.0],
                                 [4.0, -1.5, -0.20, -0.05, 1.0]])
            with torch.no_grad():
                a = model(frames, v0=torch.tensor([0.0, 0.0]), ego_state=e_lo)
                bq = model(frames, v0=torch.tensor([9.0, 4.0]), ego_state=e_hi)
                c = model(torch.rand_like(frames),
                          v0=torch.tensor([0.0, 0.0]), ego_state=e_lo)
            # (1) ego REACHES the goal path. ⚠️ `z_tac`/`g_str` are
            # zero-init on the ego edge, so at step 0 only the E14 base can
            # carry it - which is exactly what `echo_base` is for. Without
            # `echo_base` this check is deferred to the trained gate, and the
            # preflight SAYS SO rather than passing silently.
            if getattr(cfg, "echo_base", False):
                if torch.equal(a["g_tac"], bq["g_tac"]):
                    print("[v3-preflight] ⛔ FAIL: ego does not move "
                          "g_tac (E11' DEAD - this is v3 wearing a v4 config)")
                    return 4
                want = v3.kinematic_goal_extrapolation(
                    e_hi[:, 0], e_hi[:, 1], e_hi[:, 3], cfg.goal_tau_seconds)
                if not torch.equal(bq["g_tac"], want):
                    print("[v3-preflight] ⛔ FAIL: E14 base is not the "
                          "kinematic extrapolation at init - the residual head "
                          "is not zero-init, so the arm does NOT start at "
                          "ha0_ext and every echo-ratio reading is off-scale")
                    return 4
            else:
                print("[v3-preflight] ⚠ ego->goal is zero-init and "
                      "UNVERIFIABLE at step 0 without --echo-base; the live "
                      "check is `echo_ratio` in the training log")
            # (2) frames STILL move the vision-borne nodes (C109: a probe that
            #     cannot fire proves nothing). ⛔ `g_tac` is deliberately
            #     EXCLUDED under `echo_base`: its residual head is zero-init, so
            #     it is vision-dead AT INIT BY DESIGN. That is the one node whose
            #     liveness the preflight genuinely cannot assert - and weakening
            #     the check to cover it would be exactly the vacuous pass C109
            #     names, so it is deferred to the logged `echo_ratio` instead.
            for k in ("g_str", "z_tac"):
                if torch.equal(a[k], c[k]):
                    print(f"[v3-preflight] ⛔ FAIL: frames do not move {k}"
                          f" - probe UNPOWERED, not clean (C109)")
                    return 4
            # (3) the ego block is WITHHELD honestly: keep=0 zeroes the base.
            e_off = e_hi.clone(); e_off[:, 4] = 0.0
            with torch.no_grad():
                d = model(frames, v0=torch.tensor([9.0, 4.0]),
                          ego_state=e_off)
            if getattr(cfg, "echo_base", False) and                     not torch.equal(d["echo_base"],
                                    torch.zeros_like(d["echo_base"])):
                print("[v3-preflight] ⛔ FAIL: keep=0 did not zero the "
                      "E14 base - a withheld ego block is leaking (X15)")
                return 4
            print("[v3-preflight] E11' OK: ego reaches the goal path, frames "
                  "still move g_str/z_tac, keep=0 withholds cleanly")
        else:
            # ================= REF-C v3 (E11, unchanged) =================
            with torch.no_grad():
                a = model(frames, v0=torch.tensor([0.0, 0.0]))
                bq = model(frames, v0=torch.tensor([9.0, 4.0]))
                c = model(torch.rand_like(frames), v0=torch.tensor([0.0, 0.0]))
            for k in ("g_str", "g_tac", "z_tac"):
                if not torch.equal(a[k], bq[k]):
                    print(f"[v3-preflight] ⛔ FAIL: v0 leaked into {k} "
                          f"(E11)")
                    return 4
                if torch.equal(a[k], c[k]):
                    print(f"[v3-preflight] ⛔ FAIL: frames do not move {k}"
                          f" - probe UNPOWERED, not clean (C109)")
                    return 4
        model.train()
    # one synthetic end-to-end loss step (fail here, not on the pod). The lan
    # LABEL pathway is exercised on the train path, not here — the hier loss
    # skips loss_gstr when `lan` is absent BY DESIGN, and the preflight's job
    # is the shared+goal surfaces.
    eps = _synth_episodes(2, cfg.core, seed=0)
    ds = V3Dataset(eps, window=cfg.core.window, max_horizon=20,
                   channels=cfg.core.encoder.in_channels)
    batch = torch.utils.data.default_collate([ds[0], ds[1]])
    # ⛔ THE PREFLIGHT MUST EXERCISE THE LAUNCH CONFIG, NOT A NEIGHBOUR OF IT.
    # MEASURED 2026-09-02: with --v7-labels the model is built with 8-wide
    # z_tac heads, but the synthetic preflight corpus carries no v7 records, so
    # the loss fell back to kin3 and the vocabulary refusal fired — the gate
    # working correctly on a config nobody would launch. A preflight that can
    # only pass in a shape the real run never takes is not a preflight, so the
    # synthetic batch is given v7-SHAPED labels (one in-band row and one
    # ignored row, which also exercises the -100 path the real corpus produces
    # on ~76 % of windows).
    if getattr(args, "v7_labels", None):
        n_lat, n_lon = len(v7l.HEADS["tac_lat"]), len(v7l.HEADS["tac_lon"])
        batch["lat_v7"] = torch.tensor([0, v7l.IGNORE_ID], dtype=torch.long)
        batch["lon_v7"] = torch.tensor([n_lon - 1, v7l.IGNORE_ID],
                                       dtype=torch.long)
        assert n_lat >= 1 and n_lon >= 1
    # --nav-from-v7: the launch feeds v7.2 tokens, so the preflight batch gets
    # v7-SHAPED nav too (one turn each way, both valid) and the position pin
    # runs HERE — a broken pin must fail the preflight, not the pod launch.
    if getattr(args, "nav_from_v7", False):
        try:
            assert_nav_token_alignment()
        except AssertionError as e:
            print(f"[v3-preflight] ⛔ FAIL: {e}")
            return 7
        batch["nav_cmd"] = torch.tensor(
            [refb.NAV_COMMANDS.index("left"), refb.NAV_COMMANDS.index("right")],
            dtype=torch.long)
        batch["nav_valid"] = torch.tensor([True, True])
    losses = compute_losses_v3(model, batch, "cpu", mode="diffusion")
    bad = [k for k, t in losses.items()
           if torch.is_tensor(t) and not bool(t.isfinite().all())]
    if bad:
        print(f"[v3-preflight] ⛔ FAIL: non-finite losses {bad}")
        return 5
    print(f"[v3-preflight] loss step OK: "
          f"{ {k: round(float(t.detach()), 4) for k, t in losses.items() if torch.is_tensor(t) and t.ndim == 0} }")
    # ⛔ `route` above is the v2.1 NAV-derived CE, NOT the LAN route. It is
    # masked by nav_valid and is bit-identical with and without every LAN flag
    # (MEASURED, D-LAN-PF) — reading it as evidence about LAN is a category
    # error the LAN arm below exists to prevent.
    if bool(getattr(args, "no_strategic", False)):
        # The LAN arm preflight FAILS the run unless `goal_str` is present,
        # finite and NON-ZERO in the loss dict. Under the bypass that term is
        # deliberately absent, so running it would refuse a correctly
        # configured arm. Say WHY, loudly, rather than skipping silently.
        print("[v3-preflight] --no-strategic: LAN arm preflight SKIPPED -- "
              "`goal_str` is deliberately not in the loss (nothing consumes "
              "g_str under the bypass). The LAN label pathway itself is "
              "unchanged.")
    elif (args.goal_str or args.graft_lan) and cfg.hier:
        rc = _lan_arm_preflight(cfg, args)
        if rc:
            return rc
    print("[v3-preflight] ✅ PASS")
    return 0


# ============================================================================
# Train loop
# ============================================================================

# ============================================================================
# SPEC_REFCV6_V2 §6 — the gradient-conflict detector's three seams
# ============================================================================
#: ⭐ The PLANNING side of the cosine, exactly as ``compute_losses_v3`` weights
#: it into the total. ⛔ The TRAJECTORY term alone, per
#: ``PREREG_BEV_CAPACITY_COMPETITION.md`` §4 (``g_traj = dL_traj/dtheta``), not
#: the whole planner objective: the pre-registered quantity is the one that gets
#: measured, and widening it afterwards would be choosing a statistic after
#: seeing a number.
CONFLICT_PLAN_TERMS = (("traj", lambda m: float(getattr(m, "_w_traj", TRAJ_WEIGHT))),)

#: ⭐ The PERCEPTION side: every aux term that reaches the shared trunk, SUMMED,
#: each at the weight it actually enters ``loss`` with. ⛔ Keyed on the loss dict
#: so a term that is absent from THIS run is absent from the cosine rather than
#: contributing a silent zero. ``map`` / ``box3d`` are refcv6 §6's two heads and
#: are listed BEFORE their loss wiring lands, deliberately: the alternative is a
#: detector that silently ignores the head it was built for.
CONFLICT_PERCEPTION_TERMS = (
    ("bev", lambda m: float(getattr(m, "_w_bev_aux", 0.0))),      # WP-D
    # refcv6 SAM3 0.5 m. ⭐ refcv7 A6: `--map-hires on` REQUIRES `--w-map 0` (the 0.5 m
    # head and loss are removed), so this term is 0.0 -- absent -- on every refcv7 arm.
    ("map", lambda m: float(getattr(m, "_w_map", 0.0))),          # refcv6 SAM3
    ("box3d", lambda m: float(getattr(m, "_w_box3d", 0.0))),      # refcv6 boxes
    # ⭐⭐ THE FOURTH GRADIENT (PI RULING 2026-09-17 R3). The ruling states the
    # trunk is now optimised FOUR ways — planner, map head, box head AND the
    # tactical behaviour decoder — and names this detector as the mitigation for
    # the attribution that costs. A detector whose aux sum omits the tactical
    # term cannot perform that mitigation.
    # ⛔ AND THE BLINDNESS PRE-DATES THE RULING. MEASURED 2026-09-17 on a
    # tactical-only backward: the tactical loss reaches the trunk with
    # `grad_abs_sum` 78,146 on the AGENT-ONLY arm (agent slots are decoded from
    # the trunk's own feature map), so this gradient has been arriving —
    # unmeasured — for as long as the term has existed. R3 is what makes it
    # load-bearing, not what creates it.
    # ⚠️ CONSEQUENCE, STATED RATHER THAN DISCOVERED: on an arm carrying BOTH a
    # perception weight and `--w-tac-v6`, the aux side of every `cd_*` row now
    # includes the tactical term, so those numbers are NOT comparable with a
    # pre-2026-09-17 run's. Nothing banked is known to be affected — no arm
    # could run `--tac-decoder-d-bev > 0` before tonight — but a reader
    # comparing across that date must know.
    ("tac_v6", lambda m: float(getattr(m, "_w_tac_v6", 0.0))),    # refcv6 §4
    # ⭐ refcv7: both new objectives reach the shared trunk (the scorer by
    # design — DrivoR lets its gradient reach the encoder), so the detector
    # must see them or R3's mitigation silently stops covering the trunk.
    ("r7_wta", lambda m: float(getattr(m, "_w_r7_wta", 0.0))),    # refcv7 D1
    ("r7_scorer", lambda m: float(getattr(m, "_w_r7_scorer", 0.0))),  # D2
    # ⭐ refcv7 NEW-2: the 10 cm map reaches the trunk through the stride-8 tap
    # (stem..layer2) and, under A6, shapes the shared 0.25 m encoder every BEV
    # consumer reads, so R3's mitigation must see it. ⚠️ On a map-hires arm the aux
    # side of every `cd_*` row includes it -- not comparable with refcv6's.
    ("map_hires", lambda m: float(getattr(m, "_w_map_hires", 0.0))),
    # ⭐⭐ refcv8 WP-B (2026-10-04): THE AGENT HEAD. MEASURED by WP-D's P-GRAD on refcv7-50,400: the agent loss
    # pays for 50.1 % of the whole-trunk update -- the single largest driver -- and this table did not list it, so
    # the in-run detector was blind to the term that moves the trunk most. It sits on the AUX side: the PLAN side
    # is the pre-registered trajectory term alone (PREREG_BEV_CAPACITY_COMPETITION sec. 4) and is not widened.
    # ⛔ CONSEQUENCE, STATED: on an arm with `--w-agent > 0` the aux side of every `cd_*` row now includes the
    # agent term, so those rows are NOT comparable with a pre-2026-10-04 run's; and a refcv6+ arm whose ONLY live
    # aux is the agent head now has the detector ON under `auto` (it had no second gradient before).
    ("agent", lambda m: float(getattr(m, "_w_agent", 0.0))),
)


def _conflict_override(args):
    """``--conflict-detector auto|on|off`` -> ``None`` / ``True`` / ``False``."""
    v = str(getattr(args, "conflict_detector", "auto") or "auto").lower()
    return None if v == "auto" else (v == "on")


def _conflict_aux_weights(model) -> dict:
    """-> ``{loss key: weight}`` for every perception term with a LIVE weight.

    ⛔ A weight of 0.0 is not a perception term: it reaches the trunk with a zero
    gradient, and a cosine against the zero vector is the degenerate NaN, not a
    measurement. Empty means "this arm has no second gradient", and
    :func:`grad_conflict.enabled_for_arm` then keeps the detector off rather than
    logging NaN for the whole run.
    """
    return {k: w for k, wf in CONFLICT_PERCEPTION_TERMS
            for w in (wf(model),) if w > 0.0}


def _conflict_terms(model, losses):
    """-> ``(L_traj, L_aux_summed)`` as WEIGHTED tensors, or ``(None, None)``.

    The weights are the ones the term enters ``loss`` with, so the cosine is
    between the gradients that actually arrive at the trunk -- not between two
    unweighted losses whose real influence differs by orders of magnitude.
    ``(None, None)`` when this batch carried no supervised aux (an all-NO_LABEL
    batch), which is a genuine absence and is logged as a missing row rather
    than as a zero.
    """
    plan = None
    for key, wf in CONFLICT_PLAN_TERMS:
        t = losses.get(key)
        if t is None or not torch.is_tensor(t):
            continue
        term = float(wf(model)) * t
        plan = term if plan is None else plan + term
    aux = None
    for key, w in _conflict_aux_weights(model).items():
        t = losses.get(key)
        if t is None or not torch.is_tensor(t) or not t.requires_grad:
            continue
        term = w * t
        aux = term if aux is None else aux + term
    if plan is None or aux is None or not plan.requires_grad:
        return (None, None)
    return (plan, aux)


#: SPEC_REFCV7 §7 (A2): `--nav-compliance-tau-rad` must EQUAL the banked τ at this tolerance --
#: the one `declared_vs_built.check_refcv7_required(tau_file=)` compares at.
NAVC_TAU_FILE_TOL = 1e-12


def _verify_navc_tau_file(args) -> dict | None:
    """-> ``{path, sha256, tau}`` for ``--nav-compliance-tau-file``, or ``None`` without it.

    ⛔ SPEC_REFCV7 §7 (A2, the PI's E1 ruling): the τ of `--graft-nav-compliance` is the BANKED
    derivation on the TRAIN split (…/2026-09-26-declared-vs-built/raw/nav_compliance_tau_train.json)
    and "its sha256 is recorded in config.json". REFUSES a missing or unreadable file, a τ that is
    not a positive finite number, and a `--nav-compliance-tau-rad` that differs from the file's τ
    by more than NAVC_TAU_FILE_TOL. Called by `train()` only: `_pin_trainer_cfg` never OPENS the
    file, because an eval rebuild re-runs the pin from the recorded argv on boxes where the file
    does not exist (`taniteval/tools/refcv3_arm.rebuild_config`) and must build the same model.
    """
    import hashlib
    p = getattr(args, "nav_compliance_tau_file", None)
    if not p:
        return None
    path = Path(p)
    if not path.is_file():
        raise SystemExit(
            f"[v3] ⛔ --nav-compliance-tau-file {p}: no such file. The tolerance must come from "
            f"the banked TRAIN-split derivation, or 'compliant' has no evidence behind it.")
    raw = path.read_bytes()
    try:
        tau = float(json.loads(raw.decode("utf-8"))["tau"])
    except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
        raise SystemExit(
            f"[v3] ⛔ --nav-compliance-tau-file {p}: not a tau file ({type(exc).__name__}: "
            f"{exc}); expected JSON with a numeric `tau` in rad.") from None
    if not (math.isfinite(tau) and tau > 0.0):
        raise SystemExit(f"[v3] ⛔ --nav-compliance-tau-file {p}: tau = {tau!r} is not a "
                         f"positive finite tolerance.")
    given = float(getattr(args, "nav_compliance_tau_rad", 0.0) or 0.0)
    if abs(given - tau) > NAVC_TAU_FILE_TOL:
        raise SystemExit(
            f"[v3] ⛔ --nav-compliance-tau-rad {given!r} differs from the banked tau {tau!r} in "
            f"{p} by {abs(given - tau):.3g} rad (> {NAVC_TAU_FILE_TOL:g}). Pass the file's value "
            f"exactly: the launch gate compares at the same tolerance.")
    return {"path": str(p), "sha256": hashlib.sha256(raw).hexdigest(), "tau": tau}


def _step_log_line(arm: str, step: int, row: dict, rig: bool) -> str:
    """The stdout line of one regular log row. refcv9 C7 (A3): the perception-only rig has NO trajectory term, so its row
    carries no `traj` key; the default arm's line is the tip's, character for character (MEASURED on the dev-box
    rig probe: reading `row['traj']` on the rig's first log row is a KeyError, raised AFTER the D3 check passes)."""
    if rig:
        return f"[v3:{arm}] step {step} loss {row['loss']:.4f} (perception-only rig: no traj term)"
    return (f"[v3:{arm}] step {step} "
            f"loss {row['loss']:.4f} traj {row['traj']:.4f}")


def _logged_after(step: int, log_every: int, steps: int) -> bool:
    """True when the step ABOUT TO RUN (the PRE-increment ``step``) is one the loop writes to
    metrics.jsonl. The loop logs AFTER ``step += 1``, on ``step % log_every == 0 or
    step == steps``, so a row FILLED before the increment has to test ``step + 1``.

    ⛔⛔ D3 (2026-09-26, MEASURED by the map-signal audit): the per-head gradient-reach row was
    filled on ``step % log_every == 0`` -- the pre-increment step -- and written after the
    increment, so fill and write never met: **0 `ga_*` keys in refcv6-r101-s0's 4,621 metrics
    rows** (only a run's FINAL row, via the ``steps`` clause, could ever carry one). Every
    instrument that fills a row before the increment uses THIS one rule, so there is a single
    definition of "this step is logged" (pinned: tests/test_grad_reach_logged.py).
    """
    n = int(step) + 1
    return n % max(1, int(log_every)) == 0 or n >= int(steps)


def _grad_reach_declared(model) -> bool:
    """Whether the run REPORTS per-head gradient reach (``ga_*``): a perception branch or the
    refcv6 tactical decoder is built (PI RULING 2026-09-17 R3), or refcv7's 10 cm map branch
    (NEW-2: its own ``ga_mh_*`` parts -- G-LIVE's "the new decoder gets a non-zero gradient").
    ONE definition, used by the loop AND by the config.json declaration, so the two cannot
    drift apart."""
    return (getattr(model, "_perception", None) is not None
            or getattr(model, "tac_decoder_v6", None) is not None
            or getattr(model, "_map_hires", None) is not None)


def _grad_reach_declaration(model, args) -> dict:
    """⛔ D3: what the run DECLARES it will log, written into config.json BEFORE step 1, so its
    metrics can be held against it (`declared_vs_built.check_logged_rows`; the loop runs that
    check itself on its FIRST log row and refuses). The key set is read off the BUILT model --
    the parts `grad_reach_report` names -- never written down here."""
    on = _grad_reach_declared(model)
    keys = sorted(k for part in (_perc.grad_reach_report(model) if on else {})
                  for k in (f"ga_{part}", f"ga_{part}_n"))
    # ⭐ refcv7 NEW-2: the 10 cm branch's parts, which the loop writes as `ga_mh_<part>`, are
    # DECLARED too, so the first-row check holds them: `check_logged_rows` looks only for
    # declared keys, and an undeclared dead 10 cm reach row would pass it.
    mh_on = bool(on) and getattr(model, "_map_hires", None) is not None
    if mh_on:
        keys = sorted(keys + [k for part in _mhr.grad_reach_report_hires(model)
                              for k in (f"ga_mh_{part}", f"ga_mh_{part}_n")])
    return {"declared": bool(on), "keys": keys,
            "cadence": "every metrics row: step % log_every == 0 or step == steps",
            "log_every": int(args.log_every),
            "source": ("refcv6_perception_branch.grad_reach_report"
                       + (" + map_head_hires.grad_reach_report_hires" if mh_on else "")
                       + ", read off the BUILT model")}


def _grad_probe_row(model, names, log_every_hit: bool = True) -> dict:
    """Per-module ``sum(|grad|)``, read BEFORE ``clip_grad_norm_`` rescales it.

    D-TACGOAL-2 / PI queue item 10. `tac_goal_tok_head` was 11,286 params at
    ``grad_abs_sum`` EXACTLY 0.00000 for all 40,284 steps of refcv5-v2 because
    ``--w-tac-goal`` defaults to 0.0 and was never passed. "Rollable and trained
    are different claims." The only way to answer *at what weight does this head
    learn* is to read the gradient the head actually receives, per step, per
    weight -- so this probe exists, and it is OFF unless asked for.

    MEASURED BEFORE CLIPPING ON PURPOSE. ``clip_grad_norm_`` rescales every grad
    by a GLOBAL factor, so a post-clip reading confounds "this head's own
    gradient" with "how big everything else's gradient was this step".

    THE RETURNED VALUES ARE NOT ROUNDED. The caller's log row rounds to 5 dp; a
    genuinely non-zero grad at a small weight (1e-8) would round to 0.0 and
    manufacture exactly the defect this probe was built to detect. The caller
    therefore merges this dict AFTER its own rounding comprehension.

    ``found`` is emitted per module so a typo'd module name reads as
    ``gp_<name>_found = 0.0`` rather than as a silent absence -- an unreadable
    module and a module with no gradient must never look the same.
    """
    out = {}
    if not names or not log_every_hit:
        # The OFF guarantee belongs to the HELPER, not only to its call site: a
        # run that names no module computes nothing and emits no key, so its
        # metrics.jsonl schema is identical to the pre-probe trainer's.
        return out
    for nm in names:
        try:
            mod = model.get_submodule(nm)
        except (AttributeError, TypeError):
            mod = None
        if mod is None:
            out["gp_%s_found" % nm] = 0.0
            continue
        n_t = n_none = n_p = 0
        g_sum = 0.0
        for p in mod.parameters(recurse=True):
            n_t += 1
            n_p += int(p.numel())
            if p.grad is None:
                n_none += 1
            else:
                g_sum += float(p.grad.detach().abs().sum().item())
        out["gp_%s_found" % nm] = 1.0
        out["gp_%s_grad_abs_sum" % nm] = g_sum
        out["gp_%s_n_grad_none" % nm] = float(n_none)
        out["gp_%s_n_tensors" % nm] = float(n_t)
        out["gp_%s_n_params" % nm] = float(n_p)
    if torch.cuda.is_available():
        # On Thor `mem_get_info`, `free`/`tegrastats` and `VmRSS` all lie, in
        # BOTH directions (3.4 GB "free" against 60 GB allocated and written).
        # Only the in-process allocator counter is admissible there.
        out["gp_cuda_max_mem_gb"] = (
            float(torch.cuda.max_memory_allocated()) / (1024.0 ** 3))
    return out


def train(args) -> dict:
    # --nav-from-v7 (E-ARCH-NAVSRC-1): refuse a mis-specified switch BEFORE any
    # data or GPU work; a no-op with the flag off.
    _check_nav_from_v7_args(args)
    _check_max_speed_args(args)            # E16; no-op with the flag off
    _check_goal_point_args(args)           # E15 (GP-2); no-op with the flags off
    _lrs.check_args(args)                  # refcv9 C6: the schedule / branch / save-at refusals (defaults: nothing)
    _wsd_src = _lrs.branch_preflight(args, build_parser(), _fam1.branch_exempt(args) | _r9p.branch_exempt(args))   # refcv9 C6: the branch's argv against its source run's (no flag: None); FAM-1: + the ACTIVE lever's own keys
    # ⛔ NOT REDUNDANT WITH THE `preflight` CALL. `main` runs `preflight`
    # ONLY under `--preflight` and otherwise calls `train` directly, so a
    # guard wired into `preflight` alone covers one launch path of two.
    check_effective_weights(args)
    nav_on = bool(getattr(args, "nav_from_v7", False))
    # ⭐ THE ANCHOR ARTIFACT IS READ FIRST: a units-less legacy file is refused
    # before any data or GPU work, the resolved units and the file's own
    # derivation constants reach `_pin_trainer_cfg` below, and the decoder is
    # BUILT under the constants the file was rolled with.
    art = _read_anchor_artifact(args)
    # MEASURED on the A40 pod 2026-09-02: the FIRST real launch died within
    # seconds -- `DataLoader worker killed by signal: Bus error ... out of
    # shared memory`. B1 payloads are ~34 MB/clip and torch's DEFAULT tensor
    # sharing passes them through /dev/shm, which is 24 GB in this container;
    # 4 workers x an LRU of decoded clips exhausts it almost immediately.
    # `file_system` sharing moves those handles off /dev/shm at no cost here
    # (the payloads are already files on disk) -- the same fix the throughput
    # sweep needed. MUST be set before any worker forks, hence the very top.
    if getattr(args, "workers", 0) > 0:
        import torch.multiprocessing as _tmp
        _tmp.set_sharing_strategy("file_system")
        print(f"[v3] tensor sharing = file_system (workers={args.workers}; "
              f"/dev/shm 24 GB vs ~34 MB/clip payloads)", flush=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else args.device
    torch.manual_seed(args.seed)
    # ⭐ SPEED (2026-09-23): opt-in cuDNN autotuning; config.json records the setting as read back.
    if bool(getattr(args, "cudnn_benchmark", False)):
        torch.backends.cudnn.benchmark = True
    cfg = _pin_trainer_cfg(
        v3.refc_v3_smoke_config(args.arm == "hier") if args.smoke else
        v3.refc_v3_sized_config(args.size, hier=args.arm == "hier"), args)
    # ⛔ SPEC_REFCV7 §7 (A2): the banked τ file, held against the float BEFORE anything is built
    _navc_tau_stamp = _verify_navc_tau_file(args)
    if _navc_tau_stamp is not None:
        cfg.nav_compliance_tau_sha256 = _navc_tau_stamp["sha256"]
    # ⛔ The delta is derived AT THE SAME SIZE both arms run at. Deriving it at a
    # different rung would compare a config pair neither arm uses. The pair is
    # pinned through the same helper as the built arm, so the recorded delta is
    # the delta of the configs that actually train.
    delta = v3.config_delta(
        _pin_trainer_cfg(v3.refc_v3_sized_config(args.size, hier=True), args),
        _pin_trainer_cfg(v3.refc_v3_sized_config(args.size, hier=False), args))
    if set(delta) != REGISTERED_DELTA_KEYS:
        raise SystemExit(f"[v3] ⛔ config delta {sorted(delta)} != registered "
                         f"{sorted(REGISTERED_DELTA_KEYS)} — amend the prereg "
                         f"first (C122).")
    _check_anchor_artifact_against_cfg(art, cfg, args)
    if args.graft_lan or args.goal_str:
        cfg.core.lan = refc.LanConfig(k=len(args.lan_arclengths))

    _r9rig_on = bool(getattr(args, "r9_perc_rig", False))      # refcv9 C7: the E1 perception-only rig (OFF: nothing)
    if _r9rig_on:
        _r9rig = _r9rig_mod
        _r9rig.pin_args(args)
    model = (v3.RefCV3Model(cfg, perc_rig=True) if _r9rig_on else v3.RefCV3Model(cfg)).to(device)
    # refcv5: the two loss weights travel ON the model, because
    # `compute_losses_v3(model, batch, device, ...)` has no `args`. PLAIN
    # attributes, never buffers -- they must not enter state_dict and change
    # checkpoint compatibility (the `_seam_conf` discipline).
    model._w_agent = float(getattr(args, "w_agent", AGENT_WEIGHT_DEFAULT))
    model._w_bev_aux = float(getattr(args, "w_bev_aux", 0.0))   # WP-D
    model._bev_shuffle = bool(getattr(args, "bev_aux_shuffle", False))
    # ---- refcv6 §2/§6: THE PERCEPTION BRANCH -------------------------- #
    # ⛔ BUILT ONLY BEHIND A POSITIVE WEIGHT, and BEFORE `build_optimizer`,
    # which is the whole reason it is here and not later: `torch.optim.Adam(
    # model.parameters(), ...)` enumerates once. A branch attached after that
    # line would be a head with parameters, gradients, and NO OPTIMIZER STATE
    # -- it would never move, and every metric would read as "the perception
    # heads do not help".
    # ⭐ At weight 0.0 NOTHING happens here: no submodule, so `model.parameters()`
    # is the same list, `state_dict()` the same keys, and the RNG draw order
    # unchanged. That is the bit-identity condition, met by construction.
    # ⭐ H-BOXCLS-1: the class weight is LOADED from a banked artifact and attached to the
    # model, so the loss sites read it without threading it through every call signature.
    # ⛔ `off` attaches None, which is BIT-IDENTICAL to every arm trained before this flag.
    model._cls_class_weight, model._cls_class_weight_stamp = None, None
    _cwmode = str(getattr(args, "agent_cls_weight", "off"))
    if _cwmode != "off":
        _cwname, _cwline = CLS_WEIGHT_CHOICES[_cwmode]
        # ⛔ ONE SPELLING of the expectation. Two call sites deriving it separately
        # is how the stamp and the tensor end up describing different arms.
        _cwline, _cwpop, _cwsrc = _cls_weight_expectation(args, _cwline)
        _cw, _cws = _agent_slots.load_cls_class_weight(
            _cwname, expect_corpus_line=_cwline, target_population=_cwpop)
        model._cls_class_weight = _cw.to(device)
        model._cls_class_weight_stamp = _cws
        print("[v3] agent cls weight: %s on corpus line %s, population %s (%s) "
              "(%d classes, imbalance %s:1, digest %s)"
              % (_cwmode, _cws["corpus_line"], _cws["target_population"], _cwsrc,
                 len(_cws["weights"]), _cws["imbalance_majority_to_rarest"],
                 _cws["digest"]), flush=True)
    model._w_map = float(getattr(args, "w_map", 0.0) or 0.0)
    model._w_box3d = float(getattr(args, "w_box3d", 0.0) or 0.0)
    # ⛔ The two perception loss knobs travel ON THE MODEL, like the weights above:
    # `compute_losses_v3` has no `args`. MEASURED 2026-09-23 by the first real step at
    # 416x1024 -- it read `getattr(args, ...)` there and died with NameError, which no test
    # reached because the fake perception branch has no lift (so `map_valid` was None and
    # the expression short-circuited before touching `args`).
    model._map_lift_valid_mask = bool(getattr(args, "map_lift_valid_mask", True))
    model._box3d_visible_filter = bool(getattr(args, "box3d_visible_filter", True))
    # ⭐⭐ refcv7 A9 R3: VIS-1 travels ON THE MODEL for the same reason -- the loss-time
    # batch block (`_vis1_batch_block`) has no `args`. G-DVB reads it back.
    model._vis1 = bool(getattr(args, "slot_vis1", False))
    # refcv8 WP-C I2 (OPT-IN): the box3d EVAL packs also carry pair_zh_range / pair_h_err (refcv7_loader mirrors this)
    model._det_zh_range = bool(getattr(args, "det_zh_trust", None))
    # ---- refcv7 NEW-2 + A6/A7 (SPEC_REFCV7 §6.2, §11, §12): THE MAP AT 10 cm -- #
    # ⛔ BUILT FIRST -- before the perception branch, because under A6 that branch's
    # planner pool reads THIS branch's 0.25 m encoder (its width and grid are read off
    # the built branch) -- and before `build_optimizer`. ONLY behind `--map-hires on`:
    # off => no tap, no module, no parameter, no state_dict key, no RNG draw -- the
    # tip's model, whose perception branch below is then built exactly as before.
    model._w_map_hires = 0.0
    model._map_hires = None
    model._lift_bank_hires = None
    model._map_hires_class_weight = None
    model._map_hires_class_weight_stamp = None
    model._map_hires_class_thresholds = None             # refcv7 diagnostics F1/F2: None = off
    model._map_hires_class_thresholds_stamp = None
    map_hires_stamp = None
    if _map_hires_on(args):
        _hext = _mhr.declared_extent(args)
        _s8 = model.core.encoder.enable_s8_tap()
        # the weights FIRST: their sha256 is a DECLARED field of the branch config
        # (G-HYG), which G-DVB reads back off the built branch. ⛔ Counted at THIS
        # extent (class frequencies change with range): another extent is refused.
        _hcw, _hcws = _mhr.load_class_weights(args.map_hires_class_weights,
                                              extent=_hext)
        # ⭐ refcv7 diagnostics F1/F2: the per-class thresholds (OPT-IN), BOUND to these weights
        # (p_hat = softmax(z - log w): thresholds fitted under other weights mean nothing).
        _hct, _hcts = _map_hires_class_thresholds(args, _hcw)
        _hcfg = _mhr.MapHiresConfig(
            w_map_hires=float(args.w_map_hires),
            x_max_m=float(_hext.x_max_m), y_half_m=float(_hext.y_half_m),
            grad_ckpt=bool(_mhr.declared_grad_ckpt(args)),
            near_lift_x_m=float(_mhr.declared_near_lift_m(args)),
            near_refine_blocks=int(_mhr.declared_near_refine_blocks(args)),
            class_weights_sha256=str(_hcws["sha256"]),
            decision_rule=str(getattr(args, "map_hires_decision_rule",
                                      _mhr.DECISION_RULES[0])),
            own_enc_lift64=bool(_moe64.is_on(args)),         # refcv9 E1-M3N20L64: False (the default) builds nothing new
            fpn=bool(_f1.fpn_on(args)),                      # refcv9 F1: False (the default) builds nothing new
            pv_aux=bool(_f1.pv_on(args)),                    # refcv9 F1: False (the default) builds nothing new
            banded=bool(_mbf.is_on(args)),                   # refcv9 C1: False (the default) builds nothing new
            banded_near_m=float(_mbf.near_m(args)),          # E1-NEAR20: unset = 10 m, the tip's near band (argparse -> here -> the built head)
            own_enc=bool(_moe.is_on(args)))                  # refcv9 C2: False (the default) builds nothing new
        model._map_hires = _mhr.build_map_hires_branch(model, _hcfg).to(device)
        model._w_map_hires = float(args.w_map_hires)
        _mgs.attach(model, args)                             # --map-hires-trunk-grad-scale < 1: the scale the banded head's forward reads (1.0: nothing set)
        if _mbf.is_on(args):                                 # refcv9 C1: absent (no attribute) for a default run
            setattr(model, _mbf.MODEL_ATTR, True)
        _f1.attach(model, args)                              # refcv9 F1: the weight the aux loss reads (no attribute for a default run)
        model._map_hires_class_weight = _hcw.to(device)
        model._map_hires_class_weight_stamp = _hcws
        model._map_hires_class_thresholds = None if _hct is None else _hct.to(device)
        model._map_hires_class_thresholds_stamp = _hcts
        _hpe, _htable = _read_rig_extrinsics(
            str(getattr(args, "agent_rig_extrinsics", "")))
        if _htable is None:
            raise SystemExit(
                "[v3] ⛔ --map-hires on needs a PER-CLIP extrinsics table (clip_id -> "
                "pose); this file carries a single camera. One mount pose for the "
                "whole corpus biases every cell the 0.25 m lift fills -- and, under "
                "A6, every BEV consumer's input.")
        model._lift_bank_hires = _mhr.HiresLiftGeometryBank(
            _htable, frame=_perc.frame_for_model(model), cfg=_hcfg,
            equalize_bottom_rows=int(getattr(args, "equalize_bottom_rows", 0) or 0))
        map_hires_stamp = {
            **_hcfg.as_dict(),
            # ⛔ SPEC_REFCV7 A3 + A6: the map is predicted, supervised, evaluated and
            # reported at 10 cm, and nothing at 0.5 m is supervised as a map.
            "the_map": "map_hires (10 cm, metrics keys map_hires_*); refcv7 A6 "
                       "removed the stride-16 lift and the 0.5 m map head and loss",
            "extent": _hext.as_dict(),
            "bev_source": str(getattr(args, "bev_source", _perc.BEV_SOURCES[0])),
            "planner_crop_m": [float(v) for v in (
                getattr(args, "bev_planner_crop_m", None)
                or _mhr.PLANNER_CROP_DEFAULT)],
            "trunk_tap": _s8,
            "branch_params": model._map_hires.param_breakdown(),
            "class_weights": _hcws,
            "lift_valid_mask": bool(model._map_lift_valid_mask),
            "lift_bank_n_clips": len(model._lift_bank_hires),
            "target": ("SAM3 fine_codes @ 0.1 m over the declared extent "
                       "(tanitad.sam3_map_gt/2 on 60 m x +-16 m only; "
                       "tanitad.sam3_map_gt/3 with anchored coordinates otherwise)"),
            "fine_spec": dict(_hext.fine_spec),
            "loss": "hard-label CE, 8 classes, ignore_index 255, class-weighted",
        }
        if _mfp.is_on(args):                 # refcv9 --w-map-fp: absent (no attribute, no key) for a default run
            setattr(model, _mfp.MODEL_ATTR, _mfp.weight(args))
            map_hires_stamp["map_fp"] = _mfp.stamp(args, float(_hext.x_max_m), float(_hext.y_half_m),
                                                   tuple(_hcfg.out_hw))
            print("[v3] refcv9 map precision: --w-map-fp %g on corridor rows %s cols %s (%d cells)" % (
                _mfp.weight(args), map_hires_stamp["map_fp"]["corridor_rows"],
                map_hires_stamp["map_fp"]["corridor_cols"], map_hires_stamp["map_fp"]["n_corridor_cells"]), flush=True)
        if _mbf.is_on(args):                  # refcv9 C1: absent for a default run (config.json unchanged)
            map_hires_stamp["banded"] = _mbf.stamp(model._map_hires)
            map_hires_stamp["loss"] = "refcv9 banded R7 loss (map_banded.banded_map_loss); the 8-way CE is NOT computed"
            print("[v3] refcv9 C1 banded map head: %s, %d cells, params %s" % (
                [(g["name"], g["shape"]) for g in map_hires_stamp["banded"]["bands"]],
                map_hires_stamp["banded"]["n_cells"], model._map_hires.param_breakdown()), flush=True)
        if _moe.is_on(args):                  # refcv9 C2: absent for a default run (config.json unchanged)
            map_hires_stamp["own_enc"] = _moe.stamp(model._map_hires)
            print("[v3] refcv9 C2 map own encoder: lift %d -> %d channels, map_encoder params %d" % (
                map_hires_stamp["own_enc"]["lift_width_before"], map_hires_stamp["own_enc"]["lift_width"],
                map_hires_stamp["own_enc"]["map_encoder_params"]), flush=True)
        if _f1.fpn_on(args):                  # refcv9 F1: absent for a default run (config.json unchanged)
            map_hires_stamp["f1"] = _f1.stamp(model._map_hires)
            print("[v3] refcv9 F1 map FPN tap (zero-init): fpn params %d, pv_aux params %s, w_pv_aux %g" % (
                map_hires_stamp["f1"]["fpn"]["params"], map_hires_stamp["f1"].get("pv_aux", {}).get("params"), _f1.weight(args)), flush=True)
        if _moe64.is_on(args):                # refcv9 E1-M3N20L64: absent for a default run (config.json unchanged)
            map_hires_stamp["own_enc_lift64"] = _moe64.stamp(model._map_hires)
            print("[v3] refcv9 E1-M3N20L64 map own encoder (unwidened lift %d): map_encoder params %d" % (
                map_hires_stamp["own_enc_lift64"]["lift_width"], map_hires_stamp["own_enc_lift64"]["map_encoder_params"]), flush=True)
        if _hcts is not None:                 # absent (not null) for a default run: config.json unchanged
            map_hires_stamp["class_thresholds"] = {
                k: _hcts[k] for k in ("path", "sha256", "schema", "tau_phat_logit", "provenance")}
            map_hires_stamp["monitor_tolerance_cells"] = int(_mhr.MONITOR_TOL_CELLS)
            print("[v3] refcv7 map-hires class thresholds: rule %s, file sha256 %s, tolerance %d cells"
                  % (str(_hcfg.decision_rule), _hcts["sha256"][:12], int(_mhr.MONITOR_TOL_CELLS)),
                  flush=True)
        print("[v3] refcv7 map-hires: w=%.4g, extent %g m x +-%g m -> %s at 0.1 m, "
              "grad_ckpt %s, near-lift %g m, near-refine %d, tap %s, params %s, class "
              "weights sha256 %s"
              % (model._w_map_hires, _hext.x_max_m, _hext.y_half_m,
                 list(_hcfg.out_hw), _hcfg.grad_ckpt, float(_hcfg.near_lift_x_m),
                 int(_hcfg.near_refine_blocks), _s8,
                 model._map_hires.param_breakdown(), _hcws["sha256"][:12]), flush=True)
    _bw.attach(model, args)                                  # refcv9 T1: the zero-init fuse on model._map_hires + the hook on its lift (OFF: nothing)
    _r9ph.attach(model, args)                                # refcv9 C10: model._r9_photometric (the seed + the step the loop sets); no parameter, no state_dict key (OFF: nothing)
    model._perception = None
    model._lift_bank = None
    perception_stamp = None
    # ⭐ refcv7 A6: under `map_hires_pool` the branch is the CONSUMER side only (the
    # planner pool, the BEV tokens, the box head); `_pin_map_hires` has guaranteed a
    # consumer exists, so it never trains on nothing.
    _bev_src = str(getattr(args, "bev_source", _perc.BEV_SOURCES[0])
                   or _perc.BEV_SOURCES[0])
    if model._w_map > 0.0 or model._w_box3d > 0.0 or _bev_src == "map_hires_pool":
        _pcfg = _perc.PerceptionBranchConfig(
            w_map=model._w_map, w_box3d=model._w_box3d, bev_source=_bev_src,
            planner_crop_m=tuple(float(v) for v in (
                getattr(args, "bev_planner_crop_m", None)
                or _mhr.PLANNER_CROP_DEFAULT)))
        # ⭐⭐ refcv7 A9: the box head's four refinement fields, from the SAME mapping the
        # agent head uses (`_slot_refine_kwargs`) -- a declared frozen-dataclass replace.
        _pcfg = _dc.replace(_pcfg, **_slot_refine_kwargs(args),
                            query_select=str(getattr(args, "slot_query_select", "learned") or "learned"))
        model._perception = _perc.build_perception_branch(model, _pcfg).to(device)
        _bbf.attach(model, args)                             # refcv9 B3: the decoder's B3 state + the loss attributes (OFF: nothing)
        _pwf.attach(model, args)                             # refcv9 C8: W-MAP-2 projection / W-BOX tokens + gates (OFF: nothing)
        _bda.attach(model, args)                             # refcv9 C3: the training-only depth head on model._perception + model._w_box_depth (OFF: nothing)
        _p3f.attach(model, args)                             # refcv9 C4: the training-only B2 head (or the B2c BEV head) on model._perception + its weight attribute (OFF: nothing)
        _r10b.attach(model, args)                           # refcv10 R10-BEV: the training-only BEV semantic head on model._perception + model._w_r10_bev_sem; BEFORE the optimiser (its parameters must be in it) (OFF: nothing)
        _r10w.attach(model, args)                           # refcv10 P1 R10-WPS: the training-only heads on model._perception (one per `bev_wp` sampler layer), the tap on every sampler, model._w_r10_wps; BEFORE the optimiser (OFF: nothing)
        if _bc5.s8_named(args):                              # refcv9 C5 lever 3: the horizon row is read off the rig camera bank (built again below, M18); OFF: nothing
            model._rig_camera, _ = _build_rig_camera(cfg, args)
        _bc5.attach(model, args)                             # refcv9 C5-REST: the box3d decoder deepened to --r9-box-layers N, D2 cap re-checked (OFF: nothing)
        _pframe = _perc.frame_for_model(model)
        if model._w_map > 0.0:
            _pe, _ptable = _read_rig_extrinsics(
                str(getattr(args, "agent_rig_extrinsics", "")))
            if _ptable is None:
                raise SystemExit(
                    "[v3] ⛔ --w-map > 0 needs a PER-CLIP extrinsics table "
                    "(clip_id -> pose); this file carries a single camera. "
                    "One mount pose for the whole corpus biases every BEV "
                    "cell the lift fills.")
            model._lift_bank = _perc.LiftGeometryBank(
                _ptable, frame=_pframe, stride=int(_pcfg.stride),
                equalize_bottom_rows=int(
                    getattr(args, "equalize_bottom_rows", 0) or 0))
        perception_stamp = {
            **_pcfg.as_dict(),
            # ⛔ C26: the rows zeroed at the trunk AND marked unobserved in the lift.
            "equalize_bottom_rows": int(getattr(args, "equalize_bottom_rows", 0) or 0),
            "branch_params": model._perception.param_breakdown(),
            **({} if _pwf.stamp(model, args) is None else {"plan_wires": _pwf.stamp(model, args)}),   # refcv9 C8 (absent when OFF)
            "fmap_s16_channels": int(model.core.encoder.s16_dim),
            "fmap_s16_hw": list(model.core.encoder.s16_shape),
            "frame": {"height": int(_pframe.height), "width": int(_pframe.width),
                      "projection": str(_pframe.projection),
                      "f_ref": float(_pframe.f_ref)},
            "map_gt_root": str(getattr(args, "map_gt_root", None) or "") or None,
            "join3d": str(getattr(args, "join3d", None) or "") or None,
            "lift_bank_n_clips": (0 if model._lift_bank is None
                                  else len(model._lift_bank)),
            # ⛔ The PI's constraint, IN THE RUN RECORD: a reader who opens
            # config.json in isolation learns which corpus was the BEV target.
            "bev_map_target": (
                "SAM3 semantic maps (tanitad.sam3_map_gt/2)" if _bev_src == "s16_lift"
                else "none at 0.5 m (refcv7 A6): the pooled BEV is the 10 cm branch's "
                     "0.25 m encoder, supervised by the 10 cm SAM3 map (config "
                     "map_hires) and by its consumers' losses"),
            "lidar_as_training_target": False,
        }
        print("[v3] refcv6 perception: w_map=%.4g w_box3d=%.4g bev_source=%s; params %s"
              % (model._w_map, model._w_box3d, _bev_src,
                 model._perception.param_breakdown()), flush=True)
    # ⛔⛔ refcv6 §6: REFUSE A DETECTOR THAT CAN NEVER READ ANYTHING -- HERE,
    # before `config.json` is written and before a single batch is loaded.
    # MEASURED 2026-09-17 on the smoke path: `--conflict-detector on` with no
    # live perception weight built the detector, printed "ON", stamped
    # `conflict_detector.enabled=true` -- and emitted ZERO `cd_*` rows for the
    # whole run, because there is no second gradient. That is the `--w-agent`
    # defect verbatim: a run whose record claims an instrument it never read.
    # ⭐ `auto` is already correct (it returns False with no aux); only the
    # explicit override can reach this, so only the override is refused.
    if _conflict_override(args) is True and not _conflict_aux_weights(model):
        raise SystemExit(
            "[v3] ⛔ --conflict-detector on, but NO perception term has a live "
            "weight (%s). The detector would be built and stamped while its "
            "second gradient does not exist, and metrics.jsonl would carry no "
            "cd_* key for the entire run -- an instrument in the run record "
            "that was never read. Pass a perception weight (--bev-aux col|xcol "
            "with --w-bev-aux > 0 and --agent-join), or --conflict-detector "
            "auto." % ", ".join("%s=%s" % (k, wf(model))
                                for k, wf in CONFLICT_PERCEPTION_TERMS))
    # D-TACGOAL: same carrier, same reason. ⛔ `_tac_goal_pos_weight` and
    # `_tac_goal_class_mask` are set from THE LOADED SPLIT further down (never
    # from a literal -- `goal_pos_weight.__doc__` is explicit, and it is the
    # derived-constant trap that moved HORIZON 7 -> 8). They stay None here so
    # a w>0 arm that somehow reached the loop without a join trains UNWEIGHTED
    # and UNMASKED rather than silently using another split's constants.
    model._w_tac_goal = float(getattr(args, "w_tac_goal", 0.0) or 0.0)
    model._tac_goal_pos_weight = None
    model._tac_goal_class_mask = None
    # ⭐ refcv6 §4: same carrier, same reason. The pos_weight and class_mask
    # above are SHARED with this channel and are fitted from the loaded split
    # further down, never from a literal.
    model._w_tac_v6 = float(getattr(args, "w_tac_v6", 0.0) or 0.0)
    # ⭐ refcv7 — the weights on the BUILT model, and the same built-vs-weight
    # refusal refcv6 applies, read off the object rather than argv.
    model._w_r7_wta = float(getattr(args, "w_r7_wta", 0.0) or 0.0)
    model._w_r7_scorer = float(getattr(args, "w_r7_scorer", 0.0) or 0.0)
    model._r7_n_perturb = int(getattr(args, "r7_n_perturb", 0) or 0)
    model._r7_nav_tau_rad = float(getattr(args, "r7_nav_tau_rad", 0.0) or 0.0)
    model._r7_calls = 0
    _r7_built = getattr(model, "refcv7_wta", None) is not None
    if _r7_built != (model._w_r7_wta > 0.0):
        raise SystemExit(
            "[refcv7] ⛔ the MODEL and the WEIGHT disagree: refcv7 heads are "
            "%s but --w-r7-wta is %.6g." % ("BUILT" if _r7_built else "None",
                                           model._w_r7_wta))
    # ⛔⛔ A BUILT DECODER WITH NO LIVE WEIGHT IS REFUSED HERE TOO — and this
    # is NOT redundant with `_pin_refcv6_tactical`. That guard reads ARGV;
    # this one reads THE MODEL THAT WAS ACTUALLY BUILT. The 2026-09-17
    # `--image-hw` post-mortem is exactly this distinction: a refusal that
    # diffs argv PASSED while the defect lived between argv and the model.
    _tac6_built = getattr(model, "tac_decoder_v6", None) is not None
    if _tac6_built != (model._w_tac_v6 > 0.0):
        raise SystemExit(
            "[v3] ⛔ refcv6 §4 disagreement between the MODEL and the WEIGHT: "
            "`model.tac_decoder_v6` is %s but --w-tac-v6 is %.6g. %s This is "
            "read off the BUILT OBJECT, not off argv, because a guard that "
            "diffs argv cannot see a defect that lives between argv and the "
            "model."
            % ("BUILT" if _tac6_built else "None", model._w_tac_v6,
               ("The decoder's parameters would receive no gradient for the "
                "whole run — the `tac_goal_tok_head` defect (11,286 params, "
                "grad_abs_sum exactly 0, 40,284 steps) at 200x the scale."
                if _tac6_built else
                "The loss would have no logits to read and would refuse at "
                "the first batch, after the model was already built.")))
    model._w_u0 = float(getattr(args, "w_u0", U0_WEIGHT_DEFAULT))
    # E15 (GP-2): same carrier, same reason. `_check_goal_point_args` has
    # already refused `--goal-point-inject` with a zero weight, so a built head
    # is always supervised.
    model._w_goal_point = float(getattr(args, "goal_point_w",
                                        GOAL_POINT_WEIGHT_DEFAULT))
    # ⛔ WIRED, not `= None`. Until 2026-09-05 this line read `= None` and the
    # attribute was never assigned, so `--agent-w-project` / `--agent-w-ground`
    # were SILENT NO-OPS while being stamped into config.json (mm-decisions
    # M18). `_build_rig_camera` REFUSES at pin time when a non-zero weight has
    # no camera, so reaching this line with a weight > 0 and `cam is None` is
    # now unreachable from any argv.
    model._rig_camera, _cam_stamp = _build_rig_camera(cfg, args)
    # ⛔ M18 ONE LEVEL IN: the camera exists and the term still trains
    # nothing. MEASURED at startup, with its own positive control.
    _ground_probe = assert_ground_prior_is_supervised(model, args)
    # ⛔ THE ANCHOR VOCABULARY IS LOAD-BEARING AND ITS ABSENCE WAS SILENT.
    # refcv3 trained without `--anchors` and nobody noticed for the whole run,
    # because this branch printed nothing and recorded nothing. MEASURED cost:
    # the synthetic fallback's oracle-in-vocabulary ADE is 0.9433 m, WORSE than a
    # single straight line (0.6780 m), against the data-driven set's 0.4369 m — so
    # the model's CEILING was below the trivial floor before training began.
    # The base trainer has always been loud here (`refc_train.py:918-923`); this
    # one was not. Both branches now speak, and the default is a WARNING, not a
    # default. See RETRACTION_LOG and `.../2026-09-04-refcv3-smoothness/`.
    if args.anchors:
        assert art is not None                       # read at the top of train()
        anc = art.anchors.to(device)
        _ctrl = None if art.controls is None else art.controls.to(device)
        # ⛔ BOTH DIRECTIONS ARE REFUSED, LOUDLY. A v0-conditioned build given a
        # controls-free file would silently fall back to fixed paths — the exact
        # vocabulary this arm exists to replace — and a fixed build given a
        # controls file would train against a bank rolled at one reference speed
        # while the file's author meant per-window. Neither failure is visible in
        # any artifact the run leaves behind, so neither is allowed to be silent.
        _want = bool(getattr(args, "anchor_v0_conditioned", False))
        if _want and _ctrl is None:
            raise SystemExit(
                "[v3] ⛔ --anchor-v0-conditioned given but "
                f"{args.anchors} carries no `controls` [N, 2]. The bank is "
                "rolled per window from those controls; there is nothing to "
                "roll.")
        if _ctrl is not None and not _want:
            raise SystemExit(
                f"[v3] ⛔ {args.anchors} carries `controls` [N, 2] (a "
                "v0-CONDITIONED vocabulary) but --anchor-v0-conditioned was NOT "
                "given. Its paths are the family rolled at the REFERENCE speed "
                "only, and training on them fixed would silently be a different "
                "experiment.")
        model.core.decoder.load_anchors(
            anc.to(device), None if _ctrl is None else _ctrl.to(device))
        try:
            import hashlib
            _sha = hashlib.sha256(
                anc.detach().float().cpu().numpy().tobytes()).hexdigest()[:16]
        except Exception:                      # provenance is best-effort, never fatal
            _sha = "unavailable"
        print(f"[v3] anchors: loaded {tuple(anc.shape)} from {args.anchors} "
              f"(sha256 {_sha})", flush=True)
        if _ctrl is not None:
            _ok = bool(((_ctrl[:, 0] == 0) & (_ctrl[:, 1] == 0)).any())
            _u = art.control_units
            print(f"[v3] anchors: v0-CONDITIONED, controls {tuple(_ctrl.shape)} "
                  f"(accel, {'lateral accel' if _u == 'alat' else 'curvature'}), "
                  f"units={_u} (source: {art.control_units_source}), rolled "
                  f"per window; withheld rows at "
                  f"{getattr(args, 'anchor_ref_speed', 10.0)} m/s. "
                  f"straight-ahead control present: {_ok}", flush=True)
            if not _ok:
                # ⚠️ RETRACTED 2026-09-05 (RETRACTION_LOG): this message used
                # to say "Rebuild with odd counts". An odd count is neither
                # necessary nor sufficient -- np.linspace(-4, 3, 13) has 13
                # nodes and NO zero (step 7/12: ..., -0.5, +0.0833, ...); only
                # a SYMMETRIC odd grid, or a re-centred one, contains 0.0.
                raise SystemExit(
                    "[v3] ⛔ the control grid does not contain {a=0, kappa=0} "
                    "EXACTLY. A linspace that does not pass through 0.0 -- an "
                    "even count on a symmetric range, or ANY count on an "
                    "asymmetric one such as np.linspace(-4, 3, 13) -- omits "
                    "it, and the set then reads 1.2768 m oracle-in-vocabulary "
                    "against 0.2610 — a 4.9x artifact that looks exactly like "
                    "a resolution finding. Rebuild so that 0.0 is a node of "
                    "BOTH axes (assert `np.any(grid == 0.0)`; re-centre if "
                    "the range is asymmetric).")
    else:
        print("[v3] ⛔ anchors: NO --anchors GIVEN — using the SYNTHETIC "
              "`default_anchors` fallback. Its oracle-in-vocabulary ADE was MEASURED "
              "at 0.9433 m, worse than a single straight line (0.6780 m) and 2.16x "
              "the data-driven vocabulary (0.4369 m). The model's ceiling is below "
              "the trivial floor. This is almost certainly NOT what you want.",
              flush=True)

    # ⭐ PI D-R9-MAPHEAD-PRECISION (`--r8-train-only-map`): the model is COMPLETE here and no data has been read.
    # Freeze everything but the three map-only modules NOW, so G-DVB (the trainer's below, and the launch gate's,
    # which captures the model at the first data read) sees the build this run trains, and build_optimizer collects
    # exactly the map-only parameters. OFF: None, nothing runs.
    _mof_rec = (_mof.apply_freeze(model) if _mof.is_r8(args) else
                # refcv9 warm start (PI 2026-10-27): --r9-train-only <sets> -- the same machinery, the named sets
                _mof.apply_train_only(model, _mof.r9_sets(args)) if _mof.is_r9(args) else None)
    _mof_mods = None if _mof_rec is None else tuple(_mof_rec["modules"])      # the TRAINABLE modules (None: no freeze)
    # the declared grad-unreachable subtrees INSIDE them stay frozen (--r9-train-only records them; r8: none)
    _mof_decl = () if _mof_rec is None else tuple(_mof_rec.get("declared_frozen") or ())
    _mof_tag = _mof.freeze_tag(_mof_rec)
    # refcv9 R9-PF calibration stage: every tensor outside the progress head frozen (OFF: None, nothing runs)
    _r9_rec = (_r9p.apply_calib_freeze(model) if (_r9p.is_on(args) and bool(getattr(args, "r9_calib_stage", False)))
               else None)
    if _r9_rec is not None:
        print("[refcv9] calibration stage: %d params trainable (the progress head), %d frozen"
              % (_r9_rec["n_trainable"], _r9_rec["n_frozen"]), flush=True)
    # refcv9 --r9-alloc-force-schedule (H-R9-ALLOC-ORACLE-1): attached to the BUILT model before any data is read, so
    # G-DVB (here and in the launch gate's capture) reads it. OFF: None, nothing attached.
    _r9af_rec = _r9af.attach(model, args)
    if _r9af_rec is not None:
        print("[refcv9] GT-in-pool schedule %s (seed %d): p = %.4f at step 0, %.4f at step %d" % (
            _r9af_rec["spec"], _r9af_rec["seed"], _r9af_rec["p_at_step0"], _r9af_rec["p_at_last_step"],
            _r9af_rec["last_step"]), flush=True)
    if _mof_rec is not None:
        print("[%s] FROZEN all but %s: %d tensors / %d params trainable, %d tensors / %d params frozen, "
              "%d running-stat norms pinned" % (_mof_tag, list(_mof_mods), _mof_rec["n_trainable_tensors"],
                                                 _mof_rec["n_trainable_params"], _mof_rec["n_frozen_tensors"],
                                                 _mof_rec["n_frozen_params"], _mof_rec["frozen_norms_pinned"]),
              flush=True)
        if _mof_rec.get("per_set"):
            print("[r9-train-only] sets %s: %s" % (_mof_rec["sets"], {s: (v["n_tensors"], v["n_params"])
                                                                      for s, v in _mof_rec["per_set"].items()}),
                  flush=True)
    # refcv10 R10-SCR: heads + labeller object BEFORE the first data-source call, where the launch gate's `trainer_capture(.., "model")` stops
    # (the gate FAILED G-DVB / G-EVAL at b2f076ce with these built after the DataLoader). The heads draw from their own seeded stream (global RNG untouched);
    # the optimiser, the warm restart and the EMA are all built later, so they still see the heads.
    _pin_r10(args)                                       # switch <-> weight <-> refcv8 <-> label inputs (both directions)
    _r10_cfg = _r10s.attach(model, args)                 # OFF: nothing built, nothing touched
    _r10_setup(model, args, _r10_cfg)                    # the labeller object + the weight (no file read; OFF: nothing)
    # data — raw epcache, v2 compressed cache, or CI-synthetic; exactly one
    n_src = sum(1 for s in (args.data_root, args.v2_cache,
                            args.synth_episodes) if s)
    if n_src != 1:
        raise SystemExit("[v3] pass exactly one of --data-root / --v2-cache / "
                         "--synth-episodes (the synthetic corpus is CI-only "
                         "and must never masquerade as a training cache)")
    v2_parity = None
    nt_guard_stats = {}                       # H-NT-DECIDE-1 K3 (filled on the --v2-cache path)
    if (getattr(args, "nt_heldout", None) or getattr(args, "nt_token_table", None)) and not args.v2_cache:
        raise SystemExit("[v3] ⛔ --nt-heldout / --nt-token-table guard a --v2-cache directory listing; without "
                         "--v2-cache they would be stamped and check nothing")
    synth_clip_ids_from_labels = None
    if args.synth_episodes:
        # ⭐ When a label blob is supplied, stamp the synthetic episodes with
        # REAL clip ids so the v7/v8 join HITS. Without this the join dies on
        # `int('synth-000')` and no v7-label channel can be smoked at all.
        # See `_synth_episodes.__doc__`. ⛔ Frames stay synthetic; only the id
        # is real, and `config.json` records that it happened.
        if args.v7_labels:
            _pre_lab, _ = v7l.load_v7_labels(args.v7_labels,
                                             allow_oracle_nav=True)
            synth_clip_ids_from_labels = [l.clip_id for l in
                                          _pre_lab[:args.synth_episodes]]
        # ⛔⛔ THE KWARG IS PASSED ONLY WHEN IT CARRIES SOMETHING, AND THAT IS
        # NOT STYLE. MEASURED 2026-09-10: passing `clip_ids=None`
        # unconditionally broke THREE tests in
        # `test_refc_v3_save_before_eval.py` that monkeypatch
        # `_synth_episodes` with their own two-line shim -- `TypeError:
        # _train_eps() got an unexpected keyword argument 'clip_ids'`. Those
        # rigs are correct and there is no reason for a NEW optional argument
        # to reach a caller that never asked for it. ⭐ Fixing the CALL SITE
        # once beats amending every shim, and it closes the whole class rather
        # than the two instances that happened to be found.
        _synth_kw = ({"clip_ids": synth_clip_ids_from_labels}
                     if synth_clip_ids_from_labels else {})
        eps = _synth_episodes(args.synth_episodes, cfg.core, seed=args.seed,
                              **_synth_kw)
    elif args.v2_cache:
        # the flagship's --v2-cache recipe (train_flagship4b.py), verbatim in
        # structure: membership guard BEFORE any GPU work, lazy LRU-bounded
        # providers (contract-identical episode surface), and the independent
        # provider-vs-guard count cross-check. `require=False` keeps
        # deliberately-non-parity corpora usable behind ONE loud line;
        # --require-parity turns the same check into a refusal.
        from tanitad.data import parity
        from tanitad.data.v2_dataset import build_v2_providers
        v2_parity = parity.assert_v2_parity_cache(
            args.v2_cache, label="v3 v2-cache", require=args.require_parity)
        # ⛔⛔ EVAL CLIPS MUST NEVER BE TRAINED ON -- AND THIS PATH HAD NO GUARD.
        # MEASURED 2026-09-23: `build_v2_providers` loads EVERY `*.v2ep.pt` in the
        # directory, and the only check before it is the PARITY membership guard above,
        # which does not refuse by default. The refcv6 corpus cache on Thor
        # (`physicalai-b1-w120-416x1024cyl`, 4,713 clips) holds **141 v7.2 EVAL clips**
        # beside the 4,572 train clips, so a launch pointed at it would have trained on
        # its own evaluation set and every eval-139 number afterwards would be void.
        # ⭐ Checked on the DIRECTORY LISTING, before a single provider is built: the
        # providers do not expose `clip_id`, but the filenames ARE `<clip_id>.v2ep.pt`.
        refuse_eval_clips_in_train(args.v2_cache, args)
        # ⛔ H-NT-DECIDE-1 K3: the NavSim held-out logs (38 selection-scan + every navtest log), checked on the
        # SAME directory listing, before a provider is built. {} when --nt-heldout is not passed.
        nt_guard_stats = _nt_guard.refuse_heldout_in_train(args.v2_cache, args)
        if nt_guard_stats:
            print(f"[v3] NT held-out guard: {nt_guard_stats['n_train_clips']} train clips on "
                  f"{nt_guard_stats['n_distinct_logs']} logs, 0 of {nt_guard_stats['n_heldout_logs']} held-out logs "
                  f"(guard sha256 {nt_guard_stats['guard_sha256'][:16]})", flush=True)
        eps = build_v2_providers(args.v2_cache, lru_size=args.v2_lru)
        if v2_parity.get("parity") and len(eps) != v2_parity["episodes_loaded"]:
            raise parity.ParityViolation(
                f"PARITY VIOLATION [v3 v2-cache]: the guard verified "
                f"{v2_parity['episodes_loaded']} clip files but the loader "
                f"built {len(eps)} providers — the _v2manifest.pt sidecar "
                f"disagrees with the directory; rebuild it "
                f"(build_v2_providers(..., rebuild=True)) and re-run.")
        if args.episodes:
            eps = eps[:args.episodes]
        print(f"[v3] {len(eps)} lazy v2 providers from {args.v2_cache} "
              f"(lru {args.v2_lru})")
    else:
        eps, train_dir = load_cached_episodes(args.data_root, "*train*",
                                              args.episodes)
        print(f"[v3] {len(eps)} episodes from {train_dir}")
    # ⛔ geometry is asserted against the EPISODES, not against the flag: a
    # 256x640 corpus fed to a 256x256 build would run (conv is size-agnostic)
    # and silently train a model whose config lies about its input.
    eh, ew = cfg.core.encoder.image_hw()
    fh, fw = int(eps[0].frames.shape[-2]), int(eps[0].frames.shape[-1])
    if (fh, fw) != (eh, ew):
        raise SystemExit(
            f"[v3] ⛔ geometry mismatch: encoder built for {eh}x{ew} but the "
            f"corpus emits {fh}x{fw} — pass --image-hw {fh} {fw} (params are "
            f"unchanged; only compute scales), or point at a matching cache.")
    want_lan = bool(args.graft_lan or args.goal_str)
    dcls = lan_dataset_class(V3Dataset) if want_lan else V3Dataset
    kw = dict(window=cfg.core.window, max_horizon=20,   # ⛔ parity: NEVER 60
              channels=cfg.core.encoder.in_channels)
    if want_lan:
        kw["lan_cfg"] = DataLanConfig(
            arclengths_m=tuple(args.lan_arclengths),
            min_lead_m=args.lan_min_lead_m)
    ds = dcls(eps, **kw)
    # ⭐ H-NT-DECIDE-1 R2: ONE window per token-episode (t = 0), BEFORE any enable_* join walks `ds.index`.
    nt_window_stats = restrict_window_starts(ds, getattr(args, "window_starts", "all"))
    # --u8-batches: the dataset emits frames AS STORED (uint8); the device-side
    # /255 is frames_to_device in compute_losses_v3. Instance attribute — the
    # V3Dataset idiom; see FailLoudWindowDataset.u8_frames (refb_train.py).
    u8 = bool(getattr(args, "u8_batches", False))
    ds.u8_frames = u8
    ds.newest_row_only = bool(_r9rig_on and u8)      # refcv9 S1: the rig's loader decodes + ships the ONE row it reads (OFF: False, the tip's window)
    nav_stats = eval_nav_stats = v7_manifest = None
    tac_goal_stats = None                       # D-TACGOAL
    _r10rh_stats = {}                           # refcv10 P7(b)+(c) R10-REDHOLD: the patch census (set at the v9 join when --r10-redhold-labels is on)
    _r10l_stats = {}                            # refcv10 P7(d) R10-LIGHT: the join census (set at the v9 goal census when --r10-light-labels is on)
    pose_sync_stats = eval_pose_sync_stats = None            # refcv8 X10 (opt-in)
    if getattr(args, "pose_sync_sidecar", None):
        pose_sync_stats = ds.enable_pose_sync(args.pose_sync_sidecar)
        print(f"[v3] pose-sync: {pose_sync_stats['n_covered']}/{pose_sync_stats['n_clips']} clips shifted "
              f"({pose_sync_stats['n_uncovered_read_unshifted']} unshifted)", flush=True)
    nav_args_stats = eval_nav_args_stats = None
    max_speed_stats = eval_max_speed_stats = None
    max_speed_v6_stats = eval_max_speed_v6_stats = None
    clip_clock_stats = eval_clip_clock_stats = None       # A16 label clock
    tac_v6_stats = None
    # ---- v7.2 label join (PI 2026-09-02: MANDATORY for this launch) --------
    if args.v7_labels:
        from tanitad.data.v2_dataset import stable_episode_id
        labels, manifest = v7l.load_v7_labels(args.v7_labels,
                                              allow_oracle_nav=True)
        by_sid = {stable_episode_id(l.clip_id): l for l in labels}
        ds.v7_by_sid = by_sid
        # ⭐ refcv8 X4: snapshot THIS split's v7 policy NOW, before the eval load overwrites the module state.
        ds._v7_scope = r8train.v7_scope_for(v7l)     # None when the policy travels on the labels (WP-A fix)
        ds.v7_dt = 0.1
        # ⭐⭐ A16 2026-09-26: the label clock (tanitad/data/clip_clock.py), resolved ONCE.
        clip_clock_stats = ds.enable_clip_clock(getattr(args, "clip_clock_sidecar", None))
        # ⛔⛔ G3: the clock is VERIFIED against the measured one before any batch is read.
        clip_clock_stats["g3"] = ds.assert_label_clock_true(
            getattr(args, "clip_clock_sidecar", None), split="train",
            synthetic=bool(getattr(args, "synth_episodes", 0)),
            max_unverified_frac=getattr(args, "label_clock_max_unverified", None))
        # ---- ⭐ PI 2026-09-16: the absence-is-negative sidecar ------------
        # ⛔ Loaded HERE, before the manifest is stamped into the run record,
        # so a run that used the ruling cannot produce a config.json that does
        # not say so. The guard runs against the ACTUAL loaded split: a future
        # blob that makes a new token CoT-backed fails at launch rather than
        # half-applying the ruling for a whole training run.
        if getattr(args, "cot_negative_sidecar", None):
            cot_sc, manifest = v7l.load_cot_negative_sidecar(
                args.cot_negative_sidecar, manifest)
            v7l.assert_sidecar_matches_presence(labels, cot_sc)
            ds.cot_negative_sidecar = cot_sc
            print(f"[v3] cot-absence-negative: {len(cot_sc.tokens)} tokens, "
                  f"{len(cot_sc.by_digest)} clips, sidecar md5 {cot_sc.md5}",
                  flush=True)
        v7_manifest = manifest.to_dict()      # md5 + BOTH stamps
        # ⛔ COVERAGE IS REPORTED, NOT ASSUMED. MEASURED 2026-09-02: the v7.2
        # train set joins 4,572/4,713 = 97.0 % of B1 but only 190/2,400 =
        # 7.9 % of the PARITY corpus — so the same flag on the wrong cache
        # silently supervises the tactical heads on ~8 % of clips. The launch
        # record must carry the number, and a low one must be loud.
        # ⛔ A NON-INTEGER episode_id used to die here as a bare
        # `ValueError: invalid literal for int() ... 'synth-000'`, which reads
        # like a broken FLAG and is actually a corpus that structurally cannot
        # carry a label. Name it instead. (MEASURED 2026-09-10; the synthetic
        # corpus can now be stamped with real clip ids — `_synth_episodes`.)
        try:
            hit = sum(1 for e in eps if int(e.episode_id) in by_sid)
        except (TypeError, ValueError) as exc:
            raise SystemExit(
                f"[v3] ⛔ --v7-labels: this corpus's `episode_id` is not an "
                f"integer, so the label join ({len(by_sid)} records keyed by "
                f"`stable_episode_id(clip_id)`) can never hit. This is NOT the "
                f"label blob failing. The synthetic corpus stamps real clip "
                f"ids only when --v7-labels is passed to --synth-episodes; a "
                f"v2 cache always carries integer ids. ({exc})") from None
        frac = hit / max(len(eps), 1)
        print(f"[v3] v7.2 labels: {len(labels)} records, joined "
              f"{hit}/{len(eps)} episodes = {100 * frac:.1f} % "
              f"(release {manifest.release if hasattr(manifest, 'release') else '?'})")
        if frac < 0.5:
            raise SystemExit(
                f"[v3] ⛔ v7.2 label coverage {100 * frac:.1f} % — refusing to "
                f"launch. The PI made v7.2 supervision MANDATORY; below half "
                f"the corpus the tactical/strategic heads would train on a "
                f"minority of clips while the run LOOKED labelled. Check the "
                f"cache is B1 (97.0 %) and not the parity corpus (7.9 %).")
        # ---- ⭐⭐ E16: the map/nav posted-limit ceiling, from the SAME
        # label join. ⛔ Independent of --nav-from-v7: the ceiling is its own
        # channel and tying it to the nav source would make two levers one.
        # ---- ⭐⭐ D-TACGOAL: the goal-SET target channel, and the two
        # constants that MUST come from this split rather than a literal.
        # ⛔ `goal_pos_weight` is n_neg/n_pos capped at 50 and `mask_report`
        # switches off every class with positives but NO supervised negative
        # (5 of 22 on the v7.2 train blob) -- an unmasked logit there can only
        # ever be pushed towards 1, which degrades the shared trunk and
        # inflates any pooled score. Both are stamped into config.json, so the
        # run record says what the head was actually trained on.
        # ⭐ refcv6 §2b: the ego-history channel is a DATASET decision, taken
        # here so the trainer's `pose_hist` refusal fires at launch.
        ds.ego_history = bool(getattr(args, "ego_history", False))
        # ⭐ refcv7: the scorer's NC/TTC oracle needs the future agent boxes
        ds.r7_agent_future = float(getattr(args, "w_r7_scorer", 0.0) or 0.0) > 0.0
        # ⭐⭐ refcv6 §4 SHARES THIS CHANNEL, AND THAT IS THE POINT. The
        # behaviour decoder's 22 validity queries are supervised by the SAME
        # `tactical_goal_targets` (y, w) pair, under the SAME
        # `goal_pos_weight` and the SAME `mask_report` class mask, as
        # `--w-tac-goal`. Re-deriving a second copy would be the
        # derived-constant trap (HORIZON 7 -> 8) with two heads reading two
        # quantizations of one label set.
        # ⚠️ THE LABEL FACTS THAT TRAVEL WITH EVERY TACTICAL NUMBER, and they
        # are computed HERE from the loaded split, never from a literal:
        # after the PI's absence-as-negative ruling 21 of 22 tokens are
        # trainable, but NINE sit ON the `goal_pos_weight` cap of 50 (so for
        # those nine THE CAP, NOT THE DATA, sets the weight) and TEN sit under
        # the n = 200 scoreability floor. `tanitad/train/panel_refusals.py`
        # enforces both; a pooled accuracy over 22 tokens is dominated by
        # FOLLOW_LANE at 79.4 % prevalence and says nothing.
        _w_tv6 = float(getattr(args, "w_tac_v6", 0.0) or 0.0)
        if (float(getattr(args, "w_tac_goal", 0.0) or 0.0) > 0.0
                or _w_tv6 > 0.0):
            ds.tac_goal_targets = True
            ds.tac_goal_negatives = str(getattr(args, "tac_goal_negatives",
                                                "measured"))
            _neg = {"negatives": ds.tac_goal_negatives,
                    "sidecar": ds.cot_negative_sidecar}
            tac_goal_census = v7l.goal_supervision_census(labels, **_neg)
            tac_goal_mask = _tac_goal_head.mask_report(tac_goal_census)
            tac_goal_pw = v7l.goal_pos_weight(labels, **_neg)
            model._tac_goal_pos_weight = torch.tensor(tac_goal_pw,
                                                      dtype=torch.float32)
            model._tac_goal_class_mask = torch.tensor(tac_goal_mask["mask"],
                                                      dtype=torch.float32)
            tac_goal_stats = {
                "negatives": ds.tac_goal_negatives,
                "cot_absence_negative": (ds.cot_negative_sidecar.to_dict()
                                         if ds.cot_negative_sidecar else None),
                "n_trainable": int(tac_goal_mask["n_trainable"]),
                "n_total": int(tac_goal_mask["n_total"]),
                "trainable": list(tac_goal_mask["trainable"]),
                "masked_why": tac_goal_mask["masked_why"],
                "pos_weight": [float(x) for x in tac_goal_pw],
                "census": tac_goal_census,
            }
            # ⛔ PER CLASS, NEVER POOLED, AND THE CAPPED/UNSCOREABLE COUNTS
            # ARE PRINTED BESIDE THE TRAINABLE ONE. A bare "21/22 trainable"
            # invites the reading that 21 classes are learnable from data;
            # for the ones ON the cap it is the CAP that sets the weight.
            # ⛔ THE CAP IS READ FROM `goal_pos_weight`'s OWN SIGNATURE, never
            # retyped. It is a DEFAULT PARAMETER (`cap: float = 50.0`), not a
            # module constant, and a literal 50.0 here would be a second copy
            # that goes stale the day the DataFlyWheel moves it — the
            # derived-constant trap this file already carries three scars from.
            _pw_cap = float(_inspect.signature(
                v7l.goal_pos_weight).parameters["cap"].default)
            _n_capped = sum(1 for x in tac_goal_pw
                            if float(x) >= _pw_cap - 1e-6)
            _n_unscoreable = sum(
                1 for _t in vocab_v7.TACTICAL_GOAL_TOKENS_V7
                if int((tac_goal_census.get(_t) or {}).get("pos", 0) or 0)
                < vocab_v7.GOAL_MIN_N_FOR_METRIC)
            tac_goal_stats["n_on_pos_weight_cap"] = int(_n_capped)
            tac_goal_stats["pos_weight_cap"] = float(_pw_cap)
            tac_goal_stats["n_under_scoreability_floor"] = int(_n_unscoreable)
            tac_goal_stats["scoreability_floor_n"] = int(
                vocab_v7.GOAL_MIN_N_FOR_METRIC)
            print(f"[v3] tac_goal: {tac_goal_stats['n_trainable']}"
                  f"/{tac_goal_stats['n_total']} classes trainable "
                  f"(negatives={ds.tac_goal_negatives}), "
                  f"w_tac_goal={float(getattr(args, 'w_tac_goal', 0.0) or 0.0)}"
                  f" w_tac_v6={_w_tv6}"
                  f" | {_n_capped} ON the pos_weight cap "
                  f"{_pw_cap:g} (the CAP, not the data, "
                  f"sets their weight), {_n_unscoreable} under the n="
                  f"{int(vocab_v7.GOAL_MIN_N_FOR_METRIC)} scoreability floor "
                  f"-- report PER CLASS, never pooled", flush=True)
            # ⛔ A CHANNEL THAT IS ON AND TEACHES NOTHING IS THE DEFECT THIS
            # PACKAGE CLOSES, ONE LAYER UP. Refuse at LAUNCH, not after a
            # GPU day.
            if tac_goal_stats["n_trainable"] == 0:
                raise SystemExit(
                    "[v3] ⛔ --w-tac-goal/--w-tac-v6 > 0 but ZERO of "
                    f"{tac_goal_stats['n_total']} goal classes are trainable "
                    "on this split (every class lacks positives or lacks a "
                    "supervised negative). The head would be built, stamped "
                    "and supervised by an all-masked target.")
        if getattr(args, "max_speed_input", False):
            max_speed_stats = ds.enable_max_speed(
                manifest, str(getattr(args, "max_speed_mode",
                                      msi.DEFAULT_MODE)))
        # ⛔ refcv6 §5 — the OTHER ceiling channel. `_pin_refcv6_tactical` has
        # already refused the two together, so this `elif` can never shadow
        # E16; it is written as a separate `if` anyway so that a future
        # loosening of the pin cannot make one channel silently win.
        if (getattr(args, "max_speed_input_v6", False)
                and getattr(args, "r8_speed_input", None) not in r8train.R8_SPEED_PAST_ONLY):
            if getattr(args, "r8_speed_input", None) == r8train.R8_SPEED_LABEL:       # PI 2026-10-11
                max_speed_v6_stats = ds.enable_r8_speed_label(
                    str(args.speed_max_sidecar_v6), manifest,
                    all_unknown=bool(getattr(args, "r8_speed_unknown_always", False)))   # H-NT-DECIDE-1
            else:
                max_speed_v6_stats = ds.enable_max_speed_v6(
                    str(args.speed_max_sidecar_v6), manifest)
        # ---- --nav-from-v7 (E-ARCH-NAVSRC-1, PI 2026-09-02): the nav INPUT
        # from the record's token — the input refav1 already trains on. The
        # v1 derivation feeds `follow` (+invalid) on 94.6 % of B1 windows
        # (MEASURED, nav-source-agreement package); the two agree on 65.5 %.
        if nav_on:
            nav_stats = ds.enable_nav_from_v7(manifest)
            # ⭐ D-GSTR-1 P3 (E13b): the args, fitted HERE — on the TRAIN
            # split — and handed down to the eval dataset unchanged.
            if getattr(args, "nav_args", False):
                nav_args_stats = ds.enable_nav_args()
    # ---- refcv8 WP-B: the v9 release (WP-A INTEGRATION.md) -- inputs + targets, joined on the trainer's clock -- #
    r8_v9_stats = None
    if getattr(args, "r8_v9_labels", None):
        _j8 = r8train.load_v9_join(args.r8_v9_labels, expect_md5=args.r8_v9_md5,
                                   rc_variant=args.r8_rc_variant, lat_variant=args.r8_v9_lat_variant)
        ds.r8_nav_from_v9 = bool(getattr(args, "r8_nav_from_v9", False))
        _c8 = ds.enable_r8_v9(_j8, targets=bool(getattr(args, "refcv8", False)))
        ds.r8_v9_cons = float(getattr(args, "w_r8_v9_cons", 0.0) or 0.0) > 0.0     # MM ruling Q2
        r8_v9_stats = {"train": dict(_j8.manifest, join={_k: _v for _k, _v in _c8.items() if _k != "rows"})}
        if getattr(args, "r8_speed_input", None) in r8train.R8_SPEED_PAST_ONLY:
            max_speed_v6_stats = ds.enable_r8_speed(args.r8_speed_input)
        print("[v3] refcv8 v9 release %s (md5 %s): %d windows joined over %d clips, census %s"
              % (_j8.manifest["split"], _j8.manifest["md5"][:8], _c8["n_joined"], _c8["n_clips"],
                 _j8.manifest["census"]["violations"]), flush=True)
        if ds.tac_goal_targets and ds.r8_v9_targets:
            # ⛔ the goal pos_weight / class mask are re-derived FROM THE v9 TRAIN WINDOWS (never the v7.2
            # per-clip census): the BCE is now over v9's per-frame cells.
            _cen8 = r8train.v9_goal_census(_j8, _c8["rows"])
            # ⛔ refcv10 P7(d) R10-LIGHT: the override must reach the CENSUS the class mask / pos_weight are derived from, or TL_RED (pos 0 on the NAVSIM release) is masked OFF and the label trains nothing
            _r10rh_stats = _r10rh.attach_dataset(ds, args, _j8.manifest["md5"])      # refcv10 P7(b)+(c): the censored-HOLD patch (+ the optional oversample); OFF: {}
            _r10l_stats = _r10l.attach_dataset(ds, args, _clip_table_for_caches(args.v2_cache)[0] if _r10l.is_on(args) else {})
            _cen8 = _r10l.patch_census(_cen8, _r10l_stats)
            _msk8 = _tac_goal_head.mask_report(_cen8)
            _cap8 = float(_inspect.signature(v7l.goal_pos_weight).parameters["cap"].default)
            _pw8 = r8train.v9_goal_pos_weight(_cen8, v7l.TAC_GOAL_TOKENS, _cap8)
            model._tac_goal_pos_weight = torch.tensor(_pw8, dtype=torch.float32)
            model._tac_goal_class_mask = torch.tensor(_msk8["mask"], dtype=torch.float32)
            _r10rh.attach_model(model, args, _r10rh_stats)      # refcv10 P7(b)+(c): what G-DVB reads; OFF: nothing
            _r10l.attach_model(model, args, _r10l_stats)        # refcv10 P7(d): what G-DVB reads (the TL_RED class is trainable on THIS model); OFF: nothing
            tac_goal_stats = {"source": "v9", "release_md5": _j8.manifest["md5"],
                              "n_trainable": int(_msk8["n_trainable"]), "n_total": int(_msk8["n_total"]),
                              "trainable": list(_msk8["trainable"]), "masked_why": _msk8["masked_why"],
                              "pos_weight": [float(x) for x in _pw8], "census": _cen8,
                              "pos_weight_cap": _cap8,
                              "n_on_pos_weight_cap": int(sum(1 for x in _pw8 if x >= _cap8 - 1e-6)),
                              "n_under_scoreability_floor": int(sum(
                                  1 for _t in vocab_v7.TACTICAL_GOAL_TOKENS_V7
                                  if int(_cen8.get(_t, {}).get("pos", 0)) < vocab_v7.GOAL_MIN_N_FOR_METRIC)),
                              "scoreability_floor_n": int(vocab_v7.GOAL_MIN_N_FOR_METRIC)}
            if tac_goal_stats["n_trainable"] == 0:
                raise SystemExit("[refcv8] ⛔ the v9 goal census leaves ZERO trainable goal classes")
    # ---- refcv5 WP-6: the obstacle.offline join (E-AGT-HEAD labels) -------
    # ⛔ The reader is RESTRICTED to this corpus's episode ids. The full train
    # join is 433,040 records / 12.1 M boxes and costs ~2.1 GB RSS (MEASURED
    # 2026-09-05); a tiny rig must not pay that, and a run must not silently
    # hold a corpus it is not training on.
    agent_stats = eval_agent_stats = None
    map_stats = eval_map_stats = None
    map_fine_stats = eval_map_fine_stats = None       # refcv7 NEW-2
    join3d_stats = eval_join3d_stats = None
    vis1_stamp = vis1_stats = eval_vis1_stats = _vis1_sc = None     # refcv7 A9 R3
    det_gates = None                     # refcv7 diagnostics F4: per-head gates (OPT-IN)
    det_nms_cfg = None                   # refcv8 WP-C I1: per-head NMS radius + gate (OPT-IN)
    det_zh_cfg = None                    # refcv8 WP-C I2: z / h range trust table (OPT-IN)
    calib_dl = calib_stamp = None        # refcv7 A10 §15.3: the INFORMATIVE TRAIN P = R gate
    join_digest = _verify_agent_join(args)
    if getattr(args, "agent_join", None):
        from train_p8_occupancy import JoinFileReader
        _t_join = time.time()
        _rd = JoinFileReader(
            args.agent_join,
            episode_ids={int(e.episode_id) for e in eps},
            with_rates=not bool(getattr(args, "agent_join_no_rates", False)),
            # refcv6 §6: the 3-D join is keyed BY TRACK, so the 2-D rows must
            # carry their track ids or `cz`/`h` could only be aligned by
            # position. Paid for ONLY when --join3d is actually passed.
            with_track_ids=bool(getattr(args, "join3d", None)),
            # refcv8 WP-C I3 (OPT-IN): the ego-as-agent rows removed and the id-switch rate rows MASKED, at
            # read time, TRAIN reader only (the eval reader below is deliberately unmasked). None = the tip reader.
            defect_masks=(_jlh.JoinDefectMasks.load(args.join_defect_masks)
                          if getattr(args, "join_defect_masks", None) else None))
        print(f"[v3] agent join loaded: {_rd.n_records} records / "
              f"{_rd.n_clips} clips (filtered out "
              f"{_rd.n_records_filtered_out}) in {time.time() - _t_join:.1f} s")
        # ⭐ WP-D: the SAME reader, the SAME join, one target more. The BEV
        # spec is attached BEFORE `enable_agent_join` runs its census so a
        # single pass over the window index covers both.
        if str(getattr(args, "bev_aux", "off")) != "off":
            ds.bev_spec = _bev_aux.PolarBEVSpec(
                n_az=int(cfg.core.encoder.grid_shape[1]),
                n_rng=int(getattr(args, "bev_aux_rng", 24)),
                r_max_m=float(getattr(args, "bev_aux_rmax", 60.0)))
            ds.bev_occlusion = str(getattr(args, "bev_aux_occlusion", "mask"))
        agent_stats = ds.enable_agent_join(
            _rd, pad=int(getattr(args, "agent_pad", 0)),
            allow_legacy_ids=bool(getattr(
                args, "agent_join_allow_legacy_ids", False)))
        if _rd.defect_masks is not None:         # refcv8 WP-C I3: the counts + the list's sha256 (absent by default)
            agent_stats["defect_masks"] = _rd.defect_stats()
            print("[v3] WP-C join defect masks: %s" % (agent_stats["defect_masks"],), flush=True)
    # ---- refcv6 §2/§6: the SAM3 map GT and the 3-D cuboid join ------------ #
    # ⛔ AFTER `enable_agent_join`, because `_agent_item` is what widens to 3-D
    # and the coverage census below walks the same window index.
    # ⛔ THE WHOLE BLOCK IS GATED, INCLUDING THE MANIFEST READ. An unconditional
    # `_clip_table_for_caches` would read every cache's manifest on a run that
    # asked for no perception at all -- work the tip does not do, on a path
    # where `--v2-cache` may be None (`--synth-episodes`). Measured here: it
    # crashed the bit-identity control, which is exactly what that control is
    # for.
    _clip_of_ep, _cache_nstack = {}, 0
    if getattr(args, "map_gt_root", None) or getattr(args, "join3d", None):
        _clip_of_ep, _cache_nstack = _clip_table_for_caches(args.v2_cache)
    if getattr(args, "map_gt_root", None) and _map_hires_on(args):
        # ⭐ refcv7 NEW-2 + A6/A7: the 10 cm codes are the ONLY map target -- read
        # standalone at the DECLARED extent through the fine reader, with their OWN
        # coverage census (same floor). ⛔ No 0.5 m store: nothing at 0.5 m is a map
        # target, and a /3 file past the old window has no /2 twin.
        map_fine_stats = ds.enable_map_hires(
            _sem_fine.FineMapGTStore(
                Path(args.map_gt_root),
                max_open=int(getattr(args, "map_lru", 4) or 4),
                extent=_mhr.declared_extent(args)),
            _clip_of_ep, _cache_nstack,
            min_coverage=getattr(args, "map_min_coverage", None))
    elif getattr(args, "map_gt_root", None):
        map_stats = ds.enable_map_gt(
            _perception_targets.MapGTStore(
                Path(args.map_gt_root),
                max_open=int(getattr(args, "map_lru", 4) or 4)),
            _clip_of_ep, _cache_nstack,
            min_coverage=getattr(args, "map_min_coverage", None))
    if getattr(args, "join3d", None):
        if ds.agent_join is None:
            raise SystemExit(
                "[v3] ⛔ --join3d without --agent-join: the 3-D join WIDENS "
                "the 2-D target block by track id; with no 2-D block there is "
                "nothing to widen and the heights would be loaded and dropped.")
        if not getattr(ds.agent_join, "has_track_ids", False):
            raise SystemExit(
                "[v3] ⛔ --join3d, but the 2-D join carries no `track_id` on "
                "any agent. The cuboid heights are keyed BY TRACK, so every "
                "target would be masked OFF and the run would report "
                "`box3d_n_z 0` for its whole life while config.json names a "
                "3-D join -- a 3-D arm that is silently the 2-D rung.")
        # ⛔⛔ THE INDEX-SPACE TRAP, AND IT IS SILENT IN BOTH DIRECTIONS.
        # `JoinFileReader` (the 2-D seam) keys on `frame_idx`, the EPISODE
        # index; `AgentJoin3D` keys on `frame`, the RAW v2ep index. They differ
        # by `n_stack - 1` -- 2 frames = 0.2 s at 10 Hz. Join on the wrong key
        # and every `cz`/`h` belongs to a moment 0.2 s from the one the trunk
        # saw; the loss stays finite, non-zero and plausible, and NOTHING
        # RAISES. ⭐ MEASURED by a sweep over offsets -3..+3 on 8 real clips
        # (`…/2026-09-17-refcv6-perception-training/raw/join3d_offset_sweep.json`):
        # at +2 = `n_stack - 1`, 2,955/2,955 agents match the 2-D rows EXACTLY
        # (mean |dx| 0.0000 m); at EVERY other offset 0.0 % match and mean |dx|
        # >= 3.24 m -- including the naive +0, which reads 3.24 m.
        # ⇒ `n_stack` is therefore LOAD-BEARING here, and a 0 would silently
        # apply an offset of -1. It is read from the manifest, and refused.
        if int(_cache_nstack) < 1:
            raise SystemExit(
                "[v3] ⛔ --join3d but the v2 manifest reports no n_stack "
                "(%r). It is what converts the 2-D join's EPISODE index into "
                "the 3-D join's RAW v2ep frame, and a wrong value shifts every "
                "cuboid height by that many frames -- 0.2 s per frame, "
                "finite-and-plausible in the loss, visible in no metric."
                % (_cache_nstack,))
        if ds.map_clip_of_ep is None:
            ds.map_clip_of_ep, ds.map_n_stack = _clip_of_ep, _cache_nstack
        join3d_stats = ds.enable_join3d(require_join3d(
            _agent_cuboid.open_join3d(args.join3d, clips=set(_clip_of_ep.values())),
            args.join3d, len(set(_clip_of_ep.values()))))
        join3d_stats["frame_key"] = "RAW v2ep (= episode index + n_stack - 1)"
        join3d_stats["n_stack"] = int(ds.map_n_stack)
        print("[v3] 3-D cuboid join: %s" % join3d_stats, flush=True)
    # ---- refcv7 A9 R3: the VIS-1 sidecar (refused, never degraded) ---------------- #
    if getattr(args, "slot_vis1", False):
        _vis1_sc = _vis1.VIS1Sidecar(args.vis1_sidecar)
        vis1_stamp = _vis1_sc.stamp()
        vis1_stats = ds.enable_vis1(_vis1_sc, split="train")
        print("[v3] VIS-1 sidecar: %s sha256 %s (%d clips, %d frames, %d rows)"
              % (Path(args.vis1_sidecar).name, _vis1_sc.sha256[:16], _vis1_sc.n_clips,
                 _vis1_sc.n_frames, _vis1_sc.n_rows), flush=True)
        # A10 §15.3 (INFORMATIVE): the FIXED TRAIN calibration windows (the audit's 256 / 64
        # clips), banked by sha12 + window start. Missing windows are COUNTED, never refused:
        # the readout is informative and must not decide whether a run can train.
        _cal_pos, _cal_miss = _det_metrics.calib_indices(
            ds.index, lambda _e: ds._vis1_sha12[int(ds.episodes[_e].episode_id)])
        calib_stamp = {"artifact": _det_metrics.CALIB_WINDOWS_FILE,
                       "windows_sha256": _det_metrics.load_calib_windows()["windows_sha256"],
                       "n_listed": len(_cal_pos) + int(_cal_miss), "n_found": len(_cal_pos),
                       "role": "INFORMATIVE P = R gate only (A10 §15.3)"}
        if getattr(args, "det_presence_gates", None):
            det_gates, _dg_stamp = _det_metrics.load_head_gates(args.det_presence_gates)
            calib_stamp["presence_gates"] = _dg_stamp        # absent for a default run
            print("[v3] refcv7 per-head detection gates %s (file sha256 %s)"
                  % (det_gates, _dg_stamp["sha256"][:12]), flush=True)
        if getattr(args, "det_nms", None):          # refcv8 WP-C I1 (OPT-IN)
            det_nms_cfg, _dn_stamp = _det_nms.load_head_nms(args.det_nms)
            calib_stamp["det_nms"] = _dn_stamp            # absent for a default run
            print("[v3] WP-C per-head NMS %s (file sha256 %s)"
                  % (det_nms_cfg, _dn_stamp["sha256"][:12]), flush=True)
        if getattr(args, "det_zh_trust", None):     # refcv8 WP-C I2 (OPT-IN)
            det_zh_cfg, _dz_stamp = _det_zh.load_zh_trust(args.det_zh_trust)
            calib_stamp["det_zh_trust"] = _dz_stamp       # absent for a default run
            print("[v3] WP-C z/h range trust: near field %.1f m (file sha256 %s)"
                  % (det_zh_cfg["near_field_m"], _dz_stamp["sha256"][:12]), flush=True)
        if _cal_pos:
            calib_dl = torch.utils.data.DataLoader(
                torch.utils.data.Subset(ds, _cal_pos), batch_size=args.batch,
                shuffle=False, num_workers=0, drop_last=False)
        print("[v3] P0 calibration set: %d of %d TRAIN windows found"
              % (len(_cal_pos), len(_cal_pos) + int(_cal_miss)), flush=True)
    # launch-line P4: the run PRINTS its episode/window counts at start — the
    # only way a parity claim about the enumeration is checkable from the log.
    print(f"[v3] {len(eps)} episodes -> {len(ds)} windows "
          f"(window {cfg.core.window}, max_horizon 20, "
          f"image_hw {cfg.core.encoder.image_hw()}, "
          f"tac_vocab {cfg.tac_vocab_version})")
    # ---- held-out eval split (PI 2026-09-02: "an eval step at 100 step") ---
    # ⛔ THE LEAK THIS CLOSES, MEASURED: the v7.2 release splits 4,572 train /
    # 147 eval with ZERO intersection, but the raw B1 corpus is 4,713 = 4,572 +
    # 141 of those eval clips. Training on "all of B1" therefore trains on 141
    # eval clips, and every eval number off them would be optimistic and
    # inadmissible. The launch trains the 4,572 and evaluates the held-out set.
    eval_dl = None
    eval_win_dl = None
    if args.eval_cache and args.eval_every:
        # the SAME provider call the train side uses (refc_v3_train:680) —
        # a second construction path would be a second contract.
        from tanitad.data.v2_dataset import build_v2_providers
        e_eps = build_v2_providers([args.eval_cache], lru_size=args.v2_lru)
        overlap = ({int(e.episode_id) for e in eps}
                   & {int(e.episode_id) for e in e_eps})
        if overlap:
            raise SystemExit(
                f"[v3] ⛔ REFUSING: {len(overlap)} episodes appear in BOTH the "
                f"train cache and the eval cache. A held-out split that is not "
                f"held out measures memorisation.")
        e_ds = dcls(e_eps, **kw)
        e_ds.u8_frames = u8     # the eval decodes in the MAIN process: 4x less there too
        e_ds.newest_row_only = bool(_r9rig_on and u8)       # refcv9 S1: the held-out eval decodes ONE row, not 28 (OFF: False)
        if getattr(args, "pose_sync_sidecar", None):             # refcv8 X10: the eval GT rides the SAME clock
            eval_pose_sync_stats = e_ds.enable_pose_sync(args.pose_sync_sidecar)
        if args.eval_labels:
            from tanitad.data.v2_dataset import stable_episode_id
            e_lab, e_man = v7l.load_v7_labels(args.eval_labels,
                                              allow_oracle_nav=True)
            e_ds.v7_by_sid = {stable_episode_id(l.clip_id): l for l in e_lab}
            e_ds._v7_scope = r8train.v7_scope_for(v7l)        # refcv8 X4: the EVAL split's own policy
            e_ds.v7_dt = 0.1
            eval_clip_clock_stats = e_ds.enable_clip_clock(
                getattr(args, "clip_clock_sidecar", None))
            # ⛔ E2(b): the EVAL split never raises the cap -- its unverified clips are EXCLUDED
            # from the TACTICAL family (n + reason in config.json); the other families keep them.
            eval_clip_clock_stats["g3"] = e_ds.assert_label_clock_true(
                getattr(args, "clip_clock_sidecar", None), split="eval",
                synthetic=bool(getattr(args, "synth_episodes", 0)),
                max_unverified_frac=getattr(args, "label_clock_max_unverified", None),
                exclude_unverified_tactical=True)
            # the in-training eval sees the SAME nav source as training
            # (refused above when --eval-labels is missing)
            if nav_on:
                eval_nav_stats = e_ds.enable_nav_from_v7(e_man)
                # ⛔ THE EVAL DATASET IS HANDED THE TRAIN SPLIT'S NORMALISER,
                # NEVER ITS OWN. Fitting here would be a statistic fitted on
                # the data it is about to score.
                if getattr(args, "nav_args", False):
                    eval_nav_args_stats = e_ds.enable_nav_args(
                        stats=ds.nav_arg_stats)
            # ⭐⭐ D-TACGOAL-EVAL-1 — the eval dataset needs the goal-set
            # TARGET, for precisely the reason the WP-D block below needs
            # `bev_spec`, and it is here because arm `C_w0p05` of the
            # 2026-09-11 weight sweep DIED ON IT: 400/400 training steps
            # done, checkpoint written, then the step-400 eval raised the
            # REFUSE-DO-NOT-SKIP guard and the process exited 1 with no eval
            # row. `SystemExit` derives from BaseException, so the eval
            # block's `except Exception` cannot catch it
            # (`issubclass(SystemExit, Exception)` is False).
            # ⛔ WHY IT MATTERS BEYOND A DIAGNOSTIC: refcv6 arm C is
            # refcv5-v2's argv plus `--w-tac-goal`, and that argv carries
            # `--eval-every 500`. Arm C would have died at STEP 500 OF
            # 40,284.
            # ⛔ THE pos_weight AND class_mask ARE NOT REFITTED HERE. They
            # live on the MODEL and were fitted on the TRAIN split; fitting
            # them on the eval split would be a statistic fitted on the data
            # it is about to score. Only the TARGET is wired.
            # ⚠️ On an eval split whose records carry no goal token this is
            # still correct and still not a crash: every cell is IGNORE_W, so
            # `tac_goal_loss` returns a real 0.0 WITH `n_supervised == 0`
            # saying why — the documented control, never a silent skip.
            # ⭐ refcv6 §2b: the EVAL split is fed the same channel, or the
            # in-training eval would run a model whose condition is missing an
            # input it was trained with.
            e_ds.ego_history = bool(getattr(args, "ego_history", False))
            e_ds.r7_agent_future = (
                float(getattr(args, "w_r7_scorer", 0.0) or 0.0) > 0.0)
            # ⭐ refcv6 §4 rides the SAME eval wiring, and for the SAME reason
            # arm C_w0p05 died on it: the in-training eval calls
            # `compute_losses_v3`, whose refcv6 block REFUSES (SystemExit, so
            # `except Exception` cannot catch it) when `--w-tac-v6 > 0` meets
            # a batch with no `tac_goal_y`. Without this line a refcv6
            # tactical arm dies at the FIRST eval with the training compute
            # already paid for.
            if (float(getattr(args, "w_tac_goal", 0.0) or 0.0) > 0.0
                    or float(getattr(args, "w_tac_v6", 0.0) or 0.0) > 0.0):
                e_ds.tac_goal_targets = True
                e_ds.tac_goal_negatives = str(getattr(
                    args, "tac_goal_negatives", "measured"))
            # ---- refcv8 WP-B: the v9 EVAL release, joined + censused exactly like the train one ------------- #
            if getattr(args, "r8_v9_labels_eval", None):
                _j8e = r8train.load_v9_join(args.r8_v9_labels_eval, expect_md5=args.r8_v9_eval_md5,
                                            rc_variant=args.r8_rc_variant, lat_variant=args.r8_v9_lat_variant)
                e_ds.r8_nav_from_v9 = bool(getattr(args, "r8_nav_from_v9", False))
                _c8e = e_ds.enable_r8_v9(_j8e, targets=bool(getattr(args, "refcv8", False)))
                e_ds.r8_v9_cons = float(getattr(args, "w_r8_v9_cons", 0.0) or 0.0) > 0.0
                r8_v9_stats["eval"] = dict(_j8e.manifest,
                                           join={_k: _v for _k, _v in _c8e.items() if _k != "rows"})
                if getattr(args, "r8_speed_input", None) in r8train.R8_SPEED_PAST_ONLY:
                    eval_max_speed_v6_stats = e_ds.enable_r8_speed(args.r8_speed_input)
            # ⭐ E16 — the eval dataset is fed the SAME ceiling channel.
            # ⚠️ No normaliser is handed down and none is fitted: the ladder
            # is PINNED road law, not a statistic of the split, which is
            # exactly why quantizing to a fitted quantile was rejected.
            if getattr(args, "max_speed_input", False):
                eval_max_speed_stats = e_ds.enable_max_speed(
                    e_man, str(getattr(args, "max_speed_mode",
                                       msi.DEFAULT_MODE)))
            # ⛔ refcv6 §5 on the EVAL split, with its OWN sidecar. An eval
            # dataset fed no ceiling would run a model whose condition is
            # missing an input it was TRAINED with — a train/eval channel
            # mismatch that reads as a capability drop.
            # ⚠️ `--speed-max-sidecar-v6-eval` falls back to the train
            # sidecar ONLY when the eval labels are the same blob; otherwise
            # the reader's md5 guard refuses, which is the intended outcome.
            if (getattr(args, "max_speed_input_v6", False)
                    and getattr(args, "r8_speed_input", None) not in r8train.R8_SPEED_PAST_ONLY):
                _esc = str(getattr(args, "speed_max_sidecar_v6_eval", None) or args.speed_max_sidecar_v6)
                if getattr(args, "r8_speed_input", None) == r8train.R8_SPEED_LABEL:    # PI 2026-10-11
                    eval_max_speed_v6_stats = e_ds.enable_r8_speed_label(_esc, e_man)
                else:
                    eval_max_speed_v6_stats = e_ds.enable_max_speed_v6(_esc, e_man)
        # the eval sees the SAME label source as training, with its OWN
        # episode restriction -- and the SAME pad, so the two blocks are
        # directly comparable rather than two different paddings.
        if getattr(args, "agent_join", None):
            from train_p8_occupancy import JoinFileReader as _JFR
            # ⛔ `with_track_ids` MUST MATCH THE TRAIN READER (:6118). Without it
            # `lookup_track_ids` returns None for every eval window -- its own
            # docstring says so -- `__getitem__` falls to `zh_targets(t)`'s
            # all-False mask, and the eval reports `box3d_z` / `box3d_h` =
            # **0.0 with n_z = n_h = 0**: a zero that reads as PERFECT.
            # MEASURED 2026-09-18 by the 139-clip coverage pass, over 900 windows
            # on BOTH halves, while the TRAIN side of the SAME runs had
            # `box3d_n_z == box3d_n_matched` EXACTLY (23=23, 41=41, 34=34).
            # ⇒ the two readers are built in two places and only one carried the
            # flag; a default that silently disables supervision is worse than a
            # refusal, because nothing in the log says the term went dark.
            _e_rd = _JFR(args.agent_join,
                         episode_ids={int(e.episode_id) for e in e_eps},
                         with_rates=not bool(getattr(
                             args, "agent_join_no_rates", False)),
                         with_track_ids=bool(getattr(args, "join3d", None)))
            # ⭐ WP-D: the EVAL dataset is handed the SAME BEV spec as the
            # train dataset -- and NOT for symmetry.  ⛔ MEASURED 2026-09-07
            # by reading source before the first GPU-hour: without this line
            # `e_ds.bev_spec` stays None, the eval batch carries no `bev_occ`,
            # and `compute_losses_v3`'s REFUSE-DO-NOT-SKIP guard raises
            # **SystemExit** -- which derives from BaseException, so the eval
            # block's `except Exception` CANNOT catch it (verified:
            # `issubclass(SystemExit, Exception)` is False).  The run would
            # die at the FIRST eval with the compute already paid for -- the
            # `t1_eval` class where an analysis-time failure destroys a
            # completed rollout.
            # ⚠️ On an eval cache with NO join coverage this is still correct
            # and still not a crash: every frame is NO_LABEL, so the term is
            # the documented control -- loss exactly 0.0 with
            # `bev_n_supervised == 0` saying why, never a silent skip.
            if str(getattr(args, "bev_aux", "off")) != "off":
                e_ds.bev_spec = _bev_aux.PolarBEVSpec(
                    n_az=int(cfg.core.encoder.grid_shape[1]),
                    n_rng=int(getattr(args, "bev_aux_rng", 24)),
                    r_max_m=float(getattr(args, "bev_aux_rmax", 60.0)))
                e_ds.bev_occlusion = str(getattr(args, "bev_aux_occlusion",
                                                 "mask"))
            eval_agent_stats = e_ds.enable_agent_join(
                _e_rd, pad=int(ds.agent_pad),
                allow_legacy_ids=bool(getattr(
                    args, "agent_join_allow_legacy_ids", False)))
        # ---- refcv6 §2/§6 on the HELD-OUT split ------------------------- #
        # ⛔ Its own coverage census, never the train split's. The eval cache
        # is a different clip set, and quoting the train number for it is the
        # scope error this programme has measured in six other costumes.
        if getattr(args, "map_gt_root", None) \
                or getattr(args, "join3d", None):
            _e_clip, _e_ns = _clip_table_for_caches([args.eval_cache])
            if getattr(args, "map_gt_root", None) and _map_hires_on(args):
                # refcv7 NEW-2 + A6/A7: the 10 cm target only, standalone
                eval_map_fine_stats = e_ds.enable_map_hires(
                    _sem_fine.FineMapGTStore(
                        Path(args.map_gt_root),
                        max_open=int(getattr(args, "map_lru", 4) or 4),
                        extent=_mhr.declared_extent(args)),
                    _e_clip, _e_ns,
                    min_coverage=getattr(args, "map_min_coverage", None))
            elif getattr(args, "map_gt_root", None):
                eval_map_stats = e_ds.enable_map_gt(
                    _perception_targets.MapGTStore(
                        Path(args.map_gt_root),
                        max_open=int(getattr(args, "map_lru", 4) or 4)),
                    _e_clip, _e_ns,
                    min_coverage=getattr(args, "map_min_coverage", None))
            if getattr(args, "join3d", None) and e_ds.agent_join is not None:
                if e_ds.map_clip_of_ep is None:
                    e_ds.map_clip_of_ep, e_ds.map_n_stack = _e_clip, _e_ns
                eval_join3d_stats = e_ds.enable_join3d(require_join3d(
                    _agent_cuboid.open_join3d(
                        args.join3d, clips=set(_e_clip.values())),
                    args.join3d, len(set(_e_clip.values())), split="eval"))
        if getattr(args, "slot_vis1", False) and _vis1_sc is not None:
            eval_vis1_stats = e_ds.enable_vis1(_vis1_sc, split="eval")
        _bw.attach_dataset(e_ds, model, args)               # refcv9 T1: the EVAL forward is warped too, so the eval dataset carries the history (OFF: nothing)
        # FIXED **and REPRESENTATIVE** windows.
        # ⛔ shuffle=False ALONE IS A TRAP, and it bit this eval on its first
        # run: taking the first N windows takes them from the START of the
        # first episodes (window NOW ~0.7-2 s), and every v7.2 record is
        # anchored at t0 = 8.0 s with a +-2 s band — so `eval_lat_tac` read
        # exactly 0.0000, an eval that silently never measured the tactical
        # heads while reporting a clean number. ⇒ take a DETERMINISTIC RANDOM
        # subset (seeded, computed once) and iterate it in a fixed order: still
        # the same windows at every step, but drawn from the whole corpus.
        g_ev = torch.Generator().manual_seed(12345)
        n_need = args.eval_batches * args.batch
        perm = torch.randperm(len(e_ds), generator=g_ev)[:n_need].tolist()
        eval_dl = torch.utils.data.DataLoader(
            torch.utils.data.Subset(e_ds, perm),
            batch_size=args.batch, shuffle=False,
            num_workers=0, drop_last=True)
        print(f"[v3] held-out eval: {len(e_eps)} episodes -> {len(e_ds)} "
              f"windows, {args.eval_batches} fixed batches every "
              f"{args.eval_every} steps", flush=True)
        # ⭐ W-BOOTSTRAP: the SAME windows, in the SAME deterministic order, at
        # batch 1 -- so a 'batch mean' IS the window value and the rows can be
        # clustered by `episode_id` without decomposing the loss.
        if getattr(args, "eval_window_dump", None):
            eval_win_dl = torch.utils.data.DataLoader(
                torch.utils.data.Subset(e_ds, perm),
                batch_size=1, shuffle=False, num_workers=0, drop_last=False)
            print(f"[v3] eval WINDOW DUMP on -> {args.eval_window_dump} "
                  f"({len(perm)} windows, batch 1, separate pass)", flush=True)

    # ⛔ IN-FLIGHT BATCHES ARE THE SHM COST, NOT THE CLIP CACHE. MEASURED
    # 2026-09-02: two launches died on `Bus error ... out of shared memory`
    # even with file_system sharing. One collated batch is
    #   20 x window 8 x 9ch x 256 x 640 x 4B ~= 940 MB
    # so workers x prefetch_factor batches are in flight at once: 4 x 2 = 8
    # ~= 8 GB against a 24 GB /dev/shm, plus the eval loader's own. The knob
    # that actually bounds this is prefetch_factor, and it had been left at
    # torch's default of 2.
    pf = {"prefetch_factor": args.prefetch_factor} if args.workers > 0 else {}
    if args.workers > 0:
        print(f"[v3] loader: workers={args.workers} prefetch={args.prefetch_factor}"
              f" -> <={args.workers * args.prefetch_factor} batches in flight",
              flush=True)
    # ⭐ The in-flight bytes are COMPUTED and PRINTED (and stamped into
    # config.json) so the shm budget is checkable from train.log: frames +
    # future_frames per collated batch = B x (window + max_horizon) x C x H x W
    # x (1 B uint8 | 4 B fp32). At the live shape (20 x 28 x 9 x 256 x 640)
    # that is 3.30 GB fp32 / 0.83 GB uint8 per batch — the two /dev/shm
    # segments MEASURED per worker on 2026-09-02 (2,359,296,064 B and
    # 943,718,464 B) are exactly these two tensors plus a 64 B header each.
    _h, _w = cfg.core.encoder.image_hw()
    frame_batch_bytes = (args.batch * (1 if ds.newest_row_only else cfg.core.window + kw["max_horizon"])
                         * cfg.core.encoder.in_channels * _h * _w
                         * (1 if u8 else 4))
    n_flight = args.workers * args.prefetch_factor if args.workers > 0 else 1
    print(f"[v3] u8_batches={u8}: frames+future_frames = "
          f"{frame_batch_bytes / 1e9:.3f} GB per collated batch "
          f"({'uint8' if u8 else 'float32'}), <= {n_flight} in flight "
          f"-> ~{n_flight * frame_batch_bytes / 1e9:.2f} GB", flush=True)
    # ⛔ NOT `shuffle=True`: its permutation comes from the global RNG, which a relaunch
    # re-seeds, so every resume replayed the start of the epoch. See ResumableEpochSampler.
    _bda.attach_dataset(ds, model, args)    # refcv9 C3B: B1's depth targets are built in the DataLoader workers (ds._r9_bd; OFF: nothing)
    _p3f.attach_dataset(ds, model, args)    # refcv9 C4: B2's / B2c's targets are built in the DataLoader workers (ds._r9_p3; OFF: nothing)
    _bw.attach_dataset(ds, model, args)     # refcv9 T1: the history (past frames + past poses) is read in the DataLoader workers (ds._r9_bw; OFF: nothing)
    _r10b_stats = _r10b.attach_dataset(ds, args, _clip_table_for_caches(args.v2_cache)[0] if _r10b.is_on(args) else {})    # refcv10 R10-BEV: the NAVSIM BEV-semantic labels, joined on (clip, raw row) for EVERY window at launch (ds._r10_bev; OFF: nothing, no manifest read)
    _r10w_stats = _r10w.attach_dataset(ds, args, _clip_table_for_caches(args.v2_cache)[0] if _r10w.is_on(args) else {})    # refcv10 P1 R10-WPS: the NAVSIM scene labels, joined on clip for EVERY window at launch (ds._r10_wps; OFF: nothing, no store read)
    _train_sampler = ResumableEpochSampler(len(ds), int(args.seed), int(args.batch))
    dl = torch.utils.data.DataLoader(
        ds, batch_size=args.batch, sampler=_train_sampler, num_workers=args.workers,
        **pf,
        drop_last=True, persistent_workers=args.workers > 0)

    withheld_stamp = _apply_withheld_bank(model, args, eps, device)

    _r10_attach_resolver(model, args, _r10_cfg)          # refcv10 R10-SCR: the clip -> (token, metric-cache path) resolver (reads data; heads + labeller are attached above, before the data source)
    opt = build_optimizer(model, args)
    # ⛔ THE RECIPE IS CHECKED ON THE OBJECT THAT WILL RUN, AT STARTUP. See
    # `assert_optimizer_matches_recipe`: the 2026-09-22 review measured the encoder
    # multiplier destroyed every step while config.json stamped it, and no guard saw it.
    assert_optimizer_matches_recipe(opt, args, model=model)
    sched = _lrs.make_sched(args)          # refcv9 C6: cosine (bit-identical to the lambda this replaced) | wsd
    _sched_probe = _lrs.assert_sched_matches_args(sched, args)    # G-DVB (lr_schedule / wsd_decay_steps): the BUILT sched against argv

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    ck = out_dir / "ckpt.pt"
    _wsd_branch = _lrs.stage_branch(args, out_dir, _wsd_src)     # refcv9 C6: a branch's stable ckpt becomes THIS run's ckpt.pt (no flag: None)
    _data_order = {"scheme": ResumableEpochSampler.SCHEME, "seed": int(args.seed),
                   "resumed_from": None, "legacy_checkpoint": False}
    # K2DC: the controller the argv declares (None = OFF: nothing is attached, the tip's constant weight). Built BEFORE the resume block
    # (the checkpoint's `map_dose_ctl` is restored into it there) and BEFORE G-DVB (which reads it off the model).
    _dose = _mdc.controller_for(args)
    _dose_groups = {}
    if _dose is not None:
        model._map_dose_ctl = _dose
        _dose_groups = _mdc.groups_for(model, _dose)
    # refcv10 R10-BEV dose: the SECOND controller (the r10_bev_sem term; None = OFF: nothing attached, `--w-r10-bev-sem` stays a constant). Same place, same reason as K2DC's.
    _bdose = _bdc.controller_for(args)
    _bdose_groups = {}
    if _bdose is not None:
        setattr(model, _bdc.MODEL_ATTR, _bdose)
        _bdose_groups = _bdc.groups_for(model, _bdose)
    # refcv10 P4 dose: the GENERAL controller over --r10-dose-terms (None = OFF: nothing attached, every weight stays its constant). Same place, same reason as K2DC's / R10-BEV's.
    _rdose = _r10d.controller_for(args, TRAJ_WEIGHT)
    _rdose_groups = {}
    if _rdose is not None:
        setattr(model, _r10d.MODEL_ATTR, _rdose)
        _rdose_groups = _r10d.groups_for(model, _rdose)
    _fam1.attach_weight(model, args)      # FAM-1 FL2: the weight / ref path the loss and G-DVB read (OFF: no attribute); the replays call the same hop
    _fam1.attach_anchor(model, args)      # FAM-1 FL2: theta_0 from --r9-trunk-l2sp-ref, frozen (train() only; OFF: nothing)
    _fam1.anchor_check(model, args)       # FAM-1 FL2: the anchor covers exactly the trainable core.encoder tensors, is frozen and is not in the state_dict
    _ema_resume = _b1_resume = None       # refcv8 R8-WARMUP: what the resumed checkpoint carries
    _r9pj_warm = None                     # refcv9 PR: the exempt warm-restart record (None: strict resume, or a fresh start)
    _r10_warm = None                      # refcv10 R10-SCR: the exempt warm-restart record (None: strict resume, or a fresh start)
    _r10b_warm = None                     # refcv10 R10-BEV: the exempt warm-restart record (None: strict resume, or a fresh start)
    _r10w_warm = None                     # refcv10 P1 R10-WPS: the exempt warm-restart record (None: strict resume, or a fresh start)
    _wpi_warm = None                      # refcv10 P3 --wp-index: the exempt warm-restart record (None: strict resume, or a fresh start)
    _rng_resume = None                    # RNG-RESUME: ckpt["rng"] of the checkpoint this run resumes (None: fresh, or an OLD checkpoint)
    if ck.exists():
        state = torch.load(ck, map_location=device, weights_only=False)
        _ema_resume, _b1_resume = _resume_ema_guard(state, args)     # refuses a mismatch BEFORE any state is loaded
        _resume_p10_guard(state, model)                              # v8F alpha-1: the same P10, or REFUSE
        _fam1.drop_dose_state(state, args)                           # FAM-1 FL1: its controller-ON source ckpt carries a controller state this launch deliberately drops (detach + no controller only; else nothing)
        _mdc.resume_guard(state, _dose)                                # K2DC: controller ON needs the checkpoint's state (restores w_eff), OFF refuses one; BEFORE any state is loaded
        if _r10_cfg.enabled and _r10b.is_on(args):               # R10 stack merge: ONE warm-restart branch per launch; the two levers are separate arms
            raise SystemExit("[r10] --online-pdm-scorer (R10-SCR) and --r10-bev-sem (R10-BEV) are separate arms: launch ONE (the warm restart admits one head set)")
        if str(getattr(args, "wp_index", "off")) != "off" and (_r10_cfg.enabled or _r10b.is_on(args) or _r10w.is_on(args)):               # refcv10 P3: the same rule -- `--wp-index on` is its own arm (the warm restart admits ONE head set)
            raise SystemExit("[p3-wpi] --wp-index on is a separate arm from R10-SCR / R10-BEV / R10-WPS: launch ONE (the warm restart admits one head set)")
        if _r10w.is_on(args) and (_r10_cfg.enabled or _r10b.is_on(args)):               # refcv10 P1: the same rule, for the third head set
            raise SystemExit("[r10] --r10-wps is a separate arm from R10-SCR / R10-BEV: launch ONE (the warm restart admits one head set)")
        _bdc.resume_guard(state, _bdose, warm_restart=bool(_r10b.is_on(args) and not _r10bres.state_has_new_keys(state)))     # R10-BEV dose: the same, with the ONE exemption of the head's own warm restart (A1's ckpt predates the controller)
        _r10d.resume_guard(state, _rdose, warm_restart=bool((_r10_cfg.enabled and not _r10res.state_has_new_keys(state)) or (_r10b.is_on(args) and not _r10bres.state_has_new_keys(state))
                                                              or (_r10w.is_on(args) and not _r10wres.state_has_new_keys(state))))     # refcv10 P4 dose: the same, with the ONE exemption of a head set's own warm restart (its ckpt predates the controller)
        if _r10_cfg.enabled and not _r10res.state_has_new_keys(state):
            # refcv10 R10-SCR: A1's ckpt.pt has no scorer heads -- the ONE declared exemption (refcv10_resume), nothing else relaxes
            _r10_warm = _r10res.warm_resume(model, opt, state)
            print("[r10] warm restart: %d new `%s*` tensors admitted, optimiser re-keyed by position" % (
                _r10_warm["n_new_keys"], _r10res.NEW_PREFIX), flush=True)
        elif _r10b.is_on(args) and not _r10bres.state_has_new_keys(state):
            # refcv10 R10-BEV: A1's ckpt.pt has no BEV semantic head -- the ONE declared exemption (refcv10_bev_resume), nothing else relaxes
            _r10b_warm = _r10bres.warm_resume(model, opt, state)
            print("[r10-bev] warm restart: %d new `%s*` tensors admitted, optimiser re-keyed by position" % (
                _r10b_warm["n_new_keys"], _r10bres.NEW_PREFIX), flush=True)
        elif _r10w.is_on(args) and not _r10wres.state_has_new_keys(state):
            # refcv10 P1 R10-WPS: A1's ckpt.pt has no waypoint scene heads -- the ONE declared exemption (refcv10_wps_resume), nothing else relaxes
            _r10w_warm = _r10wres.warm_resume(model, opt, state)
            print("[r10-wps] warm restart: %d new `%s*` tensors admitted, optimiser re-keyed by position" % (
                _r10w_warm["n_new_keys"], _r10wres.NEW_PREFIX), flush=True)
        elif str(getattr(args, "wp_index", "off")) != "off" and not _wpires.state_has_new_keys(state):
            # refcv10 P3: A1's ckpt.pt has no `wp_index` bias heads -- the ONE declared exemption (refcv10_wpi_resume), nothing else relaxes
            _wpi_warm = _wpires.warm_resume(model, opt, state)
            print("[p3-wpi] warm restart: %d new `*%s*` tensors admitted, optimiser re-keyed by position" % (
                _wpi_warm["n_new_keys"], _wpires.MARK), flush=True)
        elif _r9p.joint_on(args) and not _r9pres.state_has_new_keys(state):
            # refcv9 PR: the WSD branch source's ckpt.pt has no `r9_prog.*` head -- the ONE declared exemption (refcv9_prog_resume), nothing else relaxes
            _r9pj_warm = _r9pres.warm_resume(model, opt, state)
            print("[r9-prog] warm restart: %d new `r9_prog.*` tensors admitted, source optimiser groups loaded, head group fresh" % (
                _r9pj_warm["n_new_keys"],), flush=True)
        else:
            model.load_state_dict(state["model"])          # strict — resume exact
            opt.load_state_dict(state["opt"])
        step = int(state["step"])
        print(f"[v3] resumed {args.arm} at step {step}")
        _data_order.update(resume_data_position(state, _train_sampler, len(ds),
                                                args.batch))
        _data_order["resumed_at_step"] = step
        # ⭐ RNG-RESUME: the streams are restored LATER (just before the first step, see `rng_state_restore`'s call), because
        # `iter(dl)` and every other launch-time call still consumes the freshly seeded stream. An OLD checkpoint is named.
        _rng_resume = state.get(RNG_CKPT_KEY)
        _data_order["rng"] = {"schema": RNG_SCHEMA, "in_ckpt": _rng_resume is not None}
        if _rng_resume is None:
            print(f"[v3] ⚠️ RESUMED FROM A ckpt.pt WITHOUT RNG STATE (missing key: {RNG_CKPT_KEY!r}; ckpt keys "
                  f"{sorted(state)}): the random streams restart from --seed {int(args.seed)}, so this relaunch is NOT "
                  f"bit-equal to the uninterrupted run (dropout / diffusion noise / sampler draws differ from step "
                  f"{step} on).", flush=True)
    # refcv8 WP-B: --init-from (the warm start). A run that RESUMES its own ckpt.pt ignores it (resume wins).
    _init_stamp = None
    if getattr(args, "init_from", None):
        if ck.exists():
            _init_stamp = {"path": str(args.init_from), "applied": False,
                           "why": "resumed this run's own ckpt.pt (resume wins)"}
        else:
            # refcv9 FULL-WARM: BOTH warm starts admit the declared refcv9 modules (banded head, B3 DN, own encoder, B1 / B2 / B2c aux heads,
            # T1 fuse) through ONE list, `refcv9_perc_rig.refcv9_warm_exemptions`; config.json["init_from"] records them (`r9_declared_new`)
            _init_stamp = dict((_r9rig.warm_start_perc_rig if _r9rig_on else r8train.warm_start_from)(model, args.init_from),
                               applied=True)
            print("[v3] warm start from %s (md5 %s, source step %s): %d keys loaded, %d new refcv8 keys, "
                  "optimiser fresh" % (args.init_from, _init_stamp["md5"][:8], _init_stamp["source_step"],
                                        _init_stamp["n_loaded"], _init_stamp["n_new_refcv8_keys"]), flush=True)
    # ⛔⛔ G-DVB (SPEC_REFCV7 §2): ARGV against the BUILT model, skipping the config in between.
    # `assert_seams_are_built` below compares the stamp (built FROM the config) with the model,
    # so a lever lost between argv and the config is lost from both and they agree -- that is
    # how refcv6-r101-s0 passed with `--equalize-bottom-rows 43` and an un-equalised trunk.
    # Here -- after the withheld bank, the optimizer and any resume, BEFORE the seam stamp,
    # config.json and the first step -- every registered lever is read off the modules, and any
    # mismatch REFUSES.
    # ⭐ PI D-R9-MAPHEAD-PRECISION: the frozen planner IS the shipped one -- every tensor against --init-from (the
    # shipped EMA model) bit for bit (fresh: all of them; resume: the frozen ones), then the guard that re-reads the
    # frozen tensors at every logged / saved step. OFF: nothing runs.
    _mof_guard = _mof_src = None
    if _mof_rec is not None:
        _mof_src, _mof_rec["init_from"] = _mof.load_source(args.init_from)
        _mof_rec["init_from"]["verify"] = _mof.verify_against_source(model, _mof_src, fresh=not ck.exists(),
                                                                     modules=_mof_mods, declared=_mof_decl)
        _mof_guard = _mof.FrozenStateGuard(_mof_src, modules=_mof_mods, declared=_mof_decl)
        print("[%s] --init-from %s (md5 %s, kind %s, step %s): %s over %d keys" % (
            _mof_tag, args.init_from, _mof_rec["init_from"]["md5"][:8], _mof_rec["init_from"]["kind"],
            _mof_rec["init_from"]["step"], _mof_rec["init_from"]["verify"]["result"],
            _mof_rec["init_from"]["verify"]["checked_keys"]), flush=True)
    _dvb.refuse_on_mismatch(model, args, build_parser(), where="train")
    if _dose is not None:                       # K2DC: G-DVB read model._w_map_hires == argv's INITIAL weight; from here the run's weight is the controller's (a resume: the checkpoint's)
        model._w_map_hires = float(_dose.w_eff)
    if _bdose is not None:                      # R10-BEV dose: G-DVB read model._w_r10_bev_sem == argv's INITIAL weight; from here the weight is the controller's (a resume: the checkpoint's)
        setattr(model, _bdc.WEIGHT_ATTR, float(_bdose.w_eff))
    if _rdose is not None:                      # refcv10 P4 dose: G-DVB read every dosed term's model._w_* == argv's INITIAL weight; from here the weights are the controller's (a resume: the checkpoint's)
        _r10d.sync_weights(model, _rdose)
    # ⛔ M18: the record is CHECKED before it is written. A knob that does not
    # reach config.json refuses the run here, not in an audit months later.
    _seams = _seam_stamp(cfg, args)
    _seams["agent_rig_camera"].update(
        assert_rig_camera_covers(model, ds, args))
    _seams["agent_ground_prior_probe"] = _ground_probe
    # ⭐ D-TACGOAL-1 / D-ROLL-1h: the record states the FACT, read off the
    # constructed module -- never re-derived from the config, which is
    # intent. Same idiom as `agent_rig_camera` two lines up.
    _seams["tac_goal_tok_head"]["built"] = (
        getattr(model, "tac_goal_tok_head", None) is not None)
    _seams["max_speed_input"]["built"] = (
        getattr(model, "max_speed_cond", None) is not None)
    # ⛔ refcv6 §4/§5: read off the BUILT OBJECT, never re-derived from cfg —
    # the `param_breakdown_v3` idiom, and the reason is the `--image-hw`
    # post-mortem: a second copy of the build condition is how a record drifts
    # from the model it claims to describe.
    # ⭐ refcv6 coupling (1): the FACT, read off the constructed decoder.
    _seams["bev_coupling"]["built"] = (None if getattr(model.core, "_perc_rig", False)     # refcv9 C7: no decoder built
                                       else model.core.decoder.bev_coupling_provenance())
    _seams["tac_decoder_v6"]["built"] = (
        getattr(model, "tac_decoder_v6", None) is not None)
    if getattr(model, "tac_decoder_v6", None) is not None:
        # ⭐ THE PARAMETER LEDGER, IN THE RUN RECORD. The whole defect was
        # 2,262,020 parameters nobody could see from the artifact.
        _seams["tac_decoder_v6"]["param_breakdown"] = \
            model.tac_decoder_v6.param_breakdown()
        _seams["tac_decoder_v6"]["provenance"] = \
            model.tac_decoder_v6.provenance()
        _seams["tac_decoder_v6"]["loss_weights"] = \
            v6tac.TacticalLossWeights().to_dict()
    # ⭐ H-BOXCLS-1: `built` is the digest of the tensor the MODEL CARRIES, computed by
    # `cls_weight_digest` off `model._cls_class_weight` -- never re-read from the artifact.
    # ⛔ That distinction IS the check: re-reading the file would agree with itself forever
    # and could not see a flag that parsed but never reached the loss, which is precisely the
    # defect `305debd` fixed for `occ_from_geometry`.
    _cwv = getattr(model, "_cls_class_weight", None)
    _seams["agent_cls_weight"]["built"] = (
        None if _cwv is None else _agent_slots.cls_weight_digest(_cwv))
    _seams["max_speed_onehot_v6"]["built"] = (
        getattr(model, "max_speed_1h_v6", None) is not None)
    assert_knobs_stamped(args, _seams)
    # ⛔ ...and the record is checked against the MODEL, not only against
    # the config that produced it. A config is intent; only the built
    # modules are fact. See `assert_seams_are_built`.
    assert_seams_are_built(model, _seams)
    _run_config = {
        "arm": args.arm, "seed": args.seed, "argv": sys.argv[1:],
        **_lrs.config_stamp(args, _wsd_branch), "lr_factor_probe": _sched_probe,    # refcv9 C6: schedule, decay length, branch source (path, md5, step)
        # ⭐ the backend setting as it IS, read back -- not the flag that asked for it
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        # ⭐ the backbone levers as the BUILT trunk reports them (`bn_folded`, `bn_pinned`,
        # `chunk_ckpt`, `bf16`, `channels_last`) -- the seam stamp says what was asked for
        "trunk_memory_levers": _trunk_levers_built(model),
        # ⭐ whether this process RESUMED, and where in the data order it picked up
        "data_order": _data_order,
        # ⭐ A7: `null` is the baseline (no recalibration) and is distinguishable
        # from a trainer that predates the flag -- the `refcv6: null` convention.
        "trunk_bn_recalib": None,
        # ⭐ G-DVB passed (it refuses otherwise): what it compared, for the record
        "declared_vs_built": {"registry_entries": len(_dvb.REGISTRY),
                              "built_checks": sum(1 for _l in _dvb.REGISTRY.values()
                                                  if _l.kind in ("built", "loss")),
                              "mismatches": 0,
                              # batch 3 (a): the modules this build froze BY DESIGN, and why
                              "grad_unreachable": _dvb.declared_grad_unreachable(model),
                              "module": "tanitad/train/declared_vs_built.py"},
        # ⛔ D3: what this run declares it LOGS -- held against metrics.jsonl at the first row
        "grad_reach_logging": _grad_reach_declaration(model, args),
        # ⛔ `argv` records what was TYPED and the seam stamps record what
        # was BUILT; neither says whether each weight's loss term is
        # actually reached. A run record that does not carry its effective
        # weights cannot be audited afterwards.
        "effective_weights": effective_weights_stamp_v3(args, echo=True),
        "registered_delta": {k: [repr(a), repr(b)]
                             for k, (a, b) in delta.items()},
        "param_breakdown": v3.param_breakdown_v3(model),
        "goal_provenance": refc.RefCModel.goal_provenance(),
        "provenance_roles": model.provenance_roles(),   # v4: INSTANCE call —
        # the refused edge differs between v3 (v0) and v4 (future ego),
        # so a static declaration could not tell the two arms apart, which
        # is exactly the "declared provenance" failure the audit exists for.
        "horizons": list(cfg.core.trajectory.horizons),
        # ⭐⭐ THE SELECTION / VOCABULARY STAMP. MEASURED 2026-09-04: refcv3's
        # config.json recorded NEITHER, so its own artifact cannot answer
        # "which anchor vocabulary?" or "how wide was the reach band?" — and
        # the answer to the first was `default_anchors` (SYNTHETIC), whose
        # oracle-in-vocabulary ADE 0-2 s is 1.0882 m against 0.3796 m for the
        # data-driven set and 0.6843 m for a single straight line. A silent
        # fallback to the synthetic default is exactly what an unstamped run
        # cannot rule out afterwards, so it is stamped here by CONTENT
        # (sha256 + shape), not by the presence of a path.
        "anchors": (None if _r9rig_on else _anchor_stamp(      # refcv9 C7: the rig builds no decoder, hence no vocabulary
            getattr(args, "anchors", None), model.core.decoder.anchors,
            model.core.decoder.anchor_controls
            if getattr(model.core.decoder, "anchor_v0_cond", False) else None,
            getattr(args, "anchor_control_units", None) or "kappa",
            art=art)),
        # ⭐⭐ THE SEAM STAMP (2026-09-05). MEASURED 2026-09-04: none of the
        # hierarchy-seam booleans were in config.json at any nesting level,
        # so the live arm could not rebuild its own model config from its
        # own record. `_seam_stamp` names each one.
        "seams": _seams,
        # ⭐ H-EGO-LIT-4: the withheld-row bank policy, with the random
        # control's marginal on record.
        "withheld_bank": withheld_stamp,
        "selection": {
            "sel_reach_clamp": bool(cfg.core.sel_reach_clamp),
            "sel_accel_max": float(cfg.core.sel_accel_max),
            # ---- refcv5 P14 --------------------------------------------- #
            # ⛔ STAMPED BECAUSE THE ABSENCE OF THIS ROW IS HOW THE DEFECT
            # SURVIVED. refcv5's `config.json` recorded `sampler: ddim` and
            # `sampler_train_t_max: 50` and said NOTHING about what ranked the
            # fan, so a reader had no way to tell a sampled-and-ranked arm from
            # a sampled-then-ranked-by-a-stale-score arm. `sampler_ranks_the_fan`
            # is the one key that separates them and it lived only in per-batch
            # telemetry, which nobody re-reads.
            "sel_refined": bool(getattr(cfg.core, "sel_refined", False)),
            "sel_score_emitted": bool(getattr(cfg.core, "sel_score_emitted",
                                              False)),
            "sel_score_emitted_t": int(getattr(cfg.core,
                                               "sel_score_emitted_t", -1)),
            "sel_score_emitted_t_source": str(
                getattr(args, "sel_score_emitted_t_source", "operator")),
            # The single fact a reader needs, precomputed, in the CONFIG.
            "sampler_ranks_the_fan": bool(
                getattr(cfg.core, "sel_refined", False)
                and getattr(cfg.core, "sel_score_emitted", False)),
            "p14_note": (
                "sampler_ranks_the_fan is False unless BOTH sel_refined and "
                "sel_score_emitted are set. False means the emitted fan was "
                "ranked by a score computed before any sample was drawn. "
                "MEASURED ceiling on the banked fan (n=881/40 ep, paired "
                "episode-cluster bootstrap): base 0.4728 -> 0.1914 m ADE "
                "(+0.2813, CI [+0.2127,+0.3543]), a >2x-better trajectory in "
                "the fan on 41.09 % of windows; xl +0.3075 m, 45.40 %."),
            "horizon_s": float(cfg.core.selection().horizon_s),
            "band_ms": float(cfg.core.sel_accel_max
                             * cfg.core.selection().horizon_s),
            "note": ("horizon_s is DERIVED from max(horizons); the 72.08 % / "
                     "77.28 % kill statistics quoted elsewhere are 2 s numbers "
                     "and do NOT hold here (re-derived 2026-09-04)."),
        },
        "goal_tau_steps": list(cfg.goal_tau_steps),
        "admission_sigma_m": cfg.admission_sigma_m,
        # ⭐⭐ THE EGO STAMP (v4). refcv3 recorded NEITHER ego knob, so a
        # finished run cannot answer "was the speed masked?" from its own
        # artifact - and that answer changes what every longitudinal number
        # MEANS. A run's config.json is the only durable record it has.
        "ego": {
            "ego_state_inject": bool(getattr(cfg, "ego_state_inject", False)),
            "echo_base": bool(getattr(cfg, "echo_base", False)),
            "ego_valid_channel": bool(cfg.core.ego_valid_channel),
            "ego_dropout": float(cfg.core.ego_dropout),
            "tactical_speed_input": bool(cfg.core.tactical_speed_input),
            "channels": (["v0", "a_long", "yaw_rate", "curvature", "keep"]
                         if getattr(cfg, "ego_state_inject", False)
                         else ["v0"]),
            "derivation": ("t0 = last OBSERVED frame; a_long = corpus ax "
                           "(actions[:,-1,1]); curvature = tan(steer)/2.9 "
                           "(actions[:,-1,0]); yaw_rate = v0*curvature. NO "
                           "finite differencing, NO future read."),
            "wheelbase_mode": "const2p9",
        },
        # ⭐ THE RUNG, STAMPED. `--size` decides ~4x of the parameter count and
        # was recorded NOWHERE, so a finished run could not say which rung it
        # was — and with a VALIDATION-RIG rung now reachable by name, an
        # unstamped run is one whose numbers cannot be told apart from a
        # registered arm's. `rig_rung: true` is the refusal token: nothing
        # carrying it may enter MODEL_REGISTRY.md.
        "size": args.size,
        "rig_rung": bool(args.size in v3.V3_RIG_SIZES),
        # ⛔ the deliberate-regression stamp. A run whose frames were
        # ablated is a GATE CONTROL; its numbers are not the model's and the
        # artifact must say so on its own.
        "ablate_frames": bool(args.ablate_frames),
        # the 2026-09-01 B1-readiness fields — the config.json is the ONLY
        # durable record of what corpus/geometry/vocab a run actually used.
        "image_hw": list(cfg.core.encoder.image_hw()),
        "tac_vocab_version": cfg.tac_vocab_version,
        "v2_cache": args.v2_cache, "require_parity": bool(args.require_parity),
        "v2_parity": v2_parity,
        # --u8-batches (2026-09-02): the in-flight dtype and its per-batch
        # frame bytes — a relaunch arm must be identifiable from its record.
        "u8_batches": u8,
        "frame_batch_bytes_est": frame_batch_bytes,
        # --nav-from-v7 (E-ARCH-NAVSRC-1): the nav SOURCE is stamped EITHER
        # way, so an arm is identifiable from its own artifacts
        # (C-NAV-SOURCE-DIVERGENCE). `v7_labels` is the label manifest —
        # md5 + the allow_oracle_nav stamp — None without --v7-labels.
        "nav_from_v7": nav_on,
        "nav_cmd_derivation": (NAV_FROM_V7_DERIVATION if nav_on
                               else NAV_V1_DERIVATION),
        "nav_from_v7_stats": ({"train": nav_stats, "eval": eval_nav_stats}
                              if nav_on else None),
        # ⭐⭐ D-TACGOAL: WHAT THE GOAL HEAD WAS ACTUALLY TRAINED ON.
        # The per-token census, the class mask with its REASONS, and the
        # split-fitted pos_weight. ⛔ None when the channel is off, so the
        # record distinguishes "not asked for" from "asked for and empty".
        "w_tac_goal": float(getattr(args, "w_tac_goal", 0.0) or 0.0),
        "tac_goal_stats": tac_goal_stats,
        # ⭐ D-GSTR-1 P3 (E13b): the nav ARGS channel. ⛔ A tensor carries its
        # UNITS or it is inadmissible — the raw slots are METRES and SECONDS,
        # the normaliser is fit-split-only, and `window_real_distance_frac`
        # is the number that decides whether the channel carries information
        # at all (69.97 % of train RECORDS present distance 0.0).
        "nav_args": bool(getattr(args, "nav_args", False)),
        "nav_args_stats": ({"train": nav_args_stats,
                            "eval": eval_nav_args_stats}
                           if getattr(args, "nav_args", False) else None),
        # ⭐⭐ E16 — the max-speed channel's own census, so an arm is
        # identifiable from its own artifacts. ⛔ `window_ceiling_frac` is
        # THE number that decides whether the channel carried information;
        # `provenance: ego-future` inside `meta` is the caveat any result
        # must be read against.
        "max_speed_input": bool(getattr(args, "max_speed_input", False)),
        "max_speed_mode": (str(getattr(args, "max_speed_mode",
                                       msi.DEFAULT_MODE))
                           if getattr(args, "max_speed_input", False)
                           else None),
        "max_speed_stats": ({"train": max_speed_stats,
                             "eval": eval_max_speed_stats}
                            if getattr(args, "max_speed_input", False)
                            else None),
        # ⭐⭐ E16 — THE PROVENANCE STAMP, and the PI's binding condition on
        # using this channel at all (2026-09-10). It names the SOURCE FIELD,
        # the WINDOW and the word `oracle`, exactly as `nav_cmd_derivation`
        # above does for the nav token — the same class of signal, an INPUT
        # simulating a vehicle service, never a training signal.
        # ⛔ `_assert_speed_max_stamp` below REFUSES TO START a --max-speed-input
        # run that would reach this point without it, and refuses the mirror
        # case (stamp present, flag off). ⛔ NO CAPABILITY CLAIM MAY BE
        # CREDITED TO THIS CHANNEL WITHOUT THIS STRING BESIDE IT.
        "speed_max_derivation": (SPEED_MAX_DERIVATION
                                 if getattr(args, "max_speed_input", False)
                                 else None),
        # ⚠️ A synthetic corpus whose episode ids were stamped from REAL label
        # clip_ids so the v7/v8 join could hit. Frames are still synthetic —
        # recorded so such a run can never be mistaken for a trained arm.
        "synth_clip_ids_from_labels": synth_clip_ids_from_labels,
        "v7_labels": v7_manifest,
        # ⭐ H-NT-DECIDE-1: the NavSim held-out guard census and the window filter ({} = not requested).
        "nt_decide": {"heldout_guard": nt_guard_stats, "window_starts": nt_window_stats,
                      "r8_speed_unknown_always": bool(getattr(args, "r8_speed_unknown_always", False))},
        # ⭐ refcv5 WP-6: WHICH labels the detector saw, and HOW MANY windows
        # actually carried one. A run that stamps `w_agent > 0` without this
        # cannot say whether its detector was supervised on 100 % or 3 % of
        # its windows -- and those are different experiments.
        "agent_join": str(getattr(args, "agent_join", None) or "") or None,
        # ⛔ M18: WHICH artifact the join's digest covers, and whether this run
        # actually checked it. A hash without its artifact scope is a number,
        # not a verification, so the run records the scope it verified under
        # -- or the reason it verified nothing.
        "agent_join_digest": join_digest,
        "agent_join_stats": ({"train": agent_stats, "eval": eval_agent_stats}
                             if agent_stats is not None else None),
        # ⭐⭐ refcv7 A9: the refined slot heads AS BUILT, and the VIS-1 sidecar BY DIGEST.
        # ⛔ `None` for a pre-A9 arm, so its record differs by nothing a comparison acts on.
        "slot_refine": _slot_refine_block(args, model),
        **({"r9_box_b3": _bbf.stamp(model, args)} if _bbf.is_any(args) else {}),     # refcv9 B3; absent for a default run
        **({"r9_box_depth_aux": _bda.stamp(model, args)} if _bda.is_on(args) else {}),   # refcv9 C3; absent for a default run
        **({"r9_box_persp_aux": _p3f.stamp(model, args)} if _p3f.is_persp(args) else {}),   # refcv9 C4 (B2); absent for a default run
        **({_bc5.STAMP_KEY: _bc5.stamp(model, args)} if _bc5.is_any(args) else {}),         # refcv9 C5-REST (B4); absent for a default run
        **({"r9_box_bev2_aux": _p3f.stamp(model, args)} if _p3f.is_bev2(args) else {}),     # refcv9 C4 (B2c); absent for a default run
        **({"r9_bev_warp": _bw.stamp(model, args)} if _bw.is_on(args) else {}),     # refcv9 T1; absent for a default run
        **({"r9_hist_supervise_geom": _bw.geom_stamp(model, args)} if _bw.geom_on(args) else {}),     # refcv9 T1v; absent for a default run
        **({_r9ph.STAMP_KEY: _r9ph.stamp(model, args)} if _r9ph.is_on(args) else {}),     # refcv9 C10; absent for a default run
        "vis1": ({"sidecar": vis1_stamp, "rule": _vis1.vis1_rule_dict(),
                  "train": vis1_stats, "eval": eval_vis1_stats, "calib": calib_stamp}
                 if vis1_stamp is not None else None),
        # ⭐⭐ refcv6 §2/§6. ⛔ `None` when both weights are 0.0 — the key is
        # absent-as-null rather than a zeroed block, so a default run's
        # config.json differs from the pre-branch trainer's by NOTHING a
        # comparison can act on, and a perception run can never be mistaken
        # for one. It carries the COVERAGE, not merely the paths: a run that
        # stamps `w_map > 0` without it cannot say whether the trunk saw the
        # map on 100 % or 3 % of its windows, and those are different
        # experiments (the `agent_join_stats` argument, one head over).
        "refcv6_perception": (
            None if perception_stamp is None else
            {**perception_stamp,
             "map_gt_stats": {"train": map_stats, "eval": eval_map_stats},
             "join3d_stats": {"train": join3d_stats,
                              "eval": eval_join3d_stats}}),
        # ⭐ refcv7 NEW-2 (SPEC_REFCV7 §6.2) -- `None` with --map-hires off (the
        # absent-as-null rule above). ON, it carries the branch config, the trunk
        # tap read off the BUILT trunk, the class-weights file's sha256 and the
        # 10 cm coverage of both splits.
        "map_hires": (
            None if map_hires_stamp is None else
            {**map_hires_stamp,
             "map_fine_stats": {"train": map_fine_stats,
                                "eval": eval_map_fine_stats}}),
        # ⭐⭐ refcv6 §4 — the tactical layer's own block, `None` when the
        # weight is 0.0 for the same absent-as-null reason as the perception
        # block above: a default run's config.json must differ from the
        # pre-wiring trainer's by NOTHING a comparison can act on.
        # ⛔ IT CARRIES THE LABEL LIMITS, not merely the weight. A tactical
        # number quoted without them is unreadable: 9 of 22 tokens sit ON the
        # pos_weight cap (for those the CAP, not the data, sets the weight)
        # and 10 of 22 sit under the n=200 scoreability floor.
        # ⛔ Its scene sources are read off the BUILT decoder -- this block
        # once hard-coded AGENT-ONLY and would have mislabelled every R2 arm.
        "refcv6_tactical": _refcv6_tactical_block(args, model, tac_goal_stats),
        # ⭐ refcv8 WP-B: every switch + the dedicated seed + the new-parameter count (None on a refcv7 arm)
        "init_from": _init_stamp,
        # refcv10 R10-SCR: what the launch declares AND what was built (None when the switch is off: a default config.json is unchanged)
        "r10_scorer": (_r10s.declared_stamp(model, args) if _r10_cfg.enabled else None),
        "r10_warm_restart": _r10_warm,
        # refcv10 R10-BEV: what the launch declares AND what was built (None when the switch is off: a default config.json is unchanged)
        "r10_bev_sem": (_r10b.stamp(model, args) if _r10b.is_on(args) else None),
        # refcv10 P1 R10-WPS: what the launch declares AND what was built (None when OFF: a default config.json is unchanged)
        "r10_wps": (_r10w.stamp(model, args) if _r10w.is_on(args) else None),
        "r10_wps_labels": (_r10w_stats or None),
        "r10_wps_warm_restart": _r10w_warm,
        **_r10d.config_stamp(k2dc=_dose, r10_bev=_bdose, r10=_rdose),   # MM 2026-12-10: the BUILT dose controllers (K2DC, R10-BEV, generic R10); OFF: no key
        **({} if not _r9p.joint_on(args) else {"r9_prog_joint": dict(_r9p.joint_stamp(model, args), warm_restart=_r9pj_warm)}),   # refcv9 PR (B2c); OFF: no key
        "p3_wp_index_warm_restart": _wpi_warm,        # refcv10 P3: None unless the resume admitted the wp_index heads
        "r10_bev_labels": (_r10b_stats or None),
        # refcv10 P7(b)+(c) R10-REDHOLD: what the launch declares AND what was built (None when OFF)
        "r10_redhold_labels": (_r10rh.stamp(model, args) if _r10rh.is_on(args) else None),
        "r10_redhold_census": (_r10rh_stats or None),
        # refcv10 P7(d) R10-LIGHT: what the launch declares AND what was built (None when OFF: a default config.json is unchanged)
        "r10_light_labels": (_r10l.stamp(model, args) if _r10l.is_on(args) else None),
        "r10_light_census": (_r10l_stats or None),
        "r10_bev_warm_restart": _r10b_warm,
        "refcv9": (None if getattr(model, "r9_prog", None) is None else
                   dict(model.cfg.refcv9.to_dict(), n_params=_r9p.count_params(model.r9_prog), calib_stage=_r9_rec)),
        # refcv9 --r9-alloc-force-schedule: the schedule, its seed and its p at the first / last step (None when off)
        "r9_alloc_force": _r9af_rec,
        "refcv8": (dict(model.cfg.refcv8.to_dict(), n_params=int(getattr(model, "r8_n_params", 0)),
                         rc_dropout=float(args.r8_rc_dropout), nav_args_dropout=float(args.r8_nav_args_dropout),
                         v7_policy_scope=(ds._v7_scope.to_dict() if getattr(ds, "_v7_scope", None) else None),
                         v7_policy_travels=bool(r8train.v7_policy_travels(v7l)),
                         rc_noise_m=[float(args.r8_rc_noise_along_m), float(args.r8_rc_noise_lat_m)],
                         no_rc=bool(getattr(args, "r8_no_rc", False)), v9=r8_v9_stats,
                         speed_unknown_p=(None if not getattr(args, "r8_speed_input", None) else float(
                             r8train.R8_SPEED_UNKNOWN_P if args.r8_speed_unknown_p is None
                             else args.r8_speed_unknown_p)),
                         regression_arm={"derange_feed": bool(getattr(args, "r8_derange_feed", False)),
                                         "rc_roll": bool(getattr(args, "r8_rc_roll", False)),
                                         "roll_targets": getattr(args, "r8_roll_targets", None),
                                         "roll_speed_input": bool(getattr(args, "r8_roll_speed_input", False))})
                    if bool(getattr(model, "r8_enabled", False)) else None),
        # ⭐⭐ refcv6 §5 — the 4-way one-hot set-speed census.
        # ⭐⭐ A16 2026-09-26: WHICH clock read the labels, and how many clips fell back.
        "label_clock": ({"train": clip_clock_stats, "eval": eval_clip_clock_stats}
                        if clip_clock_stats is not None else None),
        # ⭐ refcv8 X10: None = the pose-to-image offset is UNCORRECTED (every refcv<=7 run). Never a silent default.
        "pose_sync": ({"train": pose_sync_stats, "eval": eval_pose_sync_stats}
                      if pose_sync_stats is not None else None),
        "refcv6_max_speed": ({"train": max_speed_v6_stats,
                              "eval": eval_max_speed_v6_stats}
                             if max_speed_v6_stats is not None else None),
        # ⛔⛔ THE §5 STAMP IS A PRECONDITION, NOT A FIELD — and it keys on
        # `speed_max_derivation_v6`, so E16's stamp cannot satisfy this guard
        # or vice versa. Two ladders sharing one key is how an arm ends up
        # describing a ceiling it never fed.
        "speed_max_derivation_v6": (
            v6ms.SPEED_MAX_DERIVATION_V6
            if (getattr(args, "max_speed_input_v6", False)
                and getattr(args, "r8_speed_input", None) not in r8train.R8_SPEED_PAST_ONLY) else None),
        # ⭐ refcv8 X3: the PAST-ONLY source's own stamp, on its own key (r8train.assert_r8_speed_stamp)
        "r8_speed_derivation": r8train.speed_derivation(getattr(args, "r8_speed_input", None),
                                                        bool(getattr(args, "r8_speed_enc8", False))),
    }
    # ⛔⛔ E16 — THE STAMP IS A PRECONDITION, NOT A FIELD. A --max-speed-input
    # run whose record would not declare the channel's ego-future provenance
    # REFUSES TO START here, before config.json is written and before a single
    # step is taken. Pinned with a deliberate-regression arm in
    # stack/tests/test_speed_max_derivation_stamp.py.
    _assert_speed_max_stamp(_run_config, args)
    # ⛔⛔ refcv6 §5 — the SAME precondition for the 4-way channel, and it is a
    # SEPARATE call on a SEPARATE key on purpose. The PI authorised an
    # EGO-FUTURE input on the axis that owns most of the oracle gap; that is
    # defensible exactly as long as every artifact says so. Both directions
    # refuse: a channel with no stamp, and a control that carries one.
    v6ms.assert_speed_max_stamp_v6(
        _run_config, bool(getattr(args, "max_speed_input_v6", False))
        and getattr(args, "r8_speed_input", None) not in r8train.R8_SPEED_PAST_ONLY)
    r8train.assert_r8_speed_stamp(_run_config, getattr(args, "r8_speed_input", None),
                                  enc8=bool(getattr(args, "r8_speed_enc8", False)))
    if _mof_rec is not None:              # PI D-R9-MAPHEAD-PRECISION: the flag, the trainable list + count, the source
        _run_config["r9_train_only" if _mof.is_r9(args) else "map_only_ft"] = _mof_rec
    (out_dir / "config.json").write_text(json.dumps(_run_config, indent=1),
                                         encoding="utf-8")

    log = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")
    _gp_names = [t.strip() for t in
                 str(getattr(args, "grad_probe_modules", "") or "").split(",")
                 if t.strip()]
    _gp_row = {}
    if _gp_names:
        print("[v3] grad probe ON for %d module(s): %s"
              % (len(_gp_names), ", ".join(_gp_names)), flush=True)
    # ---- SPEC_REFCV6_V2 §6: the gradient-conflict detector ----------------- #
    # ⛔ ON BY DEFAULT FOR refcv6 ARMS, off otherwise. `for_model` returns None
    # when the flag is off, so the off path constructs nothing at all and the
    # step below is the pre-detector step, byte for byte.
    # ⛔ The refcv6 block is read off the CONFIG THE MODEL WAS BUILT FROM, and
    # `None` (the baseline) stays distinguishable from a live block -- the same
    # discipline `_refcv6_flags_of` states for the F-flags, and the reason
    # `config.json` stamps `refcv6: null` instead of omitting the key.
    # refcv8 X4: the gradient-share instrument (off = 0 = the tip's loop and row, byte for byte)
    _gs_every = int(getattr(args, "grad_share_every", 0) or 0)
    _gs_groups = _gshare.param_groups(model) if _gs_every > 0 else {}
    _gs_keep = _gshare.parse_keep(getattr(args, "grad_share_terms", None))   # None = every term (the tip's reading)
    _gs_at = _gshare.parse_at(getattr(args, "grad_share_at", None), _gs_every,
                              int(getattr(args, "steps", 0) or 0))                # None = every _gs_every-th row
    _cd_aux = _conflict_aux_weights(model)
    _cd_on = _gcf.enabled_for_arm(
        getattr(getattr(cfg, "core", cfg).decoder, "refcv6", None),
        override=_conflict_override(args), aux_present=bool(_cd_aux))
    _cd_cfg = _gcf.ConflictConfig(
        enabled=_cd_on,
        # ⚠️ RESOLVED from the model, never assumed: `RefCV3Model` wraps the
        # trunk at `core.encoder.` while `RefCModel` holds it at `encoder.`, and
        # a prefix that matches nothing would log NaN for the whole run.
        trunk_prefixes=(_gcf.resolve_trunk_prefixes(model) if _cd_on
                        else _gcf.TRUNK_PREFIX_CANDIDATES),
        mode=str(getattr(args, "conflict_mode", _gcf.MODE_PROBE)),
        every=max(1, int(getattr(args, "conflict_every", 1))))
    _cd = _gcf.GradientConflictDetector.for_model(model, _cd_cfg)
    _cd_row, _cd_checked = {}, False
    if _cd is not None:
        _p = _cd.provenance()
        print("[v3] conflict detector ON (%s, plan side=%s, every=%d): "
              "theta_trunk = %d tensors / %d params in %d groups (%s); "
              "aux terms = %s"
              % (_cd_cfg.mode, _gcf.PLAN_SIDE[_cd_cfg.mode], _cd_cfg.every,
                 _p["n_trunk_tensors"], _p["n_trunk_params"], len(_p["groups"]),
                 ", ".join(sorted(_p["groups"])),
                 ", ".join(sorted(_cd_aux))), flush=True)
        # ⚠️ SAY THE COST OUT LOUD, AT START. The prereg budgets this at "one
        # extra backward over the trunk -- no extra GPU-day"; MEASURED on the
        # dev box it is +72..104 % of step time in `probe` and +26..62 % in
        # `subtract`, RISING with trunk size. A run that discovers that from its
        # wall clock at hour 6 has already paid for it.
        print("[v3] ⚠️ conflict detector MEASURED overhead (dev-box CPU, batch "
              "2, 77k-6.9M trunks): probe +72..104%%, subtract +26..62%% of "
              "step time, rising with trunk size. Divide by --conflict-every "
              "(%d) to amortise; the GPU figure is UNVERIFIED."
              % _cd_cfg.every, flush=True)
        # ⭐ the detector's own config goes into the RUN RECORD, so a
        # `cd_*`-free metrics.jsonl and a run that never enabled it are
        # distinguishable after the fact -- the `refcv6: null` discipline.
        _run_config["conflict_detector"] = _cd_cfg.as_dict()
        _run_config["conflict_detector"]["aux_terms"] = sorted(_cd_aux)
        (out_dir / "config.json").write_text(json.dumps(_run_config, indent=1),
                                             encoding="utf-8")
    # ---- A7 (2026-09-19): BatchNorm RECALIBRATION, then kept frozen ------- #
    # ⛔ AFTER the seeded model build (so a random-init trunk is recalibrated on its
    # OWN init) and BEFORE step 1 and before `iter(dl)`. Off by default: with the
    # flag unset nothing below executes and the loop is byte-identical.
    _bnr_loader = None
    if int(getattr(args, "trunk_bn_recalib", 0) or 0) > 0:
        _bnr_loader, _run_config["trunk_bn_recalib"] = _bn_recalib_start(
            model, dl, args, device, out_dir)
        (out_dir / "config.json").write_text(json.dumps(_run_config, indent=1),
                                             encoding="utf-8")
    # ---- refcv8 R8-WARMUP: the weight EMA and the B1 guard (OFF = --ema-decay 0 = nothing below runs) ------- #
    # ⛔ Built HERE -- after the withheld bank, the resume, the --init-from warm start and the BN recalibration -- so a
    # fresh shadow starts from the weights step 1 will actually train, and a resumed one is loaded over them.
    _ema = _b1 = None
    if float(getattr(args, "ema_decay", 0.0) or 0.0) > 0.0:
        # --r8-train-only-map: the shadow holds the map-only tensors ONLY (a frozen tensor's EMA is itself)
        _ema = _wema.WeightEMA(model, float(args.ema_decay),
                               exclude=(_mof.ema_exclude_for(_mof_mods, _mof_decl) if _mof_rec is not None
                                        else None))
        if _ema_resume is not None:
            try:
                if _r9pj_warm is not None:                 # refcv9 PR: the shadow gains the r9_prog head (live init); everything else is the checkpoint's
                    _ema_resume = _r9pres.extend_ema_state(_ema_resume, _ema, model)
                if _r10_warm is not None:                  # the shadow gains the new heads (live init); everything else is the checkpoint's
                    _ema_resume = _r10res.extend_ema_state(_ema_resume, _ema, model)
                if _r10b_warm is not None:                 # refcv10 R10-BEV: the shadow gains the new head (live init); everything else is the checkpoint's
                    _ema_resume = _r10bres.extend_ema_state(_ema_resume, _ema, model)
                if _r10w_warm is not None:                 # refcv10 P1 R10-WPS: the shadow gains the new heads (live init); everything else is the checkpoint's
                    _ema_resume = _r10wres.extend_ema_state(_ema_resume, _ema, model)
                if _wpi_warm is not None:                  # refcv10 P3 --wp-index: the shadow gains the four bias heads (live init); everything else is the checkpoint's
                    _ema_resume = _wpires.extend_ema_state(_ema_resume, _ema, model)
                _ema.load_state_dict(_ema_resume, model)
            except _wema.EMAStateError as e:
                raise SystemExit(f"[v3] ⛔ resume REFUSED: the checkpoint's EMA does not fit this run: {e}")
        if getattr(args, "b1_guard_ref_ap2m", None) is not None:
            _b1 = _b1_resume if _b1_resume is not None else _wema.b1_guard_state(
                float(args.b1_guard_ref_ap2m),
                _wema.B1_DEFAULT_STEP if getattr(args, "b1_guard_step", None) is None else int(args.b1_guard_step))
        _run_config["ema"] = {
            "decay": _ema.decay, "n_tensors": len(_ema.shadow), "n_params": int(_ema.numel),
            "shadow_bytes": int(_ema.nbytes), "num_updates_at_start": int(_ema.num_updates),
            "init": "resumed ckpt.pt['ema']" if _ema_resume is not None else "the weights at step %d" % step,
            "b1_guard": dict(_b1) if _b1 is not None else None}
        (out_dir / "config.json").write_text(json.dumps(_run_config, indent=1), encoding="utf-8")
        print("[v3] EMA decay %g: shadow = %d tensors, %d values = %.1f MB fp32 on %s (%s)%s" % (
            _ema.decay, len(_ema.shadow), _ema.numel, _ema.nbytes / 1e6,
            next(iter(_ema.shadow.values())).device,
            "resumed at %d updates" % _ema.num_updates if _ema_resume is not None else "fresh",
            "; B1 guard armed: ref %.5f at step >= %d" % (_b1["ref_ap2m"], _b1["guard_step"])
            if _b1 is not None else ""), flush=True)
    if _mof_rec is not None:
        # ⭐ PI D-R9-MAPHEAD-PRECISION: the EMA shadows the map-only tensors only, and on a fresh start raw == EMA ==
        # the shipped model; then the frozen state is read once more before step 1
        _mof_bad = (_mof.ema_problems(_ema, model, _mof_src, fresh=not ck.exists(), modules=_mof_mods,
                                      declared=_mof_decl)
                    if _ema is not None else [])
        if _mof_bad:
            raise SystemExit("[%s] ⛔ the EMA is not the %s EMA:\n  - " % (_mof_tag, _mof_tag)
                             + "\n  - ".join(_mof_bad))
        _mof_guard.assert_ok(model, "start (step %d)" % step)
        _mof_rec["ema_check"] = ("no EMA (--ema-decay 0)" if _ema is None else
                                 "shadow = %d %s tensors; %s" % (
                                     len(_ema.shadow), "map-only" if _mof_tag == "map-only" else "trainable",
                                     "fresh: raw == EMA == --init-from, bit for bit"
                                     if not ck.exists() else "resumed"))
        _run_config["r9_train_only" if _mof.is_r9(args) else "map_only_ft"] = _mof_rec
        (out_dir / "config.json").write_text(json.dumps(_run_config, indent=1), encoding="utf-8")
        _mof_src = None                   # the guard keeps the frozen reference; the map-only source is not needed
    t0, model = time.time(), model.train()
    # the data POSITION, saved in ckpt.pt -- a resumed run continues the same permutation
    _dpos = {"epoch": _train_sampler.epoch, "batch": _train_sampler.skip_batches}
    it = iter(dl)
    _bev_parity_checked = False        # WP-D: the E-DEC-18b gate fires once
    _d3_checked = False                # D3: declared-vs-LOGGED, held at the first log row
    _seed_batch = None
    if bool(getattr(args, "smoke_seed_ego_frames", False)) and step == 0:
        _seed_batch = smoke_seed_batch(ds, dl, int(args.batch))
        print(f"[v3] SMOKE: the first batch is {int(_seed_batch['vis1_rekeyed'].numel())} ego-stripped windows "
              f"(re-keyed {int(_seed_batch['vis1_rekeyed'].sum())})", flush=True)
    # ⭐⭐ RNG-RESUME: THE RESTORE. It is the LAST thing that touches the random streams before the first step -- after
    # `torch.manual_seed(args.seed)`, the model / head init draws, the dataset and `iter(dl)` (which DRAWS the worker base seed
    # from the global stream even at --workers 0) and the smoke seed batch -- so the state the next step consumes is the one the
    # checkpoint was written with. Restored BEFORE the B1 catch-up below, whose re-save must carry the restored streams.
    if _rng_resume is not None:
        _rng_rep = rng_state_restore(_rng_resume, model)
        _data_order["rng"].update(_rng_rep)              # `_run_config["data_order"]` IS this dict: rewrite config.json with the outcome
        (out_dir / "config.json").write_text(json.dumps(_run_config, indent=1), encoding="utf-8")
        print(f"[v3] RNG-RESUME: restored {_rng_rep['restored']}"
              + (f"; ⛔ NOT restored {_rng_rep['skipped']}" if _rng_rep["skipped"] else ""), flush=True)
    # ⭐ refcv8 R8-WARMUP, B1 guard: a RESUME at or past the guard step with the guard still PENDING means the previous
    # process died between the step-N checkpoint (written BEFORE the eval) and the step-N eval -- the eval that dies
    # most often (C-REFCV3-EVAL-DEATH). The weights loaded here are exactly the ones that eval would have read, so read
    # the EMA AP now, BEFORE the next training step, instead of deciding at the next scheduled eval after more steps at
    # the uncut head rate.
    if _b1 is not None and _ema_resume is not None and not _b1["decided"] and step >= _b1["guard_step"] \
            and eval_dl is not None:
        _gc_snap = rng_state_capture(model) if EVAL_STREAM_NEUTRAL else None      # RNG-RESUME: this eval stands where the step-N eval stood
        _gc_row = _ema_eval_row(model, _ema, eval_dl, args, device, det_gates, det_nms_cfg, det_zh_cfg)
        if _gc_snap is not None:
            rng_state_restore(_gc_snap, model)
        try:
            _b1_row = _wema.b1_guard_apply(_b1, step, _gc_row, opt)
        except _wema.B1GuardError as e:
            raise SystemExit(f"[v3] ⛔ B1 guard (catch-up on resume): {e}")
        if _b1_row is not None:
            _b1_row["b1_catch_up_on_resume"] = True
            log.write(json.dumps(_b1_row) + chr(10))
            log.flush()
            _atomic_save(_ckpt_payload(model, opt, step, _dpos, len(ds), args, _ema, _b1), ck)
            print("[v3:eval] B1 GUARD (catch-up on resume) at step %d: EMA box3d AP@2 m %.5f vs refcv7-50,400 %.5f -> %s" % (
                step, _b1_row["b1_ema_box3d_ap2m"], _b1_row["b1_ref_box3d_ap2m"], _b1_row["b1_guard"].upper()), flush=True)
    # ⭐ H-NT-DECIDE-1 (`--snapshot-steps`): the held-out selection reads' snapshots (EMA + RAW, model-only, the
    # milestone layout). Step 0 is written HERE, before the first update, and only on a FRESH start: it is the
    # warm-start identity control K0's input (the --init-from weights exactly as this trainer loaded them).
    _nt_snaps = parse_snapshot_steps(getattr(args, "snapshot_steps", None), int(args.steps))
    _save_at = _lrs.parse_save_at(getattr(args, "save_at", None), int(args.steps))      # refcv9 C6: --save-at (default: none)
    if 0 in _nt_snaps and step == 0:
        _atomic_save({"model": model.state_dict(), "step": 0}, out_dir / "ckpt_0.pt")
        if _ema is not None:
            _save_ema_model(_ema, model, 0, out_dir / "ckpt_ema_0.pt")
        print(f"[v3:{args.arm}] step-0 snapshot -> ckpt_0.pt" + (" + ckpt_ema_0.pt" if _ema is not None else ""),
              flush=True)
    while step < args.steps:
        if _seed_batch is not None:
            batch, _seed_batch = _seed_batch, None       # an EXTRA batch: `_dpos` and the iterator are untouched
        else:
            it, batch = next_train_batch(it, dl, _train_sampler, _dpos)
        # ⛔⛔ SCALE EACH GROUP FROM ITS OWN `initial_lr`, NEVER FROM `args.lr`.
        # MEASURED 2026-09-22: this loop wrote `args.lr * sched(step)` into EVERY
        # group, so `build_optimizer`'s encoder group -- correctly built at
        # 5.0e-05 against the heads' 1.0e-04, ratio 0.5000 -- was overwritten to the
        # HEAD rate on the very first step. Ratio read **1.0000 at steps
        # 0/1/1999/2000/15000/29999**, i.e. 21.28 M encoder params (99.3 % of the
        # trainable weight) trained at the head rate for the whole run while
        # `config.json` stamped `encoder_lr_mult: 0.5`. SPEC §2's "encoder lr x0.5"
        # -- DiffusionDrive `rl_config.py:124-128`, the recipe the arm claims to
        # follow -- was therefore never applied by any run.
        # ⭐ `initial_lr` is latched ONCE from what `build_optimizer` decided, so
        # the multiplier lives in exactly one place and the schedule is a pure
        # scalar on top of it. `sched` still returns the same shape for every group.
        apply_lr_schedule(opt, args, sched, step)
        # ⭐ H-EGO-LIT-4: the withheld bank goes live after the warm-up. Set
        # EVERY step (not once) so a resumed run lands in the right regime,
        # and logged so the record says which bank each step trained on.
        _wb_active = step >= args.withheld_bank_warmup
        if not _r9rig_on:                       # refcv9 C7: no decoder to set
            model.core.decoder.anchor_withheld_bank = (
                args.withheld_bank if _wb_active else "fixed")
        # ⭐ step-cost lever 2: `_logged_after` is the SAME test the log block below uses (the
        # post-increment step), so every row that is written still carries every key.
        if bool(getattr(model, "r8_enabled", False)):
            _r8c = model.cfg.refcv8
            model._r8_tf_ratio = r8train.tf_ratio(step, args.steps, _r8c.tf_start, _r8c.tf_end)
            _r9af.apply_step(model, step)                   # refcv9 GT-in-pool schedule (absent: no-op)
            model._r8_rc_dropout = float(args.r8_rc_dropout)
            model._r8_nav_args_dropout = float(args.r8_nav_args_dropout)
            model._r8_rc_noise = (float(args.r8_rc_noise_along_m), float(args.r8_rc_noise_lat_m))
            model._r8_no_rc = bool(getattr(args, "r8_no_rc", False))
            model._r8_derange_train = bool(getattr(args, "r8_derange_feed", False))
            model._r8_rc_roll_train = bool(getattr(args, "r8_rc_roll", False))
            model._r8_roll_targets = getattr(args, "r8_roll_targets", None)
            r8train.apply_emit_schedule(model, step)        # MM ruling Q1: extras emitted only from emit_start
        if getattr(args, "r8_speed_input", None):
            model._r8_speed_unknown_p = float(r8train.R8_SPEED_UNKNOWN_P if getattr(args, "r8_speed_unknown_p", None)
                                              is None else args.r8_speed_unknown_p)
            model._r8_roll_speed_train = bool(getattr(args, "r8_roll_speed_input", False))
        # refcv8 X4 + WP-B 2026-10-05: under a bf16 trunk the gradient-share statistic is read on an fp32 REPLAY of
        # this very step (grad_share.fp32_replay restores RNG, dedicated generators and buffers), BEFORE the training
        # forward -- a bf16 backward cannot meet the linearity control (MEASURED 5.9e-3 vs the 1e-4 bar on Thor).
        _r9ph.set_step(model, step)                         # refcv9 C10: the augmentation draw is a pure function of (seed, step) -- also for the fp32 replay below (OFF: nothing)
        _gs_due = (_gs_every > 0 and _logged_after(step, args.log_every, args.steps)
                   and _gshare.due(step + 1, _gs_every, _gs_at))
        _gs_replay = None
        if _gs_due and _gshare.bf16_levers(model):
            _gs_replay = _gshare.fp32_replay(
                model, lambda: compute_losses_v3(model, batch, device, mode=args.mode,
                                                 ablate_frames=args.ablate_frames, log_metrics=False),
                _gs_groups, _gshare.weights_of(model, TRAJ_WEIGHT), keep=_gs_keep)
        # K2DC hop 1: the controller's own fp32 replay (bf16 trunk only; on ITS schedule, `dcp_` prefix -- the gs_ rows above are untouched)
        _dose_replay = _mdc.probe_before_forward(
            _dose, model, step + 1, _dose_groups,
            lambda: compute_losses_v3(model, batch, device, mode=args.mode,
                                      ablate_frames=args.ablate_frames, log_metrics=False), TRAJ_WEIGHT)
        # R10-BEV dose hop 1: the second controller's own fp32 replay (bf16 trunk only; its own schedule, `dcbp_` prefix)
        _bdose_replay = _bdc.probe_before_forward(
            _bdose, model, step + 1, _bdose_groups,
            lambda: compute_losses_v3(model, batch, device, mode=args.mode,
                                      ablate_frames=args.ablate_frames, log_metrics=False), TRAJ_WEIGHT)
        # refcv10 P4 dose hop 1: the general controller's own fp32 replay (bf16 trunk only; its own schedule, `dosep_` prefix)
        _rdose_replay = _r10d.probe_before_forward(
            _rdose, model, step + 1, _rdose_groups,
            lambda: compute_losses_v3(model, batch, device, mode=args.mode,
                                      ablate_frames=args.ablate_frames, log_metrics=False), TRAJ_WEIGHT)
        losses = compute_losses_v3(model, batch, device, mode=args.mode,
                                   ablate_frames=args.ablate_frames,
                                   log_metrics=_logged_after(step, args.log_every, args.steps))
        losses["withheld_bank_active"] = float(_wb_active)
        losses.update(_r9ph.metrics(model))                 # refcv9 C10: `aug/photometric_frac` (the fraction of this batch's samples jittered); {} when OFF
        # ⛔⛔ WP-D: THE LOSS-SCALE PARITY GATE, AT THE FIRST SUPERVISED STEP.
        # `E-DEC-18b` MEASURED the sibling PSG term sitting 10-30x above the
        # objective it was meant to support, at EVERY weight tested, and
        # destroying the encoder — and that was visible only AFTER the GPU-days
        # were spent. This is that check, moved to before them. It fires ONCE,
        # on the first step that actually had supervised cells (step 0 can be
        # all-NO_LABEL, and a ratio computed on a 0.0 term would pass the gate
        # while measuring nothing — the same vacuity the `n` in every log row
        # exists to expose). ⛔ It RAISES SystemExit; a run whose aux term
        # already dwarfs its objective should not spend the card.
        if (not _bev_parity_checked
                and float(losses.get("bev_n_supervised", 0.0)) > 0.0
                and "bev" in losses):
            _bev_parity = _refc_bev_aux.assert_loss_parity(
                float(getattr(model, "_w_bev_aux", 0.0)),
                float(losses["bev"].detach()), float(losses["traj"].detach()))
            _bev_parity_checked = True
            print("[v3] WP-D loss parity OK at step %d: "
                  "w*bev/traj = %.4f in %s" % (step, _bev_parity["ratio"],
                                               _bev_parity["band"]), flush=True)
        if "r8_drv" in losses and float(losses.get("n_drv", 0.0)) > 0.0 and not getattr(model, "_r9_wcost_printed", False):
            # refcv9 C8 W-COST: the step-0 (first labelled step) ratio critic-BCE / trajectory-loss; --w-r8-drivable is set from THIS (~0.1), never from eval
            model._r9_wcost_printed = True
            print("[v3] refcv9 W-COST at step %d: critic-BCE / trajectory-loss = %.4f  (critic BCE %.4f, traj %.4f, n_drv %d, --w-r8-drivable %.4g; "
                  "target weighted ratio ~0.1 => w = 0.1 / ratio)" % (
                      step, _pwf.wcost_ratio(float(losses["r8_drv"]), float(losses["traj"])), float(losses["r8_drv"]),
                      float(losses["traj"]), int(losses["n_drv"]), float(args.w_r8_drivable)), flush=True)
        opt.zero_grad(set_to_none=True)
        # ---- SPEC_REFCV6_V2 §6: cos(g_traj, g_aux) on the shared trunk ----- #
        # ⛔ BEFORE the backward, because the two gradients must be SEPARATE;
        # ⛔ LOGGED AND REPORTED, NEVER A STOP RULE -- nothing below halts,
        # clips, re-weights or projects anything. `measure` uses
        # `torch.autograd.grad`, which does NOT accumulate into `.grad`, so the
        # `backward()` that follows writes exactly the bytes it wrote before the
        # detector existed (tests/test_refcv6_grad_conflict.py proves the step
        # is bit-identical with the flag ON as well as off).
        if _cd is not None:
            # ⛔ cleared EVERY step: with `--conflict-every > 1` a retained row
            # would re-log the previous step's reading under this step's number,
            # which is a fabricated measurement, not a stale one.
            _cd_row = {}
            _cd_lt, _cd_la = _conflict_terms(model, losses)
            if _cd_lt is not None and _cd_la is not None:
                if not _cd_checked:
                    # ⛔ THE PROBE REFUSES TO RUN IF ANY CONTROL MISSES
                    # (PREREG_BEV_CAPACITY_COMPETITION.md §4). Raising here
                    # costs one step; a run whose probe cannot read +1 costs the
                    # whole card and answers nothing.
                    _cd_ctl = _cd.self_check(_cd_lt, _cd_la)
                if not _cd_checked and getattr(_cd_ctl, "deferred", False):
                    # ⭐ the plan gradient on the trunk is EXACTLY zero on this step
                    # (refcv6's zero-initialised `control_head` makes it so on step 1):
                    # the controls cannot be read yet, so NO reading is taken and they
                    # run again next step -- `self_check` refuses if it never changes.
                    _cd_row = {"cd_deferred": 1}
                elif not _cd_checked:
                    _cd_checked = True
                    print("[v3] conflict controls OK: cos(g,g)=%r cos(g,-g)=%r "
                          "detached cos=%r conflict=%r |g_aux|=%r"
                          % (_cd_ctl.self_cos, _cd_ctl.negated_cos,
                             _cd_ctl.detached_cos, _cd_ctl.detached_conflict,
                             _cd_ctl.detached_norm_aux), flush=True)
                    log.write(json.dumps({"step": step,
                                          "conflict_controls":
                                              _cd_ctl.as_dict(),
                                          "conflict_provenance":
                                              _cd.provenance()}) + "\n")
                    log.flush()
                # ⛔ only once the controls have READ: a deferred step takes no reading.
                if (_cd_checked and step % _cd_cfg.every == 0
                        and _cd_cfg.mode != _gcf.MODE_SUBTRACT):
                    _cd_row = _cd.measure(_cd_lt, _cd_la, step=step).row()
        # ⭐ refcv8 X4: the gradient-share reading, on a LOGGED step only, BEFORE the backward. `autograd.grad`
        # never touches `.grad`, so the backward below writes the bytes it writes without the instrument.
        _gs_row = {}
        if _gs_replay is not None:
            _gs_row = _gs_replay                 # the fp32 replay of THIS step (bf16 trunk)
        elif _gs_due:
            _gs_row = _gshare.measure(_gshare.term_tensors(losses, _gshare.weights_of(model, TRAJ_WEIGHT), _gs_keep),
                                      losses["loss"], _gs_groups)
        # K2DC hop 2: the controller's reading (BEFORE the backward, `autograd.grad` only) -> its decision `dc_*`; {} when not due / OFF
        _dose_row = _mdc.read_after_losses(_dose, model, losses, step + 1, _dose_groups, TRAJ_WEIGHT, _dose_replay)
        # R10-BEV dose hop 2: the r10_bev_sem reading (BEFORE the backward) -> its decision `dcb_*`; {} when not due / OFF
        _bdose_row = _bdc.read_after_losses(_bdose, model, losses, step + 1, _bdose_groups, TRAJ_WEIGHT, _bdose_replay)
        # refcv10 P4 dose hop 2: the N-term reading (BEFORE the backward) -> its decision `dose_<term>_*`; {} when not due / OFF; an unreachable dosed term RAISES
        _rdose_row = _r10d.read_after_losses(_rdose, model, losses, step + 1, _rdose_groups, TRAJ_WEIGHT, _rdose_replay)
        # ⚠️ `subtract` mode reads `.grad`, so it must run AFTER the backward
        # (and the backward must retain the graph for its one aux pass) and
        # BEFORE `clip_grad_norm_`, which rescales `.grad` in place.
        # (`_cd_la` is only reached when `_cd is not None`, where the tuple
        #  unpack above has always bound it.)
        _cd_sub = (_cd is not None and _cd_cfg.mode == _gcf.MODE_SUBTRACT
                   and _cd_la is not None and _cd_checked
                   and step % _cd_cfg.every == 0)
        if _cd_sub:
            losses["loss"].backward(retain_graph=True)
        else:
            losses["loss"].backward()
        if _cd_sub:
            _cd_row = _cd.measure_after_backward(_cd_la, step=step).row()
        # K2DC hop 3: AFTER this step's backward the solved weight becomes `model._w_map_hires`, the attribute `_map_hires_loss` /
        # `_map_banded_loss` multiply the map term by -- so it acts from the NEXT step (no firing: nothing happens)
        _mdc.apply_weight(_dose, model, _dose_row)
        # R10-BEV dose hop 3: the solved weight becomes `model._w_r10_bev_sem`, the attribute `refcv10_bevsem.loss_term` multiplies the CE by -- from the NEXT step
        _bdc.apply_weight(_bdose, model, _bdose_row)
        # refcv10 P4 dose hop 3: every dosed term's weight attribute := the controller's weight -- the attribute the loss multiplies by, from the NEXT step
        _r10d.apply_weight(_rdose, model, _rdose_row)
        # D-TACGOAL-2: read the gradient HERE -- after backward,
        # before the global clip rescales it, and before the next
        # zero_grad wipes it.
        _gp_row = _grad_probe_row(
            model, _gp_names,
            log_every_hit=bool(_gp_names) and _logged_after(
                step, args.log_every, args.steps))
        # ⛔⛔ refcv6 §2/§6 — PER-HEAD GRADIENT REACH, READ, NEVER ASSUMED.
        # HERE for the same reason `_grad_probe_row` is: after `backward`,
        # before the global clip rescales it, before the next `zero_grad`
        # wipes it. ⚠️ The failure it exists for is `tac_goal_tok_head`: 11,286
        # parameters with `grad_abs_sum` EXACTLY 0 for all 40,284 steps --
        # parsed, stamped, reaching nothing, and invisible in every loss value.
        # A head whose `_ga` row is 0.0 while its loss is finite is that class.
        # ⭐⭐ WIDENED BY PI RULING 2026-09-17 R3. The trunk is now optimised
        # FOUR ways — planner, map head, box head AND the tactical behaviour
        # decoder — and the ruling's own named mitigation for the attribution
        # it costs is per-head reach plus the conflict detector. Gating this on
        # `_perception` alone would leave a tactical arm with NO reach row at
        # all, which is the `tac_goal_tok_head` blind spot one head over.
        # ⛔ Still nothing on an arm with neither seam: `_pr_row` stays empty,
        # no `ga_*` key enters metrics.jsonl, and bit-identity is untouched.
        _pr_row = {}
        _ga_on = _grad_reach_declared(model)
        # ⛔⛔ D3 (2026-09-26): `_logged_after` tests the POST-increment step -- the one the log
        # below writes. The old `step % log_every == 0` filled pre-steps 0, 50, 100 ... that are
        # written as steps 1, 51, 101 ... -- never a log step: 0 `ga_*` keys in refcv6's 4,621 rows.
        if _ga_on and _logged_after(step, args.log_every, args.steps):
            for _pk, _pv in _perc.grad_reach_report(model).items():
                _pr_row[f"ga_{_pk}"] = _pv["grad_abs_sum"]
                _pr_row[f"ga_{_pk}_n"] = _pv["n_params_with_grad"]
            # ⭐ refcv7 NEW-2: the 10 cm branch's own parts, read after the backward
            # (G-LIVE: "the new decoder gets a non-zero gradient"). `trunk_s8_stage`
            # also carries the main pass's gradient; the tap's own share is proven
            # by the detached-seam control in tests/test_map_head_hires.py.
            if getattr(model, "_map_hires", None) is not None:
                for _pk, _pv in _mhr.grad_reach_report_hires(model).items():
                    _pr_row[f"ga_mh_{_pk}"] = _pv["grad_abs_sum"]
                    _pr_row[f"ga_mh_{_pk}_n"] = _pv["n_params_with_grad"]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        if _ema is not None:                 # refcv8 R8-WARMUP: after EVERY optimiser step (off: not executed)
            _ema.update(model)
        step += 1
        if _mof_guard is not None and (step % args.log_every == 0 or step == args.steps
                                       or step % args.save_every == 0):
            _mof_guard.assert_ok(model, "step %d" % step)     # BEFORE any row or checkpoint of this step is written
        if step % args.log_every == 0 or step == args.steps:
            # ⚠️ The tensor filter silently DROPPED every plain-float
            # diagnostic — `tac_label_v7`, `tac_label_rows`, `nav_injected`
            # were emitted by the loss and never reached the log, so "did the
            # v7.2 labels actually train?" was answerable only by INFERRING it
            # from the CE magnitude (lat 1.22 ~ ln 3 vs lat_tac 2.13 ~ ln 8).
            # A diagnostic that does not survive to the log is not a
            # diagnostic. Scalars now pass through as themselves.
            # ⭐ refcv7 NEW-2: the 10 cm loss and its per-class signal are NOT rounded
            # -- a rare class's gradient norm is ~1e-6 and 5 dp would write the exact
            # 0.0 that reads as "no signal" (the `_gp_row` lesson); see
            # `_train_row_scalars`.
            row = _train_row_scalars(losses, model)
            row.update(step=step, elapsed_s=round(time.time() - t0, 1),
                       lr=opt.param_groups[0]["lr"],
                       data_epoch=int(_dpos["epoch"]),
                       data_batch=int(_dpos["batch"]))
            # ⛔ On Thor (unified memory) this is the ONLY admissible device-memory
            # reading -- `mem_get_info`, `free` and `tegrastats` all mis-report there.
            if torch.cuda.is_available():
                row["cuda_max_mem_gb"] = round(
                    torch.cuda.max_memory_allocated() / 2 ** 30, 3)
            # ⭐ --trunk-dedup-frames, observed rather than asserted: frame SLOTS the trunk
            # filled vs frames it actually COMPUTED, summed over every trunk call since the
            # last row (a refcv6 window: 10 of 24; the future frames: nothing to share).
            _enc = getattr(getattr(model, "core", None), "encoder", None)
            _ddc = getattr(_enc, "dedup_counts", None)
            if _ddc and _ddc[0] > 0:
                row["trunk_frame_slots"], row["trunk_frames_computed"] = map(int, _ddc)
                _enc.dedup_counts = [0, 0]
            # AFTER the rounding comprehension above, deliberately:
            # a real 1e-8 gradient rounded to 5 dp reads 0.0, which
            # is the exact signature of the defect this measures.
            if _gp_row:
                row.update(_gp_row)
            # AFTER the rounding comprehension, same reason: a real 1e-8
            # gradient rounded to 5 dp reads 0.0, which is EXACTLY the
            # signature of the defect this measures.
            if _pr_row:
                row.update(_pr_row)
            if _gs_row:                          # exact, AFTER the rounding (a 1e-4 share must not read 0)
                row.update(_gs_row)
            if _dose_row:                          # K2DC: the controller's probe + decision, exact (never rounded)
                row.update(_dose_row)
            if _bdose_row:                         # R10-BEV dose: the second controller's probe (`dcbp_*`) + decision (`dcb_*`), exact
                row.update(_bdose_row)
            if _rdose_row:                         # refcv10 P4 dose: the general controller's probe (`dosep_*`) + decision (`dose_<term>_*`), exact
                row.update(_rdose_row)
            # ⛔ AFTER the rounding comprehension, for the same reason as
            # `_gp_row`: a conflict of -1e-8 rounded to 5 dp reads 0.0, which is
            # "no conflict" -- the exact misreading this instrument exists to
            # prevent. With the detector off `_cd_row` is `{}` and the log
            # schema is identical to the pre-detector trainer's.
            if _cd_row:
                row.update(_cd_row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            # ⛔⛔ D3: a DECLARED instrument must WRITE. The first log row is held against
            # config.json's own `grad_reach_logging` declaration (the row is written first, so
            # the evidence stays in metrics.jsonl), and a dead instrument costs `log_every`
            # steps instead of a run (refcv6-r101-s0: 0 `ga_*` keys in 4,621 rows).
            if not _d3_checked:
                _d3_checked = True
                _d3_bad = _dvb.check_logged_rows(_run_config, [row])
                if _d3_bad:
                    raise SystemExit(
                        "[v3] ⛔ D3: a declared instrument did not reach metrics.jsonl at "
                        "the first log row (step %d):\n  - %s"
                        % (step, "\n  - ".join(str(m) for m in _d3_bad)))
            print(_step_log_line(args.arm, step, row, bool(getattr(model.core, "_perc_rig", False))))
        elif _cd_row:
            # ⛔ A CONFLICT READING THAT FALLS ON A STEP THE LOG SKIPS GETS ITS OWN ROW, under
            # its own step. MEASURED 2026-09-23 on the launched refcv6 run: --conflict-every 10
            # measures on logged steps 10k+1, --log-every 50 writes rows at 50k -- never the
            # same step -- so every reading was computed (~10 % of run time) and discarded.
            # `_cd_row` is cleared every step above, so this cannot re-log a stale reading.
            log.write(json.dumps({"step": step, **_cd_row}) + "\n")
            log.flush()
        # ---- checkpoint FIRST, eval second (C-REFCV3-EVAL-DEATH) ----------
        # ⛔ THE ORDER OF THESE TWO BLOCKS IS LOAD-BEARING. MEASURED 2026-09-02:
        # refcv3 died SILENTLY at --eval-every 500 boundaries (steps 2,000 /
        # 4,500 / 6,000 / 10,500 / 17,000; empty stderr): the pod's memory
        # cgroup (v1, 50 GB, oom_kill 24, max_usage == limit) SIGKILLs the
        # trainer while the in-training eval decodes its 20-window batches in
        # the MAIN process on top of the six workers' in-flight fp32 batches.
        # The eval used to run BEFORE the save, so a death inside it lost every
        # step since the previous boundary -- the 17,000 death left ckpt.pt at
        # 16,500. Saving first bounds the cost of an eval death to ZERO
        # training steps. Training itself is untouched (same steps, same
        # losses; the eval still runs at the same point), and the checkpoint
        # is identical either way on EVERY parameter and optimizer tensor
        # (pinned by tests/test_refc_v3_save_before_eval.py) -- with ONE
        # measured exception that is a pre-existing defect, not an effect of
        # the order: compute_losses_v3 calls core.update_tactical_prior()
        # UNCONDITIONALLY, so the eval's held-out LABELS EMA into the
        # lat/lon_log_prior buffers (2 of 192 model tensors). The old order
        # saved the post-eval buffers, this order saves the pre-eval ones;
        # the leak itself is escalated (gate that call on model.training),
        # and the test flips strict-xfail -> pass the day it lands. The only
        # other observable change is that the step-N eval row / [v3:eval]
        # line now come AFTER the ckpt.pt write; metrics.jsonl's own row
        # order is unchanged (the save writes no row) and nothing consumes
        # the cross-file order. The memory fix itself (uint8 in-flight
        # batches) is a separate change.
        if step % args.save_every == 0 or step == args.steps:
            _atomic_save({"model": model.state_dict(),
                        "opt": opt.state_dict(), "step": step,
                        "data_pos": {"scheme": ResumableEpochSampler.SCHEME,
                                     "epoch": int(_dpos["epoch"]),
                                     "batch": int(_dpos["batch"]),
                                     "n": len(ds), "seed": int(args.seed),
                                     "batch_size": int(args.batch)},
                        # optimizer-id-ordered names: stack/scripts/zerograd_gate.py (post-training gate)
                        "param_names": _opt_param_names(model, opt),
                        **_bdc.ckpt_extra(model), **_r10d.ckpt_extra(model), **_ema_ckpt_extra(_ema, _b1), **_mdc.ckpt_extra(model), **_p10_ckpt_extra(model), **_rng_ckpt_extra(model)}, ck)
            # the one line that makes the order VERIFIABLE from train.log
            print(f"[v3:{args.arm}] ckpt step {step} -> {ck.name}",
                  flush=True)
        if step in _save_at:                 # refcv9 C6: --save-at, a FULL-STATE ckpt at a named (stable-phase) step
            _atomic_save(_ckpt_payload(model, opt, step, _dpos, len(ds), args, _ema, _b1), out_dir / (_lrs.FULL_CKPT_FMT % step))
            print(f"[v3:{args.arm}] full-state ckpt step {step} -> {_lrs.FULL_CKPT_FMT % step}", flush=True)
        if step in MILESTONES or step in _nt_snaps:      # H-NT-DECIDE-1: + the --snapshot-steps (RAW, model-only)
            _atomic_save({"model": model.state_dict(), "step": step},
                       out_dir / f"ckpt_{step}.pt")
        if _ema is not None:                 # refcv8 R8-WARMUP: the EMA weights, model-only, beside the live ones
            if step in MILESTONES or step in _nt_snaps:
                _save_ema_model(_ema, model, step, out_dir / f"ckpt_ema_{step}.pt")
            if step == args.steps:
                _save_ema_model(_ema, model, step, out_dir / "model_ema.pt")
                print(f"[v3:{args.arm}] EMA model-only -> model_ema.pt", flush=True)
        # ---- held-out eval (PI 2026-09-02) --------------------------------
        # ⚠️ WHAT THIS IS AND IS NOT: an in-training MONITOR at T0 on the same
        # loss surface, over a FIXED set of held-out windows. It is NOT the
        # four-metric-family result and must never be quoted as one — the
        # binding families (longitudinal / lateral / tactical / strategic with
        # paired episode-cluster CIs) are a separate T1 job. What it buys is
        # the ability to see generalisation move DURING a 25 h run instead of
        # after it, and to catch train-only improvement early.
        if eval_dl is not None and (step % args.eval_every == 0
                                    or step == args.steps):
            # ⭐ RNG-RESUME: the eval draws from the global stream (sampler noise, the eval iterator's base seed), and
            # the checkpoint above was written BEFORE it. Without this a resume from this step's checkpoint starts on a
            # stream the uninterrupted run had already moved past. Restored at the end of the block.
            _eval_stream = rng_state_capture(model) if EVAL_STREAM_NEUTRAL else None
            model.eval()
            acc, nb_e, eval_err = {}, 0, None
            det_packs = {}          # refcv7 A9 P0: pooled per-window detection packs
            # ⚠️ FAIL LOUD, SURVIVE. An in-training eval is a DIAGNOSTIC; it
            # must never take the run down. A CUDA OOM or a decode error raised
            # in here used to propagate out of train() and END THE RUN. It is
            # now logged as an `eval_error` row + a `[v3:eval] FAILED` line
            # (traceback to stderr), the model goes back to train mode, and
            # training continues from the checkpoint written just above.
            # ⛔ A kernel SIGKILL -- the cgroup OOM killer of
            # C-REFCV3-EVAL-DEATH -- CANNOT be caught by any Python handler;
            # for that case the save-before-eval order above is the whole
            # protection.
            try:
                with torch.no_grad():
                    for eb in eval_dl:
                        if nb_e >= args.eval_batches:
                            break
                        el = compute_losses_v3(
                            model, eb, device, mode=args.mode,
                            ablate_frames=args.ablate_frames)
                        for k, v in el.items():
                            if torch.is_tensor(v) and v.ndim == 0:
                                acc[k] = acc.get(k, 0.0) + float(v.detach())
                            elif isinstance(v, (int, float, bool)):
                                acc[k] = acc.get(k, 0.0) + float(v)
                        for _hd in _det_metrics.HEADS:
                            if el.get(f"_det_pack_{_hd}"):
                                det_packs.setdefault(_hd, []).extend(
                                    el[f"_det_pack_{_hd}"])
                        nb_e += 1
            except Exception as exc:          # noqa: BLE001 (by design)
                import traceback            # local: this block is the boundary
                traceback.print_exc()
                eval_err = f"{type(exc).__name__}: {exc}"
            model.train()
            if eval_err is not None:
                log.write(json.dumps({"step": step, "eval_error": eval_err,
                                      "eval_batches_done": nb_e}) + chr(10))
                log.flush()
                # ASCII-safe on purpose: a UnicodeEncodeError raised while
                # REPORTING the failure would defeat the survival.
                print("[v3:eval] FAILED at step %d: %s -- training continues"
                      % (step, eval_err.encode("ascii", "backslashreplace")
                         .decode("ascii")), flush=True)
            elif nb_e:
                erow = _eval_row_from_acc(acc, nb_e, model)
                # ⭐⭐ refcv7 A9 P0: detection is MEASURED, pooled over the eval windows (AP is a
                # joint ranking, never a batch mean). NaN (undefined) is written as null.
                for _hd, _pk in det_packs.items():
                    for _dk, _dv in _det_metrics.summarise(_pk, _hd).items():
                        erow[_dk] = (None if (isinstance(_dv, float) and _dv != _dv)
                                     else round(float(_dv), 5))
                    # ⭐ refcv7 diagnostics F4: the census AT the per-head gate, NEW keys only
                    # (`{}` unless --det-presence-gates; never read by the planner)
                    for _dk, _dv in _det_metrics.gated_census_keys(_pk, _hd, det_gates).items():
                        erow[_dk] = (None if (isinstance(_dv, float) and _dv != _dv)
                                     else round(float(_dv), 5))
                    # ⭐ refcv8 WP-C I1 + I2: the census AFTER centre-distance NMS (eval_<head>_nms_*) and box3d
                    # z / h BY RANGE (eval_box3d_zh_*), NEW keys only -- `{}` for a default run; never read by the
                    # planner or a loss. ONLY the eval_box3d_zh_nearfield_* z / h keys are quotable.
                    for _dk, _dv in _wpc_eval_keys(_pk, _hd, det_nms_cfg, det_zh_cfg).items():
                        erow[_dk] = (None if (isinstance(_dv, float) and _dv != _dv)
                                     else round(float(_dv), 5))
                    if erow.get(f"eval_{_hd}_conf_ratio_alarm") == 1.0:
                        print("[v3:eval] ALARM %s conf_ratio %s outside [0.5, 1.5] (A10 "
                              "§15.3, a Watch alarm, not a stop)"
                              % (_hd, erow.get(f"eval_{_hd}_conf_ratio")), flush=True)
                # A10 §15.3 INFORMATIVE: the P = R gate on the FIXED TRAIN calibration windows, in
                # eval mode with the RNG isolated (the W-BOOTSTRAP discipline). It can never take
                # the run down: a failure is stamped into the row and training continues.
                if calib_dl is not None:
                    _cpk = {}
                    try:
                        model.eval()
                        with _RngIsolated(device, None), torch.no_grad():
                            for _cb in calib_dl:
                                _cl = compute_losses_v3(
                                    model, _cb, device, mode=args.mode,
                                    ablate_frames=args.ablate_frames)
                                for _hd in _det_metrics.HEADS:
                                    if _cl.get(f"_det_pack_{_hd}"):
                                        _cpk.setdefault(_hd, []).extend(
                                            _cl[f"_det_pack_{_hd}"])
                        for _hd, _pk in _cpk.items():
                            for _dk, _dv in _det_metrics.calib_keys(_pk, _hd).items():
                                erow[_dk] = (None if (isinstance(_dv, float) and _dv != _dv)
                                             else round(float(_dv), 5))
                    except Exception as _cexc:          # noqa: BLE001 (informative)
                        import traceback as _tb
                        _tb.print_exc()
                        erow["eval_calib_error"] = f"{type(_cexc).__name__}: {_cexc}"
                    finally:
                        model.train()
                if _ema is not None:         # refcv8 R8-WARMUP: the EMA weights through the SAME eval, ema_ keys
                    erow.update(_ema_eval_row(model, _ema, eval_dl, args, device,
                                              det_gates, det_nms_cfg, det_zh_cfg))
                erow.update(step=step, eval_batches=nb_e,
                            eval_windows=nb_e * args.batch)
                log.write(json.dumps(erow) + chr(10))
                log.flush()
                print(f"[v3:eval] step {step} "
                      f"loss {erow.get('eval_loss', float('nan')):.4f} "
                      f"traj {erow.get('eval_traj', float('nan')):.4f} "
                      f"lat_tac {erow.get('eval_lat_tac', float('nan')):.4f}",
                      flush=True)
                if _ema is not None:
                    print(f"[v3:eval] step {step} EMA loss {erow.get('ema_eval_loss', float('nan')):.4f} "
                          f"traj {erow.get('ema_eval_traj', float('nan')):.4f} "
                          f"box3d_ap2m {erow.get(_wema.B1_METRIC_KEY)}", flush=True)
                if _eval_stream is not None:     # RNG-RESUME: the B1 re-save just below must carry the stream the run CONTINUES with
                    rng_state_restore(_eval_stream, model)
                if _b1 is not None:          # refcv8 R8-WARMUP B1 guard: decides ONCE, at the first eval >= guard_step
                    try:
                        _b1_row = _wema.b1_guard_apply(_b1, step, erow, opt)
                    except _wema.B1GuardError as e:
                        raise SystemExit(f"[v3] ⛔ B1 guard: {e}")
                    if _b1_row is not None:
                        log.write(json.dumps(_b1_row) + chr(10))
                        log.flush()
                        # ⛔ The checkpoint of THIS step was written BEFORE the eval (the order above is load-bearing)
                        # and so carries the guard as still PENDING. Re-write it with the decision, or a continuation of
                        # a finished run (or a resume after a crash right here) would decide a second time.
                        if step % args.save_every == 0 or step == args.steps:
                            _atomic_save(_ckpt_payload(model, opt, step, _dpos, len(ds), args, _ema, _b1), ck)
                            print(f"[v3:{args.arm}] ckpt step {step} re-saved with the B1 guard decision", flush=True)
                        print("[v3:eval] B1 GUARD at step %d: EMA box3d AP@2 m %.5f vs refcv7-50,400 %.5f -> %s%s" % (
                            step, _b1_row["b1_ema_box3d_ap2m"], _b1_row["b1_ref_box3d_ap2m"],
                            _b1_row["b1_guard"].upper(),
                            " (head peak lr %.3e -> %.3e)" % (_b1_row["b1_head_peak_lr_before"],
                                                              _b1_row["b1_head_peak_lr_after"])
                            if _b1_row["b1_cut"] else ""), flush=True)

            # ---- W-BOOTSTRAP: per-window rows, so the paired episode-cluster
            # bootstrap becomes reachable. ⚠️ A SEPARATE pass: the aggregate row
            # above is untouched, so every banked comparison still holds.
            if eval_win_dl is not None:
                _n_win, _dump_err = 0, None
                # ⛔⛔ EVAL MODE AND A FORKED RNG -- BOTH REQUIRED (2026-09-19, found
                # preparing A7, the dump's first real consumer;
                # tests/test_eval_window_dump_mode.py). The aggregate block above
                # ENDS by restoring train mode, so this pass used to run in TRAIN
                # mode: ego- and route-dropout (0.5 each) fired on the held-out
                # windows, and compute_losses_v3's `if model.training:` gate
                # re-opened C-REFCV3-EVAL-PRIOR-LEAK (held-out labels EMA'd into
                # core.lat/lon_log_prior). Its draws -- and creating this loader's
                # iterator -- also moved the global RNG, so every later training
                # step differed from the same run without the dump. MEASURED on
                # refcv6-windump-20260919, the SAME 16 windows: dump-row mean traj
                # 14.50351 vs the aggregate eval_traj 14.59615.
                model.eval()
                try:
                    with _RngIsolated(device, None), torch.no_grad():
                        with open(args.eval_window_dump, "a",
                                  encoding="utf-8") as _wf:
                            for _wb in eval_win_dl:
                                _wl = compute_losses_v3(
                                    model, _wb, device, mode=args.mode,
                                    ablate_frames=args.ablate_frames)
                                _row = {"step": int(step),
                                        "episode_id": int(
                                            _wb["episode_id"].reshape(-1)[0])}
                                for _k, _v in _wl.items():
                                    if torch.is_tensor(_v) and _v.ndim == 0:
                                        _row[_k] = float(_v.detach())
                                    elif isinstance(_v, (int, float, bool)):
                                        _row[_k] = float(_v)
                                _wf.write(json.dumps(_row) + chr(10))
                                _n_win += 1
                except Exception as _exc:          # noqa: BLE001 (by design)
                    import traceback
                    traceback.print_exc()
                    _dump_err = f"{type(_exc).__name__}: {_exc}"
                model.train()
                # ⛔ n IS STATED, always. A read over fewer windows than a gate's
                # floor must be reported as underpowered, never quoted bare.
                log.write(json.dumps({
                    "step": step, "eval_window_dump": str(args.eval_window_dump),
                    "eval_window_rows": _n_win,
                    "eval_window_dump_error": _dump_err}) + chr(10))
                log.flush()
                print(f"[v3:eval] window dump: {_n_win} rows -> "
                      f"{args.eval_window_dump}", flush=True)
            if _eval_stream is not None:         # RNG-RESUME: the training stream goes on exactly as it would without the eval
                rng_state_restore(_eval_stream, model)
                _eval_stream = None
    # ---- A7: did the freeze hold, and how stale did it get? -------------- #
    if _bnr_loader is not None:
        _bn_recalib_finish(model, _bnr_loader, args, device, out_dir,
                           _run_config, step)
    # ⛔ the done-marker, SAME turn as completion (the v5f supervisor lesson).
    (out_dir / "summary.json").write_text(
        json.dumps({"done": True, "step": step, "arm": args.arm,
                    "seed": args.seed,
                    "wallclock_s": round(time.time() - t0, 1),
                    **_ema_summary_extra(_ema, _b1)}),
        encoding="utf-8")
    log.close()
    print(f"[v3:{args.arm}] DONE at {step} — summary.json written")
    return {"step": step}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--size",
                    choices=tuple(v3.V3_SIZES) + tuple(v3.V3_RIG_SIZES),
                    default="small",
                    help="encoder rung. 'small' is the AS-REGISTERED arm "
                         "(62,930,419); 'xl' is the D-008 >=250M rung "
                         "(217,760,775). ⛔ The size axis moves the ENCODER "
                         "ONLY — the H-vs-F delta is identical at every rung "
                         "(pinned by tests). ⚠️ Anything but 'small' VOIDS the "
                         "registered cost line in PREREG_REFC_V3.md; amend "
                         "BEFORE any read, never after. ⛔ 'tiny' (16,989,725) "
                         "is the VALIDATION RIG rung (V3_RIG_SIZES), not a "
                         "member of the registered ladder: it exists so a "
                         "design change can be gated on the dev box before it "
                         "earns compute, and NOTHING measured at it is a model "
                         "claim or may enter MODEL_REGISTRY.md.")
    ap.add_argument("--arm", choices=("hier", "flat"), required=True,
                    help="v3-H (goal cascade) or v3-F (flat) — the dominance "
                         "pair; delta pinned to the registered lever set")
    ap.add_argument("--data-root", default=None,
                    help="raw epcache root of ep_*.pt (parity-guarded; the "
                         "physicalai-train-e438721ae894 convention)")
    ap.add_argument("--v2-cache", nargs="+", default=None,
                    help="v2 compressed cache dir(s) of *.v2ep.pt (e.g. the B1 "
                         "corpus physicalai-b1-w120-256x640cyl). Swaps the raw "
                         "loader for the lazy LRU-bounded v2 providers; the "
                         "window contract is identical. Pair with "
                         "--image-hw 256 640 for the B1 geometry — the run "
                         "REFUSES a geometry mismatch either way.")
    ap.add_argument("--prefetch-factor", type=int, default=1,
                    help="batches prefetched PER WORKER. One collated batch is "
                         "~940 MB at batch 20, so workers x prefetch bounds "
                         "shared-memory use; torch's default of 2 put 8 "
                         "batches in flight and exhausted a 24 GB /dev/shm.")
    ap.add_argument("--u8-batches", action="store_true",
                    help="ship frames/future_frames through the DataLoader as "
                         "uint8 and convert to float32 [0,1] ON THE DEVICE "
                         "(the dataset contract's own /255). Cuts every "
                         "in-flight batch 4x: at batch 20 / window 8 / 20 "
                         "future frames / 9ch / 256x640 one collated batch is "
                         "3.30 GB fp32 -> 0.83 GB uint8, so 6 workers x "
                         "prefetch 1 hold ~4.95 GB of /dev/shm instead of "
                         "~19.8 GB (the unreclaimable share that put refcv3's "
                         "50 GB cgroup at its cap and OOM-killed it at eval "
                         "steps, MEASURED 2026-09-02). Loss bit-identical "
                         "(pinned). Default OFF: the live run resumes "
                         "byte-identical; this is a next-relaunch arm.")
    ap.add_argument("--eval-cache", default=None,
                    help="HELD-OUT v2 cache (the v7.2 eval split). ⛔ MUST be "
                         "disjoint from --v2-cache: 141 of the 147 v7.2 eval "
                         "clips sit inside the raw B1 corpus, so training on "
                         "'all of B1' trains on the eval set (MEASURED "
                         "2026-09-02).")
    ap.add_argument("--eval-labels", default=None,
                    help="s2_labels_v7.2_eval.jsonl.gz for the eval split")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="run the held-out eval every N steps (0 = off)")
    ap.add_argument("--eval-batches", type=int, default=8,
                    help="FIXED number of eval batches — the same windows "
                         "every time, so step-to-step deltas are the model "
                         "moving and not the sample moving")
    ap.add_argument("--label-clock-max-unverified", type=float, default=None,
                    help="⛔ G3 (SPEC_REFCV7 FIX-2): the largest fraction of a split's clips "
                         "that may lack a MEASURED clock in --clip-clock-sidecar (their labels "
                         "cannot be shown within 0.05 s of the truth). Default None = "
                         "LABEL_CLOCK_MAX_UNVERIFIED_FRAC (0.01). A larger value is an OPERATOR "
                         "decision and is stamped in config.json `label_clock.*.g3`. MEASURED on "
                         "refcv6's splits: train 22/4,369 (0.50 %%), eval 3/139 (2.16 %%).")
    ap.add_argument("--pose-sync-sidecar", default=None,
                    help="⭐ refcv8 X10 (OPT-IN, default OFF): JSON-lines {sid, dt_s, n_rows, delta_us} built by "
                         "`scripts/build_pose_sync_sidecar.py` from each clip's camera timestamps. Re-samples the "
                         "TRAINING window's ego state (pose_last/v0, future poses, pose_hist, goal_tac, actions) at "
                         "the instant the NOW image was captured (0-34 ms later than its stored pose; MEASURED mean "
                         "16.5 ms). No row index, label clock or (sid,k) join moves. Adds NO inference input. "
                         "Stamped in config.json `pose_sync`.")
    ap.add_argument("--clip-clock-sidecar", default=None,
                    help="A16 2026-09-26: JSON-lines {sid, grid_start_s, dt_s} built by "
                         "`scripts/build_clip_clock_sidecar.py` from each clip's 100 Hz "
                         "egomotion log -- the TRUE clock the v7/v8 labels are read on. "
                         "Without it dt comes from the clip's own poses and grid_start is "
                         "0.0 (counted in config.json `label_clock`).")
    ap.add_argument("--v7-labels", default=None,
                    help="s2_labels_v7.2_*.jsonl.gz — the RELEASED tactical "
                         "vocabulary (8x8). Joined per window on "
                         "stable_episode_id(clip_id), the v7.2 index's own "
                         "'ONLY admissible join key'. Sets tac_vocab_version "
                         "to v7.0; without it the trainer derives kin3 (3x3) "
                         "from poses. Coverage is PRINTED and a run below "
                         "50 %% is REFUSED.")
    # ---- D-TACGOAL-1 / D-ROLL-1h: THE TACTICAL-GOAL SET HEAD ------- #
    # ⛔ OPT-IN, AND THE DEFAULT IS LOAD-BEARING. Building this head on
    # the vocabulary alone (D-ROLL-1) added 11,286 params to every rebuild
    # of a checkpoint trained before it existed, so refcv4b, three refcv3
    # checkpoints and the LIVE refcv5 run all stopped loading -- refcv5 was
    # unRESUMABLE, not merely unrollable. A default-OFF switch is what lets
    # a pre-drift `argv` (which cannot mention a flag that did not exist)
    # rebuild the parameter set it was trained with.
    ap.add_argument("--tac-goal-tok-head", action="store_true",
                    help="D-TACGOAL-1: build the 22-token tactical-goal "
                         "SET head (+11,286 params at d_tac 512). "
                         "Requires --v7-labels; kin3 has no tactical goal "
                         "vocabulary and refuses it. OFF by default so a "
                         "banked checkpoint rebuilds with the parameter "
                         "set it was trained with (D-ROLL-1).")
    ap.add_argument("--w-tac-goal", type=float, default=0.0,
                    help="D-TACGOAL: weight on the 22-token tactical-goal SET "
                         "loss (multi-label BCE, tac_goal_head.tac_goal_loss). "
                         "⛔ DEFAULT 0.0 AND THE TERM IS THEN ABSENT FROM THE "
                         "GRAPH -- not multiplied by zero -- so a recipe that "
                         "does not pass it is bit-identical to the pre-wiring "
                         "trainer at a fixed seed. Needs --tac-goal-tok-head "
                         "and --v7-labels; REFC_WEIGHT_GATES refuses a weight "
                         "whose term can never be reached. ⚠️ This weight is "
                         "ADDITIVE: nothing is taken from MANEUVER_WEIGHT and "
                         "no existing term is rebalanced -- that is a PI "
                         "decision (queue item 10), not this flag's.")
    ap.add_argument("--cot-negative-sidecar", default=None,
                    help="⭐ PI 2026-09-16: the absence-is-negative SIDECAR. "
                         "Required by, and only usable with, "
                         "--tac-goal-negatives cot-absence-negative. The path "
                         "IS the opt-in (there is no boolean), the loader "
                         "refuses a sidecar built over a different blob md5, "
                         "and the policy + both md5s are stamped into "
                         "config.json so an arm that supervised caption-"
                         "absence as a negative is identifiable from its own "
                         "artifacts. ⚠️ MEASURED exposure: 692/867 = 79.8 %% of "
                         "the clips asked the traffic-light question WITH a "
                         "visible light carry no traffic-light token. ⛔ That "
                         "is a PRESENCE rate, NOT a false-negative rate -- the "
                         "token is a REACTION, and a light governing another "
                         "lane is a present light with a correctly absent "
                         "reaction. It bounds how many of these new negatives "
                         "COULD be wrong; how many ARE is unmeasured "
                         "(2026-09-16-flywheel-negatives/RESULT.md §4.5).")
    ap.add_argument("--tac-goal-negatives", default="measured",
                    choices=["measured", "geometry", "all",
                             "cot-absence-negative"],
                    help="what an ABSENT goal token means. 'measured' "
                         "(default) reads provenance PER TOKEN FROM THE "
                         "LOADED SPLIT and supervises a negative only for "
                         "geometry-emitted tokens. ⛔ 'all' supervises every "
                         "absent cell: MEASURED, 3,574 of 4,572 clips were "
                         "never ASKED the traffic-light question, so 'all' "
                         "teaches the head that ~78 %% of the corpus has no "
                         "traffic light on no evidence. 'geometry' uses the "
                         "frozen declaration instead of the blob, kept so the "
                         "declaration/data divergence stays measurable.")
    ap.add_argument("--conflict-detector", choices=("auto", "on", "off"),
                    default="auto",
                    help="SPEC_REFCV6_V2 §6 / PREREG_BEV_CAPACITY_COMPETITION "
                         "§4: log cos(g_traj, g_aux) on the SHARED TRUNK every "
                         "step, pooled and per parameter group, plus the two "
                         "scale-SENSITIVE channels (|g_aux|/|g_traj| and the "
                         "projection onto g_traj) that the cosine is blind to. "
                         "'auto' (default) is ON for refcv6 arms with a live "
                         "perception weight and OFF otherwise. LOGGED AND "
                         "REPORTED, NEVER A STOP RULE -- the only thing it "
                         "refuses is to START when its own +1 / 0 / -1 "
                         "controls miss. With it off nothing is constructed "
                         "and metrics.jsonl carries no cd_* key; with it on "
                         "the training step is still bit-identical "
                         "(tests/test_refcv6_grad_conflict.py).")
    ap.add_argument("--conflict-mode", choices=("probe", "subtract"),
                    default="probe",
                    help="'probe' (default) is the PRE-REGISTERED statistic: "
                         "cos(g_traj, g_aux), two extra partial backwards. "
                         "MEASURED overhead on the dev box (CPU, batch 2): "
                         "+72 to +104 %% of step time. 'subtract' costs ONE "
                         "extra backward (+26 to +62 %% MEASURED) by recovering "
                         "the planning gradient from `.grad` by linearity -- "
                         "but its planning side is then the WHOLE planning "
                         "objective, not L_traj. ⛔ That is a DIFFERENT "
                         "statistic; every row it writes stamps "
                         "cd_plan_side=total_minus_aux, and it is not "
                         "interchangeable with 'probe' in a B2 verdict. Both "
                         "leave the training step bit-identical.")
    ap.add_argument("--conflict-every", type=int, default=1,
                    help="log the conflict reading every N steps (default 1, "
                         "which is what the prereg asks for). Raise it only if "
                         "the MEASURED overhead is unacceptable on the real "
                         "trunk -- and then say so in the run record, because "
                         "a median over sparse steps is a different statistic.")
    ap.add_argument("--grad-probe-modules", default="",
                    help="D-TACGOAL-2 / PI queue item 10: comma-separated "
                         "dotted module paths (e.g. "
                         "'tac_goal_tok_head,core.decoder.offset_head') whose "
                         "sum(|grad|) is written into metrics.jsonl on every "
                         "log step, UNROUNDED, measured BEFORE "
                         "clip_grad_norm_. EMPTY BY DEFAULT: with this flag "
                         "absent nothing is computed and the log schema is "
                         "unchanged, so a recipe that does not pass it is "
                         "identical to the pre-probe trainer. It exists "
                         "because tac_goal_tok_head took grad_abs_sum EXACTLY "
                         "0.00000 for all 40,284 steps of refcv5-v2 and "
                         "nothing in the run record said so.")
    ap.add_argument("--v2-lru", type=int, default=6,
                    help="per-process LRU of decoded-payload clips for "
                         "--v2-cache. ⚠️ B1 payloads are ~34 MB/clip "
                         "(256x640 PNG) — the old '2-4 MB' sizing is 8-17x "
                         "low (MEASURED, V5F_SIGKILL.md), and under "
                         "shuffle the hit rate is ~lru/n_clips, so big "
                         "values buy RAM pressure, not throughput. 6 "
                         "matches the v6 chain's setting.")
    ap.add_argument("--equalize-bottom-rows", type=int, default=0,
                    help="C26 mitigation. Zero the bottom N rows of EVERY frame before "
                         "normalisation (train AND eval), and mark them UNOBSERVED in the "
                         "BEV lift. MEASURED 2026-09-23 over the 4,713-clip 416x1024 B1 "
                         "cache: 57.73 %% of clips carry a 26-43 row black strip whose "
                         "presence identifies the rig (0.899 decodable on eval-139); the "
                         "rest carry none. N = 43 (the measured corpus MAX) makes the "
                         "region constant. 0 = off, bit-identical.")
    ap.add_argument("--smoke-seed-ego-frames", action="store_true",
                    help="SMOKE ONLY (refused above 100 steps): the FIRST batch is built from windows whose NOW frame "
                         "is a --join-defect-masks ego-footprint frame, so the VIS-1 re-key path runs at full size "
                         "(read: `vis1_rekeyed` > 0 at step 1). An EXTRA batch: the data order after it is untouched.")
    ap.add_argument("--allow-eval-clips-in-train", action="store_true",
                    help="⛔ DELIBERATE, NAMED OVERRIDE. Permit v7.2 EVAL clips in "
                         "--v2-cache. Refused by default because training on them voids "
                         "every eval-139 number the arm reports. Stamped into config.json.")
    # ---- H-NT-DECIDE-1 (PREREG_NT_DECIDE, PI 2026-10-21): the NavSim token-episode corpus. INPUT PATH ONLY --
    # none of these flags touches the model; each defaults to the pre-NT behaviour, byte for byte.
    ap.add_argument("--window-starts", choices=("all", "first"), default="all",
                    help="H-NT-DECIDE-1 R2: 'first' keeps exactly ONE window per TRAIN episode, t = 0 (a NavSim "
                         "token-episode's NOW is its t0 frame; windows t >= 1 have no frame by contract and would "
                         "raise on decode). Applied to the TRAIN dataset only, BEFORE any join walks the index; the "
                         "eval139 monitor keeps every window. 'all' (default) = the pre-NT index, unchanged.")
    ap.add_argument("--snapshot-steps", type=str, default=None,
                    help="H-NT-DECIDE-1: comma list of steps that each write a model-only RAW ckpt_<step>.pt AND (with "
                         "--ema-decay) ckpt_ema_<step>.pt, beside the fixed MILESTONES. 0 = the step-0 save (fresh "
                         "start only), the warm-start identity control K0's input. Default: none (pre-NT behaviour).")
    ap.add_argument("--nt-heldout", type=str, default=None,
                    help="H-NT-DECIDE-1 K3: the held-out log file (tanitad.nt_heldout/1: the 38 selection-scan logs "
                         "+ every navtest log). REFUSES a --v2-cache clip on any of them. Needs --nt-heldout-sha256 "
                         "and --nt-token-table.")
    ap.add_argument("--nt-heldout-sha256", type=str, default=None,
                    help="H-NT-DECIDE-1: the pinned sha256 of --nt-heldout (the launch gate binds the exact list)")
    ap.add_argument("--nt-token-table", type=str, default=None,
                    help="H-NT-DECIDE-1: clip_id -> (token, log_name) for every --v2-cache clip (nt_labels.py's "
                         "token_table_nt.json); a clip it does not name is REFUSED (unknown provenance)")
    ap.add_argument("--require-parity", action="store_true",
                    help="REFUSE unless --v2-cache references a REGISTERED "
                         "corpus key (B1 is unregistered as of 2026-09-01: "
                         "expect the loud NON-PARITY line without this flag; "
                         "registering B1 is the cross-arm-comparability "
                         "instrument)")
    ap.add_argument("--image-hw", type=int, nargs=2, default=None,
                    metavar=("H", "W"),
                    help="build the encoder at this input geometry (B1: "
                         "256 640). Params unchanged (fully-conv trunk); "
                         "compute scales with area. Applies to --preflight "
                         "too, so the gate runs at the launch geometry.")
    ap.add_argument("--synth-episodes", type=int, default=0,
                    help="CI-ONLY synthetic corpus (mutually exclusive with "
                         "--data-root / --v2-cache)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--mode", choices=("classifier", "diffusion"),
                    default="diffusion")
    ap.add_argument("--anchors", default=None,
                    help="6 s anchor vocabulary (build_refc_anchors.py over "
                         "V3_HORIZONS; the model's synthetic default otherwise)")
    ap.add_argument("--n-anchors", type=int, default=None,
                    help="anchor vocabulary size. Needed when the built file is "
                         "not the 128 the size preset assumes; `load_anchors` "
                         "refuses a shape mismatch, so a wrong value is loud.")
    ap.add_argument("--anchor-v0-conditioned", action="store_true",
                    help="refcv4-b: the anchor file carries `controls` [N, 2] = "
                         "(accel, curvature) and the bank is ROLLED PER WINDOW "
                         "from that window's measured v0 instead of being a "
                         "fixed set of paths in absolute metres. MEASURED on the "
                         "4,823-window banked surface: the fixed-path set reads "
                         "0.3773 m oracle-in-vocabulary (+0.0777 [+0.0528, "
                         "+0.1044] SEPARATED WORSE than ha = 0.2996); the "
                         "v0-conditioned family at 117 candidates reads 0.2610 "
                         "(-0.0387 [-0.0652, -0.0104] BEATS ha). Requires a "
                         "`controls` entry in --anchors; refused without one.")
    ap.add_argument("--anchor-control-units", default=None,
                    choices=["kappa", "alat"],
                    help="⛔ EXPLICIT OVERRIDE ONLY (default None): the anchor "
                         "artifact is the authority on what its own `controls` "
                         "column MEANS, and a controls-carrying file that "
                         "declares no `control_units` is REFUSED unless this "
                         "flag names them (recorded in config.json as "
                         "control_units_source='cli-override-legacy-file'); "
                         "a file that declares a different unit than this "
                         "flag is refused too. MEASURED 2026-09-04: the live "
                         "refcv4b anchors.pt declared nothing, and its "
                         "lateral column read as curvature gives 396 g at "
                         "36 m/s against the true 0.31 g. "
                         "What channel 1 of the anchor controls MEANS. "
                         "'kappa' = curvature 1/m, integrated as supplied. "
                         "'alat' = LATERAL ACCELERATION m/s^2, with curvature "
                         "DERIVED per window as a_lat / max(v0, 4.0)^2 and "
                         "clamped. MEASURED: a constant-CURVATURE family is "
                         "unflyable at speed (104 of 117 anchors break a mu=0.7 "
                         "circle at v0 = 27 m/s, peak 3.96 g); under 'alat' the "
                         "control space IS the Kamm-circle space, and the same "
                         "117 anchors read 0.1987 m oracle-in-vocabulary "
                         "(-0.1009 [-0.1213, -0.0813] vs ha) with 0/117 over "
                         "mu = 0.7 and a 0.68 g peak.")
    ap.add_argument("--anchor-ref-speed", type=float, default=10.0,
                    help="m/s the bank is rolled at where the ego channel was "
                         "WITHHELD by --ego-dropout. Rolling a withheld row from "
                         "its true v0 would put the withheld channel into the "
                         "candidate GEOMETRY, which is a harder leak than the "
                         "ranking one S2 guards.")
    # ---- refcv5 WP-4 / WP-6 ----------------------------------------------
    g5 = ap.add_argument_group(
        "refcv5", "WP-4 (control-space sampler) and WP-6 (agent tokens). "
        "EVERY flag here defaults to OFF, and OFF means NOT CONSTRUCTED: a "
        "run that passes none of them is bit-identical to refcv4b.")
    g5.add_argument("--sampler", default="none", choices=["none", "ddim"],
                    help="E-DDA-3. 'ddim' replaces the metre-space truncated "
                         "denoise with an anchored Gaussian in CONTROL space, "
                         "so every sample re-rolls through the kinematic model "
                         "and is flyable by construction. Needs a "
                         "v0-conditioned vocabulary and --w-u0 > 0.")
    g5.add_argument("--sampler-space", default="control",
                    choices=["control", "metre"],
                    help="DELIBERATE REGRESSION. 'metre' is the DD-literal "
                         "arm that noises the WAYPOINTS; pre-registered to "
                         "FAIL the flyability gate. If it does NOT fail, the "
                         "instrument cannot see what it is cited for: VOID.")
    g5.add_argument("--sampler-train-t-max", type=int, default=50,
                    help="train timestep ~ U[0, t_max). DD uses 50.")
    g5.add_argument("--sampler-infer-t", type=int, default=8,
                    help="the truncation point at eval. DD uses 8.")
    g5.add_argument("--sampler-steps", type=int, default=2,
                    help="DDIM steps at inference. DD uses 2; "
                         "D-REFC-DDAUDIT-2 MEASURED that passes beyond 2 "
                         "collapse the fan spread 104 -> 42 m, so this is NOT "
                         "a capacity knob.")
    g5.add_argument("--sampler-groups", type=int, default=1,
                    help="G samples per anchor. Only G=1 is implemented; G>1 "
                         "refuses and names the three consumers that still "
                         "assume an N-wide fan.")
    # ---- refcv5 P14: THE SAMPLER MUST RANK THE FAN IT EMITTED ----------- #
    # ⛔⛔ THESE TWO FLAGS DID NOT EXIST IN THIS TRAINER, AND THAT IS THE WHOLE
    # DEFECT. MEASURED 2026-09-06: `sel_refined` / `sel_score_emitted` appear
    # ZERO times in `refc_v3_train.py` (control: `sel_` appears 8 times, so the
    # zero is not a broken probe), while `refc_train.py` -- the v1.2 trainer --
    # has carried both since D-SEL. So `AnchoredDiffusionDecoder` implements
    # emitted-fan ranking, `refc.py` stamps `sampler_ranks_the_fan:
    # bool(self.sel.refined)` into every telemetry row, and the refcv5 arm had
    # NO WAY TO SET IT. It shipped `False`: the fan is SAMPLED, then ranked by
    # the CLASSIFIER surface -- a score computed BEFORE any sample was drawn.
    #
    # ⭐ WHAT IT COSTS, MEASURED ON THE BANKED FAN AT ZERO GPU (n = 881 windows
    # / 40 episodes, paired episode-cluster bootstrap):
    #   refc-base-30k  ADE 0.4728 shipped vs 0.1914 fan-best -- a recoverable
    #                  +0.2813 m, 95 % CI [+0.2127, +0.3543], separated;
    #                  a >2x-better trajectory sits IN THE FAN on 41.09 % of
    #                  windows and the ranking does not pick it.
    #   refc-xl-30k    +0.3075 m, CI [+0.2397, +0.3778]; 45.40 % of windows.
    # ⚠️ That is a CEILING on the lever, not its expected value -- it is what a
    # perfect re-ranking of the SAME fan would buy.
    #
    # ⛔ THE TWO ARE A PAIR AND THE TRAINER REFUSES THEM SPLIT (mirroring
    # `refc_train.py`'s own refusal). `--sel-refined` ALONE is the MEASURED
    # HARMFUL lever: 0.0259 m separated WORSE, flipping 29.82 % of picks and
    # lowering BOTH minority recalls -- because it ranks by a score that is one
    # pass STALE. `--sel-score-emitted` is what makes the score describe the
    # EMITTED fan; together they are the fix, apart they are the defect.
    g5.add_argument("--sel-refined", action="store_true",
                    help="rank by the REFINED/SAMPLED confidence instead of "
                         "the classifier surface. [!] ALONE THIS IS THE "
                         "MEASURED-HARMFUL LEVER (0.0259 m separated WORSE): "
                         "it ranks by a 1-pass-stale score. Must be paired "
                         "with --sel-score-emitted.")
    g5.add_argument("--sel-score-emitted", action="store_true",
                    help="P14. Score the EMITTED fan with one extra pass whose "
                         "OFFSET IS DISCARDED, so `anchor_traj` is bit- "
                         "unchanged and every banked oracle-in-fan contrast "
                         "stays comparable. Requires --sel-refined.")
    g5.add_argument("--sel-score-emitted-t", type=int, default=-1,
                    help="timestep for the emitted-fan scoring pass. -1 "
                         "continues the loop's own schedule. [!] ON A SAMPLER "
                         "ARM PASS 0: the sampler conditions through the "
                         "CONTINUOUS `time_mlp`, and t must name the fully "
                         "denoised state the fan actually is.")
    g5.add_argument("--ack-ddim-no-u0", action="store_true",
                    help="⭐ PI RULING 2026-09-11. PERMIT `--sampler ddim` with "
                         "`--w-u0 0` (refcv6 arm D) and STAMP the choice into "
                         "config.json as `u0_absent_under_ddim`. ⛔ This is a "
                         "RECORD, not a fix: the arm is still a denoiser "
                         "supervised only through the integrator, and every log "
                         "row still says 'sampler: ddim'. ⛔ Without it the "
                         "refusal stands. D-DDV1-NO-DENOISING-LOSS: DD-v1 has "
                         "no epsilon-prediction and no denoising MSE at all, so "
                         "our --w-u0 is an invention rather than a port, and "
                         "this trainer's own default is already 0.0.")
    g5.add_argument("--w-u0", type=float, default=U0_WEIGHT_DEFAULT,
                    help="weight on the x0 loss, in CONTROL space -- the only "
                         "term that supervises the sampler in the space it "
                         "samples in.")
    # ---- refcv5 STAGE 0: the FEASIBILITY-AWARE DECODE ------------------- #
    # ⛔⛔ THESE FLAGS EXIST BECAUSE THE MECHANISM WAS UNREACHABLE. MEASURED
    # 2026-09-05: `refc_v3_train.py` contained the string `feasible` ZERO
    # times, while `DecoderConfig.feasible_decode` and its projection had been
    # built, validated and banked. A capability the search cannot reach is not
    # a capability -- `DESIGN_CONSTRAIN_BY_CONSTRUCTION.md` part (2), *make the
    # good representable, ALONE IT DOES NOTHING*, observed on our own asset.
    #
    # What it buys, MEASURED on the refcv3 fan: `envelope` 0.8879 -> 0.0000 and
    # `kamm_over` 0.8408 -> 0.0000 (structural zeros, not small numbers),
    # `peak_g` 4.1789 -> 0.5964 g = 96.87 % of the gap; at MATCHED `fan_peak_g`
    # it costs -0.0103 m of oracle-ADE where an isotropic shrink costs +0.7680.
    # At T1 the whole deployment cost is `ade_0_2s` +0.0012 m -- 1.2 mm -- while
    # yaw-rate error falls 80.4 %. The RL stage this replaces FAILED its
    # committed exit at both seeds at +0.0362 m while making the fan LESS safe.
    #
    # ⛔ DEFAULT OFF, and OFF RETURNS THE SAME OBJECT (`refc.py::_feasible`
    # first line), so a run that passes none of these is bit-identical to
    # today -- proven at 4,823/4,823 windows, max |delta| = 0.0.
    g5.add_argument("--feasible-decode", action="store_true",
                    help="project every emitted fan onto the friction-feasible "
                         "set INSIDE the decoder, at every pass that moves a "
                         "waypoint. An envelope- or Kamm-violating path becomes "
                         "UNREPRESENTABLE -- an identity, not a penalty. A "
                         "reward moves the ranking by 0.001 and a post-train "
                         "veto closed ~2.7 pct of the gap while regressing T1 "
                         "+0.0362 m; both are soft, because they penalise a "
                         "path the decode can still emit.")
    g5.add_argument("--feasible-mu", type=float, default=0.7,
                    help="friction circle. <= 0 disables the Kamm disc and "
                         "keeps only the box clamp.")
    g5.add_argument("--feasible-entry", action="store_true",
                    help="also bind the FIRST step's speed to v0 +- a*dt. The "
                         "pre-registered `+entry` variant drives "
                         "`fan_infeasible` 0.8916 -> 0.0000 EXACTLY across all "
                         "51,200 candidates, and is the only variant that "
                         "removes the `off_reach` +0.2311 regression. Needs a "
                         "v0-conditioned bank: without v0 there is no entry "
                         "speed to bind to, and it is REFUSED at startup.")
    g5.add_argument("--feasible-a-max", type=float, default=4.0,
                    help="longitudinal box clamp, m/s^2. Defaults to the "
                         "SCORER's own A_MAX_MPS2 -- a projection run at a "
                         "different bound is approximately feasible and "
                         "reports a residual that looks like noise.")
    g5.add_argument("--feasible-kappa-max", type=float, default=0.2,
                    help="curvature box clamp, 1/m.")
    g5.add_argument("--feasible-prefix-slots", type=int, default=4,
                    help="the UNIFORM prefix the scorer differentiates (4 = "
                         "the 2 s window at 0.5 s spacing). ⛔ The prefix dt is "
                         "DERIVED from anchor_slots and a NON-UNIFORM prefix is "
                         "REFUSED at startup, never guessed -- the `df` / "
                         "`step_s` scope family in a geometry costume.")
    g5.add_argument("--agent-cls-weight", default="off",
                    choices=["off", "train2400", "b1"],
                    help="H-BOXCLS-1. 'train2400' weights the slot `cls` term by INVERSE TRAIN "
                         "FREQUENCY, read from the banked artifact "
                         "`tanitad/data/agent_cls_weights_train2400.json` (2,308 episodes / "
                         "12,122,129 boxes, imbalance 1071.1:1). 'off' is bit-identical to today. "
                         "MEASURED: the unweighted cls term collapses to ONE class of ten on "
                         "2000/2000 slots, and the signal IS linearly readable from the head's own "
                         "features (d7fa093), so the collapse is an OBJECTIVE failure.")
    g5.add_argument("--agents", default="off",
                    choices=["off", "head", "oracle"],
                    help="E-AGT-*. 'head' = the LEARNED monocular 3D head "
                         "(the deliverable arm; vision-only at inference, "
                         "obstacle.offline as TRAIN-TIME labels). 'oracle' = "
                         "GROUND-TRUTH boxes fed at inference: the CEILING, "
                         "INADMISSIBLE as a capability claim, run ONCE to "
                         "price the mechanism before any detector GPU-day. If "
                         "the oracle does not separate on LONGITUDINAL AND "
                         "TACTICAL the whole mechanism is refused.")
    g5.add_argument("--w-agent", type=float, default=AGENT_WEIGHT_DEFAULT,
                    help="weight on the GT-supervised detection set loss.")
    g5.add_argument("--agent-queries", type=int,
                    default=AGENT_QUERIES_DEFAULT,
                    help="detection queries. 300 since SPEC_REFCV7 A9 R4 (>= 2x the "
                         "120-target max on the refcv6 corpus line); before that 100, "
                         "ruled by the Master Mind "
                         "(mm-decisions M17) on the TRAIN corpus: mean 4.39, "
                         "p99 30, MAX 94 over 433,040 frames / 12,122,129 "
                         "boxes / 2,308 clips. The previous 32 came from "
                         "val40 (max 24) and is REFUTED on train -- it drops "
                         "41,362 boxes (2.18 pct) on 3,250 frames and "
                         "match_slots keeps the NEAREST N, so the nearest "
                         "SACRIFICED target sits at 13.1 m, inside the "
                         "braking envelope. N=64 does not fix it either "
                         "(33.9 m). 94 is a max over a SAMPLE, not a bound; "
                         "100 carries headroom and is DETR's ordinary budget.")
    g5.add_argument("--agent-w-project", type=float, default=0.0,
                    help="weight on the IMAGE-PLANE term. A monocular head "
                         "supervised only in BEV metres is asked to regress "
                         "the one axis it cannot directly see, with no term "
                         "in the space it can. NEEDS --agent-rig-camera: a "
                         "non-zero weight with no camera REFUSES (it used to "
                         "no-op while being stamped -- mm-decisions M18).")
    g5.add_argument("--agent-w-ground", type=float, default=0.0,
                    help="weight on the road-plane range prior. Costs NO "
                         "label (rig z=0 IS the road plane, MEASURED), so it "
                         "also trains on the NO_LABEL frames past ~20 s. "
                         "NEEDS --agent-rig-camera, and prefers "
                         "'extrinsics': it back-projects through the road "
                         "plane, so a NOMINAL (pitch-free) mount biases its "
                         "range directly.")
    g5.add_argument("--agent-rig-camera", default="off",
                    choices=list(AGENT_RIG_CAMERA_SOURCES),
                    help="the RigCamera the two monocular terms are computed "
                         "against. 'off' = none, and then a non-zero "
                         "--agent-w-project/--agent-w-ground REFUSES at "
                         "startup. 'nominal' = boresight-forward mount with "
                         "NO pitch (stamped as such). 'extrinsics' = built "
                         "from a sensor_extrinsics quaternion on file -- the "
                         "only admissible constructor for corpus work.")
    g5.add_argument("--agent-rig-extrinsics", default=None,
                    help="JSON with the front-wide sensor_extrinsics "
                         "quaternion (qx/qy/qz/qw = rotation_cam_to_vehicle) "
                         "and optional x/y/z [m] in the rig frame. Required "
                         "by --agent-rig-camera extrinsics.")
    g5.add_argument("--agent-rig-extrinsics-allow-partial",
                    action="store_true",
                    help="accept a PER-CLIP extrinsics table that does not "
                         "cover every episode of the run. Without it a gap "
                         "REFUSES: the uncovered rows get no camera, both "
                         "monocular terms skip them, and config.json would "
                         "still read mount_pose_scope PER-CLIP -- the M18 "
                         "dead-flag defect with a camera in place of a "
                         "weight. The coverage is stamped either way.")
    g5.add_argument("--agent-cam-height", type=float, default=1.5,
                    help="mount height [m] for --agent-rig-camera nominal. "
                         "The MEASURED corpus band is 1.43-1.56 m; outside "
                         "it the run warns, and outside 0.5-3.0 m it "
                         "refuses.")
    g5.add_argument("--agent-sigma-range", type=float, default=0.0,
                    help="E-AGT-BUDGET: range-noise sigma (m) on the ORACLE "
                         "boxes. The sigma where separation dies IS the "
                         "detector specification.")
    g5.add_argument("--agent-miss-rate", type=float, default=0.0,
                    help="E-AGT-BUDGET: the miss rate on the ORACLE boxes.")
    g5.add_argument("--agent-join", default=None,
                    help="obstacle.offline join file (.jsonl or .jsonl.xz) "
                         "-- the TRAIN-TIME LABELS for --agents head. Without "
                         "it the batch carries no `agent_box` and "
                         "--w-agent > 0 REFUSES, because a run that stamps "
                         "w_agent > 0 while training no detector reads as "
                         "'the agent head does not help'. Train corpus: "
                         "HF Sayood/tanitad-ph0-aug120 -> "
                         "joins/train2400_agents.jsonl.xz (2,308 clips, "
                         "433,040 frames, md5 "
                         "24cbdca8c3b23aafc2fb17e6bf99cf76).")
    g5.add_argument("--join-defect-masks", default=None,
                    help="refcv8 WP-C I3 / fixes 3+4 (OPT-IN): the join label-defect list "
                         "(tanitad.join_label_defects/1, sha12-keyed; "
                         "stack/tanitad/configs/refcv8_join_label_defects.json, mined from the train2400 join). "
                         "The TRAIN join reader drops the ego-as-agent boxes and MASKS the id-switch rate rows; "
                         "the EVAL reader is unmasked (eval comparability with refcv7). Counts + sha256 in "
                         "config.json[agent_join_stats][train][defect_masks]. Needs --agent-join.")
    g5.add_argument("--agent-pad", type=int, default=0,
                    help="targets per window in the padded block. 0 = the "
                         "join's own MEASURED max, so nothing is truncated "
                         "before match_slots applies its counted nearest-N "
                         "policy. A smaller value truncates VISIBLY (counted "
                         "in agent_n_truncated), never silently.")
    g5.add_argument("--agent-join-no-rates", action="store_true",
                    help="skip the per-track rate finite differences. The "
                         "rates term is then computed over ZERO items and "
                         "SAYS SO -- but v_rel_x is what the LONGITUDINAL "
                         "family (closing speed, TTC) is built from, so the "
                         "default computes them.")
    g5.add_argument("--agent-join-verify", default="auto",
                    choices=["auto", "off"],
                    help="check --agent-join against its sidecar's DECLARED "
                         "digest scope (mm-decisions M18). 'auto': verify if "
                         "a sidecar exists; REFUSE if it exists and declares "
                         "no scope (the two joins' md5s cover DIFFERENT "
                         "artifacts -- train's the .xz, val40's the .jsonl -- "
                         "and guessing from the filename is MEASURED wrong); "
                         "warn if there is no sidecar at all. 'off' records "
                         "in config.json that the operator checked nothing.")
    g5.add_argument("--agent-join-allow-legacy-ids", action="store_true",
                    help="accept a join that matches this corpus ONLY through "
                         "the LEGACY 16-bit episode id. That key is the first "
                         "4 BYTES of the clip id and COLLIDES (34 of 2,308 "
                         "clips on the train join), so an episode absent from "
                         "the join can match a different clip that is "
                         "present. Stamped into config.json.")
    # ---- refcv7 A9 (SPEC_REFCV7 §14): the REFINED slot heads, BOTH of them ---------- #
    g5.add_argument("--slot-presence-loss", default="bce", choices=["bce", "focal"],
                    help="refcv7 A9 R1, for BOTH slot heads (box3d + agent). 'focal' = sigmoid "
                         "focal presence (alpha 0.25, gamma 2, weight 2.0, / n matched GT) AND "
                         "the focal matching cost -- the 5/5 nuScenes camera-head recipe. 'bce' "
                         "(default) = the pre-A9 BCE with NO_OBJECT_W 0.1, bit-identical.")
    g5.add_argument("--slot-presence-prior", type=float, default=0.05,
                    help="refcv7 A9 R1: the presence logit's INIT prior for both slot heads "
                         "(A9: 0.01; default 0.05 = the pre-A9 AgentSlotDecoder.PRESENCE_PRIOR).")
    g5.add_argument("--slot-deep-supervision", action="store_true",
                    help="refcv7 A9 R2: supervise EVERY decoder layer of both slot heads "
                         "(shared norm+head, re-matched per layer, summed; 0 parameters). "
                         "Inference reads the last layer.")
    g5.add_argument("--slot-vis1", action="store_true",
                    help="refcv7 A9 R3: VIS-1 targets with IGNORE semantics for both slot heads "
                         "(POSITIVE = in field AND vis_frac >= 0.30 AND >= 100 px; every other "
                         "real object IGNORE). Needs --vis1-sidecar, --agent-join, --join3d. "
                         "Also turns on the P0 detection metrics in the in-run eval.")
    g5.add_argument("--slot-query-select", choices=("learned", "heatmap", "learned_ref"),
                    default="learned",
                    help="refcv7 A14 (SPEC_REFCV7 §19): the BOX head's query selection. learned (default) = the "
                         "learned query table, bit-identical; heatmap = HQS: each query anchored at a cell of a "
                         "BEV centre heatmap's top-K (DINO mixed query selection), box centre = anchor + "
                         "tanh(raw) x 4 m. Needs BEV features (--w-map > 0 or --bev-source map_hires_pool). "
                         "learned_ref = one TRAINABLE anchor per query (DAB-DETR static anchors), same "
                         "position embed and anchor-relative centre, no heatmap.")
    g5.add_argument("--vis1-sidecar", default=None,
                    help="refcv7 A9 R3: the VIS-1 sidecar (.npz) from "
                         "scripts/precompute_vis1_sidecar.py, covering EVERY clip of the train "
                         "and eval caches; its sha256 is stamped in config.json[vis1].")
    g5.add_argument("--det-presence-gates", default=None,
                    help="refcv7 diagnostics F4 (OPT-IN): the per-head detection gate JSON "
                         "(stack/tanitad/configs/refcv7_det_presence_gates_train.json: the TRAIN "
                         "P = R gate of box3d and agent). The in-run eval ALSO reports the census "
                         "at those gates under NEW keys eval_<head>_gated_* (conf_ratio, its A10 "
                         "alarm, precision/recall/F1); the declared 0.5-gate keys keep their "
                         "meaning. Never reaches the planner. Needs --slot-vis1.")
    g5.add_argument("--det-nms", default=None,
                    help="refcv8 WP-C I1 / F4b (OPT-IN): the per-head centre-distance NMS JSON "
                         "(tanitad.det_nms/1: radius_m + gate + p_floor per head; "
                         "stack/tanitad/configs/refcv7_det_nms_train.json is bound to refcv7-r101-s0 @ 50,400 -- a "
                         "refcv8 checkpoint needs its own, INTEGRATION_WPC I4). The in-run eval ALSO reports the "
                         "census after NMS at the file's own gate under NEW keys eval_<head>_nms_*; the declared "
                         "keys keep their meaning. Never reaches the planner or a loss. Needs --slot-vis1.")
    g5.add_argument("--det-zh-trust", default=None,
                    help="refcv8 WP-C I2 / fix 5 (OPT-IN): the z / h range-trust JSON (tanitad.det_zh_trust/1, "
                         "stack/tanitad/configs/refcv8_box_zh_range_trust.json). The in-run eval ALSO reports box3d "
                         "z / h error BY RANGE under NEW keys eval_box3d_zh_*; bins beyond the derived near field "
                         "(30 m) are flagged low-trust and ONLY the eval_box3d_zh_nearfield_* keys may be quoted. "
                         "Needs --slot-vis1, --w-box3d > 0 and --join3d.")
    g5.add_argument("--agent-presence-hard", action="store_true",
                    help="hard-mask sub-threshold slots instead of soft "
                         "scaling. Soft is the default BECAUSE a hard mask has "
                         "zero gradient to the presence head through the "
                         "planner loss.")
    # ---- WP-D: the BEV auxiliary loss (TRAINING-ONLY) -------------------
    g5.add_argument("--bev-aux", default="off", choices=["off", "col", "xcol"],
                    help="WP-D. Supervise the trunk's feature map with a POLAR "
                         "agent-occupancy target built from the same "
                         "obstacle.offline join --agent-join loads. TRAINING-"
                         "ONLY: the head is constructed LAST and removing it "
                         "is BIT-IDENTICAL at the planner's output (pinned by "
                         "stack/tests/test_bev_aux.py). 'col' = one ray MLP "
                         "per azimuth column, no cross-column mixing (the "
                         "CHEAP FLOOR, and the arm the cylindrical projection "
                         "justifies); 'xcol' = one self-attention block over "
                         "the column tokens, so cross-column reasoning is an "
                         "ABLATION rather than an assumption.")
    g5.add_argument("--w-bev-aux", type=float, default=0.0,
                    help="weight on the BEV auxiliary loss. ⛔ Checked against "
                         "the trajectory loss at step 0 by "
                         "refc_bev_aux.assert_loss_parity: E-DEC-18b MEASURED "
                         "the sibling PSG term sitting 10-30x above the "
                         "objective it was meant to support, at EVERY weight "
                         "tested, and destroying the encoder.")
    g5.add_argument("--bev-aux-occlusion", default="mask",
                    choices=["mask", "none"],
                    help="the THIRD STATE. 'mask' (default) marks cells behind "
                         "an occluder UNOBSERVABLE and does not supervise "
                         "them. ⛔ 'none' is the DELIBERATE REGRESSION: it "
                         "supervises occluded space as FREE, which is the "
                         "two-state merge WP-A flagged. MEASURED on B1 EVAL "
                         # ⚠️ `%%`, NOT `%`. argparse formats a help string
                         # against a dict, so a bare `% o` becomes a `%o`
                         # conversion and `--help` dies with `TypeError: %o
                         # format: an integer is required, not dict`. MEASURED
                         # here 2026-09-07: this exact defect, caught by
                         # `test_p14_trainer_help_lists_the_flags_and_mine_are_ascii`
                         # -- which is why that test asserts on the RETURN CODE
                         # of a real `--help` subprocess and not on the text.
                         "(26,394 frames): 17.66 %% of cells are occluded and "
                         "27.96 %% of OCCUPIED cells are, so 'none' mislabels "
                         "more than a quarter of the agents as empty road.")
    g5.add_argument("--bev-aux-detach", action="store_true",
                    help="⛔ DELIBERATE REGRESSION: the head reads a DETACHED "
                         "feature map, so it learns the target and teaches the "
                         "trunk NOTHING. The arm that proves the aux gradient "
                         "actually reaches the trunk.")
    g5.add_argument("--bev-aux-rng", type=int, default=24,
                    help="range bins over --bev-aux-rmax (24 x 2.5 m = 60 m, "
                         "matching bev_raster's x_fwd_m).")
    g5.add_argument("--bev-aux-rmax", type=float, default=60.0,
                    help="target range, metres.")
    g5.add_argument("--bev-aux-pos-weight", type=float, default=30.61,
                    help="BCE positive-class weight. ⭐ A pre-registered "
                         "CONSTANT from the MEASURED corpus base rate "
                         "(3.1634 %% of supervised cells over the whole B1 "
                         "EVAL join => (1-p)/p = 30.61), NEVER computed from "
                         "the batch: a batch-derived weight makes two arms "
                         "with identical flags optimise different objectives.")
    g5.add_argument("--bev-aux-shuffle", action="store_true",
                    help="⭐ THE INFORMATION CONTROL. Pair each row's features "
                         "with ANOTHER row's BEV target (a deterministic "
                         "roll-by-1 over a SHUFFLED batch, so the partner is "
                         "an unrelated window and NO RNG is consumed — the "
                         "arm stays seed-comparable with the real one). Same "
                         "head, same parameter count, same gradient "
                         "magnitude, ZERO information. ⛔ If the real arm's "
                         "gain over aux-off is matched here, the gain is a "
                         "capacity/regularisation effect and NOT agent "
                         "content — the WP-A `shuffled` control, moved from "
                         "the probe into the trainer.")
    g5.add_argument("--bev-aux-hidden", type=int, default=256)
    g5.add_argument("--bev-aux-dtok", type=int, default=64)
    # ---- refcv5 WP-B (`E-WP-INDEX-1`): DiffusionDrive coupling (1) -------- #
    g5.add_argument("--wp-index", default="off", choices=["off", "on"],
                    help="⭐⭐ WP-B — WAYPOINT-INDEXED cross-attention into "
                         "the SPARSE agent tokens. Each anchor query's current "
                         "waypoint estimate (metres, ego frame) is the ADDRESS: "
                         "the metric relation between those waypoints and each "
                         "agent slot's decoded centre becomes a per-head "
                         "additive attention bias, so the trajectory's own "
                         "geometry decides which agent it reads. ⛔ NOT a "
                         "fusion block — the query LATENT never enters the "
                         "address. ⛔ REQUIRES --agents head|oracle: with no "
                         "agent tokens there is nothing to address and the arm "
                         "would read as 'the index does not help' while never "
                         "having had one. ⛔ Indexes the SPARSE tokens and "
                         "never a dense BEV raster (WP-A MEASURED a "
                         "quantisation floor of AP 0.4713 on the raster route "
                         "that no training removes).")
    g5.add_argument("--wp-index-mode", default="geom",
                    choices=list(_refc_wp_index.WP_INDEX_MODES),
                    help="⛔ THE PRE-REGISTERED CONTROLS, as run modes. "
                         "geom = the treatment. shuffle = waypoints permuted "
                         "ACROSS THE BATCH, so each row is addressed with "
                         "another sample's geometry — if this matches the real "
                         "arm the coupling is CAPACITY, not CONTENT (refuses "
                         "batch < 2, where the permutation is the identity). "
                         "const = every waypoint at --wp-index-const-xy, the "
                         "no-information address; its known value is a bias "
                         "IDENTICAL across the anchor axis.")
    g5.add_argument("--wp-index-detach", action="store_true",
                    help="⛔ THE DETACHED CONTROL. Compute the address but "
                         "block the gradient it would send back through the "
                         "waypoints and the agent boxes into the trunk. Its "
                         "known value is a trunk gradient of EXACTLY zero "
                         "through the index path.")
    g5.add_argument("--wp-index-radius-m", type=float, default=0.0,
                    help="> 0 turns on the DEFORMABLE/LOCAL variant: an agent "
                         "further than this from every waypoint of a query is "
                         "masked out of that query's attention. 0 (default) is "
                         "the soft bias-only index, which is the PRIMARY arm; "
                         "the radius is the pre-registered NEXT LEVER if the "
                         "soft arm misses its bar.")
    g5.add_argument("--wp-index-hidden", type=int, default=32,
                    help="width of the per-layer bias MLP. Cost is "
                         "`8*h + h + h*H + H` per decoder layer — 552 params "
                         "per layer at h=32, H=8, and param_breakdown reports "
                         "it on its OWN line, carved out of `decoder`.")
    g5.add_argument("--wp-index-scale-m", type=float, default=10.0,
                    help="metres. Normaliser for the metric address features "
                         "(NOT a cut-off — that is --wp-index-radius-m).")
    g5.add_argument("--wp-index-const-xy", type=float, nargs=2,
                    default=(10.0, 0.0), metavar=("X_M", "Y_M"),
                    help="the const control's fixed address, metres, ego "
                         "frame (x forward, y left).")
    ap.add_argument("--withheld-bank", default="fixed",
                    choices=list(refc.WITHHELD_BANK_MODES),
                    help="H-EGO-LIT-4: the speed a WITHHELD row's anchor bank "
                         "is rolled at (v0-conditioned vocabularies only). "
                         "fixed = --anchor-ref-speed (the shipped roll; "
                         "bit-identical to the pre-flag trainer); pred = the "
                         "model's OWN detached vision-only g_tac 2 s speed "
                         "(SparseDrive's pattern), clamped to [0, "
                         "--withheld-speed-max]; random = a draw from the "
                         "TRAINING marginal of v0 (the blindness CONTROL); "
                         "none = every row at the reference speed (the field's "
                         "speed-blind vocabulary). Stamped in config.json "
                         "under seams.withheld_bank and withheld_bank.")
    ap.add_argument("--withheld-bank-warmup", type=int, default=0,
                    help="steps trained on the FIXED withheld bank before "
                         "--withheld-bank pred/random goes live (the goal "
                         "head's speed is noise at step 0). Logged per step "
                         "as withheld_bank_active.")
    ap.add_argument("--withheld-speed-max", type=float, default=35.0,
                    help="clamp for --withheld-bank pred, m/s.")
    ap.add_argument("--sel-accel-max", type=float, default=None,
                    help="S2 reach-clamp bound in m/s^2. RE-DERIVE IT FOR THE "
                         "HORIZON: `horizon_s` is max(horizons)*0.1, so the "
                         "band is a*horizon_s. The 2.5 default is a 2 s number "
                         "(+-5 m/s); at 6 s it opens to +-15 m/s and kills "
                         "only 18.02 pct of a data-driven vocabulary. MEASURED "
                         "pick for V3_HORIZONS: 2.0 (+-12 m/s, kills 26.23 "
                         "pct, deletes 0.000 pct of eval / 0.007 pct of train "
                         "GT, dADE +0.00000 m).")
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    # ---- refcv9 C6 (REFCV9_DESIGN sec. 2.6 R6): the WSD schedule + the decay branch (tanitad/train/lr_schedule.py) ---- #
    ap.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="cosine",
                    help="cosine (default: warm-up then cosine to 0, bit-identical to the pre-C6 lambda) | wsd (warm-up, STABLE "
                         "at the peak, then a LINEAR decay to 0 over the last --wsd-decay-steps steps).")
    ap.add_argument("--wsd-decay-steps", type=int, default=0,
                    help="N > 0 iff --lr-schedule wsd: the length of the linear decay (the last N of --steps). The refcv9 full "
                         "run: --warmup 1000 --steps 73280 --wsd-decay-steps 12458; E2: --steps 6000 --wsd-decay-steps 1000.")
    ap.add_argument("--wsd-branch-from", type=str, default=None,
                    help="a NEW run (own --out) that resumes the FULL state of this STABLE-phase checkpoint (ckpt.pt / "
                         "ckpt_full_<s>.pt of a --lr-schedule wsd run, config.json beside it) at step s, and decays linearly "
                         "over s .. s+M to 0. REFUSES a warm-up/decay-phase checkpoint, an argv that differs from the source's "
                         "(except --out/--steps/--save-at/branch flags), and --steps != s + M. Needs --wsd-branch-decay M.")
    ap.add_argument("--wsd-branch-decay", type=int, default=0,
                    help="M > 0 iff --wsd-branch-from: the branch's decay length; --steps must be the source step + M.")
    ap.add_argument("--save-at", type=str, default=None,
                    help="comma list of steps that each write a FULL-STATE ckpt_full_<step>.pt (model, optimiser, EMA, data "
                         "position: resumable, so it can seed a --wsd-branch-from), beside ckpt.pt. Default: none.")
    # ---- refcv6 §2: the trunk and the optimiser the papers actually use --- #
    # ⛔ BOTH DEFAULT TO TODAY'S BEHAVIOUR. `--trunk refc` + `--opt adam` is
    # bit-for-bit the pre-refcv6 trainer (pinned by
    # tests/test_refcv6_trunk.py::test_default_optimiser_is_bit_identical).
    ap.add_argument("--trunk", choices=("refc", "timm"), default="refc",
                    help="refcv6 §2. `timm` builds `resnet34.a1_in1k` with "
                         "ImageNet weights (DiffusionDrive's trunk and "
                         "DiffusionDrive's init, `rl_config.py:16-18`); it "
                         "REFUSES to build if the weights did not load. "
                         "`refc` (default) is the in-repo random-init 90.5 M "
                         "trunk. ⚠️ The two differ in feat_dim (512 vs "
                         "base_width*8): switching is a new arm, never a "
                         "resume.")
    ap.add_argument("--trunk-in-channels", type=int, default=0,
                    help="0 = leave the config's `in_channels` alone. It is "
                         "3*K: the stack width the corpus delivers, and K is "
                         "DERIVED from it. 9 = our 3-frame stack (the PI's "
                         "2026-09-16 default), 3 = DD's single frame.")
    ap.add_argument("--trunk-name", default="resnet101.a1_in1k",
                    help="timm backbone id. ⭐ PI 2026-09-16: PRIMARY "
                         "`resnet101.a1_in1k` (42,500,160 params; 1024 @ "
                         "stride-16 / 2048 @ stride-32), SECOND COMPARISON RUN "
                         "`resnet34.a1_in1k` (21,284,672; 256 / 512) -- the "
                         "papers' and DiffusionDrive's own. Every channel "
                         "count is read from timm's `feature_info`, so a swap "
                         "needs no model-code change.")
    ap.add_argument("--eval-window-dump", default=None, metavar="PATH",
                    help="⭐ write ONE JSONL ROW PER EVAL WINDOW to PATH, each "
                         "carrying `episode_id` = stable_episode_id(clip_id). "
                         "⛔ Without this the eval emits only BATCH MEANS with no "
                         "id, and `taniteval.ci.paired_episode_cluster_bootstrap` "
                         "-- the only admissible interval in this programme -- is "
                         "NOT REACHABLE BY ANY RESCORE. Off by default; a SEPARATE "
                         "batch-1 pass, so the in-training monitor above is "
                         "unchanged and every banked comparison still holds.")
    ap.add_argument("--trunk-chunk-ckpt", type=int, default=0,
                    help="⭐ recompute the backbone in leading-batch slices of N "
                         "(gradient checkpointing). 0 = OFF (default, unchanged "
                         "behaviour). MEASURED 2026-09-18: resnet101 at 416x1024 "
                         "batch 1 goes 22.34 GB (OOM) -> 2.887 GB and 4.2-4.9 s/step "
                         "with N=1, all 22 heads live -- 1.96-2.28 d for a full "
                         "40,284-step arm on this 8 GB card. ⚠⚠ `--arm hier` calls "
                         "the trunk on frames.reshape(b*w, ...) with window 8, so at "
                         "batch 1 the backbone sees 24 images, not 3. ⛔ REFUSED "
                         "without --trunk-frozen-bn: chunking alone changes "
                         "BatchNorm (-40%% on resnet34 ga_trunk, MEASURED) and would "
                         "silently make the arm incomparable.")
    ap.add_argument("--trunk-frozen-bn", action="store_true",
                    help="⛔ pin every backbone BatchNorm to its ImageNet running "
                         "statistics. This CHANGES THE ARM and is stamped into "
                         "config.json for that reason. Required by "
                         "--trunk-chunk-ckpt, where it is what makes chunking EXACT "
                         "(chunked vs unchunked agree to 7.2e-6, MEASURED). The "
                         "pin survives the trainer's own model.train(), which "
                         "recurses and would otherwise silently un-freeze it.")
    ap.add_argument("--trunk-bf16", action="store_true",
                    help="⭐ SPEED: run the BACKBONE ONLY under bf16 autocast; its "
                         "outputs are cast back to float32, so the fusion, decoders, "
                         "trajectory integration and every loss stay fp32. MEASURED "
                         "2026-09-23 on Thor: the refcv6 step is GPU-bound and ~2/3 "
                         "of GPU time is memory-bound backbone elementwise work (BN, "
                         "ReLU, residual adds), which bf16 halves. --trunk timm only. "
                         "Stamped in config.json.")
    ap.add_argument("--trunk-fold-bn", action="store_true",
                    help="⭐ SPEED: fold every FROZEN backbone BatchNorm into the conv before "
                         "it -- the same function (BN(conv(x;W)) = conv(x; s*W) + beta - "
                         "mu*s), with no separate BN pass. MEASURED 2026-09-23 on Thor: BN "
                         "was ~23 %% of GPU time. gamma/beta still train; state_dict keys "
                         "are unchanged. Requires --trunk-frozen-bn. Stamped.")
    ap.add_argument("--trunk-dedup-frames", action="store_true",
                    help="⭐ SPEED, EXACT: compute each DISTINCT frame of the window's "
                         "overlapping K-frame stacks once and gather it into every stack "
                         "that uses it (a D-015 row stacks frames j..j+K-1, so a window of "
                         "W rows holds W+K-1 distinct frames: refcv6 10, not 24). With BN "
                         "frozen that is the same function with the same gradients; the "
                         "overlap is VERIFIED per batch by exact equality. Requires "
                         "--trunk-frozen-bn. Logged per step as trunk_frame_slots / "
                         "trunk_frames_computed; stamped.")
    ap.add_argument("--trunk-compile", action="store_true",
                    help="⭐ SPEED: run the backbone through torch.compile (Inductor). MEASURED "
                         "2026-09-23 on Thor: backbone fwd+bwd 1.53x faster and closer to "
                         "strict fp32 than eager bf16. The compiled callable sits outside the "
                         "module tree, so state_dict keys are unchanged. --trunk timm only. "
                         "Stamped; trunk_memory_levers records the backend.")
    ap.add_argument("--cudnn-benchmark", action="store_true",
                    help="⭐ SPEED: torch.backends.cudnn.benchmark = True -- cuDNN times "
                         "its convolution algorithms once per input shape and keeps the "
                         "fastest (our shapes are fixed). Changes WHICH algorithm runs, "
                         "not the model; off by default so the default path is "
                         "unchanged. Stamped in config.json.")
    ap.add_argument("--trunk-channels-last", action="store_true",
                    help="⭐ SPEED: keep the BACKBONE in NHWC (channels_last). "
                         "MEASURED 2026-09-23 on Thor: 12 %% of GPU time was cuDNN's "
                         "NCHW<->NHWC conversions around each convolution. --trunk "
                         "timm only. Stamped in config.json.")
    ap.add_argument("--trunk-bn-recalib", type=int, default=0,
                    help="⭐ A7 (2026-09-19): before step 1, re-estimate every backbone "
                         "BatchNorm's running statistics on N FIXED training windows "
                         "(torch.optim.swa_utils.update_bn semantics: reset, momentum "
                         "None, train mode, no_grad; chunking bypassed so a BN batch "
                         "is never a single image), then keep them frozen. 0 = OFF "
                         "(default, byte-identical). ⛔ WHY: with --trunk-frozen-bn a "
                         "RANDOM-init trunk's BN stores mean 0 / var 1 (MEASURED, 36 "
                         "layers on resnet34) and is the IDENTITY -- no normalisation "
                         "-- while an ImageNet trunk keeps ImageNet's. An "
                         "ImageNet-vs-random knockout without this is two variables. "
                         "Requires --trunk-frozen-bn and --trunk timm. Stamped into "
                         "config.json; the statistics are banked in "
                         "bn_recalib_stats.pt and the end-of-run freeze check and "
                         "staleness in bn_recalib.json.")
    ap.add_argument("--trunk-bn-recalib-seed", type=int, default=0,
                    help="the seed that draws the --trunk-bn-recalib windows. "
                         "⛔ INDEPENDENT of --seed on purpose: every arm of a panel "
                         "must recalibrate on byte-identical windows in the same "
                         "order. Its index list is digested (sha12) into config.json.")
    ap.add_argument("--trunk-mode", choices=("shared", "inflate"),
                    default="shared",
                    help="⭐ PI 2026-09-16: FRAME HISTORY IS REQUIRED. "
                         "`shared` (DEFAULT) runs the SAME weights over each "
                         "of the K frames, 3 ImageNet-normalised channels "
                         "each, and fuses AFTER the trunk at both strides -- "
                         "which keeps the ImageNet prior EXACT. `inflate` is "
                         "the cheaper alternative arm: ONE pass with a "
                         "3K-channel stem whose weights are repeated and "
                         "divided by K.")
    ap.add_argument("--trunk-fuse", choices=("concat1x1", "attn", "last"),
                    default="concat1x1",
                    help="temporal fusion over the K per-frame maps. `last` is "
                         "the single-frame CONTROL. Identity-initialised on "
                         "the NEWEST frame, so history is a REMOVABLE graft "
                         "and step 0 is bit-identical to K = 1.")
    ap.add_argument("--trunk-fuse-plain-init", action="store_true",
                    help="⛔ DELIBERATE REGRESSION of the identity init. "
                         "Without the identity, 'K frames beat 1 frame' is "
                         "confounded with 'a random 1x1 conv was inserted'.")
    # ⛔⛔ THE KNOCKOUT ARM HAD NO SWITCH. `CNNEncoderConfig.trunk_pretrained`
    # is a real field (`refc.py:348`, *"False is the knockout arm"*), consumed
    # at `refc.py:1439` and stamped into config.json at `:3325` -- and until
    # 2026-09-17 NO CLI FLAG REACHED IT, so the ImageNet-vs-random-init
    # comparison the field exists for could not be run from argv at all. Same
    # class as the `--w-agent` defect with the direction reversed: not a flag
    # that reaches nothing, but a config that no flag reaches.
    ap.add_argument("--trunk-pretrained", dest="trunk_pretrained",
                    action="store_true", default=None,
                    help="load timm's ImageNet weights (the DEFAULT; the trunk "
                         "REFUSES to build if they did not really load).")
    ap.add_argument("--no-trunk-pretrained", dest="trunk_pretrained",
                    action="store_false",
                    help="⛔ THE KNOCKOUT ARM: build the SAME timm "
                         "architecture with a RANDOM init. Without it, 'the "
                         "ImageNet prior helps' is unfalsifiable -- the "
                         "comparison arm cannot be built. Stamped into "
                         "config.json as trunk_pretrained: false.")
    # ---- refcv6 §2/§6: THE PERCEPTION BRANCH (PI 2026-09-16) ------------- #
    # *"train jointly the resnet-trunk, the bev map (based on the sam2 maps as
    # gt) and a head for 3d bounding boxes extracted from the resnet trunk"*.
    # ⛔ BOTH WEIGHTS DEFAULT TO 0.0, and at 0.0 NOTHING is built: no module,
    # no parameters in the optimiser, no key in metrics.jsonl, no block in
    # config.json. The default path is bit-identical to the pre-branch trainer.
    g6 = ap.add_argument_group("refcv6 perception (map + 3-D boxes)")
    g6.add_argument("--w-map", type=float, default=0.0,
                    help="weight on the SAM3 BEV map loss (9-class soft CE on "
                         "SEEN cells only, `bev_encoder.map_soft_ce`). > 0 "
                         "needs --map-gt-root and --agent-rig-extrinsics (the "
                         "lift back-projects through the road plane, so the "
                         "mount pose is per clip). ⛔ SAM3 maps are the ONLY "
                         "BEV map target -- LiDAR is NOT a training target "
                         "(PI); it may be quoted as an independent evaluation "
                         "reference.")
    g6.add_argument("--w-box3d", type=float, default=0.0,
                    help="weight on the 3-D cuboid set loss "
                         "(`box3d_head.box3d_set_loss`, Hungarian, metres). "
                         "> 0 needs --agent-join AND --join3d.")
    # ⛔ DEFAULT ON, AND THAT IS A BEHAVIOUR CHANGE (2026-09-23). Until then the
    # refcv6 box path applied no field cut at all while the v6 seam one module over
    # always has. `--no-box3d-visible-filter` is the deliberate-regression arm.
    # ⛔ It also selects the CLASS-WEIGHT POPULATION: the frequencies the `cls` term
    # meets move by up to 1.746x under the filter.
    g6.add_argument("--box3d-visible-filter", dest="box3d_visible_filter",
                    action="store_true", default=True,
                    help="apply `refc_agents.visible_target_filter` to the 3-D box "
                         "targets BEFORE the query budget (DEFAULT). MEASURED on "
                         "v7-B1: 59.805 %% of raw targets are outside the 120 deg "
                         "field, 50.038 %% are behind the ego, and the nearest-N "
                         "budget spent 50.076 %% of its slots on them.")
    g6.add_argument("--no-box3d-visible-filter", dest="box3d_visible_filter",
                    action="store_false",
                    help="DELIBERATE REGRESSION: train the 3-D box head on every box "
                         "in the join, including the ones behind the ego. Requires "
                         "--agent-cls-weight to resolve to a raw_join vector.")
    g6.add_argument("--map-lift-valid-mask", dest="map_lift_valid_mask",
                    action="store_true", default=True,
                    help="narrow the map loss's `seen` mask to cells the camera "
                         "reaches at THIS instant, using the lift's own `valid` "
                         "(DEFAULT). MEASURED: 11.048 %% of map supervision sits on "
                         "cells BEVLift has already replaced with `unobserved`.")
    g6.add_argument("--no-map-lift-valid-mask", dest="map_lift_valid_mask",
                    action="store_false",
                    help="DELIBERATE REGRESSION: supervise every `seen` cell, "
                         "including the ones no camera reached in this frame.")
    g6.add_argument("--map-gt-root", default=None,
                    help="directory of `<sha12>.sam3mapgt.npz` (or the "
                         "canonical semantic_maps/gt/ layout). Clip ids appear "
                         "in artifacts ONLY as sha12.")
    g6.add_argument("--map-min-coverage", type=float, default=None,
                    help="floor on the fraction of TRAIN WINDOWS that have a "
                         "map frame; below it the run REFUSES rather than "
                         "training on fewer cells. Default = "
                         "`perception_targets.MIN_MAP_COVERAGE` (0.90).")
    g6.add_argument("--map-lru", type=int, default=4,
                    help="how many clips' decompressed `cart_frac` arrays to "
                         "keep resident (~14 MB each for 201 frames).")
    # ---- refcv7 NEW-2 (SPEC_REFCV7 §6.2): the SAM3 map at 10 cm ---------- #
    # ⛔ DEFAULT OFF, and off builds NOTHING: no trunk tap, no branch, no target,
    # no metrics key, `config.json["map_hires"] = null` -- a default run is the
    # tip's run. ⚠️ Named `map-hires` on purpose: `--refcv7` / `--w-r7-*` are the
    # DrivoR-T levers (SPEC_REFCV7 §6.1), which a refcv7 launch keeps OFF.
    g6.add_argument("--map-hires", choices=("off", "on"), default="off",
                    help="refcv7 NEW-2 + A6/A7: THE map, at 10 cm -- ONE lift @ 0.25 m on "
                         "the STRIDE-8 trunk map over the declared extent (default "
                         "100 m x +-30 m -> 1000 x 600 logits, 8 classes), whose encoder "
                         "also feeds every BEV consumer (--bev-source map_hires_pool). "
                         "The 0.5 m map head and loss are REMOVED (--w-map must be 0). "
                         "Needs --trunk timm, --trunk-frozen-bn, --map-gt-root (/3 GT at "
                         "the extent), --agent-rig-camera extrinsics and "
                         "--map-hires-class-weights.")
    g6.add_argument("--w-map-hires", type=float, default=0.0,
                    help="weight on the 10 cm map CE (hard labels, ignore 255 = not "
                         "seen, class-weighted). > 0 exactly when --map-hires on.")
    g6.add_argument("--map-hires-class-weights", default=None,
                    help="the median-frequency class-weights JSON "
                         "(stack/scripts/compute_map_class_weights.py over the TRAIN "
                         "split's 10 cm GT; clipped at 25). Its sha256 is stamped "
                         "into config.json; a DRY RUN file is refused.")
    # ⭐ SPEC_REFCV7 A4 (1), the map-signal audit's D1: under a class-weighted CE the
    # softmax learns q_c ∝ w_c P(c|x), so the DECISION is declared, never implied.
    g6.add_argument("--map-hires-decision-rule", choices=tuple(_mhr.DECISION_RULES),
                    default="prior_corrected",
                    help="the 10 cm map's decision rule for the in-run IoU counts and "
                         "every eval: prior_corrected = argmax(z - log w) with the SAME "
                         "frozen class weights the loss uses (DEFAULT, the calibrated "
                         "decision), or raw = argmax(z), or class_threshold = the "
                         "MULTI-LABEL per-class rule `p_hat_c >= tau_c` (needs "
                         "--map-hires-class-thresholds). The raw rule is always logged "
                         "beside it as the diagnostic (map_hires_interraw/unionraw_*).")
    g6.add_argument("--map-hires-class-thresholds", default=None,
                    help="refcv7 diagnostics F1/F2 (OPT-IN): the per-class threshold JSON "
                         "(stack/tanitad/configs/refcv7_map_hires_class_thresholds_train.json, "
                         "TRAIN-fitted on logit(p_hat_c), bound to the frozen class weights). "
                         "Required by --map-hires-decision-rule class_threshold; with any "
                         "rule it ALSO adds the thresholded IoU (map_hires_iouthr_*) and the "
                         "0.2 m boundary-tolerant IoU (map_hires_iou2thr_*) per class x band "
                         "to the in-run rows. Unset = no new key, no extra compute.")
    # ⭐⭐ SPEC_REFCV7 §11.2 / §12 (A6, A7): the map EXTENT is a declared parameter.
    # Unset = the extent the pre-registered census rule selected (A7: 100 m x +-30 m).
    g6.add_argument("--map-hires-x-max-m", type=float, default=None,
                    help="the 10 cm map's extent AHEAD, metres (a multiple of 0.5 m, "
                         ">= 60). Unset = %g (SPEC_REFCV7 §12). The reader refuses GT "
                         "of any other extent; the lift, the decoder, the bands and the "
                         "class weights follow it." % _sem_fine.EXTENT_REFCV7.x_max_m)
    g6.add_argument("--map-hires-y-half-m", type=float, default=None,
                    help="the 10 cm map's extent to EACH SIDE, metres (a multiple of "
                         "0.5 m, >= 16). Unset = %g (SPEC_REFCV7 §12)."
                         % _sem_fine.EXTENT_REFCV7.y_half_m)
    # ⭐ NEW-2 R2 (SPEC_REFCV7 A12): the 0.1 m NEAR-RANGE LIFT into the 10 cm decoder.
    g6.add_argument("--map-hires-near-lift-m", type=float, default=None,
                    help="NEW-2 R2 (SPEC_REFCV7 A12): ALSO lift the stride-8 map at the 10 cm "
                         "label cell over x in [0, M) m, full width, and ADD it to the 10 cm "
                         "decoder's upsampled input on those rows. Map-only: the shared "
                         "0.25 m encoder and the planner pool are untouched. A multiple of "
                         "0.5 m, at most the map extent. Unset / 0 = no near lift (NEW-2 as "
                         "landed).")
    # ⭐ NEW-2 R3 (SPEC_REFCV7 §20, A15): the near refine block(s), stacked on the near lift.
    g6.add_argument("--map-hires-near-refine-blocks", type=int, default=None,
                    help="NEW-2 R3 (SPEC_REFCV7 §20, A15): residual 0.1 m blocks (3x3 dilation "
                         "2 -> GN -> GELU -> 3x3 dilation 4, last conv zero-initialised) on the "
                         "NEAR rows of the 10 cm decoder, after the near lift is added. Needs "
                         "--map-hires-near-lift-m > 0. Map-only. Unset / 0 = none (R2 as "
                         "landed).")
    g6.add_argument("--map-hires-grad-ckpt", choices=("on", "off"), default=None,
                    help="recompute the 10 cm branch's encoder and decoder in backward. "
                         "Unset = ON under --map-hires on (SPEC_REFCV7 §12 item 4: the "
                         "decoder's saved activations at b16 are ~21.4 GB unchecked at "
                         "the A7 extent, ~1.14 GB checkpointed).")
    # ⭐⭐ SPEC_REFCV7 §11.1 (A6, PI option (c)): WHERE every BEV consumer's features
    # come from. DEFAULT s16_lift = refcv6, byte for byte.
    g6.add_argument("--bev-source", choices=tuple(_perc.BEV_SOURCES),
                    default=_perc.BEV_SOURCES[0],
                    help="s16_lift = refcv6 (stride-16 lift + 0.5 m encoder, behind "
                         "--w-map > 0); map_hires_pool = refcv7 A6: the box head, the "
                         "30 x 16 BEV tokens and the BEV coupling read the 10 cm "
                         "branch's 0.25 m encoder, cropped to the planner window and "
                         "2 x 2 average-pooled to 0.5 m. Required with --map-hires on "
                         "whenever a BEV consumer is built.")
    g6.add_argument("--bev-planner-crop-m", type=float, nargs=2, default=None,
                    metavar=("X_MAX_M", "Y_HALF_M"),
                    help="the planner window cropped out of the map extent BEFORE the "
                         "0.5 m pooling (SPEC_REFCV7 §12 item 2). Unset = 60 16: the "
                         "planner grid (120 x 64) and its 30 x 16 tokens of 2 x 2 m stay "
                         "refcv6's -- the only value the consumers are built for.")
    g6.add_argument("--join3d", default=None,
                    help="the 3-D agent join (`*_agents_3d.jsonl.xz`) whose "
                         "`cz`/`h` widen the 2-D targets. ⛔ NOTE the field "
                         "names are `cz`/`h`, NOT the parquet's "
                         "`center_z`/`size_z`. Absent 3-D labels are a MASK, "
                         "never a zero (`box3d_head.zh_targets`).")
    # ---- refcv6 §4: THE TACTICAL BEHAVIOUR DECODER (PI 2026-09-16) ------- #
    # ⭐ THE PI, verbatim: *"The tactical layer must learn to emitt the valid
    # tactical behaviors, choose the best architecture for it. It shoudl learn
    # them from the scene embeddings, for the agent and the map."*
    #
    # ⛔⛔ WHY THESE FLAGS EXIST AT ALL — the defect they close. MEASURED
    # 2026-09-17 at tip 837c308: `refcv6_tactical.TacticalBehaviourDecoder` is
    # BUILT (`refc_v3.py:1128`), FORWARD-RUN (`:1622`), and writes
    # `cache["tacv6_*"]` (`:1627`) — and this file contained **ZERO**
    # occurrences of the string `tacv6`. 2,262,020 parameters (d_bev 256) with
    # NO GRADIENT PATH and no flag that could switch them on. That is
    # `tac_goal_tok_head` — 11,286 params at `grad_abs_sum` EXACTLY 0 for all
    # 40,284 steps of refcv5-v2 — rebuilt 200x larger one layer up.
    #
    # ⛔ THE DEFAULT IS 0.0/OFF AND AT THE DEFAULT NOTHING IS BUILT: no module,
    # no optimiser tensor, no metrics key, no config block. A recipe that does
    # not pass these is BIT-IDENTICAL to the pre-wiring trainer at a fixed seed
    # (proven on artifacts, not on an exit code — see the RESULT's bit-identity
    # section), which is what lets this land beside a live recipe.
    g6t = ap.add_argument_group("refcv6 tactical behaviour decoder (§4)")
    g6t.add_argument("--tac-decoder-v6", action="store_true",
                     help="build the DETR-style behaviour decoder (2 layers, "
                          "d=256; 38 queries = 22 behaviours + 8 lat + 8 lon) "
                          "over the SCENE — agent slots (and BEV tokens when "
                          "a build supplies them). ⛔ Image tokens are "
                          "STRUCTURALLY excluded. Needs --arm hier, "
                          "--v7-labels and --agents. The agent slots are "
                          "always a key/value source; the MAP is one too "
                          "only with --tac-decoder-d-bev 96 and --w-map > 0 "
                          "(PI ruling R2) -- without them the arm is "
                          "AGENT-ONLY and its config.json says so. ⛔ REFUSES "
                          "with --w-tac-v6 0: a built head with no live "
                          "weight is exactly the 2,262,020-parameter "
                          "zero-gradient defect this flag exists to close.")
    g6t.add_argument("--w-tac-v6", type=float, default=0.0,
                     help="weight MULTIPLIER on the tactical layer's own "
                          "losses (goal BCE 0.05 + lat CE 0.025 + lon CE "
                          "0.025, i.e. the existing MANEUVER_WEIGHT budget "
                          "0.1 re-split three ways by "
                          "`refcv6_tactical.TacticalLossWeights`; the "
                          "confidence head is a SUB-SPLIT of the goal BCE, "
                          "not a fourth term). ⛔ DEFAULT 0.0 AND THE TERM IS "
                          "THEN ABSENT FROM THE GRAPH — not multiplied by "
                          "zero — so the no-flag path is bit-identical. "
                          "⚠️ 1.0 reproduces the spec's weights exactly; this "
                          "multiplier exists so the budget can be scaled "
                          "without editing the spec's split.")
    g6t.add_argument("--tac-decoder-d-bev", type=int, default=0,
                     help="declared WIDTH of the BEV tokens fed to the "
                          "behaviour decoder; 0 (default) = agent slots only. "
                          "⛔ The token COUNT is always derived from the "
                          "tensor (`bev_feats_to_tokens`); only the CHANNEL "
                          "width is declared. ⛔ It is NOT the trunk's "
                          "stride-16 width: the tokens are the SUPERVISED MAP "
                          "branch's features, so the only admissible value is "
                          "`BEVEncoderConfig.d_out` and anything else REFUSES "
                          "with the derived number named. ⭐ > 0 is live since "
                          "PI RULING 2026-09-17 (R2) and needs --w-map > 0 "
                          "(the lift and BEV encoder are built only behind a "
                          "live map weight).")
    g6t.add_argument("--tac-decoder-bev-detach", action="store_true",
                     help="ABLATION of PI ruling R3. By default the BEV "
                          "tokens reach the decoder ATTACHED, so the tactical "
                          "loss shapes the shared trunk — the PI's explicit "
                          "instruction (*\"you can backpropagate to the "
                          "trunk\"*). This flag cuts that path and is stamped "
                          "in config.json as `bev_detached`. ⛔ REFUSES with "
                          "--tac-decoder-d-bev 0: nothing to detach.")
    g6t.add_argument("--tac-decoder-valid-threshold", type=float, default=0.5,
                     help="sigmoid threshold at which a behaviour counts as "
                          "VALID for the selection gate and for "
                          "`tacv6_valid_frac`. Reporting only; the BCE loss "
                          "is threshold-free.")
    g6t.add_argument("--graft-behaviour-sel", action="store_true",
                     help="let the valid-behaviour set gate anchor SELECTION "
                          "(`refc.py:3135`, additive log-space term, fed "
                          "DETACHED). ⛔ Needs --tac-decoder-v6: without the "
                          "decoder no `behaviour_term` is ever produced and "
                          "the flag would be silently inert while "
                          "config.json stamps it on.")
    # ⛔⛔ FIX-4 (D-REFCV6-CONFIG-BUILD, 2026-09-26): the three refcv6 selection mechanisms
    # `provenance_roles()` declared with no flag to build them. OFF by default (bit-identical).
    g6t.add_argument("--graft-tac8-prior", action="store_true",
                     help="refcv6 §4: the 8x8 tactical posterior REPLACES the image-only "
                          "lat3/lon3 anchor prior, through NEW zero-init 8 -> n_anchors "
                          "grafts (1,872 params at 117 anchors). Needs --tac-decoder-v6. "
                          "⚠️ CHANGES THE ARM.")
    g6t.add_argument("--graft-nav-compliance", action="store_true",
                     help="refcv6 §5: the PARAMETER-FREE nav-compliance predicate reaches "
                          "the RANKED score behind ONE zero-init gate. Needs "
                          "--nav-compliance-tau-rad. ⚠️ CHANGES THE ARM.")
    g6t.add_argument("--nav-compliance-tau-rad", type=float, default=0.0,
                     help="the terminal-heading tolerance of --graft-nav-compliance, DERIVED "
                          "on the TRAIN split (no default that means anything; 0 = unset).")
    g6t.add_argument("--nav-compliance-tau-file", default=None,
                     help="SPEC_REFCV7 §7: the BANKED tau file (JSON with a numeric `tau`, e.g. "
                          ".../2026-09-26-declared-vs-built/raw/nav_compliance_tau_train.json). "
                          "Needs --nav-compliance-tau-rad too: train() REFUSES a float that "
                          "differs by > 1e-12, a missing file and an unreadable one, and stamps "
                          "{path, sha256, tau} into config.json (seams.nav_compliance_tau_file).")
    g6t.add_argument("--speed-ceiling-filter", action="store_true",
                     help="refcv6 §5: the fed 4-way set speed FILTERS THE ARGMAX (the S2 "
                          "pattern; the score stays unmasked). Needs --max-speed-input-v6. "
                          "⚠️ CHANGES THE ARM, and the channel is EGO-FUTURE derived.")
    g6t.add_argument("--plan-vmax-clamp", action="store_true",
                     help="v7F R1 equivalent (PI 2026-09-27: the max speed 'must not be exceeded'): CLAMP the "
                          "EMITTED plan to the fed ceiling at INFERENCE (refcv6_selection.cap_plan_to_limit), "
                          "beside --speed-ceiling-filter, which only CHOOSES among the fan and leaves a row with "
                          "no compliant candidate uncapped. Needs --max-speed-input-v6. The TRAINING forward "
                          "stays uncapped. Default OFF = byte-identical. CHANGES THE ARM.")
    # ---- refcv7 (PI 2026-09-19): DrivoR's proven planning heads ---------- #
    # `Project Steering/SPEC_REFCV7.md`. ⛔ A run that passes none of these is
    # BIT-IDENTICAL to refcv6 (`test_refcv7_model.py`).
    # ---- refcv8 WP-B (PI 2026-10-04 R8-3 / R8-4): tactical conditioning -------------------------------- #
    # `TanitAD Research Lab/Architecture & Inference/Research/2026-10-04-refcv8-tactical-conditioning/DESIGN.md`.
    # ⛔ A run that passes none of these is BIT-IDENTICAL to refcv7 (`test_refcv8_warm_start.py`).
    g8 = ap.add_argument_group("refcv8 WP-B (tactical conditioning)")
    g8.add_argument("--refcv8", action="store_true",
                    help="build the refcv8 seams (zero-init): per-candidate hypothesis modulation, constraint heads, "
                         "factorised selection, route-checkpoint + nav-args conditioning")
    g8.add_argument("--r8-n-alloc", type=int, default=0, help="M allocated candidates over the top-k hypotheses")
    g8.add_argument("--r8-alloc-top-k", type=int, default=4)
    g8.add_argument("--r8-alloc-emit", action="store_true", help="allow the allocated candidates to be EMITTED")
    g8.add_argument("--r8-prior-free-group", action="store_true", help="X2b: + a prior-free duplicate of every anchor")
    g8.add_argument("--r8-prior-free-emit", action="store_true")
    g8.add_argument("--r8-lat-prior-dropout", type=float, default=0.0, help="X2a: P(kappa0 -> 0) per training row")
    g8.add_argument("--r8-cond-dropout", type=float, default=0.15, help="p_uncond on phi (CFG 2207.12598)")
    g8.add_argument("--r8-tf-start", type=float, default=1.0)
    g8.add_argument("--r8-tf-end", type=float, default=0.25)
    g8.add_argument("--w-r8-cons", type=float, default=0.0,
                    help="constraint-head weight; REQUIRED > 0 with --refcv8 (SPEC_WPB: 0.05). Default 0.0 = the "
                         "REFC_WEIGHT_GATES zero-default invariant")
    g8.add_argument("--w-r8-sat", type=float, default=0.0)
    g8.add_argument("--w-r8-alloc-l1", type=float, default=0.0,
                    help="matched L1 on the allocated candidates; REQUIRED > 0 with --r8-n-alloc > 0 (SPEC_WPB: "
                         "1.0). Default 0.0 = the zero-default invariant")
    g8.add_argument("--w-r8-listwise", type=float, default=0.0,
                    help="X1: > 0 REPLACES the E9 single-winner CE by the listwise soft-target CE")
    g8.add_argument("--w-r8-subscore", type=float, default=0.0, help="X1h: Hydra-style per-candidate critics")
    # ---- refcv10 R10-SCR (PI 2026-12-04): the joint ONLINE per-term PDM scorer. ALL DEFAULTS DISABLE IT (the zero-default invariant); the
    # launch profile `r10scr` REQUIRES the switch AND a positive weight in the argv, so the lever is always named.
    g8.add_argument("--online-pdm-scorer", action="store_true",
                    help="R10-SCR: build per-term PDM heads (NC, DAC, TTC, C, EP) on the emitting pass's per-candidate query, train them "
                         "with lag-0 labels from the pinned NAVSIM v1.1 PDM scorer on the model's OWN fan, and at INFERENCE rank the "
                         "survivors by the navsim_v1 aggregate. Needs --refcv8 and --w-r10-scorer > 0.")
    g8.add_argument("--w-r10-scorer", type=float, default=0.0, help="R10-SCR BCE weight; REQUIRED > 0 with --online-pdm-scorer. Default 0.0 = the zero-default invariant")
    g8.add_argument("--r10-scorer-hidden", type=int, default=256, help="R10-SCR head width (stamped, read back by G-DVB)")
    g8.add_argument("--r10-label-backend", choices=("pdm", "synthetic"), default="pdm",
                    help="R10-SCR labeller: the real NAVSIM v1.1 PDM scorer, or a deterministic analytic CONTROL (tests / CPU smokes; the r10scr profile forbids it)")
    g8.add_argument("--r10-metric-cache", type=str, default=None,
                    help="R10-SCR: the NAVSIM v1.1 metric-cache root (`<root>/<log>/<scenario_type>/<token>/metric_cache.pkl`) covering EVERY train token")
    g8.add_argument("--r10-pdm-code-dir", type=str, default="",
                    help="R10-SCR: directory with REFe's navsim_pdm_targets.py (+ navsim_dac.py) and the `taniteval` package for the labeller workers")
    g8.add_argument("--r10-label-python", type=str, default=None,
                    help="R10-SCR: the interpreter of the NAVSIM v1.1 venv when it is not the trainer's (default: the trainer's own)")
    g8.add_argument("--r10-label-workers", type=int, default=8, help="R10-SCR: labeller worker processes (the s/step overhead is CPU-bound on this)")
    g8.add_argument("--r10-label-timeout", type=float, default=900.0, help="R10-SCR: seconds a labelled batch may take before the run raises")
    # ---- refcv10 R10-BEV (PI 2026-12-04): a BEV semantic head on the planner's pooled BEV, NAVSIM labels. ALL DEFAULTS DISABLE IT (the zero-default invariant); the
    # launch profile `r10bev` REQUIRES the switch, a positive weight, the label store and its md5 in the argv, so the lever is always named.
    _r10b.add_arguments(g8)
    # ---- refcv10 P1 R10-WPS (PI 2026-12-06): waypoint scene supervision on the `bev_wp` samples, NAVSIM labels. ALL DEFAULTS DISABLE IT; the flags are mutually required.
    _r10w.add_arguments(g8)
    # ---- refcv10 P7(d) R10-LIGHT (PI 2026-12-05): red-light LABELS for the TL_RED goal head on NAVSIM. ALL DEFAULTS DISABLE IT; the two flags are mutually required ---- #
    _r10l.add_arguments(g8)
    # ---- refcv10 P7(b)+(c) R10-REDHOLD (PI 2026-12-06 D2/D3/D5): the censored HOLD at a red standstill (PhysicalAI line). ALL DEFAULTS DISABLE IT ---- #
    _r10rh.add_arguments(g8)
    g8.add_argument("--r8-critic-drivable", action="store_true",
                    help="MM 2026-10-04 (D6 P1'): a per-candidate DRIVABLE-AREA critic -- its feature read DETACHED "
                         "from the model's own 10 cm map head (vision only), trained by BCE on the SAM3 label of the "
                         "candidate's NavSim-DAC footprint; its selection term zero-init. Needs --map-hires on.")
    g8.add_argument("--w-r8-drivable", type=float, default=0.0, help="the drivable critic's BCE weight")
    g8.add_argument("--w-r8-v9-cons", type=float, default=0.0,
                    help="MM ruling Q2: supervise the v9 CONSTRAINT vectors (lat_c 12 / lon_c 10 / speed_goal 4) with heads "
                         "on the behaviour decoder's action queries (Huber on the GT-active query; masked where the "
                         "v9 row is PARTIAL / absent / undefined). Builds the heads iff > 0; needs --r8-v9-labels.")
    g8.add_argument("--r8-base-constraints", action="store_true")
    g8.add_argument("--r8-no-modulate-base", action="store_true")
    g8.add_argument("--r8-rc-dropout", type=float, default=0.3, help="route-checkpoint dropout (>= 0.3, MM binding)")
    g8.add_argument("--r8-nav-args-dropout", type=float, default=0.5,
                    help="nav-argument dropout (token kept, args 'unknown'); NavSim-legal agents get no distance")
    g8.add_argument("--r8-v9-labels", default=None,
                    help="the WP-A v9 release npz (train): nav + route-checkpoint INPUTS and the lat / lon / goal "
                         "TARGETS (replacing v7.2's), joined on the trainer's clock")
    g8.add_argument("--r8-v9-labels-eval", default=None, help="the v9 release npz (eval139)")
    g8.add_argument("--r8-v9-md5", default=r8train.V9_RELEASE_MD5["train"],
                    help="the md5 the train release must have (refused otherwise)")
    g8.add_argument("--r8-v9-eval-md5", default=r8train.V9_RELEASE_MD5["eval139"])
    g8.add_argument("--r8-v9-lat-variant", default="a", choices=("a", "b"),
                    help="v9 lateral variant: a junction (default, D-WPA-1), b heading (the pre-registered arm)")
    g8.add_argument("--r8-rc-variant", default="A50", choices=("A30", "A50", "A80", "B"))
    g8.add_argument("--r8-rc-noise-along-m", type=float, default=2.0,
                    help="training noise on a kept route checkpoint, along-track sigma (>= 2.0, WP-A E2')")
    g8.add_argument("--r8-rc-noise-lat-m", type=float, default=0.75,
                    help="training noise, lateral sigma in the route-tangent frame (>= 0.75)")
    g8.add_argument("--r8-no-rc", action="store_true",
                    help="never feed the route checkpoint (the switch-off while the RC ruling awaits the PI)")
    g8.add_argument("--r8-nav-from-v9", action="store_true", help="R8-2: the per-frame announced nav token")
    g8.add_argument("--r8-seed", type=int, default=20261004, help="the DEDICATED generator's seed")
    g8.add_argument("--init-from", default=None,
                    help="WARM START: load this checkpoint's model state (every source key strict; every missing key "
                         "must be a refcv8 seam; fresh optimiser) when --out has no ckpt.pt of its own")
    g8.add_argument("--r8-train-only-map", action="store_true",
                    help="PI D-R9-MAPHEAD-PRECISION (2026-10-26): train ONLY the 10 cm map head's map-only modules "
                         "(_map_hires.refine / .near / .near_refine; 105,032 params on refcv8) -- everything else is "
                         "FROZEN and asserted bit-identical (parameters, BN statistics, the class-prior buffers, the "
                         "EMA). Needs --refcv8 --map-hires on with the near lift + a near refine block, --opt dd, "
                         "--conflict-detector off and --init-from = the SHIPPED EMA model (kind ema_model_only); "
                         "refuses the B1 guard, the gradient-share instrument, BN recalibration and the drivable critic. "
                         "One AdamW group `map_only` at --lr. config.json['map_only_ft'] records the trainable list.")
    g8.add_argument("--r9-train-only", default=None, metavar="SET[,SET]",
                    help="refcv9 WARM START (PI 2026-10-27): train ONLY the named module sets, freeze everything else "
                         "(perception) with --r8-train-only-map's machinery (requires_grad, one AdamW group "
                         "`train_only` at --lr, pinned norms, the class-prior write skipped, the EMA exclusion, the "
                         "shipped-EMA warm start checked bit for bit, the frozen-state guard on every logged / saved "
                         "step). Sets: `planner` = core.decoder (178 trained tensors / 15,254,091 values on refcv8; "
                         "its declared grad-unreachable subtrees stay frozen), `tactical` = the eleven tactical-branch "
                         "modules (map_only_ft.TACTICAL_MODULES; 113 / 5,476,306), `map` = the three map-only modules "
                         "(= --r8-train-only-map). Needs --refcv8 --opt dd --init-from = the SHIPPED EMA model "
                         "--conflict-detector off. config.json['r9_train_only'] records the sets, the trainable list, "
                         "the declared-frozen subtrees and the counts.")
    g8.add_argument("--w-map-fp", type=float, default=0.0,
                    help="refcv9 map precision term (PI 2026-10-27): + w x mean over GT-drivable cells of the "
                         "near-field corridor (x 0-20 m, |y| < 3 m) of the 10 cm head's p_sidewalk + p_edge. 0 (the "
                         "default) = no term, no key, the tip's graph. Logged as `map_fp` every training step.")
    g8.add_argument("--r9-map-banded", action="store_true",
                    help="refcv9 C1 (REFCV9_DESIGN 2.1/2.2): the BANDED, CHANNELLED map head -- three bands over the same extent "
                         "(0-10 m @ 0.10, 10-40 m @ 0.25, 40-100 m @ 0.50 m = 103,200 cells), channels drv / drv_sdf / sdw / lane "
                         "(+2 offsets) / edge_h / xwalk / arrow / hatch, `unobs` = the lift's own validity (losses ignore it), R7 "
                         "losses (focal + Dice, L1), band weights 1/1/0.5. Needs --map-hires on --map-hires-near-lift-m 10; "
                         "REFUSES --w-map-fp (retired). Default OFF: the tip's build, forward and loss.")
    g8.add_argument("--r9-map-banded-near-m", type=float, default=None, dest="r9_map_banded_near_m",
                    help="E1-NEAR20 (PREREG_M1_NEAR20): where the banded head's NEAR band (10 cm cells) ends: 10 (unset = the default = M1 / M2, "
                         "byte-identical to the tip) or 20 (arm M1N20: near 0-20 m @ 0.10 m = 200 x 600, mid 20-40 m @ 0.25 m, far unchanged). "
                         "Needs --r9-map-banded and --map-hires-near-lift-m EQUAL to it (10 with 10, 20 with 20); any other value is refused.")
    g8.add_argument("--r9-box-quality", action="store_true",
                    help="refcv9 B3 (REFCV9_DESIGN 2.4): QUALITY-AWARE presence -- a matched slot's presence target is "
                         "exp(-d_centre / 1 m) x yawness instead of 1 (unmatched 0), quality focal form. Needs --w-box3d > 0 and "
                         "--slot-presence-loss focal. Default OFF: the tip's loss.")
    g8.add_argument("--r9-box-dn", action="store_true",
                    help="refcv9 B3 (2.4): QUERY DENOISING -- 3 DN groups, a noised positive + 2 range-modulated negatives per GT, "
                         "TRAINING ONLY, in ONE decoder forward under a block-diagonal attention mask (no leak either way). Adds "
                         "dn_embed / dn_cls_embed to the box decoder. Default OFF: no new parameter, the tip's forward and loss.")
    g8.add_argument("--r9-box-class-sqrt", action="store_true",
                    help="refcv9 B3 (R11): the box head's CE class weights = sqrt(inverse-frequency) / mean, replacing the pure "
                         "inverse-frequency vector. Needs --agent-cls-weight != off. Default OFF.")
    g8.add_argument("--r9-box-inloss-nms", action="store_true",
                    help="refcv9 B3' (2.4): BEV-NMS at tau 0.1 INSIDE the loss -- NMS-suppressed slots are masked out of the others' "
                         "self-attention keys between layers and the Hungarian match is taken over the survivors. Launched only if "
                         "B3 misses <= 1.25 boxes/object. Default OFF.")
    g8.add_argument("--r9-map-own-enc", action="store_true",
                    help="refcv9 C2 (REFCV9_DESIGN 2.2, arm M3): the map's OWN 128-channel BEV encoder reading the shared lift, which is "
                         "widened 64 -> 128; it feeds ONLY the banded map head, the box / agents / planner BEV keep the 64-channel "
                         "encoder (stem input channels 64..127 ZERO at init). Needs --r9-map-banded. Warm start (--r9-perc-rig): lift "
                         "rows 0..63 and stem input channels 0..63 from refcv8, the rest fresh / zero. Default OFF: the tip's build.")
    g8.add_argument("--r9-map-own-enc-lift64", action="store_true",
                    help="refcv9 E1-M3N20L64 (PREREG_M3N20L64, md5 114a28de): the map's OWN 64-channel BEV encoder reading the shared lift UNCHANGED (64 "
                         "channels, nothing widened); it feeds ONLY the banded map head, the box / agents / planner BEV keep `encoder`. Needs "
                         "--r9-map-banded; exclusive with --r9-map-own-enc. Warm start (--r9-perc-rig or the full model): map_encoder.* = a COPY "
                         "of the source's _map_hires.encoder.* (no widening, nothing fresh; a missing source key REFUSES). Default OFF: the tip's build.")
    g8.add_argument("--r9-map-fpn", action="store_true",
                    help="refcv9 F1 (PREREG_F1_MAP_LEVER_2026-11-30, arm F1N20 = M1N20 + F1): an FPN tap into the 10 cm map lift -- the trunk's layer2 + up(layer3) + "
                         "up(layer4), each through a ZERO-init 1x1, added residually to the stride-8 map the 0.25 m lift AND the 0.1 m near lift sample (step 0 == the "
                         "tip's forward, exactly). Needs --r9-map-banded and --map-hires on. Warm start: `_map_hires.fpn.*` are NEW (named). Default OFF: the tip's build.")
    g8.add_argument("--r9-map-pv-aux", action="store_true",
                    help="refcv9 F1: a small image-plane class head on the FPN-fused map; target = the GT 10 cm raster re-projected into the image through the lift's own "
                         "ground-plane geometry (cylindrical rig camera), unlabelled pixels ignored. Needs --r9-map-fpn AND --w-map-pv-aux > 0 (the default weight 0 keeps "
                         "the loss out of the total, so the arm's argv must name it). Default OFF.")
    g8.add_argument("--w-map-pv-aux", type=float, default=0.0,
                    help="refcv9 F1: the weight of the image-plane aux loss. DEFAULT 0.0 = NOT in the total. Refused without --r9-map-pv-aux, and --r9-map-pv-aux is refused at 0.")
    g8.add_argument("--r9-plan-map-channels", action="store_true",
                    help="refcv9 C8 W-MAP-2 (REFCV9_DESIGN 2.7): the banded head's drv / drv_sdf / sdw / lane / unobs channels (DETACHED), resampled to "
                         "1 m over 100 m x +-30 m, enter the planner BEV pool through a ZERO-INIT 1x1 projection. Needs --r9-map-banded and "
                         "--bev-source map_hires_pool. Default OFF: the tip's build.")
    g8.add_argument("--r9-plan-box-tokens", action="store_true",
                    help="refcv9 C8 W-BOX (REFCV9_DESIGN 2.7): the top-32 box3d slots by presence become tokens appended to the planner's AND the "
                         "tactical decoder's agent-token set behind a ZERO-INIT gate per consuming layer (exact: g = 0 is the agents-only output). "
                         "Needs --agents head and --w-box3d > 0; refused with --wp-index on. K3 (retire the agent head) is NOT built. Default OFF.")
    g8.add_argument("--r9-box-depth-aux", action="store_true",
                    help="refcv9 C3 (REFCV9_DESIGN 2.3, arm B1): a TRAINING-ONLY box-derived depth head on the trunk's s8 + s16 maps -- LID "
                         "bins (80) over 0-100 m, soft two-hot targets ray-cast from the batch's own box3d cuboids through the CYLINDRICAL "
                         "model, alpha_fg 3.25 (alpha_bg inert), loss on object cells only. Needs --r9-perc-rig, --map-hires on, --agent-join, "
                         "--join3d, --agent-rig-camera extrinsics and --w-box-depth > 0. Never called by the forward (removed at inference). "
                         "Default OFF: the tip's build, forward and loss.")
    g8.add_argument("--w-box-depth", type=float, default=0.0,
                    help="refcv9 C3: the weight of the --r9-box-depth-aux term (the unweighted term is alpha_fg 3.25 x mean soft-CE over FG "
                         "cells). Must be > 0 with the flag and 0 without it. Default 0.0 (OFF).")
    g8.add_argument("--r9-bev-warp", action="store_true",
                    help="refcv9 T1 (REFCV9_DESIGN 4.3, D3): the temporal BEV warp -- the frames at t - lag (see --r9-bev-warp-lags) are lifted through the "
                         "SAME shared lift (no_grad), rigidly warped into t0's ego grid by the PAST ego motion (poses at rows <= NOW only), and fused into the "
                         "current BEV through a ZERO-INIT gated 1x1 (gate 0 = the tip's forward, exactly). Needs --r9-perc-rig, --map-hires on, --trunk timm "
                         "--trunk-mode shared. Default OFF: the tip's build, forward and loss.")
    g8.add_argument("--r9-bev-warp-lags", type=str, default="0.5,1.0",
                    help="refcv9 T1: the past-frame lags in seconds (whole multiples of 0.1 s, strictly increasing). Default 0.5,1.0 (the design's pair). "
                         "A non-default value without --r9-bev-warp is refused.")
    g8.add_argument("--r9-bev-warp-fill-only", action="store_true",
                    help="refcv9 T1h-FILL: apply the gated history term ONLY on BEV cells where the CURRENT lift is invalid: out = bev + gate * fuse(x) * (1 - valid_now), valid_now = the lift's "
                         "own valid.any(dim=1). MEASURED: the gate gradient from the history-only cells alone is sign-consistent, while the ~10x more camera-seen cells (where history is "
                         "redundant) swamp it at the null. A cell the camera sees now is then EXACTLY the lift's BEV whatever the gate. Requires --r9-bev-warp (refused otherwise). "
                         "Default OFF: the tip's mix, bit-identical.")
    g8.add_argument("--r9-bev-warp-fuse-init", type=str, choices=("rezero", "identity"), default="rezero",
                    help="refcv9 T1h-INIT: how the T1 fuse's 1x1 weight is initialised at FRESH BUILD. `rezero` (default) = today: the PyTorch default init, gate 0 -- MEASURED to be a "
                         "ReZero dead start (the trained weight stayed at its init, the gate random-walked). `identity` = the COPY init W[c, p*(C+1)+c] = 1/P, every other entry 0 "
                         "(fuse(x) = the mean of the lags' warped past BEV), gate still exactly 0 (the step-0 forward is the baseline's). Never applied over a loaded checkpoint "
                         "(resume / the eval loader's strict load / --init-from, which exempts the fuse, all come after the build). A non-default value without --r9-bev-warp is "
                         "refused. Default `rezero`: the tip's build, bit-identical.")
    g8.add_argument("--r9-bev-warp-supervise-hist", action="store_true",
                    help="refcv9 T1h (E1 arm T1h / T1hs): the 10 cm map loss's lift-valid mask becomes lift_valid_now OR hist_valid, hist_valid = the cells covered by at "
                         "least one lag's warped past lift (the fuse's own warp-valid mask: GEOMETRY ONLY, identical under --r9-bev-warp-shuffle). WHY: with the default "
                         "mask the loss never sees the cells history could fix (T1's gate stayed at |g| 0.0077). Requires --r9-bev-warp; refused with --r9-map-banded or "
                         "--no-map-lift-valid-mask. Default OFF: the tip's build, forward and loss (bit-identical).")
    g8.add_argument("--r9-hist-supervise-geom", action="store_true",
                    help="refcv9 T1v (E1 arm T1v; REFCV9_E1_T1V_PREREG.md): T1h's supervision set from GEOMETRY ALONE -- the 10 cm map loss's (and the banded loss's) lift-valid mask becomes "
                         "lift_valid_now OR hist_valid_geom, hist_valid_geom = bev_warp.hist_valid_of over the lags' MASK-ONLY warps (poses, the camera's own lift validity, the lags' has: the "
                         "SAME code as T1h's warp_bev mask). NO past-frame encode / lift / feature warp / fuse, NO bev_warp parameters, no past image read by the loader. The ALTERNATIVE to the "
                         "T1h bundle: refused with --r9-bev-warp. Lags = T1h's default 0.5,1.0 s. Requires --map-hires on; refused with --no-map-lift-valid-mask. Default OFF: the tip's build, forward and loss (bit-identical).")
    g8.add_argument("--r9-bev-warp-shuffle", action="store_true",
                    help="refcv9 T1 CONTROL (D3: the BEV-history-SHUFFLED control must read worse): the history FRAMES come from a DIFFERENT episode "
                         "(fixed derangement, seed 0); the item's own poses are kept. Without --r9-bev-warp it is refused. Default OFF.")
    g8.add_argument("--r9-box-persp-aux", action="store_true",
                    help="refcv9 C4 (REFCV9_DESIGN 2.4, arm B2): a TRAINING-ONLY FCOS3D-style perspective head on the trunk's s8 + s16 maps -- projected-centre "
                         "heatmap (Gaussian, focal), depth (80 LID bins over 0-100 m, C3's), size (log l/w/h), yaw (sin, cos), centre-ness -- with targets from "
                         "the batch's own box3d cuboids through the CYLINDRICAL model, built in the DataLoader workers. Needs --r9-perc-rig, --w-box3d > 0, "
                         "--map-hires on, --agent-join, --join3d, --agent-rig-camera extrinsics and --w-box-persp > 0. Never called by the forward. "
                         "Mutually exclusive with --r9-box-bev2-aux. Default OFF: the tip's build, forward and loss.")
    g8.add_argument("--w-box-persp", type=float, default=0.0,
                    help="refcv9 C4: the weight of the --r9-box-persp-aux term (heat + depth + size + yaw + centre-ness, each part weight 1.0). Must be > 0 with "
                         "the flag and 0 without it. Default 0.0 (OFF).")
    g8.add_argument("--r9-box-bev2-aux", action="store_true",
                    help="refcv9 C4 (REFCV9_DESIGN 4.3, arm B2c = B2's control, BEVFormer v2's BEV&BEV): a SECOND, parameter-matched (+-10 %% of B2's) "
                         "TRAINING-ONLY head on the SHARED BEV (perception.bev_feats) with the same box targets. Same preconditions as B2 except the camera. Never "
                         "called by the forward. Mutually exclusive with --r9-box-persp-aux. Default OFF.")
    g8.add_argument("--w-box-bev2", type=float, default=0.0,
                    help="refcv9 C4: the weight of the --r9-box-bev2-aux term. Must be > 0 with the flag and 0 without it. Default 0.0 (OFF).")
    g8.add_argument("--r9-box-layers", type=int, default=0,
                    help="refcv9 C5-REST (REFCV9_DESIGN 2.4 row depth, arm B4): the box3d decoder's depth N (B4 names 6). 0 (the default) = not named = the "
                         "tip's depth 3, bit-identical. The decoder is deepened in place (new layers = copies of the template layer, no RNG draw); the D2 "
                         "cap (box3d <= 12 M trainable parameters) is re-checked. Needs --w-box3d > 0; refused under a train-only freeze.")
    g8.add_argument("--r9-box-s8-horizon", action="store_true",
                    help="refcv9 C5 lever 3 (REFCV9_DESIGN 2.4 row memory, arm B4): append the 16 stride-8 rows around the rig's horizon row (x the s8 width = 2,048 tokens) to the box memory, "
                         "with their own projection + embedding. The horizon row is derived from the rig camera bank and stamped in config.json. Needs --w-box3d > 0, --map-hires on (the s8 tap) and "
                         "--agent-rig-camera extrinsics. Default OFF: the tip's memory, bit-identical.")
    g8.add_argument("--r9-box-perframe-queries", action="store_true",
                    help="refcv9 C5 lever 4 (REFCV9_DESIGN 2.4 row queries, arm B4): 200 PER-FRAME seeds (the perspective head's s8 centre heat, 3x3 NMS, DETACHED, lifted through the clip's rig "
                         "camera by E[LID range]) + 100 learned GLOBAL anchors (normalised [0,1], LR x10 as a third optimizer group `box_anchor`) = 300 anchored slots (the HQS decode). REFUSED "
                         "without --r9-box-persp-aux (+ --w-box-persp > 0); needs --opt dd, --map-hires on, --agent-rig-camera extrinsics, --slot-query-select learned. Default OFF: bit-identical.")
    g8.add_argument("--r9-photometric", action="store_true",
                    help="refcv9 C10 (REFCV9_DESIGN 2.5): per-SAMPLE photometric augmentation of the training frames AND future frames (brightness / contrast / saturation +-0.2, hue +-0.02 as a YIQ "
                         "rotation, a light 3x3 blur p=0.2, clamp [0,1]); one draw per sample from (--seed, step) -- nothing to checkpoint; IN PLACE; training forward only (eval, dump and BN "
                         "recalibration never augment); every label is untouched. Stamped in config.json[r9_photometric]; logs `aug/photometric_frac`. Default OFF: bit-identical.")
    g9 = ap.add_argument_group("refcv9 R9-PF (clean-split, regime-factored progress head; REFCV9_INMODEL_DESIGN.md)")
    g9.add_argument("--r9-perc-rig", action="store_true",
                    help="refcv9 C7 (REFCV9_DESIGN 4.3): the E1 PERCEPTION-ONLY rig -- init from refcv8 EMA-48,852 via "
                         "--init-from (named skip list tanitad/refs/refcv9_perc_rig.RIG_SKIPPED_MODULES), the NEWEST window "
                         "row only (K = 3 frames), planner / tactical modules NOT BUILT, losses = box3d / agent / map_hires "
                         "at the argv's weights. Planner flags are REFUSED. Default OFF: the tip's build, forward and loss.")
    g9.add_argument("--r9-progress-head", action="store_true",
                    help="build the R9-PF head: [z_tac.detach(); 9 t0 scalars] -> a 3-way lon decision + one arc-length "
                         "profile per decision; at eval the SELECTED path is re-timed to the decided profile before the "
                         "ceiling clamp (path from the planner, speed from the head). Trains ONLY with --r9-calib-stage.")
    g9.add_argument("--r9-calib-stage", action="store_true",
                    help="stage 2: freeze every tensor outside the head, run the model's inference path, loss = R9 only. "
                         "Run on a CLEAN split (clips the trunk never trained on), from --init-from = the final EMA model.")
    g9.add_argument("--r9-decision", default="regime", choices=_r9p.DECISIONS,
                    help="the speed decision: the head's own clean-split regime (default) or the trunk lon head's "
                         "argmax grouped into regimes (the in-model SELFSHARP control)")
    g9.add_argument("--r9-hidden", type=int, default=128, help="the head's hidden width (H2cn: 128)")
    g9.add_argument("--r9-decel-tau", type=float, default=None,
                    help="operating point: decide decel iff p_decel >= tau (fixed on the calibration split); "
                         "default argmax")
    g9.add_argument("--r9-seed", type=int, default=20261026, help="the head's dedicated init stream")
    g9.add_argument("--r9-prog-joint", action="store_true",
                    help="refcv9 PR: train the progress head INSIDE the main run (no calibration stage, nothing frozen): "
                         "loss = main + w_prog * L_PR. Needs --r9-progress-head, --r9-decision none, --w-r9-regime 0, "
                         "--residual-prior ha0_ext_pose, --opt dd. Default OFF: the tip's loss.")
    g9.add_argument("--r9-prog-ztac-grad", type=float, default=0.0,
                    help="refcv9 PR: scale (in [0, 1]) of the gradient the head's loss sends into z_tac; 0.0 = detached (the "
                         "TODAY path). > 0 needs --r9-prog-joint.")
    g9.add_argument("--r9-prog-scalar-only", action="store_true",
                    help="refcv9 PR-S: the head's input is the nine t0 scalars ONLY (BN -> Linear(9, hidden) -> GELU -> "
                         "Linear(hidden, S)); no z_tac reaches it. Needs --r9-prog-joint; refused with --r9-prog-ztac-grad != 0.")
    g9.add_argument("--w-r9-prog", type=float, default=0.0,
                    help="weight of the masked-mean L1 progress loss; REQUIRED > 0 with --r9-progress-head (design: "
                         "1.0). Default 0.0 = the REFC_WEIGHT_GATES zero-default invariant")
    g9.add_argument("--w-r9-regime", type=float, default=0.0,
                    help="weight of the decision cross-entropy; REQUIRED > 0 with --r9-decision regime (design: 1.0). "
                         "Default 0.0 = the REFC_WEIGHT_GATES zero-default invariant")
    g9.add_argument("--r9-alloc-force-schedule", default=None,
                    help="H-R9-ALLOC-ORACLE-1: P(the window's GT joint hypothesis is forced into its allocated pool) "
                         "per training step -- 'const:<p>' or 'linear:<p0>:<p1>:<start>:<end>'. 'const:1.0' = refcv8 "
                         "as trained; 'const:0.0' = the predicted-only pool of inference. Needs --refcv8 and "
                         "--r8-n-alloc > 0. Default: absent (refcv8, bit-identical)")
    g9.add_argument("--r9-alloc-force-seed", type=int, default=_r9af.DEFAULT_SEED,
                    help="seed of the schedule's PRIVATE per-(seed, step) coin stream (moves no other draw)")
    g8.add_argument("--r8-derange-feed", action="store_true",
                    help="DELIBERATE-REGRESSION arm (training only): the planner reads ANOTHER window's tactical "
                         "output (roll by one row); the tactical loss still trains on the window's own outputs")
    g8.add_argument("--r8-rc-roll", action="store_true",
                    help="DELIBERATE-REGRESSION arm (training only): each row is fed ANOTHER window's route "
                         "checkpoint (roll by one row, no RNG)")
    g8.add_argument("--r8-roll-targets", default=None, choices=("tac", "map"),
                    help="INFORMATION CONTROL (training only): roll the tactical targets (lat / lon / partial masks / "
                         "22 goals) or the 10 cm map target by one row -- same head, same gradient magnitude, zero "
                         "information (the --bev-aux-shuffle precedent)")
    g8.add_argument("--r8-alloc-emit-start", type=int, default=None,
                    help="MM ruling Q1 (I-2): the training step from which the extra candidates (allocated / "
                         "prior-free) may be EMITTED; before it they are generated and trained but never win the "
                         "argmax, so a warm start's step 0 emits refcv7's plan. Required with --init-from + an emit flag.")
    g8.add_argument("--r8-speed-input", default=None, choices=("n2", "n3", "label"),
                    help="X3 (SPEC_REFCV8 8.3, MM ruling Q5): the SOURCE of the --max-speed-input-v6 channel = the v9 "
                         "release's PAST-ONLY speed proxy (n2: the past-20-s max snapped up the road-law ladder with "
                         "a 50 km/h urban floor; n3: urban / rural / motorway). Refuses the v8 future-max sidecar. "
                         "label (PI 2026-10-11): the source is refcv7's road-type set-speed sidecar "
                         "(--speed-max-sidecar-v6 [+ -eval]; {30, 50, 100, 120} km/h, ego-future derived per clip, "
                         "accepted by the PI) fed as the road-type step, NEVER the exact future speed (a sidecar "
                         "carrying anything else refuses at load).")
    g8.add_argument("--r8-speed-enc8", action="store_true",
                    help="refcv8 (B): ALSO feed the full N2 ladder (8 steps + unknown) through a zero-init FiLM seam on "
                         "the behaviour decoder (the 4-way bins merge 70 / 80 into 100); the ceiling becomes the fed "
                         "N2 value. Needs --r8-speed-input n2.")
    g8.add_argument("--r8-speed-unknown-p", type=float, default=None,
                    help="X3: the trained 'unknown' row's rate on TRAINING windows (None = 0.45, D4 / NavSim's no-limit "
                         "share); refused outside (0, 1)")
    g8.add_argument("--r8-speed-unknown-always", action="store_true",
                    help="H-NT-DECIDE-1: the TRAIN road-type sidecar is ALL UNKNOWN by design (NavSim publishes no "
                         "speed limit; the bridge feeds the trained unknown row at inference). Admits a train "
                         "sidecar with zero known rows -- and REFUSES one that carries any known row. Needs "
                         "--r8-speed-input label. The eval sidecar is read unchanged (it must carry known rows).")
    g8.add_argument("--r8-roll-speed-input", action="store_true",
                    help="DELIBERATE REGRESSION (training only, SPEC_WPB_LADDER L4 V-VSHUF): every row takes another "
                         "window's speed input (roll by one; distribution kept, information removed)")
    g8.add_argument("--grad-share-every", type=int, default=0,
                    help="refcv8 X4 (any arm): every N steps, on a LOGGED step, measure each loss term's share of "
                         "the trunk / shared-BEV update (P-GRAD's projection statistic, tanitad/train/grad_share.py) "
                         "into the metrics row as gs_*. 0 = off (the tip's row). Must be a multiple of --log-every.")
    g8.add_argument("--grad-share-terms", type=str, default=None,
                    help="refcv8 X4: comma list of the loss terms a gradient-share reading must SEPARATE (names from "
                         "tanitad/train/grad_share.TERMS; default / 'all' = every term). Every other term folds into "
                         "gs_*_rest, so the kept terms' proj/norm and every norm_total/lin_rel_err are unchanged and "
                         "the reading costs len(terms)+2 backward passes instead of one per term (MEASURED: the full "
                         "reading inside the fp32 replay ran > 20 min on Thor and killed the R2 ladder's V0).")
    g8.add_argument("--grad-share-at", type=str, default=None,
                    help="refcv8 X4: comma list of ROW steps (step+1, as stamped in metrics) on which a reading is "
                         "taken; each must be a multiple of --grad-share-every and <= --steps. Default = every "
                         "--grad-share-every-th row (the tip's schedule). A reading costs ~16 min inside the fp32 "
                         "replay on Thor (MEASURED 2026-10-11), so a ladder arm reads only where its consumer looks.")
    _mdc.add_arguments(g8)       # K2DC: --map-hires-share-target / -every / -group / --map-hires-w-bounds (target unset = OFF)
    _bdc.add_arguments(g8)       # refcv10 R10-BEV dose: --r10-bev-share-target / -every / -group / --r10-bev-w-bounds (target unset = OFF)
    _r10d.add_arguments(g8)      # refcv10 P4 dose: --r10-dose-terms / -band / -every / -w-hi / -damping (terms unset = OFF)
    _mgs.add_arguments(g8)       # --map-hires-trunk-grad-scale (default 1.0 = OFF: no op, the tip's graph)
    _fam1.add_arguments(g8)      # FAM-1: --r9-map-hires-detach-trunk (FL1), --w-trunk-l2sp / --r9-trunk-l2sp-ref (FL2); every default OFF
    g8.add_argument("--ema-decay", type=float, default=0.0,
                    help="refcv8 R8-WARMUP: weight EMA (tanitad/train/weight_ema.py). 0 = off (the tip's loop, "
                         "checkpoint and rows, bit for bit). >0: an fp32 shadow of every trainable parameter and float "
                         "buffer is updated after every optimiser step (ema <- ema + (1-d)(p - ema)), saved in "
                         "ckpt.pt['ema'] (a resume without it REFUSES), written model-only at the final save "
                         "(model_ema.pt) and at each milestone (ckpt_ema_<step>.pt), and EVALUATED at every in-run "
                         "eval beside the live weights under ema_-prefixed keys. Ruling value 0.9998.")
    g8.add_argument("--b1-guard-ref-ap2m", type=float, default=None,
                    help="refcv8 R8-WARMUP B1 guard: refcv7-50,400's box3d AP@2 m ON THE SAME in-run eval set (a literal "
                         "from its metrics.jsonl). Arms the guard: at the first in-run eval at or after "
                         "--b1-guard-step, if ema_eval_box3d_ap2m < this value the head group's peak lr is cut to the "
                         "trunk's for the rest of the run. Needs --ema-decay > 0, an in-run eval, --slot-vis1, "
                         "--w-box3d > 0, --opt dd and --encoder-lr-mult < 1 (refused at startup otherwise).")
    g8.add_argument("--b1-guard-step", type=int, default=None,
                    help="refcv8 R8-WARMUP B1 guard: the step the guard first reads (default 1000 when armed). "
                         "Refused without --b1-guard-ref-ap2m.")
    g7 = ap.add_argument_group("refcv7 (DrivoR heads on refcv6)")
    g7.add_argument("--refcv7", action="store_true",
                    help="build the WTA proposal decoder (64 learned queries, one "
                         "token per trajectory) and the DISENTANGLED scorer "
                         "(stop-gradient re-embedding, 7 oracle sub-scores). "
                         "Needs --arm hier, --tac-decoder-v6, --trunk timm.")
    g7.add_argument("--w-r7-wta", type=float, default=0.0,
                    help="weight of the winner-takes-all L1 (DrivoR eq. 1). "
                         "⛔ REFUSED at 0 under --refcv7.")
    g7.add_argument("--w-r7-scorer", type=float, default=0.0,
                    help="weight of the scorer's 7 sub-score BCE against the "
                         "PhysicalAI oracle. Needs --agent-join, --w-map > 0 "
                         "and --r7-nav-tau-rad.")
    g7.add_argument("--r7-queries", type=int, default=64)
    g7.add_argument("--r7-d-model", type=int, default=256)
    g7.add_argument("--r7-layers", type=int, default=4)
    g7.add_argument("--r7-heads", type=int, default=8)
    g7.add_argument("--r7-img-pool", type=int, default=2,
                    help="avg-pool factor on the stride-16 map for the image "
                         "tokens (416x1024 -> 13x32 = 416 tokens at 2)")
    g7.add_argument("--r7-no-select", action="store_true",
                    help="ARM: train the scorer but keep the refcv6 pick deployed")
    g7.add_argument("--r7-scorer-self-attn", action="store_true",
                    help="ARM: DrivoR's original scorer with candidate self-"
                         "attention (a candidate's score then depends on its "
                         "companions — not a stationary search reward)")
    g7.add_argument("--r7-nav-tau-rad", type=float, default=0.0,
                    help="terminal-heading tolerance for the nav sub-score, "
                         "DERIVED on the TRAIN split by "
                         "scripts/refcv7_derive_nav_tau.py. No default.")
    g7.add_argument("--r7-n-perturb", type=int, default=32,
                    help="smooth off-proposal variants per window shown to the "
                         "scorer (the TOAD lesson: a scorer trained only on its "
                         "own proposals fails as a search reward)")
    g7.add_argument("--r7-toad", action="store_true",
                    help="TOAD test-time search over the deployed pick (CEM on the "
                         "slot controls through the vocabulary's own integrator). "
                         "⛔ EVAL/INFERENCE ONLY — skipped in model.training. Needs "
                         "--w-r7-scorer > 0: the search reward IS the scorer.")
    g7.add_argument("--r7-toad-iters", type=int, default=5)
    g7.add_argument("--r7-toad-samples", type=int, default=64)
    g7.add_argument("--r7-toad-seed", type=int, default=0,
                    help="INFERENCE seed of the search; vary it on purpose to "
                         "measure the inference-variance floor")
    g7.add_argument("--r7-w-ttc", type=float, default=5.0)
    g7.add_argument("--r7-w-ep", type=float, default=5.0)
    g7.add_argument("--r7-w-comf", type=float, default=2.0)
    # ---- refcv6 §5: THE 4-VALUE MAX-SPEED INPUT (PI 2026-09-16) ---------- #
    # ⭐ THE PI, verbatim: *"It should few discrete values: 30 kph, 50 kph,
    # 100 kph, 120 kph ... Let use it as input in our next experiment"*.
    # ⛔ A DIFFERENT CHANNEL FROM `--max-speed-input` (E16), which is the
    # CONTINUOUS 8-step ladder over the v8 `speed_max_input` block.
    # `RefCV3Model.__init__` refuses the two together and so does the pin.
    g6t.add_argument("--max-speed-input-v6", action="store_true",
                     help="feed the PI's FOUR-value set-speed {30, 50, 100, "
                          "120} km/h as a 4-way ONE-HOT into the behaviour "
                          "decoder's condition. ⛔ EGO-FUTURE DERIVED "
                          "(~1.7555 bits, MEASURED) and stamped as "
                          "`speed_max_derivation_v6` in config.json; "
                          "`refcv6_max_speed.assert_speed_max_stamp_v6` "
                          "refuses a run that would not carry the "
                          "declaration, and refuses the mirror case too. "
                          "Needs --speed-max-sidecar-v6.")
    g6t.add_argument("--speed-max-sidecar-v6", default=None,
                     help="the sidecar built by "
                          "`scripts/build_refcv6_speed_max_window.py`: one "
                          "JSON-lines record per clip carrying the "
                          "CONTAINING-WINDOW bin. ⛔ The loader joins on "
                          "`sid` (= `stable_episode_id(clip_id)`, the "
                          "corpus's only admissible join key) and refuses a "
                          "sidecar whose `source_md5` does not match the "
                          "label blob this run loaded — two quantizations of "
                          "one corpus is two experiments.")
    g6t.add_argument("--speed-max-sidecar-v6-eval", default=None,
                     help="the EVAL split's sidecar. Defaults to "
                          "--speed-max-sidecar-v6, which is correct only when "
                          "the eval labels are the SAME blob; otherwise the "
                          "reader's md5 guard refuses, which is the point.")
    # ---- refcv6 §2b: EGO HISTORY AS AN INPUT (PI 2026-09-16) ------------- #
    ap.add_argument("--ego-history", action="store_true",
                    help="⭐ PI 2026-09-16. Encode the OBSERVED window's ego "
                         "track (speed, longitudinal accel, yaw rate per step) "
                         "into a vector that joins the condition beside nav "
                         "and max speed. ⛔ PAST ONLY -- the encoder slices "
                         "before it computes and a mutation test asserts a "
                         "future index is never read.")
    ap.add_argument("--ego-history-kind", choices=("gru", "conv1d"),
                    default="gru")
    ap.add_argument("--ego-history-hidden", type=int, default=64)
    ap.add_argument("--ego-history-out", type=int, default=32)
    # ---- refcv7 NEW-1: THE PLAN IS A RESIDUAL ON A CAUSAL KINEMATIC PRIOR -
    ap.add_argument("--residual-prior", choices=_kp.RESIDUAL_PRIOR_MODES,
                    default=_kp.RESIDUAL_PRIOR_OFF,
                    help="refcv7 NEW-1 (SPEC_REFCV7 section 1). 'off' (default) "
                         "is the refcv6 decoder bit for bit. Otherwise the "
                         "sampler denoises a RESIDUAL on a causal kinematic "
                         "prior P and the plan is P + Delta. 'ha0_ext' = the "
                         "battery's echo exactly (reads the recorded steer "
                         "at t0); 'ha0_ext_pose' = the same construction "
                         "with the pose-track curvature; 'cv_yawrate' = "
                         "constant speed + constant yaw rate; 'p10' = the "
                         "FROZEN learned kinematic floor P10 (reads the "
                         "recorded steer at t0, like ha0_ext); 'p10_pose' = "
                         "the same floor refit on the POSE track only (v8F "
                         "alpha-1). Definitions: "
                         "tanitad/models/kinematic_prior.py.")
    ap.add_argument("--p10-prior", default=None,
                    help="v8F alpha-1: the frozen P10 artifact (`v8f_mini.save_p10`'s format) read when "
                         "--residual-prior p10 / p10_pose (the artifact declares which: `meta['units']`). Required "
                         "with those, REFUSED with any other mode. Loaded as "
                         "non-persistent BUFFERS (never a Parameter, never in state_dict).")
    ap.add_argument("--p10-prior-sha256", default=None,
                    help="v8F alpha-1: the sha256 of the --p10-prior file's BYTES. Required with p10; the model "
                         "build REFUSES a file that hashes otherwise, at train, at resume and at eval.")
    ap.add_argument("--opt", choices=("adam", "dd"), default="adam",
                    help="refcv6 §2. `dd` is DiffusionDrive's optimiser "
                         "(`diffusiondrivev2_rl_config.py:119-131`): AdamW, "
                         "weight_decay 1e-4, and the ENCODER parameter group "
                         "at `cfg_lr_mult` = 0.5x the head lr. `adam` "
                         "(default) is today's plain Adam, one lr, no weight "
                         "decay -- kept as the default so every banked run "
                         "stays reproducible.")
    ap.add_argument("--weight-decay", type=float, default=1e-4,
                    help="`--opt dd` only. DD's value, NOT torch AdamW's 1e-2 "
                         "default.")
    ap.add_argument("--encoder-lr-mult", type=float, default=0.5,
                    help="`--opt dd` only. DD's `cfg_lr_mult`.")
    # ---- refcv6 §3: F1..F9, each its own flag, each default OFF ----------- #
    # ⛔ With none of these passed, `refcv6_flags_from_args` returns None,
    # `DecoderConfig.refcv6` stays None, and the decoder constructs NOTHING --
    # pinned by tests/test_refcv6_diffusion.py::
    # test_all_flags_off_is_bit_identical_on_64_windows.
    g6 = ap.add_argument_group("refcv6 diffusion (F1..F9)")
    g6.add_argument("--f1-random-t", action="store_true",
                    help="F1. DD's TRAINING objective: ONE decoder call at "
                         "t ~ U[0, --f1-t-max) per sample, instead of "
                         "backprop through the 2-step inference chain. DD "
                         "`transfuser_model_v2.py:463-476`.")
    g6.add_argument("--f1-t-max", type=int, default=50,
                    help="F1's draw bound, EXCLUSIVE. 50 is DD's. 1 is the "
                         "pre-registered zero-noise regression arm.")
    g6.add_argument("--f2-dd-step", action="store_true",
                    help="F2. DD's step semantics t -> t-1 (it calls "
                         "`set_timesteps(1000)`, `:507`), which keeps ~95 pct "
                         "of the residual. Ours steps 10 -> 0 and keeps ~28 "
                         "pct.")
    g6.add_argument("--f3-per-layer", action="store_true",
                    help="F3. Per-layer offset + confidence heads, a loss term "
                         "per stage, and a DETACH between stages (DD `:379`, "
                         "`:492-497`). ⚠️ ADDS PARAMETERS -- not "
                         "checkpoint-compatible.")
    g6.add_argument("--f4-adaln", action="store_true",
                    help="F4. DD's `ModulationLayer` after every layer's FFN "
                         "(`:229-268`, applied `:337`). Today the timestep is "
                         "added ONCE, to the query. ⚠️ ADDS PARAMETERS.")
    g6.add_argument("--f4-zero-init", action="store_true",
                    help="F4 variant: zero-init the scale/shift so the "
                         "modulation starts as the identity. ⛔ DD's released "
                         "`if_zeroinit_scale` is FALSE (`:233`); this is OUR "
                         "removable-graft variant, and the stamp says which "
                         "ran.")
    g6.add_argument("--f5-emitting-conf", action="store_true",
                    help="F5a. Rank by the SAMPLER's own last-pass confidence "
                         "-- the pass that emitted the fan (DD `:544-552`). "
                         "REMOVES a decoder call; refuses alongside "
                         "--sel-score-emitted.")
    g6.add_argument("--f5-refuse-blind-rank", action="store_true",
                    help="F5 GUARD, not the feature. Refuse a sampler build "
                         "whose RANKED score is the CLASSIFIER surface -- "
                         "MEASURED 2026-09-22, a sampler-only perturbation "
                         "moves `traj` 12.20 m and `sel_score` EXACTLY 0.0, "
                         "i.e. the ranking judges the PROPOSAL, not the path. "
                         "Satisfied by --f5-emitting-conf (DD-faithful) or "
                         "--sel-refined. Default OFF: an arm that wants "
                         "'improve the geometry, keep the ranking' is "
                         "legitimate and must say so.")
    g6.add_argument("--bev-coupling", action="store_true",
                    help="refcv6 coupling (1): the BEV map read AT THE "
                         "CANDIDATE'S OWN WAYPOINTS, in every decoder layer "
                         "and on every denoising pass (DiffusionDrive "
                         "`blocks.py:88-108`), behind a zero-init gate. "
                         "⛔ Requires --w-map > 0: the dense `bev_feats` "
                         "it reads come from the MAP BRANCH.")
    g6.add_argument("--bev-coupling-learned-offsets", action="store_true",
                    help="OUR EXTENSION, off by default. Each (query, "
                         "waypoint) also predicts a bounded metric offset. "
                         "The released DD samples AT the waypoints; the "
                         "provenance stamp reports which build ran.")
    g6.add_argument("--bev-coupling-offset-max-m", type=float, default=2.0,
                    help="bound on that offset, metres (tanh-scaled).")
    g6.add_argument("--f5-focal", action="store_true",
                    help="F5b. DD's sigmoid FOCAL classification loss "
                         "(gamma 2.0, alpha 0.25, `multimodal_loss.py:"
                         "146-157`) instead of our softmax CE.")
    g6.add_argument("--f6-w-u0-zero", action="store_true",
                    help="F6. DD has ONE reconstruction loss; our --w-u0 "
                         "duplicates it in control space. Sets --w-u0 0 AND "
                         "implies --ack-ddim-no-u0, so the choice is stamped "
                         "as refcv6 F6 rather than as a bypass.")
    g6.add_argument("--f7-samples-per-anchor", type=int, default=1,
                    help="F7. G independent noise draws per anchor -> a "
                         "[B, G*N] fan (DD Tab. 6: N 20 -> 40 is +0.1 PDMS). "
                         "Requires --f7-ack-eval-join.")
    g6.add_argument("--f7-ack-eval-join", action="store_true",
                    help="F7. State that the eval consumer reads the new "
                         "`sel_anchor_id` column rather than `sel_idx`. ⛔ "
                         "Without it G > 1 still REFUSES: taniteval's dumps "
                         "join `sel_idx` as an ANCHOR id and that file is not "
                         "this agent's to change.")
    g6.add_argument("--f8-flat-noise", action="store_true",
                    help="F8. DD's FLAT waypoint-space noise: the affine "
                         "`norm_odo` box (x/56.9, y/46, `:432-441`) plus DD's "
                         "[-1, 1] clamp, giving 0.90 / 0.73 m per waypoint at "
                         "EVERY horizon. Requires --sampler-space metre.")
    g6.add_argument("--f9-assert-vocab", action="store_true",
                    help="F9. Assert the vocabulary is still v0-conditioned "
                         "and 117 anchors. F9 is a NO-CHANGE item, so it is "
                         "enforced rather than described.")
    ap.add_argument("--episodes", type=int, default=0, help="0 = all")
    ap.add_argument("--goal-str", action="store_true",
                    help="train the strategic goal head (needs the lan LABEL "
                         "field — minted WITHOUT building the input pathway, "
                         "the refc_goal_config discipline)")
    # ⭐⭐ STRATEGIC BYPASS (PI 2026-09-06, BINDING). *"remove the strategic
    # layer in the next experiments, feed the nav command to tactical and
    # operative planning ... Include a flag to ignore the strategic layer."*
    ap.add_argument("--no-strategic", action="store_true",
                    help="BYPASS the strategic layer: ctx does not condition "
                         "the decoder (operative), the strategic goal does not "
                         "FiLM the tactical state, the route readout cannot "
                         "re-rank the fan, and the E15 goal point is off. The "
                         "nav command still reaches the OPERATIVE planner "
                         "(inside the measurement vector) and the TACTICAL "
                         "state (E13 nav_to_tac) -- directly, which is the "
                         "point. BYPASS, never delete: every strategic "
                         "parameter stays in state_dict, so an ON build and an "
                         "OFF build load the same checkpoints strictly. "
                         "Implies the strategic goal aux loss is NOT applied "
                         "(nothing consumes g_str), which the config.json "
                         "stamp records.")
    ap.add_argument("--graft-lan", action="store_true",
                    help="supplied-corridor MODEL INPUT — ⛔ NOT part of any "
                         "registered v3 arm (E12); exists for diagnostics only")
    ap.add_argument("--lan-arclengths", type=float, nargs="+",
                    default=[10.0, 20.0, 40.0, 80.0])
    ap.add_argument("--lan-min-lead-m", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny CPU config (CI)")
    ap.add_argument("--preflight", action="store_true",
                    help="build + pin delta + C115 gate + E11 audit + one "
                         "synthetic loss step, then exit")
    # ---- ⭐⭐ REF-C v4 (E11' + E14 + X15), PI 2026-09-03 -----------------
    # ⚠️ There was NO CLI flag for EITHER ego knob before this, and refcv3's
    # config.json stamped NEITHER - so a finished run cannot answer "was the
    # speed masked?" from its own record. v4 adds the flags AND the stamp, and
    # the stamp is the half that still matters in six months.
    ap.add_argument("--ego-state-inject", action="store_true",
                    help="E11prime: feed the MEASURED t0 ego state (v0, "
                         "a_long, yaw_rate, curvature) to the goal/tactical "
                         "path. Implies --ego-valid-channel (refused "
                         "otherwise).")
    ap.add_argument("--echo-base", action="store_true",
                    help="E14: g_tac = kinematic extrapolation + zero-init "
                         "residual, so the trivial solution is free and every "
                         "learned parameter is spent on the scene.")
    ap.add_argument("--ego-valid-channel", action="store_true",
                    help="X15: an explicit 'the ego block is present' bit. "
                         "MEASURED n=781,635 windows: v0 is EXACTLY 0.0 on "
                         "4.4531 pct, so with --ego-dropout 0.5 the input "
                         "reads zero on 52.227 pct of TRAIN samples of which "
                         "only 4.263 pct are a genuinely stopped car (22.5:1) "
                         "- while at eval, dropout being training-only, 100 "
                         "pct are genuine. The same token means something "
                         "23.5x different between train and eval without it.")
    ap.add_argument("--ablate-frames", action="store_true",
                    help="⛔⛔ RIG ONLY - THE DELIBERATE-REGRESSION LEVER. "
                         "Replace the observed window with a scalar constant, "
                         "so the arm keeps every ego channel and NO scene "
                         "information: an echo BY CONSTRUCTION. Required by "
                         "TanitAD_ValidateAIDesign section 2 - if the "
                         "anti-echo gate does not FAIL this arm, a PASS on the "
                         "real arm means nothing. It is stamped in config.json "
                         "as `ablate_frames`; a run carrying it is a GATE "
                         "CONTROL and never a model.")
    ap.add_argument("--ego-dropout", type=float, default=None,
                    help="override core.ego_dropout. Under v4 this is ONE "
                         "draw per sample, shared by the goal path and the "
                         "measurement encoder (never two).")
    # ---- ⭐⭐ E16 (PI 2026-09-01, reaffirmed 2026-09-06): THE MAX-SPEED
    # (map/nav posted-limit) INPUT. Both flags default to the OFF/inert
    # value, because the live 40 k refcv5 run resumes through this file.
    ap.add_argument("--max-speed-input", action="store_true",
                    help="⭐⭐ E16 — FEED the map/nav POSTED-LIMIT CEILING "
                         "as a model INPUT, beside `v0` and the nav token "
                         "and nowhere near a loss. Read from the v8 label "
                         "record's `speed_max_input` block (`v_max_ms`, "
                         "units DECLARED on the wire as m/s; the v7.2 "
                         "release carries it on 0/4,572 records and the "
                         "flag REFUSES there rather than looking switched). "
                         "It stands in for a speed-limit service the way "
                         "`nav_command` stands in for the nav system. "
                         "⚠️ TRAIN/DEPLOY MISMATCH, STATED: the training "
                         "value's provenance is `ego-future` — max of the "
                         "ego's OWN REALISED speed over [t0+2 s, +6 s] — "
                         "while deployment supplies a limit the driver may "
                         "not reach. ⚠️ AND ITS RESIDUAL DEFECT: snapping "
                         "UP from a STOPPED ego reports the LOWEST limit "
                         "(75 %% of intersection clips get <= 30 km/h where "
                         "a map would say 50), so the channel can teach "
                         "'slow ego => low limit'. ⛔ Any result carries a "
                         "SHUFFLE and a WITHHOLD control or it is not "
                         "evidence. Requires --arm hier and --v7-labels. "
                         "Default OFF: no banked arm's recipe changes.")
    ap.add_argument("--max-speed-mode", choices=list(msi.MODES),
                    default=msi.DEFAULT_MODE,
                    help="how the ceiling is encoded for the model. "
                         "`quantized` (DEFAULT) snaps UP to the pinned "
                         "posted-limit ladder (20/30/50/70/80/100/120/130 "
                         "km/h — VALUES from road law, MEMBERSHIP from the "
                         "corpus, NO step is a quantile). `raw` feeds the "
                         "unquantized float, FOR COMPARISON ONLY. "
                         "⚠️ Quantization is COSMETIC as a leak fix — the "
                         "bin plus v0 still recovers the raw value at R^2 "
                         "0.9702 vs 0.8789 for v0 alone, i.e. 75.4 %% of "
                         "the future survives — and REAL as a SEMANTICS "
                         "fix: the raw ceiling sits BELOW the ego's own "
                         "current speed on 34.8 %% of clips (incoherent for "
                         "a ceiling), quantized 8.4 %%. ⛔ INERT without "
                         "--max-speed-input, and refused as such.")
    ap.add_argument("--nav-args", action="store_true",
                    help="⭐ E13b (D-GSTR-1 P3) — FEED the nav command's "
                         "CONTINUOUS ARGS `distance_m` (METRES) and `time_s` "
                         "(SECONDS) alongside its token, plus an explicit "
                         "VALIDITY BIT. MEASURED: the field is written by "
                         "s2_geom_emit_v7.nav_command() on every TURN token "
                         "(train TURN_L median 27.3 m / 7.2 s, TURN_R 36.6 m "
                         "/ 7.4 s), v6/v7f already FEED it through "
                         "NavConditioner.arg_proj, refav1 DISCARDS it, and "
                         "this loader NEVER READ it -- so refcv4b's nav input "
                         "is the stripped BEARING that is separated WORSE by "
                         "+2.3632 m. ⛔ The validity bit is NOT optional: "
                         "NAV_FOLLOW_ROAD carries `args: {}` on 2,897/2,897 "
                         "train records and a silent 0.0 says 'the turn is "
                         "here, now'. ⛔ Requires --nav-from-v7. Normaliser "
                         "is FIT-SPLIT ONLY and is stamped in config.json "
                         "with its units. Default OFF: no banked arm's "
                         "recipe changes.")
    ap.add_argument("--nav-from-v7", action="store_true",
                    help="feed the model's nav_cmd INPUT from the clip's v7.2 "
                         "nav_command token (oracle, provenance ego-future; "
                         "loaded with allow_oracle_nav=True and STAMPED in "
                         "config.json) instead of refb_labels.nav_command "
                         "(v1: net yaw over the next 15-25 s of future poses "
                         "— `follow`+invalid on 94.6 %% of B1 windows, "
                         "E-ARCH-NAVSRC-1 2026-09-02). The same input refav1 "
                         "trains on. Applies to the train AND the held-out "
                         "eval dataset (needs --eval-labels when the eval is "
                         "on). A clip without a record feeds follow + "
                         "nav_valid=False and is COUNTED. Default OFF = "
                         "byte-identical v1 behaviour (the live run resumes "
                         "through this file).")
    # ---- ⭐⭐ E15 (GP-2, 2026-09-06): THE PREDICTED METRIC GOAL POINT ----
    # Pre-registered in `.../Research/2026-09-06-goal-point/PREREG.md` (arms in
    # section 2, the launch command in section 9). Four flags, and every one of
    # them defaults to the OFF/inert value, because the live 40 k refcv5 run
    # resumes through this file.
    ap.add_argument("--goal-point-inject", action="store_true",
                    help="E15: predict a METRIC GOAL POINT (x, y) at "
                         "--goal-point-t seconds from the STRATEGIC CONTEXT "
                         "(vision only) and feed it back through a zero-init "
                         "MLP into the tactical and strategic states. "
                         "⛔ THIS REPLACES E13's categorical nav "
                         "(nav_inject -> False), by pre-registration: the ONE "
                         "variable vs the base arm is the TYPE of the route "
                         "conditioning signal, and running both would make "
                         "the arm a two-variable experiment. WHY: E13's nav "
                         "edge is MEASURED to be a PRESENCE-GATED BIAS "
                         "(inverting the token costs +0.0022 m, NOT "
                         "separated; removing it costs +0.0961 m separated => "
                         "content 2.3 pct), and an ORACLE 3-way command's "
                         "best deterministic decoding of the lateral anchor "
                         "index is 'go straight' for ALL THREE classes. The "
                         "label is the ego's own future path (TRAIN ONLY, "
                         "sanctioned); inference reads vision only.")
    ap.add_argument("--goal-point-geo-prior", action="store_true",
                    help="E15/S7: the goal point also reaches SELECTION, "
                         "through the PARAM-FREE geometric compatibility "
                         "-||bank[:, :, slot] - goal|| / scale at a fixed TIME "
                         "slot, behind ONE zero-init gate (+1 parameter). "
                         "This is the half with no degree of freedom to "
                         "collapse into: move the goal and the ranking moves "
                         "BY CONSTRUCTION. Needs --goal-point-inject.")
    ap.add_argument("--goal-point-t", type=float, default=4.0,
                    help="seconds at which the goal point is taken. ⛔ MUST "
                         "be strictly beyond the 2 s scored horizon -- a goal "
                         "inside it IS THE ANSWER -- and MUST be a model "
                         "horizon (V3_HORIZONS at 10 Hz => 0.5/1/1.5/2/3/4/5/"
                         "6 s). Refused twice: here, and structurally by "
                         "GoalPointConfig, which RAISES. Default 4.0 is the "
                         "MEASURED design point: at t=4 s the goal recovers "
                         "57.1 pct of the LONGITUDINAL and 78.4 pct of the "
                         "lateral selection ceiling, both separated.")
    ap.add_argument("--goal-point-w", type=float,
                    default=GOAL_POINT_WEIGHT_DEFAULT,
                    help="smooth-L1 weight on the NORMALISED goal point. The "
                         "pre-registered launch value is 1.0. ⛔ "
                         "--goal-point-inject with 0 is REFUSED: it builds a "
                         "head, stamps the edge, and trains it on nothing, so "
                         "the section 5 head gate (<= 1.0 m lateral / <= 2.0 "
                         "m range RMS) would fail for a reason that is not "
                         "about the goal FORM.")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    # ⛔ The audit needs the COMMAND LINE, not the namespace: 'did the
    # operator ask for this weight?' cannot be read off a value, because
    # an operator may legitimately pass the default. Absent these the
    # audit reports explicit_source: unavailable rather than guessing.
    args._ew_parser = ap
    args._ew_argv = list(sys.argv[1:] if argv is None else argv)
    if args.preflight:
        raise SystemExit(preflight(args))
    train(args)


if __name__ == "__main__":
    main()
