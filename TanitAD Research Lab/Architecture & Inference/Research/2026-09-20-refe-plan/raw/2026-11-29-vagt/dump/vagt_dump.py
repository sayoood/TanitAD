#!/usr/bin/env python3
"""vagt_dump.py -- VAGT-TRK build item B2 (card PREREG_VAGT_TRK.md section 14 B2, :425; section 13 item 6).

ONE C1 pass per token emitting C1's own outputs (s_plan [64,6], k_ship, props8 [64,8,3]) AND the agent predictions of each trained VagtHead (existence, class, box, yaw, velocity,
future) on HC40 (the 3,482-token card list) and navtest.  Output = the dump format of vagt/read/vagt_check_run.py's docstring, one npz per head: `<out>/<set>__<head>.npz`
  token [N] | presence_logit [N,Q] | cls_logits [N,Q,4] | box [N,Q,4] | yaw_vec [N,Q,2] | vel [N,Q,2] | fut [N,Q,K,3] (f8 heads) | s_plan [N,64,6] | props8 [N,64,8,3] | k_ship [N] | log [N]

Sub-commands
  dump      per-log resumable dump of 1..3 heads on one token set (heads share ONE C1 pass; the three heads are three separate trainings, D10)
  assemble  per-log shards -> one npz per head, token set checked against the expected list, then loaded by the READ DRIVER's own loader (vagt_check_run.HeadDump)
  expect    the expectation JSON of an arm, from the registered argv (chain/argv/<arm>.json) and the training dir's done.json

THE HEAD IS BUILT BY THE TRAINER'S CODE (agent_head.build_head / VagtConfig; nothing re-implemented).  Round trip (card section 13 item 6, G-EVAL): the head config is read from the
checkpoint's meta.head_config, the head is built, the saved tensors are loaded strict, and state_sha256(built head) must equal state_sha256(saved tensors) (vdt_train.state_sha256's
algorithm).  The dump REFUSES on: wrong file sha256, wrong format, a meta/config that differs from the expectation (cfg, seed, label_derange, trunk ckpt sha256, update count), a strict-load
failure, a state-sha round-trip mismatch, a non-finite output, a missing token, a CTRL-PLAN difference under --require-bit-identical, or a CTRL-PLAN request with no reference to compare.

REUSED, not copied: vdt_dump.py (the landed VDAC-TRK tool, sha256 6e47c795...fbb31 = the tip blob): take_lock / release / memgate (the dev-box GPU-lock protocol), ctrl_plan,
save_npz_det, sha256_file.  The REAL token loops (navtest: nuPlan-DB route = vdt_dump.main's loop; HC40: metadata route = hc40_heads_dump.main's loop) live inside those files' main()s and
cannot be imported, so Navtest/Hc40 sources below re-express the loop bodies as generators (UNVERIFIED on GPU: they cannot run here).  b6_forward / b6_lib are imported.
Per-log files are written to `<out>/<log>.npz` (a CTRL-PLAN failure under --require-bit-identical goes to `<out>/failed/`, so a resume does not skip it).  `RUNMETA.json` pins the heads and
C1 of a run: a resume with different heads is refused.

GPU: lock taken PER LOG and held only around that log's forwards, only when device != cpu and not --no-lock; the model sits on the CPU between logs. 
PRECISION (mirrors the trainer, never hard-coded): `trainer_precision()` parses vagt_train.run's own source: `amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda"
else contextlib.nullcontext` (vagt_train.py:448) and requires the trunk (`with torch.no_grad(), amp(): ctx = VT.visual_ctx`, :482) and the head (`with amp(): pred = head(ctx)`, :484) to run under it; it
REFUSES if the source no longer says that.  The trainer's autocast is DEVICE-CONDITIONAL: bf16 autocast on cuda only, plain fp32 on cpu.  So a cuda dump runs the HEAD under torch.autocast("cuda",
bfloat16) with the tapped ctx passed as produced (no cast), outputs .float(); a cpu dump runs fp32.  The TRUNK is C1's planner forward inside planner.infer: the dump cannot change its precision;
CTRL-CTX measures whether the tap equals the trainer's bf16 ctx.  RUNMETA.json records the precision; a resume with a different one is refused.

CTRL-CTX (`ctrlctx`, first step of run_vagt_dump.sh; PRE-REGISTERED 2026-11-29 BEFORE any real run).  N=8 fixed tokens (`ctrlctx-tokens`).  TOKEN SET CHANGED 2026-11-30 (MM, before any real CTRL-CTX run):
`--set hc40` (the DEFAULT) = the 8 smallest sha256('<log>/<token>') over the card's HC40 VAGT token list (HC40_VAGT_TOKENS.txt, sha256 c952d509...); the original rule (`--set pool`: the same rule over the
POOL50 keys, trainer's StoreKeyIndex) stays available.  Reason: there are no pool metadata pickles locally (B.META_HC40 holds the 40 HC40 logs only), and the identity tested (trainer ctx path == dump tap,
same token) is token-agnostic; the frame tree covers all 564 logs.  Same selection rule, different fixed, pre-declared set; tolerances unchanged.  Per token the head input ctx is computed (a) by the trainer's forward path (vdt_train.visual_ctx under the trainer's no_grad + autocast, same trunk, same frames, same calib) and
(b) by the dump's tap (REFe.forward's last scene_proj output), and BOTH are pushed through every head under the dump's precision.  PASS iff, over the 8 tokens and all heads:
  device cpu  (both paths run identical fp32 ops): EXACT equality of ctx and of every head field (max_abs_diff == 0.0).
  device cuda (trainer ctx is bf16-autocast; the planner's tap precision is UNVERIFIED): ctx: max|tap - trainer| <= 2**-7 * max|trainer ctx| (one bf16 rounding, eps 2**-8, doubled for the two
    paths); head fields: max|diff| <= 2**-5 * max(1, max|reference field|) (about 8 bf16 roundings across qsa + 2 CrossBlocks + heads) and yaw_vec <= 2**-5 absolute; shapes equal.
  Anything else FAILS and the dump refuses (rc 5).  Values are fixed here; they are not tuned after a real read.
AMENDMENT 2026-12-02 (MM, before any VAGT head output was read): ROUTE CHANGE, tap -> trainer function.  In the REAL sources (NavtestSource, Hc40Source) the heads are fed
`VT.visual_ctx(planner.model, img, cal)` under torch.no_grad() + the trainer amp (exactly RealTrainerCtx.__call__), on the exact `img` passed to planner.infer, `cal` from VT.CalibTable(--calib);
the scene_proj hook value is kept only as "ctx_tap" and its max |ctx_tap - ctx| per log is recorded in <log>.report.json as a DIAGNOSTIC (it decides nothing).  Tolerances (CTX_REL_BF16,
FIELD_REL_BF16) UNCHANGED.  Reason (MEASURED 2026-12-02): CTRL-CTX FAILED on cuda (ctx max|tap - trainer| 0.1977, max|ctx| ~1.4, F:/vagt_run/ctrlctx.json) while on cpu/fp32 the planner image and
tap ctx equal the trainer's EXACTLY (diag/ctx_diag_cpu.json): the cause is precision (the trainer computes ctx under bf16 autocast, the planner's own forward does not).  RUNMETA.json records
head_input_route; a resume with a different route is refused.  CTRL-CTX now tests the route the dump actually uses.
Exit codes: 0 done, 2 refused, 3 C1 sha mismatch, 4 CTRL-PLAN not bit-identical, 1 other failure.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import re
import socket
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ART = "E:/Projects/TanitAD-artifacts"
TOOL = "vagt_dump/1"
FORMAT = "vagt_head/1"                       # vagt_train.py:43
CARD_SHA = "3379186499a17de2f9ee1688ae93ab2f779d88f5ca09866940adbb2e3e001145"
HC40_LIST_SHA = "c952d509cd2d1644c85dcbc8ceebb46bacd8eeb588cd2ee749c85229a0b97d50"      # card section 16
HC40_LIST = ART + "/vagt/card/HC40_VAGT_TOKENS.txt"
HC40_REF = "F:/vdactrk_hc40_c1/hc40_dump.npz"
NT_REF_PROPS = "E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz"
NT_REF_TRK = ART + "/trkscore/work/trk_c1/trk_c1.npz"
S_DIM, N_PROP, N_HEAD = 256, 64, 6
HEAD_FIELDS = ("presence_logit", "cls_logits", "box", "yaw_vec", "vel", "fut")
TAP_MIN_TOKENS = 1000                        # real visual_ctx has 7680 tokens (vdt_dump.py:56)


class Refused(SystemExit):
    def __init__(self, msg, code=2):
        super().__init__(code)
        self.msg, self.rc = msg, code
        print(f"REFUSED: {msg}", flush=True)

    def __str__(self):
        return self.msg


# ============================================================================================ imports (paths: the trainer's own bootstrap)
def _boot():
    """agent_head / vdt_train via vagt_paths (env TANITAD_REFE_PKG = the refe dir, TANITAD_STACK); the build dir is the fallback when this file is not landed next to them."""
    for p in (str(HERE), ART + "/vagt/build"):
        if p not in sys.path:
            sys.path.append(p)
    import vagt_paths
    vagt_paths.ensure_paths()
    import agent_head as AH
    import vdt_train as VT
    return AH, VT, vagt_paths


def load_vdt():
    """the landed vdt_dump.py: $VDT_DUMP, else <plan dir>/raw/2026-11-28-vdactrk/vdt_dump.py (plan dir = parent of the refe dir), else the VDAC build copy (identical blob)."""
    if "vdt_dump_landed" in sys.modules:                  # one module object per process (tests patch its LOCK / MARK)
        return sys.modules["vdt_dump_landed"]
    cands = []
    if os.environ.get("VDT_DUMP"):
        cands.append(os.environ["VDT_DUMP"])
    ref = os.environ.get("TANITAD_REFE_PKG")
    if ref:
        cands.append(str(Path(ref).parent / "raw" / "2026-11-28-vdactrk" / "vdt_dump.py"))
    cands.append(ART + "/vdactrk/build/b23/raw/2026-11-28-vdactrk/vdt_dump.py")
    for c in cands:
        if os.path.isfile(c):
            spec = importlib.util.spec_from_file_location("vdt_dump_landed", c)
            m = importlib.util.module_from_spec(spec)
            sys.modules["vdt_dump_landed"] = m
            spec.loader.exec_module(m)
            return m
    raise Refused(f"vdt_dump.py not found in {cands}")


def _sd_shim(sd):
    return types.SimpleNamespace(state_dict=lambda: sd)


# ============================================================================================ the head: build + round trip
def load_vagt_head(path, expect=None, device="cpu"):
    """-> (head in eval mode with grads off, info).  `expect`: {file_sha256, state_sha256, cfg:{VagtConfig fields}, meta:{k: v}, update}.  Refuses loudly (Refused)."""
    import torch
    AH, VT, _ = _boot()
    expect = expect or {}
    fsha = VT.sha256_file(path)
    if expect.get("file_sha256") and fsha != expect["file_sha256"]:
        raise Refused(f"{path}: file sha256 {fsha} != the trainer's recorded vagt_head_sha256 {expect['file_sha256']}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or ck.get("format") != FORMAT or not isinstance(ck.get("head"), dict) or not isinstance(ck.get("meta"), dict):
        raise Refused(f"{path}: not a {FORMAT} checkpoint (keys {sorted(ck) if isinstance(ck, dict) else type(ck)})")
    meta = ck["meta"]
    try:
        cfg = AH.VagtConfig(**meta["head_config"])
    except (KeyError, TypeError, ValueError) as e:
        raise Refused(f"{path}: meta.head_config does not build a VagtConfig: {type(e).__name__}: {e}")
    for k, v in (expect.get("cfg") or {}).items():
        if getattr(cfg, k, "<absent>") != v:
            raise Refused(f"{path}: head config {k} = {getattr(cfg, k, '<absent>')!r} != expected {v!r}")
    for k, v in (expect.get("meta") or {}).items():
        if meta.get(k, "<absent>") != v:
            raise Refused(f"{path}: meta.{k} = {meta.get(k, '<absent>')!r} != expected {v!r}")
    if "update" in expect and expect["update"] is not None and ck.get("update") != expect["update"]:
        raise Refused(f"{path}: saved update {ck.get('update')} != expected {expect['update']}")
    sd = ck["head"]
    saved_sha = VT.state_sha256(_sd_shim(sd))
    if expect.get("state_sha256") and saved_sha != expect["state_sha256"]:
        raise Refused(f"{path}: saved head state sha256 {saved_sha} != expected {expect['state_sha256']}")
    head = AH.build_head(cfg)
    try:
        head.load_state_dict(sd, strict=True)
    except RuntimeError as e:
        raise Refused(f"{path}: the saved head does not load strict into the head the trainer builds from its own meta: {str(e)[:300]}")
    built_sha = VT.state_sha256(head)
    if built_sha != saved_sha:
        raise Refused(f"{path}: ROUND TRIP FAILED: built head state sha256 {built_sha} != saved {saved_sha}")
    facts = head.built_facts()
    if facts["fut_steps"] != cfg.fut_steps or facts["n_queries"] != cfg.n_queries:
        raise Refused(f"{path}: built facts {facts} disagree with the config {cfg}")
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    info = {"file_sha256": fsha, "state_sha256": saved_sha, "round_trip_ok": True, "cfg": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__}, "update": ck.get("update"),
            "meta_ckpt_sha256": meta.get("ckpt_sha256"), "label_derange": meta.get("label_derange"), "seed": meta.get("seed"), "n_params": facts["n_params"]}
    return head.to(device), info


_AMP_RE = r'amp = \(lambda: torch\.autocast\("(\w+)", dtype=torch\.(\w+)\)\) if device\.type == "(\w+)" else contextlib\.nullcontext'


def trainer_precision():
    """-> {"autocast_device_type", "dtype", "only_on_device"} parsed from vagt_train.run's source (vagt_train.py:448); also requires the trunk and head calls under amp() (:482, :484)."""
    import inspect
    _boot()
    import vagt_train as VTR
    src = inspect.getsource(VTR.run)
    m = re.search(_AMP_RE, src)
    if not m or not re.search(r"with torch\.no_grad\(\), amp\(\):\s+ctx = VT\.visual_ctx", src) or not re.search(r"with amp\(\):\s+pred = head\(ctx\)", src):
        raise Refused("vagt_train.run no longer declares the autocast setting this dump mirrors (vagt_train.py:448/482/484): update vagt_dump.trainer_precision")
    return {"autocast_device_type": m.group(1), "dtype": m.group(2), "only_on_device": m.group(3)}


def make_amp(device):
    """-> (context factory, description) the dump runs the head under on `device`: the trainer's setting where the trainer applies it, a null context elsewhere."""
    import contextlib
    import torch
    spec = trainer_precision()
    if str(device).split(":")[0] == spec["only_on_device"]:
        dt = getattr(torch, spec["dtype"])
        return (lambda: torch.autocast(spec["autocast_device_type"], dtype=dt)), {**spec, "applied": True, "device": str(device)}
    return contextlib.nullcontext, {**spec, "applied": False, "device": str(device)}


def run_heads(heads, ctx, amp=None):
    """ctx [1,P,ctx_dim] -> {name: {field: float32 ndarray without the batch axis}}.  Detached, no_grad; under `amp` (the trainer's autocast) the ctx is passed as produced, else cast to the head dtype."""
    import torch
    out = {}
    with torch.no_grad():
        for n, h in heads.items():
            p0 = next(h.parameters())
            if amp is not None:
                with amp():
                    o = h(ctx.detach().to(device=p0.device))
            else:
                o = h(ctx.detach().to(device=p0.device, dtype=p0.dtype))
            out[n] = {k: v[0].float().cpu().numpy().astype(np.float32) for k, v in o.items()}
    return out


# ============================================================================================ token sources
class FixtureSource:
    """TEST ONLY (env VAGT_DUMP_FIXTURE=1): the tiny random REFe trunk of vagt/build/make_smoke_fixture.py + synthetic frames (vagt_train.SynthFrames), and a deterministic stand-in for
    C1's plan outputs (fixture_plan).  It drives the same dump loop as the real sources."""
    name, min_tokens = "fixture", 1

    def __init__(self, spec):
        self.spec = spec
        self.model = None

    def logs(self):
        return [(lg, list(tk), "fixture") for lg, tk in self.spec["logs"]]

    def setup(self, device):
        import torch
        AH, VT, _ = _boot()
        import make_smoke_fixture as MSF
        import vagt_train as VTR
        from model import REFe, REFeConfig
        torch.manual_seed(int(self.spec.get("seed", 7)))
        cfg = REFeConfig(**{**MSF.TINY, "cameras": tuple(MSF.TINY["cameras"])})
        self.model = VT.freeze(REFe(cfg))
        self.fr = VTR.SynthFrames(cfg.n_cameras, cfg.img_h, cfg.img_w)
        self.VT = VT

    def meta(self):
        return {"source": "fixture", "seed": int(self.spec.get("seed", 7))}

    amp = None                                              # set by the driver to the trainer-mirroring factory

    def _img(self, log, t):
        import torch
        return torch.from_numpy(self.fr.load(log, t))[None]

    def trainer_ctx(self, log, t):
        """the TRAINER's path: vagt_train.py:482 `with torch.no_grad(), amp(): ctx = VT.visual_ctx(model, img, calib)`."""
        import contextlib
        import torch
        with torch.no_grad(), (self.amp or contextlib.nullcontext)():
            return self.VT.visual_ctx(self.model, self._img(log, t), None)

    def tap_ctx(self, log, t):
        """the DUMP's tap: a forward hook on scene_proj during REFe.forward keeps the LAST output (as the planner tap does; vdt_train.ctx_parity's route)."""
        import contextlib
        import torch
        m, seen = self.model, []
        hk = m.scene_proj.register_forward_hook(lambda mod, i, o: seen.append(o.detach()))
        try:
            ego = torch.zeros(1, m.cfg.ego_dim)
            goal = torch.zeros(1, m.cfg.n_commands if m.cfg.nav_mode != "goal" else 2 * m.cfg.n_goal_points)
            with torch.no_grad(), (self.amp or contextlib.nullcontext)():
                m(self._img(log, t), ego, goal, calib=None)
        finally:
            hk.remove()
        ctx = seen[-1]
        if self.spec.get("tap_mutate") == "flip":              # DELIBERATE REGRESSION (test only): a perturbed tap
            ctx = ctx.flip(1)
        return ctx

    def records(self, log, toks, device, misses):
        for t in toks:
            s, k, p8 = fixture_plan(t)
            yield {"token": t, "ctx": self.tap_ctx(log, t), "s_plan": s, "k_ship": k, "props8": p8}

    def finish_log(self, device):
        pass


def fixture_plan(token):
    """deterministic stand-in for C1's (s_plan [64,6], k_ship, props8 [64,8,3]) of a token."""
    g = np.random.default_rng(int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "little"))
    s = g.standard_normal((N_PROP, N_HEAD)).astype(np.float32)
    p8 = g.standard_normal((N_PROP, 8, 3)).astype(np.float32)
    return s, int(np.argmax(s.mean(-1))), p8


def _pk_dir():
    """the plan dir (PKG) vdt_dump / b6 expect in TANITAD_REFE_PKG (they append /refe and /eval).  VAGT's TANITAD_REFE_PKG is the refe dir itself (vagt_paths), so PKG = its parent."""
    _, _, vp = _boot()
    r = vp.refe_dir()
    return str(r.parent if r.name == "refe" else r)


class _TrainerRouteMixin:
    """the head-input context by the TRAINER's function (amendment 2026-12-02): VT.visual_ctx under no_grad + the trainer amp (as RealTrainerCtx.__call__)."""
    amp = None                                                  # set by the driver (dump_set / _cmd_ctrlctx)
    calib_path = None
    HEAD_INPUT_ROUTE = "trainer_visual_ctx_on_trainer_loaded_trunk"
    TRUNK_BACKBONE = "vitl16"                                    # the trainer's --backbone (run_vagt_dump.sh ctrlctx; REFePlanner(backbone="vitl16"))

    def _setup_trainer_route(self, planner):
        _, VT, _ = _boot()
        cams = tuple(planner.model.cfg.cameras)
        self.VT, self._calib, self._tr_model = VT, None, None
        self._psc = bool(getattr(planner, "per_sample_calib", False))
        self.calib_sources = {}                                  # log -> "table" | "planner" | "none" (reported in the per-log report)
        if self.calib_path:
            self._calib = VT.CalibTable(self.calib_path, cams)

    def _trainer_cal(self, log, device):
        """MM 2026-12-02 ~22:45Z: the trainer's CalibTable row when the table holds the log; else, for a per-sample-calibrated C1, the planner's OWN per-log calib
        (float64 [1, n_cam, 16], what the tap fed the model).  Why: calib_table_564.json holds 0 of the 136 navtest logs (MEASURED), so a table-only route would
        raise on every navtest log; and the planner's calib equals the table on HC40 (cpu diag: tap == trainer ctx EXACTLY; diag/calib_equal_hc40.json: all 40 logs)."""
        import torch
        if self._calib is not None and log in self._calib.logs:
            self.calib_sources[log] = "table"
            return torch.from_numpy(self._calib.get(log))[None].to(device)
        if self._psc:
            pl = self.planner
            if log not in pl._calib_cache:
                pl._calib_for(log)
            self.calib_sources[log] = "planner"
            return pl._calib_cache[log].to(device)
        self.calib_sources[log] = "none"
        return None

    def _trainer_model(self, device):
        """MM 2026-12-02 ~23:00Z: the C1 trunk loaded by the TRAINER's loader (VT.load_trunk, as RealTrainerCtx / vagt_train), not the planner's instance.
        Why (MEASURED, diag/ctx_diag_cuda.json): the two instances have identical state dicts (643 tensors, max |diff| 0.0) and each repeats bit-exactly, yet on cuda
        under the same bf16 autocast they differ by up to 0.0156 on 41 % of ctx elements; the trainer-loaded instance on the planner's image equals the reference
        EXACTLY.  Loaded lazily on cpu (the ckpt sha is checked by load_trunk), moved to the device per log, back to cpu in finish_log."""
        if self._tr_model is None:
            meta = getattr(self, "_meta", None) or {}
            ck = getattr(self, "ckpt", None) or meta.get("ckpt")
            sha = meta.get("ckpt_sha256") or getattr(self, "c1_sha256", None)
            if not ck or not sha:
                raise Refused("trainer-loaded trunk: no ckpt / ckpt_sha256 on the source")
            m, _, _ = self.VT.load_trunk(types.SimpleNamespace(ckpt=ck, ckpt_sha256=sha, backbone=self.TRUNK_BACKBONE), "cpu", None)
            a = {k: tuple(v.shape) for k, v in m.state_dict().items()}
            b = {k: tuple(v.shape) for k, v in self.planner.model.state_dict().items()}
            if a != b:
                raise Refused(f"trainer-loaded trunk and planner model differ in parameter names/shapes ({len(a)} vs {len(b)})")
            self._tr_model = m
        return self._tr_model.to(device)

    def _trainer_ctx(self, log, img, device):
        import torch
        cal = self._trainer_cal(log, device)
        m = self._trainer_model(device)
        with torch.no_grad(), (self.amp or contextlib.nullcontext)():
            return self.VT.visual_ctx(m, img.to(device), cal)   # MM: as RealTrainerCtx (img .to(device)); the planner's img may be on cpu

    def _trunk_to_cpu(self):
        if getattr(self, "_tr_model", None) is not None:
            self._tr_model.to("cpu")


class NavtestSource(_TrainerRouteMixin):
    """navtest, nuPlan-DB route: the loop of vdt_dump.main (lines ~420-480) as a generator.  UNVERIFIED (needs the GPU box, nuPlan, C1)."""
    name, min_tokens = "navtest", TAP_MIN_TOKENS

    def __init__(self, job_path, ckpt, c1_sha256, jobname, calib=None):
        self.calib_path = calib
        self.job = json.load(open(job_path, encoding="utf-8"))
        self.cmds = json.load(open(self.job["commands"], encoding="utf-8"))
        self.ckpt, self.c1_sha256, self.planner = ckpt, c1_sha256, None

    def logs(self):
        return [(e["log"], e["tokens"], e.get("split", "")) for e in self.job["logs"]]

    def setup(self, device):
        VD = load_vdt()
        got = VD.sha256_file(self.ckpt)
        if got != self.c1_sha256:
            print(f"CTRL-SHA FAIL {got} != {self.c1_sha256}")
            raise Refused(f"C1 checkpoint sha256 {got} != {self.c1_sha256}", 3)
        os.environ["TANITAD_REFE_PKG"] = _pk_dir()                    # vdt_dump's convention (the plan dir), set AFTER the head modules were imported
        pk = os.environ["TANITAD_REFE_PKG"]
        for p in (os.path.join(pk, "refe"), os.path.join(pk, "eval")):
            if p not in sys.path:
                sys.path.insert(0, p)
        spec = importlib.util.spec_from_file_location("refe_navtest_seam_vagt", os.path.join(pk, "eval", "refe_navtest_seam.py"))
        self.SEAM = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.SEAM)
        import ego_yaw as EY
        import navtrain_scenarios as NS
        from planner import REFePlanner
        from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization
        self.NS, self.PI, self.VD = NS, PlannerInitialization, VD
        job = self.job
        planner = REFePlanner(checkpoint=self.ckpt, images_root=job["frames"], db_dir=os.path.dirname(job["logs"][0]["db"]), backbone="vitl16", device="cpu", select="best")
        shim = EY.attach_to_planner(planner, self.ckpt, job["yaw"])
        if shim is None:
            raise Refused("C1 declares ego_yaw but no shim was attached")
        self.cap = {}
        planner.model.scene_proj.register_forward_hook(lambda mod, a, out: self.cap.__setitem__("ctx", out.detach()))   # LAST scene_proj call = visual_ctx (model.py:758-759)
        if getattr(planner.model.cfg, "nav_mode", "goal") != "command":
            raise Refused("C1 must build in nav_mode=command")
        self.planner = planner
        self._setup_trainer_route(planner)
        self._meta = {"ckpt": self.ckpt, "ckpt_sha256": got, "rule": planner.rule, "nav_mode": "command", "per_sample_calib": bool(planner.per_sample_calib), "yaw_table": job["yaw"]}

    def meta(self):
        return {"source": "navtest", **self._meta}

    def records(self, log, toks, device, misses):
        planner = self.planner
        ent = next(e for e in self.job["logs"] if e["log"] == log)
        planner.frames.db_dir = os.path.dirname(ent["db"])
        planner.model.to(device)
        planner.device = device
        self._dev = device
        built = {sc._initial_lidar_token: sc for sc in self.NS.build_scenarios_for_log(ent["db"], toks, map_root=load_vdt().MAPS, history_rows=1, future_rows=80)}
        for tok in toks:
            sc = built.get(tok)
            if sc is None:
                misses.append((tok, "scenario builder skipped the token (margin guard)"))
                continue
            planner._scenario = sc
            planner.initialize(self.PI(route_roadblock_ids=sc.get_route_roadblock_ids(), mission_goal=sc.get_mission_goal(), map_api=sc.map_api))
            ego = sc.get_ego_state_at_iteration(0)
            img = planner._image_for(ego)
            if img is None:
                misses.append((tok, f"no frames: {planner.frames.miss_reason}"))
                continue
            planner.driving_command = self.cmds[f"{log}/{tok}"]
            planner.goal_diag = None
            self.cap.pop("ctx", None)
            traj, score, k = planner.infer(ego, img)
            tap = self.cap["ctx"]                                             # MM: read BEFORE the trainer-route forward, whose scene_proj call re-fires the hook
            ctx_tr = self._trainer_ctx(log, img, device)                      # the heads' input: the TRAINER's function, not the tap
            p8 = np.stack([self.SEAM.to_navsim(planner.executed(traj, j).float().cpu().numpy()) for j in range(traj.shape[0])]).astype(np.float32)
            yield {"token": tok, "ctx": ctx_tr, "ctx_tap": tap,"s_plan": score.float().cpu().numpy().astype(np.float32), "k_ship": int(k), "props8": p8}

    def finish_log(self, device):
        self.planner.model.to("cpu")
        self.planner.device = "cpu"
        self._trunk_to_cpu()


class Hc40Source(_TrainerRouteMixin):
    """HC40, metadata route (27 of 40 logs have no nuPlan DB): the loop of hc40_heads_dump.main (b6_forward.build_planner, b6_lib records / MetaFrames / calibration) as a generator.
    UNVERIFIED (needs the GPU box and F:/vdactrk_* inputs)."""
    name, min_tokens = "hc40", TAP_MIN_TOKENS

    def __init__(self, job_path, jobname, calib=None):
        self.calib_path = calib
        self.job = json.load(open(job_path, encoding="utf-8"))
        if self.job.get("route") != "metadata":
            raise Refused("the HC40 source reads a metadata-route job (vdactrk/hc40hook/hc40_job.py)")
        self.cmds = json.load(open(self.job["commands"], encoding="utf-8"))
        self.paths_all = json.load(open(self.job["paths"], encoding="utf-8"))
        self.planner = None

    def logs(self):
        return [(e["log"], e["tokens"], "hc40") for e in self.job["logs"]]

    def setup(self, device):
        B6 = ART + "/vdactrk/build/b6"
        if B6 not in sys.path:
            sys.path.insert(0, B6)
        import b6_forward as BF
        import b6_lib as B
        self.BF, self.B = BF, B
        B.pk_paths()
        B.denv()                                                      # TANITAD_REFE_PKG = b6_lib.PK (what produced hc40_dump.npz)
        planner, shim, meta = BF.build_planner(self.job["yaw"])
        self.SEAM = BF.load_seam_module()
        self.cap = {}
        planner.model.scene_proj.register_forward_hook(lambda mod, a, out: self.cap.__setitem__("ctx", out.detach()))
        self.cal = B.load_calib()
        self.planner, self._meta = planner, meta
        self._setup_trainer_route(planner)

    def meta(self):
        return {"source": "hc40", **{k: v for k, v in self._meta.items() if isinstance(v, (str, int, float, bool, type(None)))}}

    def records(self, log, toks, device, misses):
        import torch
        B, BF, planner = self.B, self.BF, self.planner
        cv = B.vectors_of(self.cal, log)
        if cv is None:
            raise Refused(f"no camera calibration for {log} in calib_table_564.json", 1)
        recs = B.log_records(log, B.META_HC40, toks)
        planner.model.to(device)
        planner.device = device
        planner.frames = B.MetaFrames()
        for t, r in recs.items():
            planner.frames.add(log, r["ts"], self.paths_all[f"{log}/{t}"])
        planner._calib_cache[log] = torch.tensor([cv], dtype=torch.float64)
        planner._scenario = types.SimpleNamespace(_initial_lidar_token=None, log_name=log)
        planner.initialize(types.SimpleNamespace())
        for t in sorted(recs):
            r = recs[t]
            planner._scenario._initial_lidar_token = t
            ego = B.make_ego(r)
            img = planner._image_for(ego)
            if img is None:
                misses.append((t, f"no frames: {planner.frames.miss_reason}"))
                continue
            assert [float(x) for x in self.cmds[f"{log}/{t}"]] == [float(x) for x in r["cmd"]], f"{t}: job command != metadata command"
            planner.driving_command = r["cmd"]
            planner.goal_diag = None
            self.cap.pop("ctx", None)
            traj, score, k = planner.infer(ego, img)
            tap = self.cap["ctx"]                                             # MM: read BEFORE the trainer-route forward, whose scene_proj call re-fires the hook
            ctx_tr = self._trainer_ctx(log, img, device)                      # the heads' input: the TRAINER's function, not the tap
            p8 = np.stack([self.SEAM.to_navsim(planner.executed(traj, j).float().cpu().numpy()) for j in range(traj.shape[0])]).astype(np.float32)
            yield {"token": t, "ctx": ctx_tr, "ctx_tap": tap,"s_plan": score.float().cpu().numpy().astype(np.float32), "k_ship": int(k), "props8": p8}

    def finish_log(self, device):
        self.planner.model.to("cpu")
        self.planner.device = "cpu"
        self._trunk_to_cpu()


# ============================================================================================ CTRL-PLAN references
def _load_npz(p):
    if not os.path.isfile(p):
        raise Refused(f"reference {p} does not exist (a CTRL-PLAN reference is never skipped silently)")
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}


def load_refs(a):
    """-> (ref_props, ref_trk) dicts for vdt_dump.ctrl_plan, or (None, None).  --ref-hc40-dump builds both from one B6 dump (hc40_heads_dump.py's mapping)."""
    if a.ref_hc40_dump:
        z = _load_npz(a.ref_hc40_dump)
        ref = {"token": z["token"], "logits": z["s_plan"], "pick": z["k_ship"], "proposals": z["props8"], "s_plan": z["s_plan"], "k_ship": z["k_ship"]}
        return ref, ref
    return (_load_npz(a.ref_props) if a.ref_props else None), (_load_npz(a.ref_trk) if a.ref_trk else None)


# ============================================================================================ the dump loop
def _runmeta_check(out_dir, runmeta):
    p = Path(out_dir) / "RUNMETA.json"
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))
        if old != runmeta:
            raise Refused(f"{p} exists with different heads / C1 / set (a resume must not mix runs): {old} vs {runmeta}")
    else:
        p.write_text(json.dumps(runmeta, indent=1, sort_keys=True), encoding="utf-8")


def dump_set(src, heads, infos, out_dir, *, device="cpu", use_lock=False, refs=(None, None), require_bit_identical=False, jobname="vagt-dump",
             limit_logs=0, token_filter=None, c1_sha256=None, ctrlctx_report=None):
    """-> rc.  heads {name: head}; infos {name: load_vagt_head info}."""
    VD = load_vdt()
    if require_bit_identical and refs[0] is None and refs[1] is None:
        raise Refused("--require-bit-identical with no CTRL-PLAN reference: nothing would be compared")
    for n, i in infos.items():
        if c1_sha256 and i["meta_ckpt_sha256"] != c1_sha256:
            raise Refused(f"head {n}: trained on trunk ckpt sha256 {i['meta_ckpt_sha256']} != the C1 being dumped {c1_sha256}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "failed"), exist_ok=True)
    amp_f, prec = make_amp(device)
    amp_use = amp_f if prec["applied"] else None
    if ctrlctx_report is not None or src.name != "fixture":
        check_ctrlctx_report(ctrlctx_report, infos, prec)
    _runmeta_check(out_dir, {"tool": TOOL, "set": src.name, "c1_sha256": c1_sha256, "precision": prec,
                             "head_input_route": getattr(src, "HEAD_INPUT_ROUTE", "fixture_trainer_ctx") + ("_bf16amp" if prec["applied"] else "_fp32"),
                             "heads": {n: {"file_sha256": i["file_sha256"], "state_sha256": i["state_sha256"]} for n, i in infos.items()}})
    src.setup(device)
    if hasattr(src, "amp"):
        src.amp = amp_use
    logs = src.logs()
    if token_filter is not None:
        logs = [(lg, [t for t in tk if t in token_filter], sp) for lg, tk, sp in logs]
        logs = [e for e in logs if e[1]]
    if limit_logs:
        logs = logs[:limit_logs]
    for log, toks, split in logs:
        outp = os.path.join(out_dir, f"{log}.npz")
        if os.path.exists(outp):
            print(f"skip {log} (exists)", flush=True)
            continue
        me = json.dumps({"job": jobname, "pid": os.getpid(), "host": socket.gethostname(), "acquired": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        if device != "cpu":
            VD.memgate(f"vagt {log}")
        if use_lock:
            VD.take_lock(me)
        print(f"{log}: {len(toks)} tokens ({time.strftime('%T')})", flush=True)
        rec = {k: [] for k in ("token", "s_plan", "k_ship", "props8")}
        hrec = {n: {} for n in heads}
        misses, t0, tap_shape = [], time.time(), None
        tapdiff = 0.0
        try:
            for h in heads.values():
                h.to(device)
            for r in src.records(log, toks, device, misses):
                ctx = r["ctx"]
                if ctx.dim() != 3 or ctx.shape[0] != 1 or ctx.shape[2] != S_DIM or ctx.shape[1] < src.min_tokens:
                    raise RuntimeError(f"{r['token']}: the tap is not visual_ctx [1, P>={src.min_tokens}, {S_DIM}]: {tuple(ctx.shape)}")
                tap_shape = list(ctx.shape)
                if r.get("ctx_tap") is not None:                    # DIAGNOSTIC only: decides nothing
                    tapdiff = max(tapdiff, float((r["ctx_tap"].detach().float().cpu() - ctx.detach().float().cpu()).abs().max()))
                if tuple(r["s_plan"].shape) != (N_PROP, N_HEAD) or tuple(r["props8"].shape) != (N_PROP, 8, 3):
                    raise RuntimeError(f"{r['token']}: unexpected plan shapes {r['s_plan'].shape} {r['props8'].shape}")
                fields = run_heads(heads, ctx, amp_use)
                bad = [n for n, f in fields.items() if not all(np.isfinite(v).all() for v in f.values())]
                if bad or not np.isfinite(r["props8"]).all():
                    misses.append((r["token"], f"non-finite output (heads {bad})"))
                    continue
                rec["token"].append(r["token"])
                rec["s_plan"].append(r["s_plan"])
                rec["k_ship"].append(int(r["k_ship"]))
                rec["props8"].append(r["props8"])
                for n, f in fields.items():
                    for k, v in f.items():
                        hrec[n].setdefault(k, []).append(v)
                if len(rec["token"]) % 25 == 0:
                    print(f"  {log}: {len(rec['token'])}/{len(toks)} {time.time() - t0:.0f} s", flush=True)
        except Exception as e:                                     # noqa: BLE001 -- loud, the runner stops on rc
            if isinstance(e, SystemExit):
                raise
            print(f"FAIL {log}: {type(e).__name__}: {e}", flush=True)
            return 1
        finally:
            src.finish_log(device)
            for h in heads.values():
                h.to("cpu")
            if device == "cuda":
                import torch
                torch.cuda.empty_cache()
            if use_lock:
                VD.release(me)
        if misses or len(rec["token"]) != len(toks):
            print(f"FAIL {log}: {len(rec['token'])}/{len(toks)} records, misses {misses[:3]} (a dump must be complete)", flush=True)
            return 1
        cp = VD.ctrl_plan(rec["token"], np.stack(rec["s_plan"]), np.array(rec["k_ship"], np.int64), np.stack(rec["props8"]), refs[0], refs[1])
        arrs = {"token": np.array(rec["token"]), "s_plan": np.stack(rec["s_plan"]), "k_ship": np.array(rec["k_ship"], np.int64), "props8": np.stack(rec["props8"]), "log": np.array(log),
                "meta": np.array(json.dumps({**src.meta(), "tool": TOOL, "log": log, "split": split, "tap_shape": tap_shape, "device": device,
                                             "heads": {n: {"file_sha256": i["file_sha256"], "state_sha256": i["state_sha256"], "cfg": i["cfg"]} for n, i in infos.items()}}, sort_keys=True))}
        for n in heads:
            for k, v in hrec[n].items():
                arrs[f"{n}__{k}"] = np.stack(v)
        failed = require_bit_identical and not cp["pass_bit_identical"]
        VD.save_npz_det(os.path.join(out_dir, "failed", f"{log}.npz") if failed else outp, **arrs)
        json.dump({"log": log, "asked": len(toks), "records": len(rec["token"]), "seconds": round(time.time() - t0, 1), "ctrl_plan": cp, "ctx_tap_vs_trainer_max_abs_diff_DIAGNOSTIC": tapdiff,
                   "calib_source": getattr(src, "calib_sources", {}).get(log)},
                  open(os.path.join(out_dir, f"{log}.report.json"), "w"), indent=0)
        print(f"ZZVAGTDUMP {log} records {len(rec['token'])}/{len(toks)} ctrl_plan_bit_identical={cp['pass_bit_identical']} {time.time() - t0:.0f} s", flush=True)
        if failed:
            print(f"CTRL-PLAN FAIL on {log}: {json.dumps(cp)}", flush=True)
            return 4
    print("ZZVAGTDUMP_DONE", flush=True)
    return 0


# ============================================================================================ CTRL-CTX (tolerances pre-registered in the module docstring)
CTX_REL_BF16, FIELD_REL_BF16 = 2.0 ** -7, 2.0 ** -5
CTRLCTX_N = 8


def ctrl_ctx(heads, pairs, trainer_ctx, tap_ctx, device, amp_use=None):
    """pairs [(log, token)]; trainer_ctx / tap_ctx (log, token) -> ctx [1,P,256].  -> report dict (`pass`).  cpu: exact equality; cuda: the pre-registered bf16 bounds."""
    exact = not str(device).startswith("cuda")
    worst = {"ctx": 0.0, **{f: 0.0 for f in HEAD_FIELDS}}
    ok, rows = True, []
    for log, t in pairs:
        a, b = trainer_ctx(log, t), tap_ctx(log, t)
        row = {"token": t, "shape_equal": tuple(a.shape) == tuple(b.shape)}
        if not row["shape_equal"]:
            ok = False
            rows.append(row)
            continue
        dc = float((a.float() - b.float()).abs().max())
        worst["ctx"] = max(worst["ctx"], dc)
        okt = dc == 0.0 if exact else dc <= CTX_REL_BF16 * float(a.float().abs().max())
        fa, fb = run_heads(heads, a, amp_use), run_heads(heads, b, amp_use)
        for n in heads:
            for f in fa[n]:
                d = float(np.abs(fa[n][f].astype(np.float64) - fb[n][f].astype(np.float64)).max())
                worst[f] = max(worst[f], d)
                lim = 0.0 if exact else FIELD_REL_BF16 * (1.0 if f == "yaw_vec" else max(1.0, float(np.abs(fa[n][f]).max())))
                okt &= d <= lim
        row["pass"] = bool(okt)
        ok &= bool(okt)
        rows.append(row)
    return {"pass": bool(ok), "mode": "exact" if exact else "bf16", "n_tokens": len(pairs), "max_abs_diff": worst, "device": str(device), "rows": rows,
            "tolerance": {"ctx_rel": None if exact else CTX_REL_BF16, "field_rel": None if exact else FIELD_REL_BF16}}


def check_ctrlctx_report(path, infos, prec):
    """a real dump REFUSES (rc 5) unless a PASSING CTRL-CTX report exists for exactly these heads, this precision and device."""
    if not path or not os.path.isfile(path):
        raise Refused(f"CTRL-CTX report {path} missing: run `ctrlctx` first (no full dump without it)", 5)
    r = json.load(open(path, encoding="utf-8"))
    if not r.get("pass"):
        raise Refused(f"CTRL-CTX FAILED ({path}): {json.dumps(r.get('max_abs_diff'))}", 5)
    if r.get("heads") != {n: i["state_sha256"] for n, i in infos.items()} or r.get("precision") != prec or r.get("n_tokens") != CTRLCTX_N:
        raise Refused(f"CTRL-CTX report {path} was made for other heads / precision / token count", 5)


HC40_LIST = ART + "/vagt/card/HC40_VAGT_TOKENS.txt"
HC40_LIST_SHA = "c952d509cd2d1644c85dcbc8ceebb46bacd8eeb588cd2ee749c85229a0b97d50"


def _ctrlctx_rank(k):
    return hashlib.sha256(f"{k[0]}/{k[1]}".encode()).hexdigest()


def ctrlctx_tokens_hc40(path=HC40_LIST, sha256=HC40_LIST_SHA, n=CTRLCTX_N):
    """CTRL-CTX tokens, HC40 set (2026-11-30): the n smallest sha256('<log>/<token>') over the card's HC40 VAGT token list (lines '<log> <token>'); the list's sha256 is checked first."""
    raw = open(path, "rb").read()
    got = hashlib.sha256(raw).hexdigest()
    if got != sha256:
        raise Refused(f"{path} sha256 {got} != {sha256}")
    keys = []
    for ln in raw.decode("utf-8").splitlines():
        if ln.strip():
            p = ln.split()
            if len(p) != 2:
                raise Refused(f"bad HC40 list line {ln!r}")
            keys.append((p[0], p[1]))
    if len(set(keys)) != len(keys) or len(keys) < n:
        raise Refused("HC40 list has duplicates or fewer than n keys")
    return sorted(keys, key=_ctrlctx_rank)[:n]


def ctrlctx_tokens(pool_logs, n=CTRLCTX_N):
    """the N fixed training-pool tokens: the N smallest sha256('<log>/<token>') over the trainer's StoreKeyIndex of the pool logs (trainer's key reader, nothing re-implemented)."""
    _boot()
    import vagt_train as VTR
    keys = VTR.StoreKeyIndex(pool_logs).keys
    return sorted(keys, key=lambda k: hashlib.sha256(f"{k[0]}/{k[1]}".encode()).hexdigest())[:n]


class RealTrainerCtx:
    """the trainer's data + forward path on real frames (vagt_train.run's setup, via its own helpers).  UNVERIFIED (needs C1, the frame tree)."""

    def __init__(self, a, device, amp_use):
        import contextlib
        import torch
        _, VT, _ = _boot()
        import vagt_train as VTR
        c = types.SimpleNamespace(ckpt=a.ckpt, ckpt_sha256=a.c1_sha256, backbone=a.backbone, frame_index=a.frame_index, frame_index_sha256=a.frame_index_sha256)
        tc = VTR._TrunkCfg(c)
        self.model, meta, _ = VT.load_trunk(tc, device, None)
        cams = tuple(self.model.cfg.cameras)
        fidx = VT.make_frame_index(tc, cams)
        self.fr = VT.FrameReader(a.frames, cams, self.model.cfg.img_h, self.model.cfg.img_w, fidx)
        self.calib = VT.CalibTable(a.calib, cams) if (meta.get("per_sample_calib") and a.calib) else None
        if meta.get("per_sample_calib") and self.calib is None:
            raise Refused("the checkpoint was trained per-sample-calibrated and --calib is not named")
        self.VT, self.device, self.amp = VT, device, amp_use or contextlib.nullcontext
        self.torch = torch

    def __call__(self, log, t):
        torch = self.torch
        img = torch.from_numpy(self.fr.load(log, t))[None].to(self.device)
        cal = torch.from_numpy(self.calib.get(log))[None].to(self.device) if self.calib is not None else None
        with torch.no_grad(), self.amp():
            return self.VT.visual_ctx(self.model, img, cal)


# ============================================================================================ assemble
def read_expect_tokens(path, sha256=None):
    if sha256:
        got = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if got != sha256:
            raise Refused(f"{path} sha256 {got} != {sha256}")
    if str(path).endswith(".npz"):
        return {str(t) for t in np.load(path, allow_pickle=True)["token"]}
    return {ln.split()[-1] for ln in open(path, encoding="utf-8") if ln.strip()}


def assemble(dump_dir, set_name, out_dir, expect_tokens=None, verify_loader=True):
    """per-log shards -> `<out_dir>/<set>__<head>.npz` per head (rows sorted by token).  The token set must equal `expect_tokens` (a set) when given; the READ DRIVER's loader
    (vagt_check_run.HeadDump) must open every file and produce agents for the first row."""
    VD = load_vdt()
    rm = json.loads((Path(dump_dir) / "RUNMETA.json").read_text(encoding="utf-8"))
    shards = sorted(f for f in os.listdir(dump_dir) if f.endswith(".npz"))
    if not shards:
        raise Refused(f"no per-log dumps in {dump_dir}")
    z = [np.load(os.path.join(dump_dir, f), allow_pickle=False) for f in shards]
    toks = [str(t) for s in z for t in s["token"]]
    if len(set(toks)) != len(toks):
        raise Refused("duplicate tokens across the per-log dumps")
    if expect_tokens is not None and set(toks) != set(expect_tokens):
        miss, extra = set(expect_tokens) - set(toks), set(toks) - set(expect_tokens)
        raise Refused(f"token set differs from the expected list: {len(miss)} missing (e.g. {sorted(miss)[:2]}), {len(extra)} extra (e.g. {sorted(extra)[:2]})")
    order = np.argsort(np.array(toks))
    logs = np.concatenate([np.full(len(s["token"]), str(s["log"])) for s in z])
    shared = {k: np.concatenate([s[k] for s in z])[order] for k in ("s_plan", "k_ship", "props8")}
    shared["token"], shared["log"] = np.array(toks)[order], logs[order]
    outs = {}
    os.makedirs(out_dir, exist_ok=True)
    for h in rm["heads"]:
        arrs = dict(shared)
        for f in HEAD_FIELDS:
            if f"{h}__{f}" in z[0].files:
                arrs[f] = np.concatenate([s[f"{h}__{f}"] for s in z])[order]
        arrs["meta"] = np.array(json.dumps({"tool": TOOL, "set": set_name, "head": h, "runmeta": rm, "n": len(toks)}, sort_keys=True))
        p = os.path.join(out_dir, f"{set_name}__{h}.npz")
        VD.save_npz_det(p, **arrs)
        outs[h] = p
        if verify_loader:
            verify_loadable(p)
    return {"n_tokens": len(toks), "out": outs}


def verify_loadable(path):
    """the READ DRIVER's own loader: vagt_check_run.HeadDump opens the file and builds agents for the first token."""
    rd = os.environ.get("VAGT_READ_DIR", ART + "/vagt/read")
    if rd not in sys.path:
        sys.path.insert(0, rd)
    try:
        import vagt_check_run as V
    except Exception as e:                                          # noqa: BLE001
        raise Refused(f"cannot import the read driver from {rd}: {type(e).__name__}: {e}")
    d = V.HeadDump(path)
    d.agents(d.tokens[0], 0.5)
    for k in ("presence_logit", "cls_logits", "box", "yaw_vec", "vel", "s_plan", "props8", "k_ship"):
        if k not in d.z or len(d.z[k]) != len(d.tokens):
            raise Refused(f"{path}: field {k} missing or not one row per token")
    return len(d.tokens)


# ============================================================================================ expect (from the registered argv + done.json)
def make_expect(arm, train_dir, argv_dir=None):
    argv_dir = argv_dir or (ART + "/vagt/chain/argv")
    d = json.load(open(os.path.join(argv_dir, f"{arm}.json"), encoding="utf-8"))
    av = d["argv"]

    def flag(f):
        return av[av.index(f) + 1]
    done = json.load(open(os.path.join(train_dir, "done.json"), encoding="utf-8"))
    if done.get("trunk_unchanged") is not True:
        raise Refused(f"{train_dir}/done.json does not say trunk_unchanged true")
    if done.get("synthetic_frames"):
        raise Refused(f"{train_dir}/done.json: the head was trained on SYNTHETIC frames")
    cfg = {"ctx_dim": int(flag("--vagt-ctx-dim")), "width": int(flag("--vagt-width")), "heads": int(flag("--vagt-heads")), "depth": int(flag("--vagt-depth")),
           "n_queries": int(flag("--vagt-queries")), "fut_steps": int(flag("--vagt-fut-steps")), "seed": int(flag("--vagt-seed"))}
    return {"file_sha256": done["vagt_head_sha256"], "cfg": cfg, "update": int(flag("--vagt-max-updates")),
            "meta": {"ckpt_sha256": flag("--vagt-ckpt-sha256"), "label_derange": int(flag("--vagt-label-derange")), "seed": int(flag("--vagt-seed"))}}


# ============================================================================================ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--set", required=True, choices=("navtest", "hc40", "fixture"))
    d.add_argument("--job")
    d.add_argument("--ckpt")
    d.add_argument("--c1-sha256", help="C1's sha256: the file (navtest source) and every head's meta.ckpt_sha256 must equal it")
    d.add_argument("--head", action="append", default=[], help="name=path/to/vagt_head.pt (1-3 times)")
    d.add_argument("--expect", action="append", default=[], help="name=path/to/expect.json (vagt_dump.py expect) -- required per head unless --no-expect")
    d.add_argument("--no-expect", action="store_true", help="fixture / debugging only: heads are checked by the round trip alone")
    d.add_argument("--out-dir", required=True)
    d.add_argument("--ref-props")
    d.add_argument("--ref-trk")
    d.add_argument("--ref-hc40-dump")
    d.add_argument("--require-bit-identical", action="store_true")
    d.add_argument("--no-lock", action="store_true")
    d.add_argument("--device", default="cuda")
    d.add_argument("--limit-logs", type=int, default=0)
    d.add_argument("--first-sorted", type=int, default=0, help="CTRL-DET: only the first N tokens of the sorted job token list")
    d.add_argument("--jobname", default="vagt-dump")
    d.add_argument("--fixture-spec")
    d.add_argument("--calib", help="calib_table json (VT.CalibTable): the head-input ctx is the trainer's visual_ctx with this calibration")
    d.add_argument("--ctrlctx-report", help="the PASSING report of `ctrlctx` for these heads (required for navtest / hc40)")
    c = sub.add_parser("ctrlctx", help="CTRL-CTX: the trainer's ctx path vs the dump's tap on N=8 fixed training-pool tokens, through every head")
    c.add_argument("--set", required=True, choices=("navtest", "hc40", "fixture"))
    c.add_argument("--ctx-job", help="job (route of --set) holding exactly the ctrlctx-tokens")
    c.add_argument("--tokens", help="ctrlctx-tokens output (lines `log token`)")
    c.add_argument("--head", action="append", default=[])
    c.add_argument("--expect", action="append", default=[])
    c.add_argument("--no-expect", action="store_true")
    c.add_argument("--ckpt")
    c.add_argument("--c1-sha256")
    c.add_argument("--backbone", default="vitl16")
    c.add_argument("--frames")
    c.add_argument("--frame-index")
    c.add_argument("--frame-index-sha256")
    c.add_argument("--calib")
    c.add_argument("--device", default="cuda")
    c.add_argument("--no-lock", action="store_true")
    c.add_argument("--out", required=True)
    c.add_argument("--fixture-spec")
    t = sub.add_parser("ctrlctx-tokens")
    t.add_argument("--set", default="hc40", choices=("hc40", "pool"), help="hc40 (default, 2026-11-30): the HC40 card list; pool: the original POOL50 rule")
    t.add_argument("--pool-logs")
    t.add_argument("--pool-sha256")
    t.add_argument("--hc40-list", default=HC40_LIST)
    t.add_argument("--hc40-sha256", default=HC40_LIST_SHA)
    t.add_argument("--out", required=True)
    s = sub.add_parser("assemble")
    s.add_argument("--dump-dir", required=True)
    s.add_argument("--set", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--expect-tokens", help="HC40_VAGT_TOKENS.txt style list or an npz with `token`")
    s.add_argument("--expect-tokens-sha256")
    e = sub.add_parser("expect")
    e.add_argument("--arm", required=True, choices=("s0", "s1", "shuf"))
    e.add_argument("--train-dir", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--argv-dir")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "expect":
            x = make_expect(a.arm, a.train_dir, a.argv_dir)
            Path(a.out).write_text(json.dumps(x, indent=1, sort_keys=True), encoding="utf-8")
            print(json.dumps(x))
            return 0
        if a.cmd == "ctrlctx-tokens":
            if a.set == "hc40":
                ks = ctrlctx_tokens_hc40(a.hc40_list, a.hc40_sha256)
            else:
                if not a.pool_logs or not a.pool_sha256:
                    raise Refused("--set pool needs --pool-logs and --pool-sha256")
                _, VT, _ = _boot()
                import vagt_labels as VL
                pool = sorted(set(VT.read_list(a.pool_logs, a.pool_sha256)) & set(VL.list_logs()))
                ks = ctrlctx_tokens(pool)
            Path(a.out).write_text("\n".join(f"{lg} {t}" for lg, t in ks) + "\n", encoding="utf-8")
            print(json.dumps(ks))
            return 0
        if a.cmd == "ctrlctx":
            return _cmd_ctrlctx(a)
        if a.cmd == "assemble":
            exp = read_expect_tokens(a.expect_tokens, a.expect_tokens_sha256) if a.expect_tokens else None
            print(json.dumps(assemble(a.dump_dir, a.set, a.out_dir, exp)))
            return 0
        return _cmd_dump(a)
    except Refused as r:
        return r.rc


def _load_heads(a):
    hspec = []
    for h in a.head:
        n, _, p = h.partition("=")
        if not n or not p or n in [x[0] for x in hspec]:
            raise Refused(f"bad/duplicate --head {h!r}")
        hspec.append((n, p))
    if not hspec:
        raise Refused("at least one --head name=path")
    exp = {}
    for x in a.expect:
        n, _, p = x.partition("=")
        exp[n] = json.load(open(p, encoding="utf-8"))
    if not a.no_expect and [n for n, _ in hspec if n not in exp]:
        raise Refused("no --expect for every head")
    heads, infos = {}, {}
    for n, p in hspec:
        heads[n], infos[n] = load_vagt_head(p, exp.get(n), "cpu")
    return heads, infos


def _cmd_ctrlctx(a) -> int:
    heads, infos = _load_heads(a)
    amp_f, prec = make_amp(a.device)
    amp_use = amp_f if prec["applied"] else None
    if a.set == "fixture":
        if os.environ.get("VAGT_DUMP_FIXTURE") != "1":
            raise Refused("--set fixture is test-only (VAGT_DUMP_FIXTURE=1)")
        src = FixtureSource(json.load(open(a.fixture_spec, encoding="utf-8")))
        src.setup(a.device)
        src.amp = amp_use
        pairs = [(lg, t) for lg, tk, _ in src.logs() for t in tk][:CTRLCTX_N]
        tr, tap = src.trainer_ctx, src.tap_ctx
        use_lock = False
    else:
        if not (a.ctx_job and a.tokens and a.ckpt and a.c1_sha256 and a.frames and a.frame_index and a.frame_index_sha256):
            raise Refused("real ctrlctx needs --ctx-job --tokens --ckpt --c1-sha256 --frames --frame-index --frame-index-sha256 (and --calib)")
        pairs = [tuple(ln.split()) for ln in open(a.tokens, encoding="utf-8") if ln.strip()]
        if len(pairs) != CTRLCTX_N:
            raise Refused(f"--tokens must list exactly {CTRLCTX_N} tokens")
        src = NavtestSource(a.ctx_job, a.ckpt, a.c1_sha256, "vagt-ctrlctx", a.calib) if a.set == "navtest" else Hc40Source(a.ctx_job, "vagt-ctrlctx", a.calib)
        jt = {t for _, tk, _ in src.logs() for t in tk}
        if jt != {t for _, t in pairs}:
            raise Refused("the --ctx-job tokens are not exactly the ctrlctx tokens")
        VD = load_vdt()
        use_lock = a.device != "cpu" and not a.no_lock
        me = json.dumps({"job": "vagt-ctrlctx", "pid": os.getpid(), "host": socket.gethostname(), "acquired": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        if a.device != "cpu":
            VD.memgate("vagt ctrlctx")
        if use_lock:
            VD.take_lock(me)
        try:
            tr = RealTrainerCtx(a, a.device, amp_use)
            for h in heads.values():   # MM 2026-12-02 ~22:05Z: mirror the dump (l.512), heads on the device under the trainer's autocast. Left on cpu (_load_heads),
                h.to(a.device)         # the cuda-autocast ctx reached cpu weights: "mat1 and mat2 must have the same dtype, BFloat16 and Float" (21:57:02Z).
            src.setup(a.device)
            src.amp = amp_use
            cache = {}
            for lg, tk, _ in src.logs():
                for r in src.records(lg, tk, a.device, []):
                    cache[r["token"]] = r["ctx"]
                src.finish_log(a.device)
            tap = lambda lg, t: cache[t]                                   # noqa: E731
            rep = ctrl_ctx(heads, pairs, tr, tap, a.device, amp_use)
        finally:
            if use_lock:
                VD.release(me)
        return _write_ctrlctx(a, rep, infos, prec)
    rep = ctrl_ctx(heads, pairs, tr, tap, a.device, amp_use)
    return _write_ctrlctx(a, rep, infos, prec)


def _write_ctrlctx(a, rep, infos, prec) -> int:
    rep.update({"heads": {n: i["state_sha256"] for n, i in infos.items()}, "precision": prec, "tool": TOOL, "tokens": [r["token"] for r in rep["rows"]]})
    Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True), encoding="utf-8")
    print(f"ZZCTRLCTX pass={rep['pass']} mode={rep['mode']} max_abs_diff={json.dumps(rep['max_abs_diff'])}", flush=True)
    return 0 if rep["pass"] else 5


def _cmd_dump(a) -> int:
    if not 1 <= len(a.head) <= 3:
        raise Refused("1 to 3 --head name=path")
    hspec = []
    for h in a.head:
        n, _, p = h.partition("=")
        if not n or not p or n in [x[0] for x in hspec]:
            raise Refused(f"bad/duplicate --head {h!r}")
        hspec.append((n, p))
    exp = {}
    for x in a.expect:
        n, _, p = x.partition("=")
        exp[n] = json.load(open(p, encoding="utf-8"))
    if not a.no_expect:
        miss = [n for n, _ in hspec if n not in exp]
        if miss:
            raise Refused(f"no --expect for head(s) {miss} (vagt_dump.py expect builds it from the registered argv + done.json)")
    if a.set == "fixture":
        if os.environ.get("VAGT_DUMP_FIXTURE") != "1":
            raise Refused("--set fixture is test-only (VAGT_DUMP_FIXTURE=1)")
        src = FixtureSource(json.load(open(a.fixture_spec, encoding="utf-8")))
    elif a.set == "navtest":
        if not (a.job and a.ckpt and a.c1_sha256):
            raise Refused("navtest needs --job --ckpt --c1-sha256")
        src = NavtestSource(a.job, a.ckpt, a.c1_sha256, a.jobname, a.calib)
    else:
        if not a.job:
            raise Refused("hc40 needs --job")
        src = Hc40Source(a.job, a.jobname, a.calib)
    refs = (None, None)
    if a.set == "navtest":
        a.ref_props = a.ref_props or NT_REF_PROPS
        a.ref_trk = a.ref_trk or NT_REF_TRK
    elif a.set == "hc40" and not (a.ref_props or a.ref_trk):
        a.ref_hc40_dump = a.ref_hc40_dump or HC40_REF
    refs = load_refs(a)
    heads, infos = {}, {}
    for n, p in hspec:
        heads[n], infos[n] = load_vagt_head(p, exp.get(n), "cpu")
        print(f"head {n}: file {infos[n]['file_sha256'][:12]} state {infos[n]['state_sha256'][:12]} round_trip_ok update {infos[n]['update']}", flush=True)
    tf = None
    if a.first_sorted:
        tf = set(sorted(t for _, tk, _ in src.logs() for t in tk)[: a.first_sorted])
    return dump_set(src, heads, infos, a.out_dir, device=a.device, use_lock=(a.device != "cpu" and not a.no_lock), refs=refs, require_bit_identical=a.require_bit_identical,
                    jobname=a.jobname, limit_logs=a.limit_logs, token_filter=tf, c1_sha256=a.c1_sha256, ctrlctx_report=a.ctrlctx_report)


if __name__ == "__main__":
    sys.exit(main())
