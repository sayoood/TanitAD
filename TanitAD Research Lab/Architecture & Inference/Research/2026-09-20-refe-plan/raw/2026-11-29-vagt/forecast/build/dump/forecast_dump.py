#!/usr/bin/env python3
"""forecast_dump.py -- B-F4 of PREREG_VAGT_FORECAST.md (sec 4 arms, sec 6 controls, sec 13 B-F4) and ERRATUM_1_FORECAST.md.

Dumps the HF heads' agents (3 frames: t0, t0 - 0.5 s, t0 - 1.0 s through C1's frozen trunk, plus the measured ego motion) on HC40 and navtest in the PARENT dump's per-token format
(`vagt/dump/vagt_dump.py`: token | presence_logit [N,Q] | cls_logits | box | yaw_vec | vel | fut | s_plan | props8 | k_ship | log), so `vagt_check_run.HeadDump` and the D7 reader read it unchanged.
Extra arrays are ADDITIVE (the readers ignore them): fallback [N] int8, ego_true [N,3,3], slot_ctx_mean_abs [N,3], and per head `<name>__ego_used`.

MODES (`--head NAME=PATH@MODE`; one C1 pass serves every named head, the heads need not share a mode)
  true    HF head on the true three slots, true ego motion                                   (VA-F, VA-F-r)
  repeat  slots 1 and 2 carry t0's ctx tensor bit for bit, ego poses are the TRUE ones       (VA-F-REP; CTRL-REP-ID)
  shist   history ctx AND ego poses of slots 1, 2 come from the PARTNER token of a fixed Sattolo derangement of the ready tokens, seed 20261201 (VA-F-SHIST, CTRL-HIST-SHUF; HC40 only)
  slot0|slot1|slot2   a SINGLE-FRAME (hist_frames=0) head, e.g. HA-s0, on that slot alone      (the three single-frame dumps VA-TRK3 reads, trk3.py)
MISSING HISTORY (card sec 4, erratum 1): a token that is not READY (HC40: not in HC40_F_READY.txt, 2,247 tokens; navtest: a missing history frame, 12) takes HA-s0's agents FROM THE PARENT
VAGT DUMP FILE, by token, marked fallback=1.  Never a repeated or substituted frame, never a forward of HF.  `assemble` counts them and refuses a token the parent file lacks.
  The reader applies ONE tau per arm; the fallback rows must act at tau*_0 while the HF rows act at tau*_F.  `finalize` shifts the fallback rows' presence logit by logit(tau_F) - logit(tau_0)
  (exactly the same agent set), after the taus exist.  Until then the assembled file's fallback rows are HA-s0's raw logits.
CTRL-DET: `--first-sorted N` re-dumps the first N sorted READY tokens; `det-compare` requires every head field AND the per-slot ctx digest to agree <= 1e-5 (all three slots).
CTRL-CTX: the parent's PASSING report (head-independent evidence about the t0 tap; its heads are the VAGT heads, so only precision / n_tokens / pass are compared).
The history slots' ctx is the TRAINER's path (vdt_train.visual_ctx under the trainer's autocast, the planner's own model and per-log rig), as the heads were trained.
UNVERIFIED (cannot run here): RealHistCtx on real frames / the C1 model, the real sources' interplay with `records()` and the GPU lock; the fixtures exercise every other line.
Exit codes: 0 done, 2 refused, 3 C1 sha, 4 CTRL-PLAN not bit-identical, 1 other.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ART = "E:/Projects/TanitAD-artifacts"
for _p in (str(HERE), ART + "/vagt/forecast/build", ART + "/vagt/dump"):     # forecast_head first (it puts vagt/build on the path); NOTHING is written into the parents
    if _p not in sys.path:
        sys.path.append(_p)

import numpy as np  # noqa: E402

import forecast_head as FH  # noqa: E402
import hist_frames as HF  # noqa: E402
import vagt_dump as D  # noqa: E402

TOOL = "forecast_dump/1"
SEED_SHIST = 20261201
MODES_HF = ("true", "repeat", "shist")
MODES_SLOT = ("slot0", "slot1", "slot2")
HC40_READY = ART + "/vagt/forecast/build/HC40_F_READY.txt"
HC40_READY_SHA = "90cd479bf28811cb5264ff592d71cf1c5f56758f4c9b48a8ed29b43195d29ddf"
HC40_CARD_LIST, HC40_CARD_SHA = D.HC40_LIST, D.HC40_LIST_SHA
DET_TOL = 1e-5
Refused = D.Refused


# ============================================================================================ the shuffled-history map (Sattolo derangement)
def sattolo_perm(n: int, seed: int) -> list:
    """Sattolo's algorithm on a PCG64 stream (numpy Generator: a stable stream): ONE n-cycle, so no fixed point for n >= 2; a bijection; a pure function of (n, seed)."""
    if n < 2:
        raise Refused(f"a derangement needs n >= 2 (got {n})")
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    p = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(rng.integers(0, i))                      # 0 <= j < i  (j == i would allow a fixed point; that is what separates Sattolo from Fisher-Yates)
        p[i], p[j] = p[j], p[i]
    return p


def check_derangement(keys: list, partner: dict) -> dict:
    """no fixed point, a bijection on `keys`, and (Sattolo) one single cycle.  Returns {"ok", "problems"}."""
    pr, ks = [], set(keys)
    if set(partner) != ks:
        pr.append("partner map keys differ from the ready tokens")
    if set(partner.values()) != ks or len(set(partner.values())) != len(partner):
        pr.append("partner map is not a bijection on the ready tokens")
    fixed = [k for k in keys if partner.get(k) == k]
    if fixed:
        pr.append(f"{len(fixed)} fixed point(s), e.g. {fixed[0]}")
    if not pr:
        seen, k, n = set(), keys[0], 0
        while k not in seen:
            seen.add(k)
            k = partner[k]
            n += 1
        if n != len(keys):
            pr.append(f"not one cycle: the orbit of {keys[0]} has {n} of {len(keys)} elements")
    return {"ok": not pr, "problems": pr}


def read_ready_list(path, sha256=None) -> list:
    raw = open(path, "rb").read()
    if sha256 and hashlib.sha256(raw).hexdigest() != sha256:
        raise Refused(f"{path} sha256 {hashlib.sha256(raw).hexdigest()} != {sha256}")
    keys = []
    for ln in raw.decode("utf-8").splitlines():
        if ln.strip():
            p = ln.split()
            if len(p) != 2:
                raise Refused(f"bad ready-list line {ln!r}")
            keys.append((p[0], p[1]))
    if len(set(keys)) != len(keys):
        raise Refused(f"{path}: duplicate keys")
    return keys


def shist_partner_map(ready_keys: list, seed: int = SEED_SHIST) -> dict:
    """{(log, token): (partner log, partner token)} over the SORTED ready keys (sorted by 'log token'); a derangement by construction, re-verified."""
    ks = sorted(ready_keys, key=lambda k: f"{k[0]} {k[1]}")
    p = sattolo_perm(len(ks), seed)
    m = {ks[i]: ks[p[i]] for i in range(len(ks))}
    rep = check_derangement(ks, m)
    if not rep["ok"]:
        raise Refused("partner map is not a derangement: " + "; ".join(rep["problems"]))
    return m


def partner_map_text(m: dict) -> str:
    return "".join(f"{a[0]} {a[1]} {b[0]} {b[1]}\n" for a, b in sorted(m.items(), key=lambda kv: f"{kv[0][0]} {kv[0][1]}"))


def read_partner_map(path, sha256=None) -> dict:
    raw = open(path, "rb").read()
    if sha256 and hashlib.sha256(raw).hexdigest() != sha256:
        raise Refused(f"{path} sha256 {hashlib.sha256(raw).hexdigest()} != {sha256}")
    m = {}
    for ln in raw.decode("utf-8").splitlines():
        if ln.strip():
            a, b, c, d = ln.split()
            m[(a, b)] = (c, d)
    return m


# ============================================================================================ the head (HF or single-frame), built by the B-F2 code
def load_forecast_head(path, expect=None, device="cpu"):
    """-> (head eval/no-grad, info).  Mirrors D.load_vagt_head (same refusals) but builds by forecast_head.build_forecast_head: a parent VagtConfig dict builds hist_frames=0 = the parent head bit for bit."""
    import torch
    AH, VT, _ = D._boot()
    expect = expect or {}
    fsha = VT.sha256_file(path)
    if expect.get("file_sha256") and fsha != expect["file_sha256"]:
        raise Refused(f"{path}: file sha256 {fsha} != the trainer's recorded {expect['file_sha256']}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or ck.get("format") != D.FORMAT or not isinstance(ck.get("head"), dict) or not isinstance(ck.get("meta"), dict):
        raise Refused(f"{path}: not a {D.FORMAT} checkpoint")
    meta = ck["meta"]
    try:
        cfg = FH.ForecastConfig(**meta["head_config"])
    except (KeyError, TypeError, ValueError) as e:
        raise Refused(f"{path}: meta.head_config does not build a ForecastConfig: {type(e).__name__}: {e}")
    for k, v in (expect.get("cfg") or {}).items():
        if getattr(cfg, k, "<absent>") != v:
            raise Refused(f"{path}: head config {k} = {getattr(cfg, k, '<absent>')!r} != expected {v!r}")
    for k, v in (expect.get("meta") or {}).items():
        if meta.get(k, "<absent>") != v:
            raise Refused(f"{path}: meta.{k} = {meta.get(k, '<absent>')!r} != expected {v!r}")
    if expect.get("update") is not None and ck.get("update") != expect["update"]:
        raise Refused(f"{path}: saved update {ck.get('update')} != expected {expect['update']}")
    sd = ck["head"]
    saved_sha = VT.state_sha256(D._sd_shim(sd))
    if expect.get("state_sha256") and saved_sha != expect["state_sha256"]:
        raise Refused(f"{path}: saved head state sha256 {saved_sha} != expected {expect['state_sha256']}")
    head = FH.build_forecast_head(cfg)
    try:
        head.load_state_dict(sd, strict=True)
    except RuntimeError as e:
        raise Refused(f"{path}: the saved head does not load strict into the head built from its own meta: {str(e)[:300]}")
    built_sha = VT.state_sha256(head)
    if built_sha != saved_sha:
        raise Refused(f"{path}: ROUND TRIP FAILED: built head state sha256 {built_sha} != saved {saved_sha}")
    facts = head.built_facts()
    if facts["fut_steps"] != cfg.fut_steps or facts["n_queries"] != cfg.n_queries or facts["hist_frames"] != cfg.hist_frames:
        raise Refused(f"{path}: built facts {facts} disagree with the config {cfg}")
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    info = {"file_sha256": fsha, "state_sha256": saved_sha, "round_trip_ok": True, "cfg": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__}, "update": ck.get("update"),
            "meta_ckpt_sha256": meta.get("ckpt_sha256"), "label_derange": meta.get("label_derange"), "seed": meta.get("seed"), "n_params": facts["n_params"],
            "n_hist_params": facts["n_hist_params"], "hist_mode_meta": meta.get("hist_mode"), "expect_hist_mode": expect.get("hist_mode")}
    return head.to(device), info


def check_mode(name, mode, info):
    """the head's shape must fit the mode, and the recorded training mode must fit the requested one (HF-REP is `repeat`; HF-s0/s1 are `true`; shist re-uses a `true` head)."""
    cfg = info["cfg"]
    if mode in MODES_HF:
        if cfg["hist_frames"] != 3 or cfg["hist_ego"] != 1:
            raise Refused(f"head {name}: mode {mode} needs hist_frames=3 and hist_ego=1 (got {cfg['hist_frames']}, {cfg['hist_ego']})")
        trained = info.get("expect_hist_mode") or info.get("hist_mode_meta")
        if trained is not None and trained != ("repeat" if mode == "repeat" else "true"):
            raise Refused(f"head {name}: trained in hist mode {trained!r}, asked to dump in mode {mode!r}")
    elif mode in MODES_SLOT:
        if cfg["hist_frames"] != 0:
            raise Refused(f"head {name}: mode {mode} is for a single-frame head (hist_frames=0), got {cfg['hist_frames']}")
    else:
        raise Refused(f"head {name}: unknown mode {mode!r}")


def parse_head_arg(s):
    n, _, rest = s.partition("=")
    p, _, mode = rest.rpartition("@")
    if not n or not p or not mode:
        raise Refused(f"bad --head {s!r} (NAME=PATH@MODE)")
    return n, p, mode


# ============================================================================================ per-record inputs of each mode
def mode_inputs(mode, t0ctx, own, hist, partner=None, cache=None):
    """-> (ctx for the head forward, ego [1,3,3] or None).  ctx slots are float32 [1,P,D] stacked to [1,3,P,D] for the HF modes."""
    import torch
    cache = cache if cache is not None else {}

    def slot(rec, s):
        k = (rec.log, rec.token, s)
        if k not in cache:
            cache[k] = hist.slot_ctx(rec, s).detach().float()
        return cache[k]
    t0 = t0ctx.detach().float()
    if mode in MODES_SLOT:
        s = int(mode[-1])
        return (t0 if s == 0 else slot(own, s)), None
    if mode == "true":
        return torch.stack([t0, slot(own, 1), slot(own, 2)], 1), torch.from_numpy(own.ego_array())[None]
    if mode == "repeat":                                                    # CTRL-REP-ID: clones of the t0 tensor, the TRUE ego poses
        return torch.stack([t0, t0.clone(), t0.clone()], 1), torch.from_numpy(own.ego_array())[None]
    if mode == "shist":
        if partner is None:
            raise Refused("shist needs the partner record")
        ego = np.stack([own.ego_array()[0], partner.ego_array()[1], partner.ego_array()[2]]).astype(np.float32)
        return torch.stack([t0, slot(partner, 1), slot(partner, 2)], 1), torch.from_numpy(ego)[None]
    raise Refused(f"unknown mode {mode!r}")


def run_forecast_heads(heads, modes, t0ctx, own, hist, partner, amp=None):
    """-> ({name: {field: float32 ndarray}}, {name: ego_used [3,3]}, cache).  Detached, no_grad; under `amp` (the trainer's autocast) the ctx is passed as stacked (float32 upcast of bf16 is exact)."""
    import torch
    out, egos, cache = {}, {}, {}
    with torch.no_grad():
        for n, h in heads.items():
            p0 = next(h.parameters())
            ctx, ego = mode_inputs(modes[n], t0ctx, own, hist, partner if modes[n] == "shist" else None, cache)
            ctx = ctx.to(device=p0.device)
            ego = None if ego is None else ego.to(device=p0.device)
            if amp is not None:
                with amp():
                    o = h(ctx, ego)
            else:
                o = h(ctx.to(p0.dtype), None if ego is None else ego.to(p0.dtype))
            out[n] = {k: v[0].float().cpu().numpy().astype(np.float32) for k, v in o.items()}
            egos[n] = np.zeros((3, 3), np.float32) if ego is None else ego[0].float().cpu().numpy()
    return out, egos, cache


# ============================================================================================ history providers
class FixtureHistIndex:
    """TEST ONLY: synthetic records.  slot keys `<token>~1`, `<token>~2`; the ego of a slot is a hash of (token, slot).  spec["missing"]: tokens with no history."""
    population = "fixture"

    def __init__(self, spec):
        self.missing = set(spec.get("missing", []))

    @staticmethod
    def _ego(token):
        g = np.random.default_rng(int.from_bytes(hashlib.sha256(f"ego/{token}".encode()).digest()[:8], "little"))
        e = g.standard_normal((3, 3)) * np.array([2.0, 0.3, 0.05])
        e[0] = 0.0
        return tuple(tuple(float(x) for x in r) for r in e)

    def resolve(self, log, token, mode="true"):
        keys = (token, f"{token}~1", f"{token}~2")
        slots = [HF.FrameSlot(s, log, keys[s], None, None, None) for s in range(3)]
        if token in self.missing:
            return HF.HistRecord(log, token, "train", (slots[0], HF.Missing(1, "fixture"), HF.Missing(2, "fixture")), None, "n/a")
        if mode == "repeat":
            slots = [slots[0], HF.FrameSlot(1, log, keys[0], None, None, None), HF.FrameSlot(2, log, keys[0], None, None, None)]
        return HF.HistRecord(log, token, "train", tuple(slots), self._ego(token), "fixture")


class FixtureHistCtx:
    def __init__(self, src):
        self.src = src

    def slot_ctx(self, rec, s):
        sl = rec.slots[s]
        return self.src.tap_ctx(sl.log, sl.key)


class RealHistCtx:
    """history-slot ctx on real frames: `VT.visual_ctx(planner.model, img, calib)` under the trainer's no_grad + autocast (the path the heads trained on), the planner's own C1 model, the slot's
    OWN log rig.  kind "train" (HC40 / pool: frame index + FrameReader) or "navtest" (4 zip members per slot, decoded like REFePlanner._image_for).  UNVERIFIED: needs the GPU box."""

    def __init__(self, src, kind, frames=None, frame_index=None, frame_index_sha256=None, device="cuda", amp=None):
        import contextlib
        import types as _t
        _, VT, _ = D._boot()
        self.src, self.kind, self.VT, self.device = src, kind, VT, device
        self.amp = amp or contextlib.nullcontext
        self.fr = None
        if kind == "train":
            planner = src.planner
            cams = tuple(planner.model.cfg.cameras)
            cfg = _t.SimpleNamespace(db_root="", frame_index=frame_index, frame_index_sha256=frame_index_sha256)
            self.fr = VT.FrameReader(frames, cams, planner.model.cfg.img_h, planner.model.cfg.img_w, VT.make_frame_index(cfg, cams))

    def _decode_navtest(self, refs):
        import zipfile

        import cv2
        planner = self.src.planner
        fr = []
        for _, zp, base in refs:
            with zipfile.ZipFile(zp) as z:
                names = {os.path.basename(n): n for n in z.namelist()}
                im = cv2.imdecode(np.frombuffer(z.read(names[base]), dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                raise RuntimeError(f"undecodable frame {zp}::{base}")
            im = cv2.resize(im, (planner.cfg.img_w, planner.cfg.img_h))[:, :, ::-1]
            fr.append(np.ascontiguousarray(im.astype(np.float32).transpose(2, 0, 1)) / 255.0)
        return np.stack(fr, 0)

    def _calib(self, log):
        import torch
        planner = self.src.planner
        if not planner.per_sample_calib:
            return None
        if log not in planner._calib_cache:
            if hasattr(self.src, "cal"):                                   # HC40 metadata route (Hc40Source)
                planner._calib_cache[log] = torch.tensor([self.src.B.vectors_of(self.src.cal, log)], dtype=torch.float64)
            else:
                planner._calib_for(log)
        return planner._calib_cache[log].to(self.device)

    def slot_ctx(self, rec, s):
        import torch
        sl = rec.slots[s]
        img = self.fr.load(sl.log, sl.key) if self.kind == "train" else self._decode_navtest(sl.refs)
        with torch.no_grad(), self.amp():
            # MM 2026-12-02 ~23:08Z: the TRAINER-LOADED trunk (forecast_train.py:455 VT.load_trunk), not the planner's instance: identical weights, yet on cuda
            # bf16 the planner instance differs by up to 0.0156 (vagt/dump/diag/ctx_diag_cuda.json).  Same instance as the current-frame ctx (vagt_dump._trainer_model).
            return self.VT.visual_ctx(self.src._trainer_model(self.device), torch.from_numpy(img)[None].to(self.device), self._calib(sl.log))


# ============================================================================================ the dump loop
def _ctrlctx_ok(path, prec):
    """the parent's PASSING CTRL-CTX report (head-independent evidence about the t0 tap): pass, same precision, 8 tokens."""
    if not path or not os.path.isfile(path):
        raise Refused(f"CTRL-CTX report {path} missing: the parent's run_vagt_dump.sh writes it (no forecast dump without it)", 5)
    r = json.load(open(path, encoding="utf-8"))
    if not r.get("pass") or r.get("precision") != prec or r.get("n_tokens") != D.CTRLCTX_N:
        raise Refused(f"CTRL-CTX report {path}: pass={r.get('pass')} precision/n_tokens do not match this dump", 5)


def partition(hist, set_name, logs, ready_set=None):
    """-> ({log: [ready tokens]}, {log: [fallback tokens]}, {(log,token): HistRecord true-mode for ready}).  HC40: ready == `ready_set` exactly (a listed token that the loader calls MISSING is refused);
    navtest: ready iff the loader says READY."""
    ready, miss, recs = {}, {}, {}
    for log, toks, _ in logs:
        for t in toks:
            inlist = ready_set is None or (log, t) in ready_set
            rec = hist.resolve(log, t, "true") if inlist else None
            if rec is not None and rec.status != "READY":
                if ready_set is not None:
                    raise Refused(f"{log}/{t} is in the ready list but the history loader says MISSING: {rec.slots}")
                rec = None
            if rec is None:
                miss.setdefault(log, []).append(t)
            else:
                ctrl_frame_record(rec)
                ready.setdefault(log, []).append(t)
                recs[(log, t)] = rec
    return ready, miss, recs


# MM 2026-12-02 ~19:40Z: CTRL-FRAME (card sec 6) per run, on exactly the READY records this dump feeds the heads. Before this, it ran only
# offline (NAVTEST_SWEEP.json on navtest; ERRATUM_1's HC40 list), never on the dumped records (build agent's HANDOFF, named blocker for ADOPT).
# Every READY record must pass HF.check_frame_record at the card's 60 ms bound, and its deliberate regression (slots -0.5 s <-> -1.0 s swapped)
# must FAIL wherever the record carries anything the check can catch it by (timestamps / targets / pickle-order positions); a FAIL refuses the dump.
CTRL_FRAME = {"n_checked": 0, "n_swap_caught": 0, "n_swap_uncatchable": 0, "tol_us": HF.TOL_US}


def ctrl_frame_record(rec):
    c = HF.check_frame_record(rec, tol_us=HF.TOL_US)
    if not c["ok"]:
        raise Refused(f"CTRL-FRAME FAIL {rec.log}/{rec.token}: {c['problems']}")
    CTRL_FRAME["n_checked"] += 1
    catchable = any(sl.target_us is not None or sl.ts_us is not None or sl.seq_pos is not None for sl in rec.slots)
    if not catchable:
        CTRL_FRAME["n_swap_uncatchable"] += 1
        return
    if HF.check_frame_record(HF.swap_history_slots(rec), tol_us=HF.TOL_US)["ok"]:
        raise Refused(f"CTRL-FRAME regression NOT caught on {rec.log}/{rec.token}: swapped history slots pass the check")
    CTRL_FRAME["n_swap_caught"] += 1


def dump_forecast(src, hist, heads, infos, modes, out_dir, *, set_name, ready_set=None, partner=None, device="cpu", use_lock=False, refs=(None, None), require_bit_identical=False,
                  jobname="forecast-dump", limit_logs=0, first_sorted=0, c1_sha256=None, ctrlctx_report=None, hist_ctx_factory=None, extra_runmeta=None):
    VD = D.load_vdt()
    if require_bit_identical and refs[0] is None and refs[1] is None:
        raise Refused("--require-bit-identical with no CTRL-PLAN reference: nothing would be compared")
    for n, i in infos.items():
        check_mode(n, modes[n], i)
        if c1_sha256 and i["meta_ckpt_sha256"] != c1_sha256:
            raise Refused(f"head {n}: trained on trunk ckpt sha256 {i['meta_ckpt_sha256']} != the C1 being dumped {c1_sha256}")
    if "shist" in modes.values() and partner is None:
        raise Refused("a shist head needs --partner-map")
    os.makedirs(os.path.join(out_dir, "failed"), exist_ok=True)
    amp_f, prec = D.make_amp(device)
    amp_use = amp_f if prec["applied"] else None
    if src.name != "fixture":
        _ctrlctx_ok(ctrlctx_report, prec)
    D._runmeta_check(out_dir, {"tool": TOOL, "set": set_name, "c1_sha256": c1_sha256, "precision": prec, **(extra_runmeta or {}),
                               "heads": {n: {"file_sha256": i["file_sha256"], "state_sha256": i["state_sha256"], "mode": modes[n]} for n, i in infos.items()}})
    src.setup(device)
    if hasattr(src, "amp"):
        src.amp = amp_use
    if hist_ctx_factory is None:
        raise Refused("no history-ctx provider")
    hctx = hist_ctx_factory(src, amp_use)
    logs = src.logs()
    ready, miss, recs = partition(hist, set_name, logs, ready_set)
    cf = {**CTRL_FRAME, "set": set_name, "population": getattr(hist, "population", "?"), "n_ready": sum(len(v) for v in ready.values()), "pass": True}
    json.dump(cf, open(os.path.join(out_dir, f"ctrl_frame_{set_name}.json"), "w"), indent=0)
    print(f"ZZCTRLFRAME {json.dumps(cf, sort_keys=True)}", flush=True)
    if first_sorted:                                                    # CTRL-DET: the first N sorted READY tokens
        keep = set(sorted(t for ts in ready.values() for t in ts)[:first_sorted])
        ready = {lg: [t for t in ts if t in keep] for lg, ts in ready.items()}
        ready = {lg: ts for lg, ts in ready.items() if ts}
    todo = [(lg, ready[lg], sp) for lg, _, sp in logs if lg in ready]
    if limit_logs:
        todo = todo[:limit_logs]
    json.dump({"n_ready": sum(len(t) for t in ready.values()), "n_fallback": sum(len(t) for t in miss.values()), "fallback_by_log": {lg: len(t) for lg, t in miss.items()}},
              open(os.path.join(out_dir, "PARTITION.json"), "w"), indent=0, sort_keys=True)
    print(f"partition: ready {sum(len(t) for t in ready.values())}, fallback (parent HA-s0 bits) {sum(len(t) for t in miss.values())}", flush=True)
    for log, toks, split in todo:
        outp = os.path.join(out_dir, f"{log}.npz")
        if os.path.exists(outp):
            print(f"skip {log} (exists)", flush=True)
            continue
        me = json.dumps({"job": jobname, "pid": os.getpid(), "host": socket.gethostname(), "acquired": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        if device != "cpu":
            VD.memgate(f"forecast {log}")
        if use_lock:
            VD.take_lock(me)
        print(f"{log}: {len(toks)} ready tokens ({time.strftime('%T')})", flush=True)
        rec = {k: [] for k in ("token", "s_plan", "k_ship", "props8", "ego_true", "slot_ctx_mean_abs")}
        hrec = {n: {} for n in heads}
        misses, t0, tap_shape = [], time.time(), None
        try:
            for h in heads.values():
                h.to(device)
            for r in src.records(log, toks, device, misses):
                ctx = r["ctx"]
                if ctx.dim() != 3 or ctx.shape[0] != 1 or ctx.shape[2] != D.S_DIM or ctx.shape[1] < src.min_tokens:
                    raise RuntimeError(f"{r['token']}: the tap is not visual_ctx [1, P>={src.min_tokens}, {D.S_DIM}]: {tuple(ctx.shape)}")
                tap_shape = list(ctx.shape)
                if tuple(r["s_plan"].shape) != (D.N_PROP, D.N_HEAD) or tuple(r["props8"].shape) != (D.N_PROP, 8, 3):
                    raise RuntimeError(f"{r['token']}: unexpected plan shapes {r['s_plan'].shape} {r['props8'].shape}")
                own = recs[(log, r["token"])]
                pr = None
                if partner is not None and any(m == "shist" for m in modes.values()):
                    pk = partner[(log, r["token"])]
                    pr = hist.resolve(pk[0], pk[1], "true")
                    if pr.status != "READY":
                        raise Refused(f"partner {pk} of {log}/{r['token']} is not READY")
                fields, egos, cache = run_forecast_heads(heads, modes, ctx, own, hctx, pr, amp_use)
                bad = [n for n, f in fields.items() if not all(np.isfinite(v).all() for v in f.values())]
                if bad or not np.isfinite(r["props8"]).all():
                    misses.append((r["token"], f"non-finite output (heads {bad})"))
                    continue
                dig = np.full(3, np.nan, np.float32)
                dig[0] = float(ctx.detach().float().abs().mean())
                for s in (1, 2):
                    c = cache.get((own.log, own.token, s))
                    if c is not None:
                        dig[s] = float(c.abs().mean())
                rec["token"].append(r["token"])
                rec["s_plan"].append(r["s_plan"])
                rec["k_ship"].append(int(r["k_ship"]))
                rec["props8"].append(r["props8"])
                rec["ego_true"].append(own.ego_array())
                rec["slot_ctx_mean_abs"].append(dig)
                for n, f in fields.items():
                    for k, v in f.items():
                        hrec[n].setdefault(k, []).append(v)
                    hrec[n].setdefault("ego_used", []).append(egos[n])
                    if modes[n] == "shist":
                        hrec[n].setdefault("partner", []).append(f"{pr.log}/{pr.token}")
                if len(rec["token"]) % 25 == 0:
                    print(f"  {log}: {len(rec['token'])}/{len(toks)} {time.time() - t0:.0f} s", flush=True)
        except Refused:
            raise
        except Exception as e:                                           # noqa: BLE001 -- loud, the runner stops on rc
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
                "ego_true": np.stack(rec["ego_true"]).astype(np.float32), "slot_ctx_mean_abs": np.stack(rec["slot_ctx_mean_abs"]).astype(np.float32),
                "meta": np.array(json.dumps({**src.meta(), "tool": TOOL, "log": log, "split": split, "tap_shape": tap_shape, "device": device,
                                             "heads": {n: {"file_sha256": i["file_sha256"], "state_sha256": i["state_sha256"], "cfg": i["cfg"], "mode": modes[n]} for n, i in infos.items()}}, sort_keys=True))}
        for n in heads:
            for k, v in hrec[n].items():
                arrs[f"{n}__{k}"] = np.array(v) if k == "partner" else np.stack(v)
        failed = require_bit_identical and not cp["pass_bit_identical"]
        VD.save_npz_det(os.path.join(out_dir, "failed", f"{log}.npz") if failed else outp, **arrs)
        json.dump({"log": log, "asked": len(toks), "records": len(rec["token"]), "n_fallback_in_log": len(miss.get(log, [])), "seconds": round(time.time() - t0, 1), "ctrl_plan": cp},
                  open(os.path.join(out_dir, f"{log}.report.json"), "w"), indent=0)
        print(f"ZZFCDUMP {log} records {len(rec['token'])}/{len(toks)} ctrl_plan_bit_identical={cp['pass_bit_identical']} {time.time() - t0:.0f} s", flush=True)
        if failed:
            print(f"CTRL-PLAN FAIL on {log}: {json.dumps(cp)}", flush=True)
            return 4
    print("ZZFCDUMP_DONE", flush=True)
    return 0


# ============================================================================================ assemble (ready shards + parent fallback rows), finalize, det-compare
SHARED = ("s_plan", "k_ship", "props8")
EXTRA_SHARED = ("ego_true", "slot_ctx_mean_abs")


def assemble_forecast(dump_dir, set_name, out_dir, parent_dump, expect_tokens=None, verify_loader=True):
    """ready shards + the parent HA-s0 rows for every other token of the population -> `<out_dir>/<set>__<head>.npz` per head, rows sorted by token, `fallback` [N] int8.
    The population is `expect_tokens` when given, else the parent file's token set.  Refuses a token the parent file lacks, duplicates, or a ready token outside the population."""
    VD = D.load_vdt()
    rm = json.loads((Path(dump_dir) / "RUNMETA.json").read_text(encoding="utf-8"))
    shards = sorted(f for f in os.listdir(dump_dir) if f.endswith(".npz"))
    if not shards:
        raise Refused(f"no per-log dumps in {dump_dir}")
    z = [np.load(os.path.join(dump_dir, f), allow_pickle=False) for f in shards]
    par = {k: v for k, v in np.load(parent_dump, allow_pickle=True).items()}
    ptok = [str(t) for t in par["token"]]
    ppos = {t: i for i, t in enumerate(ptok)}
    rtoks = [str(t) for s in z for t in s["token"]]
    if len(set(rtoks)) != len(rtoks):
        raise Refused("duplicate tokens across the per-log dumps")
    pop = set(expect_tokens) if expect_tokens is not None else set(ptok)
    if not set(rtoks) <= pop:
        raise Refused(f"{len(set(rtoks) - pop)} ready tokens lie outside the population (e.g. {sorted(set(rtoks) - pop)[:2]})")
    fb = sorted(pop - set(rtoks))
    lacking = [t for t in fb if t not in ppos]
    if lacking:
        raise Refused(f"{len(lacking)} fallback tokens are not in the parent HA-s0 dump {parent_dump} (e.g. {lacking[:2]})")
    allt = np.array(sorted(pop))
    n = len(allt)
    rpos = {t: i for i, t in enumerate(rtoks)}
    isfb = np.array([t not in rpos for t in allt])
    plog = np.asarray(par["log"])
    logs = np.concatenate([np.full(len(s["token"]), str(s["log"])) for s in z]) if z else np.array([])

    def mix(shard_key, parent_arr, nanfill=None):
        """rows in `allt` order: ready rows from the shards, fallback rows from the parent (or nan)."""
        rs = np.concatenate([s[shard_key] for s in z]) if z else None
        out = None
        for i, t in enumerate(allt):
            if t in rpos:
                row = rs[rpos[t]]
            elif parent_arr is not None:
                row = parent_arr[ppos[t]]
            else:
                row = np.full(rs.shape[1:], np.nan, rs.dtype)
            if out is None:
                out = np.empty((n,) + np.asarray(row).shape, np.asarray(row).dtype)
            out[i] = row
        return out
    base = {k: mix(k, par[k]) for k in SHARED}
    base["token"] = allt
    base["log"] = np.array([logs[rpos[t]] if t in rpos else str(plog[ppos[t]]) for t in allt])
    base["fallback"] = isfb.astype(np.int8)
    for k in EXTRA_SHARED:
        base[k] = mix(k, None)
    # a fallback row's C1 outputs are the parent's, bit for bit (CTRL-PLAN ran on the parent); a ready row's were checked in-loop
    outs = {}
    os.makedirs(out_dir, exist_ok=True)
    for h in rm["heads"]:
        arrs = dict(base)
        for f in D.HEAD_FIELDS:
            if f"{h}__{f}" in z[0].files:
                parent_key = f if f in par else None
                if parent_key is None:
                    raise Refused(f"the parent dump has no field {f} for the fallback rows")
                arrs[f] = mix(f"{h}__{f}", par[f])
        if f"{h}__ego_used" in z[0].files:
            arrs["ego_used"] = mix(f"{h}__ego_used", None)
        if f"{h}__partner" in z[0].files:
            ps = np.concatenate([s[f"{h}__partner"] for s in z])
            arrs["partner"] = np.array([str(ps[rpos[t]]) if t in rpos else "" for t in allt])
        arrs["meta"] = np.array(json.dumps({"tool": TOOL, "set": set_name, "head": h, "runmeta": rm, "n": n, "n_fallback": int(isfb.sum()), "parent_dump": str(parent_dump)}, sort_keys=True))
        p = os.path.join(out_dir, f"{set_name}__{h}.npz")
        VD.save_npz_det(p, **arrs)
        outs[h] = p
        if verify_loader:
            D.verify_loadable(p)
    rep = {"set": set_name, "n_tokens": n, "n_ready": int(n - isfb.sum()), "n_fallback": int(isfb.sum()), "fallback_logs": int(len({str(base['log'][i]) for i in np.nonzero(isfb)[0]})), "out": outs}
    json.dump(rep, open(os.path.join(out_dir, f"{set_name}__FALLBACK.json"), "w"), indent=1, sort_keys=True)
    return rep


def _logit(p):
    if not 0.0 < p < 1.0:
        raise Refused(f"tau {p} not in (0, 1)")
    return float(np.log(p / (1.0 - p)))


def finalize_fallback(path_in, tau_fallback, tau_head, path_out):
    """after the taus exist: fallback rows act at tau_fallback (tau*_0) in the reader's single-tau read at tau_head (tau*_F): shift their presence logit by logit(tau_head) - logit(tau_fallback).
    sigmoid(l + d) > tau_head  <=>  l + d > logit(tau_head)  <=>  l > logit(tau_fallback): the identical agent set.  Ready rows are untouched."""
    VD = D.load_vdt()
    z = {k: v for k, v in np.load(path_in, allow_pickle=True).items()}
    if "fallback" not in z:
        raise Refused(f"{path_in} has no fallback array (not an assembled forecast dump)")
    d = _logit(tau_head) - _logit(tau_fallback)
    pl = z["presence_logit"].astype(np.float64)
    m = z["fallback"].astype(bool)
    pl[m] = pl[m] + d
    z["presence_logit"] = pl.astype(np.float32)
    z["meta"] = np.array(json.dumps({**json.loads(str(z["meta"])), "finalized": {"tau_fallback": tau_fallback, "tau_head": tau_head, "shift": d}}, sort_keys=True))
    VD.save_npz_det(path_out, **z)
    return {"n_fallback_rows_shifted": int(m.sum()), "shift": d}


def det_compare(a_path, b_path, tol=DET_TOL):
    """CTRL-DET: b (a re-run of N tokens) against a (the full dump), on the tokens of b: every head field and the per-slot ctx digest agree <= tol (NaN equal to NaN)."""
    za, zb = np.load(a_path, allow_pickle=True), np.load(b_path, allow_pickle=True)
    pa = {str(t): i for i, t in enumerate(za["token"])}
    rows = np.arange(len(zb["token"]))
    if "fallback" in zb.files:                                          # an assembled re-run also carries the parent's rows for tokens it did not re-run: compare only what it ran
        rows = np.nonzero(zb["fallback"] == 0)[0]
    tb = [str(zb["token"][r]) for r in rows]
    if not tb or any(t not in pa for t in tb):
        return {"pass": False, "reason": "the re-run has no tokens or a token the full dump lacks"}
    ia = np.array([pa[t] for t in tb])
    worst, ok = {}, True
    for k in (*D.HEAD_FIELDS, "slot_ctx_mean_abs", "ego_used", *SHARED):
        if k in zb.files:
            if k not in za.files:
                return {"pass": False, "reason": f"field {k} missing in the full dump"}
            a, b = za[k][ia].astype(np.float64), zb[k][rows].astype(np.float64)
            same_nan = np.array_equal(np.isnan(a), np.isnan(b))
            d = float(np.nanmax(np.abs(a - b))) if np.isfinite(a).any() or np.isfinite(b).any() else 0.0
            worst[k] = d
            ok &= same_nan and d <= tol
    return {"pass": bool(ok), "n_tokens": len(tb), "tol": tol, "max_abs_diff": worst}


# ============================================================================================ expect (registered argv + done.json of an HF arm)
def make_expect_forecast(argv_json, train_dir, hist_mode):
    d = json.load(open(argv_json, encoding="utf-8"))
    av = d["argv"]

    def flag(f):
        return av[av.index(f) + 1]
    done = json.load(open(os.path.join(train_dir, "done.json"), encoding="utf-8"))
    if done.get("trunk_unchanged") is not True:
        raise Refused(f"{train_dir}/done.json does not say trunk_unchanged true")
    if done.get("synthetic_frames"):
        raise Refused(f"{train_dir}/done.json: trained on SYNTHETIC frames")
    if flag("--vagt-hist-mode") != hist_mode:
        raise Refused(f"the registered argv says --vagt-hist-mode {flag('--vagt-hist-mode')}, the caller says {hist_mode}")
    cfg = {"ctx_dim": int(flag("--vagt-ctx-dim")), "width": int(flag("--vagt-width")), "heads": int(flag("--vagt-heads")), "depth": int(flag("--vagt-depth")),
           "n_queries": int(flag("--vagt-queries")), "fut_steps": int(flag("--vagt-fut-steps")), "seed": int(flag("--vagt-seed")),
           "hist_frames": int(flag("--vagt-hist-frames")), "hist_ego": int(flag("--vagt-hist-ego"))}
    return {"file_sha256": done["vagt_head_sha256"], "cfg": cfg, "update": int(flag("--vagt-max-updates")), "hist_mode": hist_mode,
            "meta": {"ckpt_sha256": flag("--vagt-ckpt-sha256"), "label_derange": int(flag("--vagt-label-derange")), "seed": int(flag("--vagt-seed"))}}


# ============================================================================================ sources (parent's) + CLI
def _build_source(a):
    if a.set == "fixture":
        if os.environ.get("VAGT_DUMP_FIXTURE") != "1":
            raise Refused("--set fixture is test-only (VAGT_DUMP_FIXTURE=1)")
        spec = json.load(open(a.fixture_spec, encoding="utf-8"))
        src = D.FixtureSource(spec)
        return src, FixtureHistIndex(spec), (lambda s, amp: FixtureHistCtx(s))
    if a.set == "navtest":
        if not (a.job and a.ckpt and a.c1_sha256):
            raise Refused("navtest needs --job --ckpt --c1-sha256")
        src = D.NavtestSource(a.job, a.ckpt, a.c1_sha256, a.jobname)
        return src, HF.NavtestHistIndex(), (lambda s, amp: RealHistCtx(s, "navtest", device=a.device, amp=amp))
    if not a.job:
        raise Refused("hc40 needs --job")
    if not (a.frames and a.frame_index and a.frame_index_sha256):
        raise Refused("hc40 needs --frames --frame-index --frame-index-sha256 (the history frames)")
    src = D.Hc40Source(a.job, a.jobname)
    return src, HF.TrainHistIndex(), (lambda s, amp: RealHistCtx(s, "train", a.frames, a.frame_index, a.frame_index_sha256, a.device, amp))


def _cmd_dump(a) -> int:
    hspec = [parse_head_arg(h) for h in a.head]
    if not hspec or len({n for n, _, _ in hspec}) != len(hspec):
        raise Refused("at least one --head NAME=PATH@MODE, names distinct")
    exp = {}
    for x in a.expect:
        n, _, p = x.partition("=")
        exp[n] = json.load(open(p, encoding="utf-8"))
    if not a.no_expect and [n for n, _, _ in hspec if n not in exp]:
        raise Refused("no --expect for every head (forecast_dump.py expect), and no --no-expect")
    src, hist, factory = _build_source(a)
    ready_set = None
    if a.set == "hc40":
        if not a.ready_list:
            raise Refused("hc40 needs --ready-list (HC40_F_READY.txt) and its sha256")
        ready_set = set(read_ready_list(a.ready_list, a.ready_sha256))
    elif a.set == "fixture" and a.ready_list:
        ready_set = set(read_ready_list(a.ready_list, a.ready_sha256))
    partner = None
    if a.partner_map:
        partner = read_partner_map(a.partner_map, a.partner_map_sha256)
        if ready_set is not None:
            rep = check_derangement(sorted(ready_set, key=lambda k: f"{k[0]} {k[1]}"), partner)
            if not rep["ok"]:
                raise Refused("the partner map is not a derangement of the ready tokens: " + "; ".join(rep["problems"]))
            if partner != shist_partner_map(sorted(ready_set), SEED_SHIST) and a.set != "fixture":
                raise Refused("the partner map is not the Sattolo derangement of seed 20261201 over the ready tokens")
    refs = (None, None)
    if a.set == "navtest":
        a.ref_props = a.ref_props or D.NT_REF_PROPS
        a.ref_trk = a.ref_trk or D.NT_REF_TRK
    elif a.set == "hc40" and not (a.ref_props or a.ref_trk):
        a.ref_hc40_dump = a.ref_hc40_dump or D.HC40_REF
    refs = D.load_refs(a)
    heads, infos, modes = {}, {}, {}
    for n, p, m in hspec:
        heads[n], infos[n] = load_forecast_head(p, exp.get(n), "cpu")
        modes[n] = m
        print(f"head {n}@{m}: file {infos[n]['file_sha256'][:12]} state {infos[n]['state_sha256'][:12]} round_trip_ok update {infos[n]['update']} hist_params {infos[n]['n_hist_params']}", flush=True)
    return dump_forecast(src, hist, heads, infos, modes, a.out_dir, set_name=src.name, ready_set=ready_set, partner=partner, device=a.device, use_lock=(a.device != "cpu" and not a.no_lock),
                         refs=refs, require_bit_identical=a.require_bit_identical, jobname=a.jobname, limit_logs=a.limit_logs, first_sorted=a.first_sorted, c1_sha256=a.c1_sha256,
                         ctrlctx_report=a.ctrlctx_report, hist_ctx_factory=factory, extra_runmeta={"ready_list_sha256": a.ready_sha256, "partner_map_sha256": a.partner_map_sha256})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--set", required=True, choices=("navtest", "hc40", "fixture"))
    d.add_argument("--job")
    d.add_argument("--ckpt")
    d.add_argument("--c1-sha256")
    d.add_argument("--head", action="append", default=[], help="NAME=PATH@MODE, MODE in true|repeat|shist|slot0|slot1|slot2")
    d.add_argument("--expect", action="append", default=[], help="NAME=expect.json (forecast_dump.py expect)")
    d.add_argument("--no-expect", action="store_true")
    d.add_argument("--out-dir", required=True)
    d.add_argument("--ref-props")
    d.add_argument("--ref-trk")
    d.add_argument("--ref-hc40-dump")
    d.add_argument("--require-bit-identical", action="store_true")
    d.add_argument("--no-lock", action="store_true")
    d.add_argument("--device", default="cuda")
    d.add_argument("--limit-logs", type=int, default=0)
    d.add_argument("--first-sorted", type=int, default=0, help="CTRL-DET: only the first N sorted READY tokens")
    d.add_argument("--jobname", default="forecast-dump")
    d.add_argument("--fixture-spec")
    d.add_argument("--ctrlctx-report")
    d.add_argument("--ready-list", help="HC40_F_READY.txt (hc40)")
    d.add_argument("--ready-sha256")
    d.add_argument("--partner-map")
    d.add_argument("--partner-map-sha256")
    d.add_argument("--frames")
    d.add_argument("--frame-index")
    d.add_argument("--frame-index-sha256")
    pm = sub.add_parser("partner-map")
    pm.add_argument("--ready-list", default=HC40_READY)
    pm.add_argument("--ready-sha256", default=HC40_READY_SHA)
    pm.add_argument("--seed", type=int, default=SEED_SHIST)
    pm.add_argument("--out", required=True)
    s = sub.add_parser("assemble")
    s.add_argument("--dump-dir", required=True)
    s.add_argument("--set", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--parent-dump", required=True, help="the assembled parent VAGT dump of HA-s0 for this set (hc40__s0.npz / navtest__s0.npz)")
    s.add_argument("--expect-tokens")
    s.add_argument("--expect-tokens-sha256")
    f = sub.add_parser("finalize")
    f.add_argument("--in", dest="inp", required=True)
    f.add_argument("--tau-fallback", type=float, required=True, help="tau*_0 (HA-s0)")
    f.add_argument("--tau-head", type=float, required=True, help="the head's own tau*_F")
    f.add_argument("--out", required=True)
    dc = sub.add_parser("det-compare")
    dc.add_argument("--a", required=True)
    dc.add_argument("--b", required=True)
    dc.add_argument("--tol", type=float, default=DET_TOL)
    e = sub.add_parser("expect")
    e.add_argument("--argv-json", required=True)
    e.add_argument("--train-dir", required=True)
    e.add_argument("--hist-mode", required=True, choices=("true", "repeat"))
    e.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "partner-map":
            m = shist_partner_map(read_ready_list(a.ready_list, a.ready_sha256), a.seed)
            txt = partner_map_text(m)
            Path(a.out).write_text(txt, encoding="utf-8", newline="\n")
            sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
            Path(a.out + ".sha256").write_text(f"{sha}  {Path(a.out).name}\n", encoding="utf-8", newline="\n")
            print(json.dumps({"n": len(m), "seed": a.seed, "sha256": sha, "fixed_points": 0}))
            return 0
        if a.cmd == "expect":
            x = make_expect_forecast(a.argv_json, a.train_dir, a.hist_mode)
            Path(a.out).write_text(json.dumps(x, indent=1, sort_keys=True), encoding="utf-8")
            print(json.dumps(x))
            return 0
        if a.cmd == "assemble":
            exp = D.read_expect_tokens(a.expect_tokens, a.expect_tokens_sha256) if a.expect_tokens else None
            print(json.dumps(assemble_forecast(a.dump_dir, a.set, a.out_dir, a.parent_dump, exp)))
            return 0
        if a.cmd == "finalize":
            print(json.dumps(finalize_fallback(a.inp, a.tau_fallback, a.tau_head, a.out)))
            return 0
        if a.cmd == "det-compare":
            r = det_compare(a.a, a.b, a.tol)
            print(json.dumps(r))
            return 0 if r["pass"] else 1
        return _cmd_dump(a)
    except Refused as r:
        return r.rc


if __name__ == "__main__":
    sys.exit(main())
