"""mk_ovr.py ORIG OUT -- a196: build v8f_t1_eval_ovr.py from the pinned v8f_t1_eval.py (sha 61e140ed) with COUNTED string replacements.

Carried from a195/mk_cap.py verbatim: REPO comes from $TREE, and the --limit mode causal_cap2 (the causal class, class 3 mapped to class 2).
Added (a196, both inference-only, both default OFF; off = nothing is installed and every output is the pinned tool's):
  --t-speed-override {none,v0,gt}  under --o-interface full, the five SPEED cells of the code O reads (M.CODE_KINDS["speed"]) are replaced:
                                   v0 = the measured ego speed at NOW (hold current speed), gt = the logged v9 label of T's tick frame (ORACLE, diagnostic only).
                                   Written into T's code at _code_pred, BEFORE the cut-interface zeroing (m.py:942-945), so under cut O provably reads zeros as before.
  --o-speed-feat-clamp X           the ego speed in O's ego-conditioning token (run_o's self._ego(p10f at NOW), m.py:864) is clamped to <= X m/s and the
                                   speed-dependent features (v, v^2, v*a, v*k, v^2*k) recomputed; P10 (m.py:882), S, T and the executor read the true speed.
The hooks are INSTANCE attributes on the loaded model (forward_infer, _code_pred, run_o): no model source is edited."""
import hashlib
import sys

orig, out = sys.argv[1:3]
src = open(orig, "rb").read()
assert hashlib.sha256(src).hexdigest() == "61e140edb9da01acbbba4eef81e74bbb68b57e2ff31842e05958759446d97397"
t = src.decode("utf-8")

OVR_BLOCK = '''# ------------------------------------------------------------------------------------------------ a196: inference-only override hooks (default OFF)
#: a196 (diagnostic copy, never a result tool). OVR is None unless --t-speed-override != none or --o-speed-feat-clamp is given; then the loaded model carries
#: three INSTANCE-level wrappers (the class and its source are untouched):
#:   forward_infer  (m.py:951)  opens a per-call context holding the batch, around the class's own forward_infer
#:   _code_pred     (m.py:782, called once per forward at m.py:927)  T's code; inside the context its five SPEED cells are replaced (--t-speed-override).
#:                  This is BEFORE the cut zeroing (m.py:942-945: code = zeros_like(code)), so an o_interface=cut model reads zeros exactly as before.
#:   run_o          (m.py:860, called at m.py:946)  with --o-speed-feat-clamp, self._ego is swapped for the clamped form for the duration of this call only:
#:                  it is reached only at m.py:864 (O's ego token). The prior call inside run_o (m.py:882) reads b["p10f"] directly, unclamped.
OVR = None
T_SPEED_OVERRIDES = ("none", "v0", "gt")


class OvrHooks:
    SPEED_CELLS = ("lon_v_target_ms", "v_a_ms", "v_end_ms", "v_lo_ms", "v_hi_ms")

    def __init__(self, model, t_speed: str = "none", clamp=None, record: bool = False):
        if t_speed not in T_SPEED_OVERRIDES:
            raise ValueError(f"--t-speed-override must be one of {T_SPEED_OVERRIDES}")
        if clamp is not None and not (math.isfinite(float(clamp)) and float(clamp) > 0.0):
            raise ValueError("--o-speed-feat-clamp must be a finite speed > 0 m/s")
        self.model, self.t_speed, self.clamp, self.record = model, t_speed, (None if clamp is None else float(clamp)), bool(record)
        self.ci = [M.CI[n] for n in self.SPEED_CELLS]
        self.idx = [M.N_GOAL + M.N_LAT + M.N_LON + c for c in self.ci]
        if sorted(self.idx) != sorted(M.CODE_KINDS["speed"]):
            raise RuntimeError(f"speed code indices {self.idx} != M.CODE_KINDS['speed'] {M.CODE_KINDS['speed']}")
        self.mu = model.cons_mu[self.ci].detach().clone()
        self.sd = model.cons_sd[self.ci].detach().clone()
        self.o_interface = str(getattr(model.cfg, "o_interface", "full"))
        self.ctx, self.side, self.last = None, None, {}
        self.stats = {"forward_calls": 0, "code_overrides": 0, "rows_overridden": 0, "gt_rows_without_label_kept_own": 0,
                      "gt_nan_cells_set_to_mu": 0, "clamp_calls": 0, "clamp_rows": 0}
        cls = type(model)
        self._fi, self._cp, self._ro, self._eg = cls.forward_infer, cls._code_pred, cls.run_o, cls._ego
        model.forward_infer = self.forward_infer
        model._code_pred = self._code_pred
        model.run_o = self.run_o

    # -- the side channel: the collated batch of the tick (labels included); read ONLY by --t-speed-override gt
    def stage(self, full):
        self.side = full

    def forward_infer(self, batch):
        self.ctx = {"batch": batch}
        self.stats["forward_calls"] += 1
        try:
            return self._fi(self.model, batch)
        finally:
            self.ctx = None

    def _speed_std(self, code):
        """[B, 5] speed cells in the code's standardised units, and the [B] rows to overwrite."""
        import torch
        b = self.ctx["batch"]
        B = code.shape[0]
        mu, sd = self.mu.to(code.device, code.dtype), self.sd.to(code.device, code.dtype)
        if self.t_speed == "v0":
            v0 = b["p10f"][:, -1, 0].to(code.device, code.dtype)          # the measured ego speed at NOW (== TickRecorder's v0)
            return (v0[:, None].expand(B, len(self.ci)) - mu) / sd, torch.ones(B, dtype=torch.bool, device=code.device)
        side = self.side
        if side is None or not torch.equal(side["p10f"].to(code.device), b["p10f"].to(code.device)):
            raise RuntimeError("--t-speed-override gt: the staged label batch is not this call's batch")
        cons = side["lab_t"]["cons"].to(code.device, code.dtype)[:, self.ci]
        has = side["lab_t"]["has"].to(code.device).bool()
        z = (cons - mu) / sd
        self.stats["gt_nan_cells_set_to_mu"] += int((~torch.isfinite(z) & has[:, None]).sum())
        self.stats["gt_rows_without_label_kept_own"] += int((~has).sum())
        return torch.nan_to_num(z, nan=0.0), has                          # _code_gt's convention (m.py:793): an undefined cell reads 0 = cons_mu

    def _code_pred(self, out):
        import torch
        code = self._cp(self.model, out)
        if self.t_speed == "none" or self.ctx is None:
            return code
        val, rows = self._speed_std(code)
        new = code.clone()
        sel = rows[:, None] & torch.ones(1, len(self.idx), dtype=torch.bool, device=code.device)
        new[:, self.idx] = torch.where(sel, val, code[:, self.idx])     # a196 OVR-WRITE
        self.stats["code_overrides"] += 1
        self.stats["rows_overridden"] += int(rows.sum())
        if self.record:
            self.last["own_code"] = code.detach().clone()
            self.last["ovr_code"] = new.detach().clone()
        return new

    def _ego_clamped(self, f8):
        import torch
        over = f8[:, 0] > self.clamp
        self.stats["clamp_calls"] += 1
        if bool(over.any()):
            self.stats["clamp_rows"] += int(over.sum())
            f = f8.double()
            v, a, k = torch.clamp(f[:, 0], max=self.clamp), f[:, 1], f[:, 2]
            g = torch.stack([v, a, k, v * v, v * a, v * k, v * v * k, a * k], 1).to(f8.dtype)   # fk.kin_features' order (fk.py:66-70)
            g[:, 1], g[:, 2], g[:, 7] = f8[:, 1], f8[:, 2], f8[:, 7]       # the speed-free features stay the input's own values
            f8 = torch.where(over[:, None], g, f8)
        return self._eg(self.model, f8)

    def run_o(self, b, adapt, last_o, ck_o, ck_ok, code):
        if self.record:
            self.last["o_code"] = code.detach().clone()
        if self.clamp is None:
            return self._ro(self.model, b, adapt, last_o, ck_o, ck_ok, code)
        self.model._ego = self._ego_clamped
        try:
            return self._ro(self.model, b, adapt, last_o, ck_o, ck_ok, code)
        finally:
            del self.model._ego

    def header(self):
        return {"t_speed_override": self.t_speed, "t_speed_is_oracle": self.t_speed == "gt", "o_speed_feat_clamp": self.clamp,
                "o_interface": self.o_interface, "speed_cells": list(self.SPEED_CELLS), "speed_code_idx": self.idx,
                "note": "a196 diagnostic copy; gt = ORACLE (logged v9 label at T's tick frame), never a result", "stats": dict(self.stats)}


def install_ovr(model, t_speed: str = "none", clamp=None, record: bool = False):
    return OvrHooks(model, t_speed, clamp, record)


# ------------------------------------------------------------------------------------------------ geometry
'''

R = [
    # ---- a195/mk_cap.py, verbatim
    ('REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))',
     'REPO = os.path.abspath(os.environ["TREE"])   # a196 copy: the code is read from the tree at $TREE (3e264bbf), never from this file\'s folder', 1),
    ('LIMIT_MODES = ("logged", "off", "causal", "causal_all")', 'LIMIT_MODES = ("logged", "off", "causal", "causal_all", "causal_cap2")', 1),
    ('    elif limit in ("causal", "causal_all"):\n', '    elif limit in ("causal", "causal_all", "causal_cap2"):\n', 1),
    ('causal_bucket(st.d["v"], st.j, CAUSAL_STEPS if limit == "causal" else None)\n',
     'causal_bucket(st.d["v"], st.j, CAUSAL_STEPS if limit in ("causal", "causal_cap2") else None)\n'
     '        if limit == "causal_cap2" and bool(it["limit_ok"]) and int(np.asarray(it["limit"]).argmax()) == 3:   # ADD195: class 3 -> class 2\n'
     '            it["limit"] = np.array([0.0, 0.0, 1.0, 0.0], np.float32)\n'
     '            if stats is not None:\n'
     '                stats["cap2_remapped"] = stats.get("cap2_remapped", 0) + 1\n', 1),
    ('    if a.limit in ("causal", "causal_all"):                              # only then',
     '    if a.limit in ("causal", "causal_all", "causal_cap2"):                              # only then', 1),
    ('(f"[j - {CAUSAL_STEPS}, j])" if a.limit == "causal" else "[0, j])")', '(f"[j - {CAUSAL_STEPS}, j])" if a.limit in ("causal", "causal_cap2") else "[0, j])")', 1),
    # ---- a196
    ('# ------------------------------------------------------------------------------------------------ geometry\n', OVR_BLOCK, 1),
    ('        full = D.collate(items)\n',
     '        full = D.collate(items)\n'
     '        if OVR is not None:                                                     # a196: the label side channel (read only by --t-speed-override gt)\n'
     '            OVR.stage(full)\n', 1),
    ('    p = sub.add_parser("analyze")\n',
     '    p.add_argument("--t-speed-override", choices=T_SPEED_OVERRIDES, default="none", help="a196 (inference only): replace the 5 SPEED cells of the code O reads under --o-interface full: v0 = hold the measured speed at NOW; gt = ORACLE (logged label at T\'s tick frame), diagnostic only. No effect under cut.")\n'
     '    p.add_argument("--o-speed-feat-clamp", type=float, default=None, help="a196 (inference only): clamp the ego speed in O\'s ego-conditioning features to <= X m/s (v, v^2, v*a, v*k, v^2*k recomputed); P10, S, T and the executor are untouched")\n'
     '    p = sub.add_parser("analyze")\n', 1),
    ('    model.to(dev).eval()\n',
     '    model.to(dev).eval()\n'
     '    global OVR\n'
     '    OVR = install_ovr(model, a.t_speed_override, a.o_speed_feat_clamp) if (a.t_speed_override != "none" or a.o_speed_feat_clamp is not None) else None\n', 1),
    ('    if a.dump_ticks:                                                     # only then: flags absent',
     '    if OVR is not None:                                                  # a196: only then (options off => the header is the pinned tool\'s)\n'
     '        header["ovr"] = OVR.header()\n'
     '    if a.dump_ticks:                                                     # only then: flags absent', 1),
]
for a, b, n in R:
    assert t.count(a) == n, (t.count(a), a[:60])
    t = t.replace(a, b)
open(out, "wb").write(t.encode("utf-8"))
print("written", out, hashlib.sha256(t.encode("utf-8")).hexdigest(), "replacements", len(R))
