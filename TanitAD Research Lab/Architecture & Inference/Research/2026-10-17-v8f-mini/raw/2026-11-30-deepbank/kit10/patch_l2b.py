#!/usr/bin/env python3
"""PREREG_L2_B (H-ST-L2B-1): build tree_l2b = tree_recov + the along head (option B-h), by asserted exact replacements.

    python patch_l2b.py SRC_TREE DST_TREE        # copies SRC_TREE to DST_TREE (refuses if DST exists), then patches DST only
    python patch_l2b.py --check DST_TREE         # re-derives the two patched files from SRC in memory and compares byte for byte

Every replacement asserts its anchor occurs EXACTLY once. Nothing outside the two files changes; the new test file is copied in.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "stack/tanitad/models/v8f_mini.py"
TRAIN = "stack/scripts/v8f_mini_train.py"
TEST_SRC = os.path.join(HERE, "test_v8f_along_head.py")
TEST_DST = "stack/tests/test_v8f_along_head.py"

M_EDITS = [
    # 1. constants (before the NEW_LEVER line) + the new keys may be fresh at --init-ckpt
    ('#: every state-dict key a declared lever may ADD to an older checkpoint\'s key set (load_init_ckpt: EXACTLY these may be fresh)\n'
     'NEW_LEVER_KEY_PREFIXES = LEVEL_KEY_PREFIXES + LEAD_KEY_PREFIXES + AUX_KEY_PREFIXES + ("e_stok.",)      # PREREG_V8F_OTBAND adds the strategic-token embedding\n',
     '#: PREREG_L2_B (`--along-head`, H-ST-L2B-1): a speed-change head AFTER the prior. ``off`` (default) builds nothing = every earlier arm, bit for bit (state dict AND outputs). ``on`` builds ``along_head``\n'
     '#: (MLP(fl, d, 1) on O\'s read h, the last Linear zero-initialised, built LAST under a forked CPU RNG) whose output dv_hat (m/s) adds ``dv_hat * t`` (t = 0.1 ... 6.0 s, the plan\'s 0.1 s grid) to the\n'
     '#: plan\'s ALONG axis (x of the ego frame at NOW) after ``upsample_prior(p30) + res``; ``p30`` is returned unchanged. No label and no loss term of its own: the plan loss trains it. The shift is linear in t\n'
     '#: through the origin, so its second difference is exactly 0.0 (``accel_term`` does not see it).\n'
     'ALONG_HEAD_MODES = ("off", "on")\n'
     'ALONG_KEY_PREFIXES = ("along_head.",)\n'
     'ALONG_HEAD_INIT_SEED = 20261208           # the head\'s first-layer init (inside a forked CPU RNG: the global stream after the build is the off model\'s)\n'
     '#: every state-dict key a declared lever may ADD to an older checkpoint\'s key set (load_init_ckpt: EXACTLY these may be fresh)\n'
     'NEW_LEVER_KEY_PREFIXES = LEVEL_KEY_PREFIXES + LEAD_KEY_PREFIXES + AUX_KEY_PREFIXES + ("e_stok.",) + ALONG_KEY_PREFIXES      # PREREG_V8F_OTBAND adds the strategic-token embedding; PREREG_L2_B the along head\n'),
    # 2. the config field
    ('    w_level: float = 0.0               # PREREG_V8F_LEVEL (`--w-level`)',
     '    along_head: str = "off"            # PREREG_L2_B (`--along-head`): off = nothing built (every earlier arm, bit for bit); on = the along speed-change head on O\'s read h, added after the prior (ALONG_HEAD_MODES)\n'
     '    w_level: float = 0.0               # PREREG_V8F_LEVEL (`--w-level`)'),
    # 3. validation
    ('        if not (math.isfinite(self.w_lead) and self.w_lead >= 0.0):\n'
     '            raise ValueError(f"w_lead must be a finite number >= 0, got {self.w_lead!r}")\n',
     '        if not (math.isfinite(self.w_lead) and self.w_lead >= 0.0):\n'
     '            raise ValueError(f"w_lead must be a finite number >= 0, got {self.w_lead!r}")\n'
     '        if self.along_head not in ALONG_HEAD_MODES:\n'
     '            raise ValueError(f"along_head must be one of {ALONG_HEAD_MODES}, got {self.along_head!r}")\n'),
    # 4. build LAST, forked RNG, zero-init last layer
    ('        self.p_gt = 1.0\n',
     '        self.along_head = None\n'
     '        if cfg.along_head == "on":                                         # PREREG_L2_B: built LAST, inside a forked CPU RNG (the global stream after the build is the off model\'s, bit for bit)\n'
     '            with torch.random.fork_rng(devices=[]):\n'
     '                torch.manual_seed(ALONG_HEAD_INIT_SEED)\n'
     '                self.along_head = _mlp(fl, d, 1, zero_last=True)           # zero-init last layer: dv_hat == 0.0 exactly at step 0, so the plan is the off model\'s bit for bit (x + 0.0 == x)\n'
     '        self.p_gt = 1.0\n'),
    # 5. run_o: the add, after the prior and O's residual; p30 unchanged
    ('            p30 = self.prior(self._at(b["p10f"], i).float(), b["base"].float())\n'
     '            return upsample_prior(p30) + res, p30\n',
     '            p30 = self.prior(self._at(b["p10f"], i).float(), b["base"].float())\n'
     '            plan = upsample_prior(p30) + res\n'
     '            if self.along_head is not None:                             # PREREG_L2_B: the along speed change, AFTER the prior and O\'s residual; p30 (what HACC and the T1 floor read) is returned unchanged\n'
     '                plan = plan + self._along_shift(h)\n'
     '            return plan, p30\n'),
    # 6. the helper (before run_o)
    ('    def run_o(self, b, adapt, last_o, ck_o, ck_ok, code):\n',
     '    def _along_shift(self, h: Tensor) -> Tensor:\n'
     '        """PREREG_L2_B: ``[B, 60, 2]`` = ``(dv_hat * t, 0)`` with ``dv_hat = along_head(h)`` (m/s, [B, 1]) and t = 0.1 ... 6.0 s (the plan\'s 0.1 s grid); fp32. Reads O\'s read ``h`` ONLY."""\n'
     '        dv = self.along_head(h.float())                                    # [B, 1]\n'
     '        t60 = torch.arange(1, N60 + 1, device=h.device, dtype=torch.float32) * (DT / 2.0)\n'
     '        x = dv * t60[None]                                                 # [B, 60]\n'
     '        return torch.stack([x, torch.zeros_like(x)], -1)\n'
     '\n'
     '    def run_o(self, b, adapt, last_o, ck_o, ck_ok, code):\n'),
    # 7. trainable group
    ('        if self.e_stok is not None:\n'
     '            g["STOK"] = [self.e_stok]',
     '        if self.along_head is not None:\n'
     '            g["ALONG"] = [self.along_head]                                          # PREREG_L2_B: G-LIVE then requires its gradient\n'
     '        if self.e_stok is not None:\n'
     '            g["STOK"] = [self.e_stok]'),
    # 8. built_levers
    ('        if cfg.w_op > 0.0 or cfg.w_tac_traj > 0.0:                         # PREREG_V8F_OTBAND',
     '        if self.along_head is not None:                                    # PREREG_L2_B: present ONLY with the head built (a flag-off model keeps its key set); the gate reads built.get("along_head", "off")\n'
     '            lv["along_head"] = "on"\n'
     '            lv["along_zero_init"] = bool(float(self.along_head[2].weight.detach().abs().sum()) == 0.0 and float(self.along_head[2].bias.detach().abs().sum()) == 0.0)\n'
     '        if cfg.w_op > 0.0 or cfg.w_tac_traj > 0.0:                         # PREREG_V8F_OTBAND'),
]

T_EDITS = [
    # 1. FLAG_CHECKS
    ('    "level_head": "lever:level_head", "w_level": "cfg:w_level",\n',
     '    "level_head": "lever:level_head", "w_level": "cfg:w_level",\n'
     '    # PREREG_L2_B (H-ST-L2B-1): the along speed-change head after the prior. `lever:along_head` = equals built_levers().get("along_head", "off"): argv -> make_config -> the BUILT model -> declared_vs_built\n'
     '    # (bad_along: a head declared and not built, built and not declared, a non-zero last layer at a fresh start are REFUSED) -> along_head_probe (G-LIVE) -> run_o\'s add line, which every caller of run_o reaches.\n'
     '    "along_head": "lever:along_head",\n'),
    # 2. argparse
    ('    # ---- PREREG_LEVELHEAD_A2 (arm LLR). All three default to the earlier behaviour and have their G-DVB entry in FLAG_CHECKS and their clause in bad_lead.\n',
     '    # ---- PREREG_L2_B (H-ST-L2B-1). Defaults to OFF; its G-DVB entry is in FLAG_CHECKS and its clause in bad_along.\n'
     '    ap.add_argument("--along-head", dest="along_head", choices=M.ALONG_HEAD_MODES, default="off",\n'
     '                    help="PREREG_L2_B: off (default) = nothing is built = every earlier arm, bit for bit (state dict AND outputs). on = a head MLP(fl, d, 1) on O\'s read h (last layer zero-initialised, built last under a "\n'
     '                         "forked CPU RNG) whose output dv_hat (m/s) adds dv_hat x t (t = 0.1 ... 6.0 s) to the plan\'s along axis after the prior and O\'s residual. No label and no loss term of its own: the plan loss trains it")\n'
     '    # ---- PREREG_LEVELHEAD_A2 (arm LLR). All three default to the earlier behaviour and have their G-DVB entry in FLAG_CHECKS and their clause in bad_lead.\n'),
    # 3. make_config
    ('                           level_head=a.level_head, w_level=a.w_level,\n',
     '                           level_head=a.level_head, w_level=a.w_level, along_head=a.along_head,       # PREREG_L2_B: the line that applies --along-head (a mutation deletes it)\n'),
    # 4. init_ckpt: the along head adds keys too
    ('        if bool(got.get("declared_new_keys")) != (a.level_head == "on" or a.lead_head == "on" or bool(a.t_stok_dir)):',
     '        if bool(got.get("declared_new_keys")) != (a.level_head == "on" or a.lead_head == "on" or bool(a.t_stok_dir) or getattr(a, "along_head", "off") == "on"):      # PREREG_L2_B: the along head adds keys too'),
    # 5. WM-only refuses it
    ('"launch_intent_w", "level_head", "w_level", "lead_head", "w_lead", "aux_cond", "detach_upper",\n',
     '"launch_intent_w", "level_head", "w_level", "along_head", "lead_head", "w_lead", "aux_cond", "detach_upper",\n'),
    # 6. bad_along (before declared_vs_built)
    ('def declared_vs_built(a, cfg, model, opt, data_info, enc=None, ego=None, sched=None, dag=None, comp=None, rec=None, t2b=None) -> list:\n',
     'def bad_along(a, model, data_info=None) -> list:\n'
     '    """PREREG_L2_B, G-DVB: ``--along-head`` read back from the BUILT model. Empty = pass. A head declared on that builds nothing, a head built that was not declared, and a head whose last layer is not\n'
     '    zero at a fresh start (the step-0 plan would not be the off model\'s) are each refused."""\n'
     '    bad = []\n'
     '    want = getattr(a, "along_head", "off")\n'
     '    built = model.built_levers()\n'
     '    got = built.get("along_head", "off")\n'
     '    if got != want:\n'
     '        bad.append(f"lever along_head: declared {want} but built {got}")\n'
     '    has_keys = [k for k in model.state_dict() if k.startswith(M.ALONG_KEY_PREFIXES)]\n'
     '    if want == "off":\n'
     '        if getattr(model, "along_head", None) is not None or has_keys:\n'
     '            bad.append(f"along_head off declared but an along head was built ({len(has_keys)} state-dict keys)")\n'
     '        return bad\n'
     '    if getattr(model, "along_head", None) is None or not has_keys:\n'
     '        bad.append("along_head on declared but no along head was built")\n'
     '        return bad\n'
     '    ic = (data_info or {}).get("init_ckpt") or {}\n'
     '    carried = bool(ic.get("applied")) and not any(k.startswith(M.ALONG_KEY_PREFIXES) for k in ic.get("fresh_keys", []))      # a lever-ON checkpoint carries its own (trained) head\n'
     '    if not built.get("along_zero_init", False) and not carried:\n'
     '        bad.append("along_head\'s last layer is not zero-initialised at a fresh start: the step-0 plan would not be the off model\'s")\n'
     '    return bad\n'
     '\n'
     '\n'
     'def declared_vs_built(a, cfg, model, opt, data_info, enc=None, ego=None, sched=None, dag=None, comp=None, rec=None, t2b=None) -> list:\n'),
    # 7. call it
    ('    bad += bad_level(a, model, data_info)                                                        # PREREG_V8F_LEVEL: --level-head / --w-level read back from the BUILT model\n',
     '    bad += bad_level(a, model, data_info)                                                        # PREREG_V8F_LEVEL: --level-head / --w-level read back from the BUILT model\n'
     '    bad += bad_along(a, model, data_info)                                                        # PREREG_L2_B: --along-head read back from the BUILT model\n'),
    # 8. the probe (before level_head_probe's def)
    ('def level_head_probe(model, batch, cfg, rtol: float = 1e-3) -> dict:\n',
     'def along_head_probe(model, batch, cfg, tol: float = 1e-4) -> dict:\n'
     '    """G-LIVE for PREREG_L2_B, on a COPY of the BUILT model and the real probe batch, through ``forward_infer`` (the path every evaluator takes) and the BUILT ``loss``. With the head off nothing runs.\n'
     '\n'
     '      identity      at the zero-init last layer the plan (traj60), traj30 and p10 equal the head-removed copy\'s EXACTLY (max |diff| 0.0)\n'
     '      bias reach    with the last weight 0 and the last bias 1.0 m/s the plan\'s x moves by exactly t (0.1 ... 6.0 s, to ``tol``), its y by EXACTLY 0.0 and p10 by EXACTLY 0.0. DELETE run_o\'s add line and this reads 0.0 -> RED\n'
     '      gradient      the BUILT loss\'s total at the zero-init head gives the last layer a non-zero gradient (the plan loss reaches dv_hat)\n'
     '      controls      with the head woken: the y-axis plan sum gives the head EXACTLY 0.0 gradient (the add is along x only) while the x-axis sum gives > 0; the frozen P10 prior\'s gradient is EXACTLY 0.0\n'
     '\n'
     '    Returns the record selfcheck.json carries; any violation is an AssertionError, which the caller turns into a refusal."""\n'
     '    if cfg.along_head != "on":\n'
     '        return {"along": "off", "pass": True, "skipped": "--along-head not named: nothing is built (the default run is the pre-change run)"}\n'
     '    m = copy.deepcopy(model).cpu()\n'
     '    m.train()\n'
     '    bt = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in batch.items()}\n'
     '    last = m.along_head[2]\n'
     '    zero0 = bool(float(last.weight.detach().abs().sum()) == 0.0 and float(last.bias.detach().abs().sum()) == 0.0)\n'
     '    head = m.along_head\n'
     '\n'
     '    def outs():\n'
     '        with torch.no_grad():\n'
     '            o = m.forward_infer(bt)\n'
     '        return o["traj60"].clone(), o["traj30"].clone(), o["p10"].clone()\n'
     '\n'
     '    on60, on30, onp = outs()\n'
     '    m.along_head = None\n'
     '    off60, off30, offp = outs()\n'
     '    m.along_head = head\n'
     '    ident = max(float((on60 - off60).abs().max()), float((on30 - off30).abs().max()), float((onp - offp).abs().max()))\n'
     '    if zero0 and ident != 0.0:\n'
     '        raise AssertionError(f"along probe: at the zero-init head the plan differs from the head-removed plan by {ident} (must be EXACTLY 0.0)")\n'
     '    with torch.no_grad():\n'
     '        w0, b0 = last.weight.detach().clone(), last.bias.detach().clone()\n'
     '        last.weight.zero_()\n'
     '        last.bias.fill_(1.0)\n'
     '    b60, _, bp = outs()\n'
     '    with torch.no_grad():\n'
     '        last.weight.zero_()\n'
     '        last.bias.zero_()\n'
     '    z60, _, zp = outs()\n'
     '    t60 = torch.arange(1, M.N60 + 1, dtype=torch.float32) * (M.DT / 2.0)\n'
     '    dx = b60[..., 0] - z60[..., 0]\n'
     '    bias_x_err = float((dx - t60[None]).abs().max())\n'
     '    bias_y = float((b60[..., 1] - z60[..., 1]).abs().max())\n'
     '    bias_p10 = float((bp - zp).abs().max())\n'
     '    if not bias_x_err <= tol:\n'
     '        raise AssertionError(f"along probe: a last bias of 1.0 m/s moves the plan\'s x by t only to {bias_x_err} (tol {tol}); x at 6 s moved by {float(dx[:, -1].mean())}: the add does not reach the plan")\n'
     '    if bias_y != 0.0 or bias_p10 != 0.0:\n'
     '        raise AssertionError(f"along probe: the bias moved y by {bias_y} and p10 by {bias_p10} (both must be EXACTLY 0.0)")\n'
     '    m.zero_grad(set_to_none=True)\n'
     '    out = m.loss(bt, p_gt=0.5, gen=torch.Generator().manual_seed(0))\n'
     '    out["terms"]["total"].backward()\n'
     '    g_last = float(last.weight.grad.abs().sum()) + float(last.bias.grad.abs().sum()) if last.weight.grad is not None else 0.0\n'
     '    if not g_last > 0.0:\n'
     '        raise AssertionError("along probe: the BUILT loss gives the zero-init head\'s last layer no gradient (the plan loss does not reach dv_hat)")\n'
     '    with torch.no_grad():\n'
     '        last.weight.copy_(torch.randn(last.weight.shape, generator=torch.Generator().manual_seed(11)) * 0.05)\n'
     '        last.bias.zero_()\n'
     '\n'
     '    def head_grad(axis):\n'
     '        m.zero_grad(set_to_none=True)\n'
     '        o = m.forward_infer(bt)\n'
     '        o["traj60"][..., axis].sum().backward()\n'
     '        return float(sum(p.grad.abs().sum() for p in head.parameters() if p.grad is not None))\n'
     '\n'
     '    gy, gx = head_grad(1), head_grad(0)\n'
     '    ctrl_prior = float(sum(p.grad.abs().sum() for p in m.prior.parameters() if p.grad is not None))\n'
     '    if gy != 0.0 or ctrl_prior != 0.0:\n'
     '        raise AssertionError(f"along probe: controls read y-axis head gradient {gy} and prior gradient {ctrl_prior} (both must be EXACTLY 0.0)")\n'
     '    if not gx > 0.0:\n'
     '        raise AssertionError("along probe: the x-axis plan gives the woken head no gradient")\n'
     '    with torch.no_grad():\n'
     '        last.weight.copy_(w0)\n'
     '        last.bias.copy_(b0)\n'
     '    return {"along": "on", "pass": True, "zero_init": zero0, "identity_max_abs": ident, "bias_x_err": bias_x_err, "bias_x_at_6s": float(dx[:, -1].mean()),\n'
     '            "bias_y_max_abs": bias_y, "bias_p10_max_abs": bias_p10, "loss_grad_last_layer": g_last, "control_y_head_grad": gy, "x_head_grad": gx, "control_prior_grad": ctrl_prior}\n'
     '\n'
     '\n'
     'def level_head_probe(model, batch, cfg, rtol: float = 1e-3) -> dict:\n'),
    # 9. run the probe in the selfcheck
    ('        try:\n'
     '            obp = oband_probe(model, probe, cfg)',
     '        try:\n'
     '            alp = along_head_probe(model, probe, cfg)         # PREREG_L2_B: G-LIVE through forward_infer and the BUILT loss; the zero-init identity, the bias reach (x by t, y and p10 EXACTLY 0.0), the loss gradient, the y-axis and prior controls (off: nothing runs)\n'
     '        except (AssertionError, ValueError) as e:\n'
     '            raise SystemExit(f"ZZDVB-REFUSEDZZ along-head: {e}")\n'
     '        try:\n'
     '            obp = oband_probe(model, probe, cfg)'),
    # 10. record it
    ('    if cfg.level_head == "on":                                          # lever-ON arms only: a flag-off selfcheck.json keeps its key set\n'
     '        sc["level_head_probe"] = lvp\n',
     '    if cfg.level_head == "on":                                          # lever-ON arms only: a flag-off selfcheck.json keeps its key set\n'
     '        sc["level_head_probe"] = lvp\n'
     '    if cfg.along_head == "on":                                          # PREREG_L2_B: lever-ON arms only (a flag-off selfcheck.json keeps its key set)\n'
     '        sc["along_head_probe"] = alp\n'),
    # 11. run record
    ('    if lead_on or cfg.aux_cond == "token":                                 # PREREG_LEVELHEAD_A2',
     '    if cfg.along_head == "on":                                             # PREREG_L2_B: the lever-ON arm\'s run record (a flag-off summary.json keeps its key set)\n'
     '        summary["along_head"] = "on"\n'
     '    if lead_on or cfg.aux_cond == "token":                                 # PREREG_LEVELHEAD_A2'),
]


def apply(text: str, edits, name: str) -> str:
    for i, (old, new) in enumerate(edits, 1):
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"PATCH REFUSED: {name} edit {i}: anchor occurs {n} times (must be 1): {old[:90]!r}")
        text = text.replace(old, new)
    return text


def read(p):
    with open(p, "rb") as f:
        return f.read().decode("utf-8")


def write(p, s):
    with open(p, "wb") as f:
        f.write(s.encode("utf-8"))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def derive(src):
    return apply(read(os.path.join(src, MODEL)), M_EDITS, MODEL), apply(read(os.path.join(src, TRAIN)), T_EDITS, TRAIN)


def main(argv):
    if argv[:1] == ["--check"]:
        src, dst = argv[1], argv[2]
        m, t = derive(src)
        ok = read(os.path.join(dst, MODEL)) == m and read(os.path.join(dst, TRAIN)) == t and open(TEST_SRC, "rb").read() == open(os.path.join(dst, TEST_DST), "rb").read()
        print("ZZ L2B PATCH CHECK", "PASS" if ok else "FAIL", "ZZ")
        return 0 if ok else 1
    src, dst = argv[0], argv[1]
    if os.path.exists(dst):
        raise SystemExit(f"PATCH REFUSED: {dst} exists")
    for p in (MODEL, TRAIN):
        if "\r\n" in read(os.path.join(src, p)):
            raise SystemExit(f"PATCH REFUSED: {p} has CRLF line ends; the anchors are LF")
    m, t = derive(src)                                # derive first: a failed anchor leaves no half-made tree
    shutil.copytree(src, dst)
    write(os.path.join(dst, MODEL), m)
    write(os.path.join(dst, TRAIN), t)
    shutil.copyfile(TEST_SRC, os.path.join(dst, TEST_DST))
    for p in (MODEL, TRAIN, TEST_DST):
        print(p, sha(os.path.join(dst, p)))
    print("ZZ L2B PATCH APPLIED ZZ")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
