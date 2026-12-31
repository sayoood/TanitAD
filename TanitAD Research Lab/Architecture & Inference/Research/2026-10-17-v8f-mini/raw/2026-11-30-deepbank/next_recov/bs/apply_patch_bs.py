"""apply_patch_bs.py: patch tree_bs/stack/scripts/v8f_mini_train.py (B-s). Each anchor must occur exactly once. Writes LF, utf-8."""
import hashlib, io, sys
P = "F:/TanitAD-scratch/rollhist/deepbank/tree_bs/stack/scripts/v8f_mini_train.py"
src = io.open(P, encoding="utf-8", newline="").read()

def sub(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:80])
    src = src.replace(old, new)

# 1 FLAG_CHECKS
sub('    "along_head": "lever:along_head",\n',
    '    "along_head": "lever:along_head",\n'
    '    # PREREG_L2_BS (B-s): the along head\'s own supervised loss. `alongsup:<k>` = equals the BUILT stage\'s lever (AlongSup.built_levers(), the object the loop calls .add on): argv -> make_along_sup -> the stage -> declared_vs_built\n'
    '    # (bad_along_sup) -> the loop: labels from the LOGGED kin3 (before the stages) and the post-stage kin3 -> AlongSup.add -> total -> backward. With --w-along-sup 0 (default) none of it runs.\n'
    '    "w_along_sup": "alongsup:w_along_sup", "along_sup_windows": "alongsup:along_sup_windows",\n')

# 2 argparse
sub('    # ---- PREREG_LEVELHEAD_A2 (arm LLR). All three default',
    '    # ---- PREREG_L2_BS (B-s). Both default to OFF / swap; their G-DVB entries are in FLAG_CHECKS and their clause in bad_along_sup.\n'
    '    ap.add_argument("--w-along-sup", dest="w_along_sup", type=float, default=0.0,\n'
    '                    help="PREREG_L2_BS: weight of the along head\'s OWN loss w x smooth_l1(dv_hat, dv_tgt), dv_tgt = LOGGED speed at NOW minus the window\'s OWN speed (m/s; the sign-flipped speed offset the read measures as dv). 0.0 (default) = no term, "\n'
    '                         "every earlier arm bit for bit. > 0 needs --along-head on, --dagger-p > 0 and --dagger-mode swap (refused otherwise)")\n'
    '    ap.add_argument("--along-sup-windows", dest="along_sup_windows", choices=ALONG_SUP_WINDOWS, default="swap",\n'
    '                    help="PREREG_L2_BS: swap (default) = the term is on the DAgger-swapped rows only (the only rows where the gap exists); all = every row, an unswapped row carries the label 0.0")\n'
    '    # ---- PREREG_LEVELHEAD_A2 (arm LLR). All three default')

# 3 wm-only defaults
sub('"w_level", "along_head", "lead_head"', '"w_level", "along_head", "w_along_sup", "along_sup_windows", "lead_head"')

# 4 constants (before FLAG_CHECKS' doc comment)
sub('#: dest -> how it is verified. "cfg:<field>"',
    'ALONG_SUP_WINDOWS = ("swap", "all")      # PREREG_L2_BS: which rows carry the along head\'s own loss\n\n'
    '#: dest -> how it is verified. "cfg:<field>"')

# 5 helpers before declared_vs_built
HELP = '''# ------------------------------------------------------------------------------------------------ PREREG_L2_BS (B-s): the along head's own supervised loss
def along_sup_labels(v_logged, b_post, windows, sel=None):
    """``(dv_tgt [B] float32, ok [B] bool)``. dv_tgt = the LOGGED speed at NOW minus the window's OWN speed at NOW (m/s) = ``-dv`` of the read (``pre_offsets``: own_v - logged_v at the final pre-roll re-base).
    ``v_logged`` = ``kin3[:, 0]`` of the batch taken BEFORE any ego stage (the loop's own call, like ``level_stage``); ``b_post`` = the batch the loss receives (its ``kin3[:, 0]`` is the OWN speed on a swapped
    row and the logged one on every other row, so dv_tgt is exactly 0.0 there). ``windows`` swap: ok only on the swapped rows ``sel`` ([B] bool, ``dag.last["sel"]``); all: every row with a finite label.
    A row without a finite label has ok False and dv_tgt 0.0 (never NaN: a NaN x a 0 mask is NaN). Labels may use the logged future and ego; the head's input stays O's read h (nothing here enters a model input)."""
    if windows not in ALONG_SUP_WINDOWS:
        raise ValueError(f"--along-sup-windows must be one of {ALONG_SUP_WINDOWS}, got {windows!r}")
    own = b_post["kin3"][:, 0].float()
    y = v_logged.float() - own
    ok = torch.isfinite(y)
    if windows == "swap":
        if sel is None:
            raise ValueError("--along-sup-windows swap needs the swap's selection mask (no DAgger swap ran)")
        ok = ok & sel.to(ok.device).bool()
    return torch.where(ok, y, torch.zeros_like(y)), ok


def along_sup_term(dv_hat, y, ok):
    """Masked mean of smooth_l1(dv_hat, y) over the ok rows (exactly 0.0 when no row is ok); fp32."""
    per = torch.nn.functional.smooth_l1_loss(dv_hat.reshape(-1).float(), y.to(dv_hat.device).float(), reduction="none")
    okf = ok.to(dv_hat.device).float()
    return (per * okf).sum() / okf.sum().clamp(min=1.0)


class AlongSup:
    """PREREG_L2_BS: the stage the loop calls. A forward hook on ``model.along_head`` captures dv_hat (with its graph) during ``model.loss``; ``add`` puts ``w x along_sup_term`` into the total.
    ``w`` 0 builds no stage at all (``make_along_sup`` returns None) = every earlier arm bit for bit."""

    def __init__(self, w, windows):
        self.w, self.windows, self.cap, self.handle = float(w), str(windows), [], None

    def attach(self, model):
        self.handle = model.along_head.register_forward_hook(lambda m, i, o: self.cap.append(o))
        return self

    def detach(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def clear(self):
        self.cap.clear()

    def add(self, T, y, ok):
        """``T`` with ``total`` += w x term and the term under ``along_sup`` (a new dict; the model's own terms are untouched). Exactly one head call must have been captured since ``clear``."""
        if len(self.cap) != 1:
            raise RuntimeError(f"ZZALONGSUP-NOT-REACHEDZZ the along head ran {len(self.cap)} times in the loss (expected exactly 1): the term cannot be attached")
        term = along_sup_term(self.cap[0], y, ok)
        self.cap.clear()
        out = dict(T)
        out["total"] = T["total"] + self.w * term
        out["along_sup"] = term.detach()
        return out

    def built_levers(self):
        return {"w_along_sup": self.w, "along_sup_windows": self.windows}


def make_along_sup(a):
    """argv -> the stage, or None at ``--w-along-sup 0`` (a non-default ``--along-sup-windows`` beside a zero weight is refused in ``bad_along_sup``: a lever that is declared and does nothing)."""
    w = float(getattr(a, "w_along_sup", 0.0))
    return AlongSup(w, getattr(a, "along_sup_windows", "swap")) if w != 0.0 else None


def bad_along_sup(a, asup, model, dag, enc=None) -> list:
    """PREREG_L2_BS, G-DVB: ``--w-along-sup`` / ``--along-sup-windows`` read back from the BUILT stage. Empty = pass."""
    w, win = getattr(a, "w_along_sup", 0.0), getattr(a, "along_sup_windows", "swap")
    bad = []
    if not (math.isfinite(w) and w >= 0.0):
        return [f"--w-along-sup {w!r} is not a finite number >= 0"]
    if win not in ALONG_SUP_WINDOWS:
        return [f"--along-sup-windows {win!r} is not one of {ALONG_SUP_WINDOWS}"]
    if w == 0.0:
        if asup is not None:
            bad.append("--w-along-sup 0 declared but a stage was built")
        if win != "swap":
            bad.append(f"--along-sup-windows {win} declared with --w-along-sup 0: a lever that is declared and does nothing")
        return bad
    if asup is None:
        return [f"--w-along-sup {w} declared but no stage was built"]
    got = asup.built_levers()
    if got["w_along_sup"] != w or got["along_sup_windows"] != win:
        bad.append(f"lever along_sup: declared (w {w}, windows {win}) but built {got}")
    if getattr(a, "along_head", "off") != "on" or getattr(model, "along_head", None) is None:
        bad.append(f"--w-along-sup {w} needs --along-head on (the head the term trains is not built): a lever that is declared and does nothing")
    if not (dag is not None and dag.active and dag.p > 0.0):
        bad.append(f"--w-along-sup {w} needs --dagger-p > 0: without swapped rows there is no speed gap (swap windows: no row; all windows: the label is 0.0 everywhere)")
    elif getattr(dag, "mode", "swap") != "swap":
        bad.append(f"--w-along-sup {w} needs --dagger-mode swap (this run has {dag.mode!r}): refused, not approximated")
    if enc is not None:
        bad.append("--w-along-sup is not supported with the LoRA encoder path (lora_step owns its loss): refused")
    if getattr(a, "wm_only", False) or getattr(a, "wm_windows", "train") == "wmonly":
        bad.append("--w-along-sup is refused with --wm-only / --wm-windows wmonly (O is not run)")
    if getattr(a, "recover_p", 0.0) > 0.0 or getattr(a, "t2_bank_p", 0.0) > 0.0:
        bad.append("--w-along-sup is refused beside --recover-p / --t2-bank-p (their batches carry no swap mask)")
    return bad


'''
sub('def declared_vs_built(a, cfg, model, opt, data_info, enc=None, ego=None, sched=None, dag=None, comp=None, rec=None, t2b=None) -> list:',
    HELP + 'def declared_vs_built(a, cfg, model, opt, data_info, enc=None, ego=None, sched=None, dag=None, comp=None, rec=None, t2b=None, asup=None) -> list:')
sub('    bad += bad_along(a, model, data_info)                                                        # PREREG_L2_B: --along-head read back from the BUILT model\n',
    '    bad += bad_along(a, model, data_info)                                                        # PREREG_L2_B: --along-head read back from the BUILT model\n'
    '    bad += bad_along_sup(a, asup, model, dag, enc)                                               # PREREG_L2_BS: --w-along-sup / --along-sup-windows read back from the BUILT stage\n')

# 6 main: build + gate
sub('    bad = declared_vs_built(a, cfg, model, opt, info, enc, ego, lr_at, dag, comp, rcv, t2b)\n',
    '    asup = make_along_sup(a)                                         # PREREG_L2_BS: None at --w-along-sup 0 (the loop runs no new line)\n'
    '    bad = declared_vs_built(a, cfg, model, opt, info, enc, ego, lr_at, dag, comp, rcv, t2b, asup)\n')

# 7 levers
sub('    levers["recover"] = rcv.built_levers() ',
    '    if asup is not None:                                              # PREREG_L2_BS: lever-ON launches only (a flag-off selfcheck.json / summary.json keeps its key set)\n'
    '        levers["along_sup"] = asup.built_levers()\n'
    '    levers["recover"] = rcv.built_levers() ')

# 8 loop
sub('    lead_on = cfg.lead_head == "on"                                # PREREG_LEVELHEAD_A2: off (the default) = the loop runs no new line\n',
    '    lead_on = cfg.lead_head == "on"                                # PREREG_LEVELHEAD_A2: off (the default) = the loop runs no new line\n'
    '    asup_int = {"n": 0}                                            # PREREG_L2_BS: rows that carried the term since the last log line\n'
    '    if asup is not None:\n'
    '        asup.attach(model)                                         # the hook is attached AFTER every probe (a probe copy never carries it)\n')
sub('                if lead_on:                                            # PREREG_LEVELHEAD_A2: the lead label of the LOGGED frame (clip index and step), taken BEFORE any ego stage',
    '                if asup is not None:                                   # PREREG_L2_BS: the LOGGED speed at NOW, taken BEFORE any ego stage (kin3[:, 0] of a swapped row is the own speed afterwards)\n'
    '                    asup_v = b["kin3"][:, 0].float().clone()\n'
    '                if lead_on:                                            # PREREG_LEVELHEAD_A2: the lead label of the LOGGED frame (clip index and step), taken BEFORE any ego stage')
sub('                if launch_on:                                          # ... and attached AFTER the stages (they return their own batch dict): the loss reads b["launch"]\n',
    '                if asup is not None:                                   # PREREG_L2_BS: dv_tgt = logged - own speed from the batch the loss will receive; swap windows: on the swapped rows (dag.last["sel"])\n'
    '                    asup_y, asup_ok = along_sup_labels(asup_v, b, asup.windows, dag.last.get("sel"))\n'
    '                    asup_int["n"] += int(asup_ok.sum())\n'
    '                if launch_on:                                          # ... and attached AFTER the stages (they return their own batch dict): the loss reads b["launch"]\n')
sub('            model.train()\n            if enc is None:\n',
    '            model.train()\n            if asup is not None:\n                asup.clear()\n            if enc is None:\n')
sub('                T = out["terms"]\n                if not torch.isfinite(T["total"]):',
    '                T = out["terms"]\n                if asup is not None:                                   # PREREG_L2_BS: the ONE loop line that adds the along head\'s own loss (a deleted line leaves the plan loss as the only teacher)\n'
    '                    T = asup.add(T, asup_y, asup_ok)\n'
    '                if not torch.isfinite(T["total"]):')
sub('                if launch_on:                                               # PREREG_V8F_LAUNCH_INTENT: per log interval (the steps since the last line)\n',
    '                if asup is not None:                                        # PREREG_L2_BS: rows that carried the term per log interval (a flag-off log line keeps its key set)\n'
    '                    rec["along_sup_n"] = asup_int["n"]\n'
    '                    asup_int["n"] = 0\n'
    '                if launch_on:                                               # PREREG_V8F_LAUNCH_INTENT: per log interval (the steps since the last line)\n')
io.open(P, "w", encoding="utf-8", newline="").write(src)
print("patched", hashlib.sha256(src.encode()).hexdigest())
