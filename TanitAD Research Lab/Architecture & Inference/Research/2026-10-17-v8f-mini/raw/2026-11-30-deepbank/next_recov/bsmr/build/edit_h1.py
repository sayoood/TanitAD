"""edit_h1.py -- hand edit of headfit.py (PREREG_L2_BSM beside read "the head fit on training rows, own-code rows and teacher-forced rows apart"):
 * the BSM arms are built from tree_bsm (RH_TREE overrides), the others from tree_bs;
 * wrappers on the LIVE copy of the model capture T's own code (`_code_pred`'s output) and the code O reads (the `code` argument of `run_o`) once per loss call (exactly one of each, or the fit raises: the prereg's own rule for the trainer's mask);
 * a row is an OWN-CODE row when O's read equals T's own code in every entry, else a TEACHER-FORCED row; the pooled fit is unchanged and two more fits are reported apart (`own_code_rows`, `teacher_forced_rows`)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed  # noqa: E402

P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/headfit.py"

ed.sub(P, "def controls_of(dv_tgt):", '''def own_row_mask(read, own):
    """[B] bool: True where the code O read equals T's own code in EVERY entry of the row (an own-code row), False where O read something else (a teacher-forced row).  read, own: arrays / tensors of shape [B, ...] (equal shapes)"""
    import numpy as np
    r, o = np.asarray(read), np.asarray(own)
    if r.shape != o.shape or r.ndim < 1:
        raise ValueError(f"O's read {r.shape} and T's own code {o.shape} differ in shape")
    return (r == o).reshape(r.shape[0], -1).all(axis=1)


def split_stats(dv_hat, dv_tgt, own):
    """the head fit apart on the own-code rows and on the teacher-forced rows (own: [n] bool, aligned with dv_hat / dv_tgt).  A part with fewer than 2 rows reads {"n": n, "not_fitted": reason}, never a number made of nothing."""
    import numpy as np
    h, y, o = np.asarray(dv_hat, np.float64).reshape(-1), np.asarray(dv_tgt, np.float64).reshape(-1), np.asarray(own, bool).reshape(-1)
    assert h.shape == y.shape == o.shape, (h.shape, y.shape, o.shape)
    out = {}
    for name, m in (("own_code_rows", o), ("teacher_forced_rows", ~o)):
        out[name] = fit_stats(h[m], y[m]) if int(m.sum()) > 1 else {"n": int(m.sum()), "not_fitted": "fewer than 2 rows of this kind"}
    out["split"] = {"n_own_code": int(o.sum()), "n_teacher_forced": int((~o).sum()), "rule": "a row is OWN-CODE when the code O read equals T's own code (model._code_pred of run_t's output) in every entry, else TEACHER-FORCED (the label code)"}
    return out


def controls_of(dv_tgt):''')

ed.sub(P, '    TREE = os.environ.get("RH_TREE", DB + "/tree_bs")\n', '    TREE = os.environ.get("RH_TREE", DB + ("/tree_bsm" if arm.startswith("BSM") else "/tree_bs"))          # BSM arms carry `--along-sup-code`, a flag only tree_bsm parses\n')

ed.sub(P, '    asup = T.AlongSup(1.0, "swap").attach(m)\n    hs, ys, idxs, base_rows, applies = [], [], [], set(), 0\n',
       '''    import inspect
    asup = (T.AlongSup(1.0, "swap", "any") if "code" in inspect.signature(T.AlongSup).parameters else T.AlongSup(1.0, "swap")).attach(m)          # the fit reads dv_hat only; the trainer's own mask is not used here
    cc = {"own": [], "read": []}
    o_cp, o_ro = m._code_pred, m.run_o

    def cp(out, *a_, **k_):
        c = o_cp(out, *a_, **k_)
        cc["own"].append(c.detach().cpu().clone())
        return c

    def ro(*a_, **k_):
        code = k_["code"] if "code" in k_ else a_[5]
        cc["read"].append(code.detach().cpu().clone())
        return o_ro(*a_, **k_)
    m._code_pred, m.run_o = cp, ro
    hs, ys, idxs, base_rows, applies = [], [], [], set(), 0
    own_flags = []
''')
ed.sub(P, "                asup.clear()\n                m.loss(b2, p_gt=0.5, gen=torch.Generator().manual_seed(7))\n",
       "                asup.clear()\n                cc[\"own\"].clear()\n                cc[\"read\"].clear()\n                m.loss(b2, p_gt=0.5, gen=torch.Generator().manual_seed(7))\n"
       "                if len(cc[\"own\"]) != 1 or len(cc[\"read\"]) != 1:\n                    raise RuntimeError(f\"T's own code was captured {len(cc['own'])} times and O's read {len(cc['read'])} times in the loss (expected exactly 1 of each)\")\n"
       "                own_row = torch.as_tensor(own_row_mask(cc[\"read\"][0].numpy(), cc[\"own\"][0].numpy()))\n")
ed.sub(P, "                ys.append(y.double().cpu()[keep].numpy())\n", "                ys.append(y.double().cpu()[keep].numpy())\n                own_flags.append(own_row[keep].numpy())\n")
ed.sub(P, "    st = fit_stats(h, y)\n", "    st = fit_stats(h, y)\n    sp = split_stats(h, y, np.concatenate(own_flags))\n")
ed.sub(P, '"strict_load_ok": strict_ok, **st, "controls": ctl,', '"strict_load_ok": strict_ok, **st, **sp, "controls": ctl,')
print("edit_h1 done")
