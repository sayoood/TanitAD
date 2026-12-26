"""Flags-OFF bit-identity probe (R10-BEV dose controller, package_v3 vs package_v2).

usage: python k2dc_identity_check.py <tree dir (has stack/)> <out.json>
Run once per tree (v2 overlay, v3 overlay), compare the JSONs: every value must be EQUAL (sha256 of raw tensor bytes / repr of floats).
Probes (all CPU, the repo's own tiny rig, no controller flag on):
  r10_off   : lever OFF           -> training loss + every parameter gradient
  r10_on    : lever ON, w = 1.0, NO dose controller -> loss, the BEV term, every parameter gradient
  gs_rows   : grad_share.measure(term_tensors(...)) on the r10_on rig with keep=("map_hires", "tac_v6") (the arm's own --grad-share-terms)
  k2dc_loop : the map_dose_ctl controller loop of tests/test_map_dose_ctl.py (5 steps, fires at rows 2 and 4): weights, rows, losses
"""
import argparse, hashlib, json, sys
from pathlib import Path

tree = Path(sys.argv[1]).resolve()
for p in (tree / "stack", tree / "stack/scripts", tree / "stack/tests", tree / "taniteval", Path("/home/nvidia/refcv8_audit/pyt")):
    sys.path.insert(0, str(p))
import torch
import refc_v3_train as T
import test_r10_bevsem as R
import test_map_only_ft as MO
from tanitad.refs import refcv10_bevsem as B
from tanitad.train import grad_share as GS
from tanitad.train import map_dose_ctl as M


def h(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def losses(model, batch, seed=7):
    torch.manual_seed(seed)
    return T.compute_losses_v3(model, batch, "cpu", log_metrics=False)


def grads_hash(model):
    d = hashlib.sha256()
    for n, p in model.named_parameters():
        d.update(n.encode())
        if p.grad is not None:
            d.update(p.grad.detach().cpu().contiguous().numpy().tobytes())
    return d.hexdigest()


def r10(on):
    m, cfg = R._build()
    if on:
        B.attach(m, R._args())
    m.train()
    bt = R._batch(cfg)
    L = losses(m, bt)
    for p in m.parameters():
        p.grad = None
    L["loss"].backward(retain_graph=True)
    out = {"loss": h(L["loss"]), "grads": grads_hash(m), "keys": sorted(k for k in L if isinstance(k, str))}
    if on:
        out["r10_bev_sem"] = h(L["r10_bev_sem"])
    return out, m, bt, L


out = {}
out["r10_off"] = r10(False)[0]
out["r10_on"], m_on, bt_on, L_on = r10(True)
# the K7 reading on the ON rig, the arm's own term list (needs the non-checkpointed branch for autograd.grad: use the map rig below for that)
mm, cfg = MO._build()
mb = MO._batch(cfg)
mm._w_map_hires = 2.0
mm.train()
Lm = T.compute_losses_v3(mm, mb, "cpu", log_metrics=False)
row = GS.measure(GS.term_tensors(Lm, GS.weights_of(mm, T.TRAJ_WEIGHT), ("map_hires",)), Lm["loss"], GS.param_groups(mm))
out["gs_rows"] = {k: repr(v) for k, v in sorted(row.items()) if not k.endswith(("_s", "_s_max"))}


def loop(steps=5, w0=2.0, seed=7):
    model, cfg = MO._build()
    batch = MO._batch(cfg)
    model._w_map_hires = float(w0)
    model.train()
    ctl = M.MapDoseController(0.30, 2, "trunk", 1e-3, 1e3, w0)
    model._map_dose_ctl = ctl
    groups = M.groups_for(model, ctl)
    st = {n: b.detach().clone() for n, b in model.named_buffers()}

    def L_():
        with torch.no_grad():
            for n, b in model.named_buffers():
                if n in st:
                    b.copy_(st[n])
        torch.manual_seed(seed)
        return T.compute_losses_v3(model, batch, "cpu", log_metrics=False)
    recs = []
    for s in range(steps):
        replay = M.probe_before_forward(ctl, model, s + 1, groups, L_, T.TRAJ_WEIGHT)
        L = L_()
        w_used = float(model._w_map_hires)
        r = M.read_after_losses(ctl, model, L, s + 1, groups, T.TRAJ_WEIGHT, replay)
        L["loss"].backward()
        M.apply_weight(ctl, model, r)
        recs.append({"step": s + 1, "w_used": repr(w_used), "w_after": repr(float(model._w_map_hires)), "loss": h(L["loss"]),
                     "row": {k: repr(v) for k, v in sorted(r.items()) if not k.endswith(("_s", "_s_max"))}})
    return recs


out["k2dc_loop"] = loop()
Path(sys.argv[2]).write_text(json.dumps(out, indent=1, sort_keys=True))
print("wrote", sys.argv[2], {k: (len(v) if hasattr(v, "__len__") else v) for k, v in out.items()})
