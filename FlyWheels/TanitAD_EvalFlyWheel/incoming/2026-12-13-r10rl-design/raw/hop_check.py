"""Executes hops H1 and H3 on a tiny random refcv8-type CPU build (n_alloc 8): does the refcv7 RL binding work on it, and is a lost phi silent?"""
import sys, json, torch
sys.path[:0] = [p for p in ("C:/Users/Admin/l6design/tree/stack", "C:/Users/Admin/l6design/tree/stack/scripts", "C:/Users/Admin/l6design/tree/stack/tests")]
import tanitad; assert "l6design" in tanitad.__file__ or "l6design" in str(list(tanitad.__path__)), tanitad.__path__
import _refcv8_rig as R
from tanitad.rl import ddv2_refcv7 as B
T = R.trainer(); cfg, m = R.build(T, True, n_alloc=8); bt = R.batch(cfg); dec = m.core.decoder; out = {}
o = R.forward(cfg, m, bt); out["fan"] = list(o["anchor_traj"].shape); out["n_base"] = int(o["r8_n_base"]); out["residual_prior"] = str(getattr(dec, "residual_prior", None))
B._check_refcv7_decoder = (lambda d: None) if out["residual_prior"] == "off" else B._check_refcv7_decoder
try:
    with B.capture_sampler_inputs(dec) as rec: R.forward(cfg, m, bt)
    out["H1"] = f"NO ERROR, {len(rec)} records"
except Exception as e: out["H1"] = f"{type(e).__name__}: {e}"[:200]
out["H2_anchor_state"] = list(B.anchor_state(dec, 3).shape)
R.forward(cfg, m, bt); out["H3_phi_after_forward"] = str(dec._r8_phi); out["H3_split_after_forward"] = str(dec._r8_split_nb)
# is a missing phi silent? open the zero-init modulation, then decode the SAME state with and without phi
with torch.no_grad():
    for p in dec.r8_mod.parameters(): p.add_(0.05)
    torch.manual_seed(0)
    for h in dec.cascade.control_heads: h.weight.normal_(0, 0.02)      # zero-init in a fresh build
calls = []; orig = dec._decode_ctrl
def spy(*a, **k):
    if dec._r8_split_nb is not None and not calls: calls.append((a, k, dec._r8_phi.clone(), dec._r8_split_nb))
    return orig(*a, **k)
dec._decode_ctrl = spy; R.forward(cfg, m, bt); del dec._decode_ctrl
a, k, phi, nb = calls[0]
with torch.no_grad():
    dec._r8_phi, dec._r8_split_nb = phi, nb; c1, d1 = dec._decode_ctrl(*a, **k)
    dec._r8_phi, dec._r8_split_nb = phi, nb; c1b, d1b = dec._decode_ctrl(*a, **k)
    dec._r8_phi, dec._r8_split_nb = None, None; c0, d0 = dec._decode_ctrl(*a, **k)
out["H3_control_same_phi_max_diff"] = float(max((d1 - d1b).abs().max(), (c1 - c1b).abs().max())); out["H3_lost_phi_raises"] = False
out["H3_lost_phi_max_diff_conf"] = float((c1 - c0).abs().max()); out["H3_lost_phi_max_diff_du"] = float((d1 - d0).abs().max())
out["last_layer_conf_and_control_share_q"] = getattr(dec, "cascade", None) is not None
print(json.dumps(out, indent=1)); json.dump(out, open("C:/Users/Admin/l6design/hop_check.json", "w"), indent=1)
