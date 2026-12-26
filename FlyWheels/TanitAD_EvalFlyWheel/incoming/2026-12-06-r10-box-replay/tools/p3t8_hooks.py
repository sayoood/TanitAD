"""MM 2026-12-06: which submodules of the decoder layers fire (via __call__) during test_8's compute_losses_v3? Run like p3t8_probe.py."""
import sys

import torch

sys.path.insert(0, ".")
import test_p3_wpi_reach as M  # noqa: E402
from _p3_rig import batch_for, load_trainer  # noqa: E402

T = load_trainer()
_a, cfg, model = M._fresh(T, gate=0.5)
fired = {}
seen = []
h = model.core.decoder.layers[-1].cross_agent.register_forward_hook(lambda m, i, o: seen.append(torch.cat([t.detach().reshape(-1).float() for t in (o if isinstance(o, (tuple, list)) else (o,)) if torch.is_tensor(t)])))
print("hooks on cross_agent", len(model.core.decoder.layers[-1].cross_agent._forward_hooks))
for li, ly in enumerate(model.core.decoder.layers):
    for name, mod in ly.named_modules():
        mod.register_forward_hook(lambda m, i, o, k=f"L{li}.{name or '<layer>'}": fired.__setitem__(k, fired.get(k, 0) + 1))
batch = batch_for(T, cfg)
model.eval()
torch.manual_seed(11)
with torch.no_grad():
    T.compute_losses_v3(model, batch, "cpu", mode="diffusion")
print("seen", len(seen), [x.shape for x in seen][:3])
print("decoder type", type(model.core.decoder).__name__, "n layers", len(model.core.decoder.layers))
print(sorted(fired.items()))
print("cross_agent in layer:", [hasattr(ly, "cross_agent") for ly in model.core.decoder.layers])
