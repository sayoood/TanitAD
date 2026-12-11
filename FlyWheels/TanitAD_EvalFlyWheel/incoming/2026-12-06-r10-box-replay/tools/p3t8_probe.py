"""MM 2026-12-06: why does test_p3_wpi_reach::test_8 read four EQUAL losses on Thor (aarch64) while it passes on the dev box? Runs the test's own
fixtures and prints the four losses + whether the wp_index MLP output reaches the decoder at all (a forward hook). Run from <tree>/stack/tests
with PYTHONPATH = <pyt>:<tree>/stack:<tree>/stack/scripts:<tree>/stack/tests."""
import sys

import torch
SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5

sys.path.insert(0, ".")
import test_p3_wpi_reach as M  # noqa: E402
from _p3_rig import batch_for, load_trainer  # noqa: E402

T = load_trainer()
_a, cfg, model = M._fresh(T, gate=0.5)
print("wp_index_cfg", getattr(model.core.decoder, "wp_index_cfg", None))
hits = []
for i, ly in enumerate(model.core.decoder.layers):
    ly.wp_index.register_forward_hook(lambda m, inp, out, i=i: hits.append((i, tuple(out.shape) if hasattr(out, "shape") else type(out).__name__,
                                                                            float(out.abs().sum()) if hasattr(out, "abs") else None)))
    gates = [n for n, _ in ly.named_parameters() if "gate" in n]
    print("layer", i, "gate params", gates[:4], [float(p.detach().abs().sum()) for n, p in ly.named_parameters() if "gate" in n][:4])
g = torch.Generator().manual_seed(5)
with torch.no_grad():
    for ly in model.core.decoder.layers:
        ly.wp_index.mlp[2].weight.copy_(torch.randn(ly.wp_index.mlp[2].weight.shape, generator=g) * SCALE)
batch = batch_for(T, cfg)
model.eval()
vals = {}
for mode in ("geom", "shuffle", "const", "zero"):
    saved = [p.detach().clone() for ly in model.core.decoder.layers for p in ly.wp_index.mlp[2].parameters()]
    if mode == "zero":
        with torch.no_grad():
            for ly in model.core.decoder.layers:
                ly.wp_index.mlp[2].weight.zero_(); ly.wp_index.mlp[2].bias.zero_()
    else:
        model.core.decoder.wp_index_cfg.mode = mode
    torch.manual_seed(11)
    hits.clear()
    with torch.no_grad():
        vals[mode] = float(T.compute_losses_v3(model, batch, "cpu", mode="diffusion")["loss"])
    print(mode, vals[mode], "wp_index calls", len(hits), hits[:1])
    model.core.decoder.wp_index_cfg.mode = "geom"
    i = 0
    with torch.no_grad():
        for ly in model.core.decoder.layers:
            for p in ly.wp_index.mlp[2].parameters():
                p.copy_(saved[i]); i += 1
model.core.decoder.wp_index_cfg.mode = "geom"
print("SCALE", SCALE, "deltas", {k: vals[k] - vals["geom"] for k in vals}, "torch", torch.__version__, "equal geom/shuffle", vals["geom"] == vals["shuffle"], "geom/const", vals["geom"] == vals["const"])
