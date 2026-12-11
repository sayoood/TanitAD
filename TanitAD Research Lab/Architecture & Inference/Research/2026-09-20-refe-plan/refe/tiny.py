"""A TINY real REFe (the real class, tiny config) for the Level 2 tests: no checkpoint, no GPU, < 30 MB."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import l2_common as C  # noqa: E402,F401
import torch
from model import REFe, REFeConfig


def tiny_cfg():
    return REFeConfig(backbone="vitl16", img_h=32, img_w=32, patch=16, width=32, depth=1, heads=2, lora_rank=2, n_registers=2, reg_heads=2, dec_width=32, dec_heads=2, dec_depth=2)


def tiny_model(seed=0):
    torch.manual_seed(seed)
    m = REFe(tiny_cfg())
    # a trained-looking scorer: randomise the head so logits are not all equal
    for n, p in m.named_parameters():
        if n.startswith(("score_q_mlp", "score_dec", "score_head")):
            with torch.no_grad():
                p.add_(0.05 * torch.randn_like(p))
    return C.freeze_trunk(m)
