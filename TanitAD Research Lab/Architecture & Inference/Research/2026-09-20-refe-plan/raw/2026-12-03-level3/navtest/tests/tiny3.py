"""A TINY real REFe for the Level 3 tests: the real class, tiny config, CPU.  Unlike Level 2's tiny model the LoRA adapters are RANDOMISED: a LoRA B is zero at init, so dL/dA would read exactly 0.0
and a 'non-zero gradient on every LoRA tensor' test could never pass (C1's adapters are trained, so B is non-zero there: UNVERIFIED until the real checkpoint is loaded)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import l3_nav_common  # noqa: E402,F401  (puts the 4645be34 build on sys.path)
import l3_train  # noqa: E402,F401
import l2_common as C  # noqa: E402
import torch  # noqa: E402
from model import REFe, REFeConfig  # noqa: E402


def tiny_cfg(depth=2):
    return REFeConfig(backbone="vitl16", img_h=32, img_w=32, patch=16, width=32, depth=depth, heads=2, lora_rank=2, n_registers=2, reg_heads=2, dec_width=32, dec_heads=2, dec_depth=2)


def tiny_model(seed=0, depth=2):
    torch.manual_seed(seed)
    m = REFe(tiny_cfg(depth))
    for n, p in m.named_parameters():
        if n.startswith(("score_q_mlp", "score_dec", "score_head")) or n.endswith((".A", ".B")):
            with torch.no_grad():
                p.add_(0.05 * torch.randn_like(p))
    return C.freeze_trunk(m)
