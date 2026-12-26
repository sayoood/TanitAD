"""DRY ONLY: C1's model_final.pt is no longer on disk (trkscore/arms/C1 holds only its sha file), so this builds the REAL-SIZE REFe (ViT-L, rank 32, 4 cams, 960x512) with RANDOM weights
(LoRA B randomised so every adapter gets a gradient).  Measures time / memory / plumbing on REAL pixels + REAL pool; says nothing about C1's numbers."""
import sys
from pathlib import Path
B = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(B))
import torch
import l3_train as T3
import l2_common as C
from model import REFe, REFeConfig

def fake_load(ckpt, sha, device="cpu", test_cfg=None):
    torch.manual_seed(0)
    m = REFe(REFeConfig.for_backbone("vitl16"))
    for n, p in m.named_parameters():
        if n.endswith((".A", ".B")):
            with torch.no_grad():
                p.add_(0.02 * torch.randn_like(p))
    return C.freeze_trunk(m), {}
C.load_c1 = fake_load
_sha = C.sha256_file
C.sha256_file = lambda p, *a, **k: _sha(p) if str(p).endswith((".csv", ".npz")) else "x"
sys.exit(T3.main(sys.argv[1:]))
