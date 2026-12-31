"""Needs the A1 EMA-12,478 checkpoint (env L7NS4B_A1_CKPT): strict load of the pinned module list with A1's dims, parameter counts, finite forward on random scene tensors, a non-zero
gradient on EVERY parameter with A1's trained gates (G-LIVE's reality check), and the md5 pin."""
import hashlib
import os

import pytest
import torch

pytest.importorskip("timm")
CK = os.environ.get("L7NS4B_A1_CKPT", "")
pytestmark = pytest.mark.skipif(not (CK and os.path.exists(CK)), reason="L7NS4B_A1_CKPT not set")

import l7ns4b_scoredec as SD  # noqa: E402


@pytest.fixture(scope="module")
def sd():
    return SD.ScoreDec.from_checkpoint(CK)


def test_md5_pin():
    h = hashlib.md5()
    with open(CK, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    assert h.hexdigest() == "0dcb5056cde01233cb43185d52cb0118"


def test_param_count_matches_the_checkpoint_key_shapes(sd):
    n = sum(p.numel() for p in sd.parameters())
    assert n == 13_827_880, n                                                                         # MEASURED 2026-12-05 on the EMA-12,478 checkpoint (CPU load)
    print("score_dec params", n)
    assert len(sd.layers) == 4 and len(sd.adaln) == 4 and sd.layers[0].cross.num_heads == 8


def test_forward_finite_and_every_parameter_gets_a_nonzero_gradient_with_a1s_gates(sd):
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    b, n = 2, 32
    sc = dict(kv=r(b, 416, 384), cond=r(b, 384), agents=r(b, 300, 384), agent_pad=torch.zeros(b, 300, dtype=torch.bool), bev=r(b, 96, 120, 64), phi=r(b, n, 17), x=r(b, n, 8, 2) * 5,
              t=torch.zeros(b))
    sd.zero_grad(set_to_none=True)
    q = sd(sc["x"], sc["kv"], sc["cond"], sc["agents"], sc["agent_pad"], sc["bev"], sc["phi"], sc["t"])
    assert q.shape == (b, n, 384) and torch.isfinite(q).all()
    q.pow(2).mean().backward()
    zero = [nm for nm, p in sd.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    print("zero-grad parameters under A1's trained weights:", zero)
    assert zero == [], zero
