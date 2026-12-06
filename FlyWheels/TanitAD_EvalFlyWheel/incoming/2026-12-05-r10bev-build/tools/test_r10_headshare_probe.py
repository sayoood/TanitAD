"""Known-value tests for r10_headshare_probe.evaluate on a tiny model (CPU). Controls: a head-only term at w 0 gives head share EXACTLY 0;
the analytic share matches; the verdict flips at the 0.5 limit; a model whose head gets no grad is refused."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r10_headshare_probe as H  # noqa: E402


class Tiny(torch.nn.Module):
    def __init__(self, detach_head=False):
        super().__init__()
        self.trunk = torch.nn.Linear(4, 4, bias=False)
        self.r10_bev_sem = torch.nn.Linear(4, 1, bias=False)
        self._w_bev = 1.0
        self.detach_head = detach_head
        with torch.no_grad():
            self.trunk.weight.copy_(torch.eye(4))
            self.r10_bev_sem.weight.fill_(1.0)


def losses_for(m, x):
    def run():
        h = m.trunk(x)
        rest = (h ** 2).sum()
        head_in = h.detach() if m.detach_head else h
        term = m.r10_bev_sem(head_in).sum()
        return {"loss": rest + m._w_bev * term}
    return run


def test_zero_weight_reads_exactly_zero_head_share():
    m = Tiny()
    x = torch.ones(1, 4)
    r = H.one(m, losses_for(m, x), "_w_bev", 0.0, "r10_bev_sem")
    assert r["head_norm"] == 0.0 and r["head_share_sq"] == 0.0


def test_share_matches_the_analytic_value():
    m = Tiny()
    x = torch.ones(1, 4)
    w = 3.0
    r = H.one(m, losses_for(m, x), "_w_bev", w, "r10_bev_sem")
    head_g2 = 4 * w ** 2                       # d(w * sum(W h))/dW = w * h, h = 1s
    trunk_g = torch.full((4, 4), 2.0) + w * torch.ones(4, 4)   # rest: 2 h x^T ; term: w * W^T x^T
    g2 = head_g2 + float((trunk_g ** 2).sum())
    assert math.isclose(r["head_share_sq"], head_g2 / g2, rel_tol=1e-6)


def test_verdict_flips_at_the_limit():
    m = Tiny(detach_head=True)                 # the term reaches only the head: its share -> 1 as w grows (with the trunk path it caps near 0.2)
    x = torch.ones(1, 4)
    lo = H.evaluate(m, [losses_for(m, x)], "_w_bev", 0.5, "r10_bev_sem")
    hi = H.evaluate(m, [losses_for(m, x)], "_w_bev", 1000.0, "r10_bev_sem")
    assert lo["verdict"] == "PASS" and lo["mean_head_share_sq_at_w_cal"] < 0.5
    assert hi["verdict"] == "BLOCK" and hi["mean_head_share_sq_at_w_cal"] > 0.5


def test_head_without_grad_is_refused():
    m = Tiny()
    x = torch.ones(1, 4)
    for p in m.r10_bev_sem.parameters():
        p.requires_grad_(False)
    with pytest.raises(SystemExit):
        H.evaluate(m, [losses_for(m, x)], "_w_bev", 5.0, "r10_bev_sem")
