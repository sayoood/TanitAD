import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
# the gate has no default launch_gate dir (MM 2026-12-04): the TESTS use the L7-NS-2 snapshot, named here; a MINT must point at the tip
os.environ.setdefault("L7NS4_LAUNCH_GATE_DIR", "C:/Users/Admin/l7ns2_work/gpu/lgs_tree/stack/scripts")
CODE = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
if CODE not in sys.path:
    sys.path.insert(0, CODE)
for _d in ("E:/Projects/TanitAD-artifacts/mm/x2pod/l7ns1_build/code", "E:/Projects/TanitAD-artifacts/mm/x2pod/fanhead_build/code"):
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.append(_d)

for _d in os.environ.get("L7NS4B_STACK", "").split(os.pathsep):           # Stage B tests need the tip's stack/ (tanitad.refs.refc) and tests/_refcv8_rig.py
    if _d and os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import l7ns4_head as H  # noqa: E402


class StandInCi:
    """Same two names as navsim_ci: a real percentile log-cluster bootstrap (B small in tests)."""
    AGG_SINGLE_STAGE = "single"

    @staticmethod
    def log_cluster_bootstrap(x, clusters, *, aggregation, n_boot=2000, seed=0, official_value=None, **k):
        x = np.asarray(x, np.float64)
        logs = sorted(set(clusters))
        idx = {l: np.flatnonzero(np.asarray(clusters) == l) for l in logs}
        rng = np.random.default_rng(seed)
        ms = []
        for _ in range(min(n_boot, 300)):
            pick = rng.integers(0, len(logs), len(logs))
            ms.append(np.concatenate([x[idx[logs[i]]] for i in pick]).mean())
        return {"status": "OK", "point": float(x.mean()), "lo": float(np.percentile(ms, 2.5)), "hi": float(np.percentile(ms, 97.5)), "n_clusters": len(logs)}


@pytest.fixture
def ci():
    return StandInCi()


def make_cfg(**over):
    d = dict(arm="a-sub", seed=0, k_pick=4, k_train=6, m_grid=(0.0, 0.02), w_nc=1.0, w_dac=1.0, w_ttc=1.0, w_c=1.0, w_ep=1.0, w_ddc=1.0, gamma=2.0, lr=1e-3, wd=0.01,
             batch_tokens=8, epochs=3, saved_epochs=(0, 1, 3), hidden1=16, hidden2=8, dropout=0.1, rank_key="sel_score_v3")
    d.update(over)
    return H.HeadCfg.from_dict(d)


def synth(n=24, k=6, seed=0, signal=True):
    """Fixture: features carry the labels (so a trained head can learn), labels in [0,1] with the real value sets."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k, H.N_FEATURES)).astype(np.float32)
    Y = np.zeros((n, k, 7), np.float32)
    for j in range(5):
        Y[..., j] = (X[..., j] > 0).astype(np.float32) if signal else rng.integers(0, 2, (n, k)).astype(np.float32)
    Y[..., 3] = 1.0
    Y[..., 4] = np.clip(0.5 + 0.3 * X[..., 4], 0, 1)
    Y[..., 5] = rng.integers(0, 3, (n, k)) / 2.0
    Y[..., 6] = H.expected_pdms(Y[..., :5])
    return X, Y, np.ones((n, k), bool), np.zeros(n, np.int64)
