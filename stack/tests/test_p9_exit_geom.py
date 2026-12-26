"""P9 EXIT-GEOM (PREREG_P9_EXIT_GEOM.md section 6): synthetic clips only, CPU.  Each mutation arm must go RED."""
import os, sys, hashlib, tempfile, shutil
import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_PK = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "TanitAD Research Lab", "Architecture & Inference", "Research", "2026-12-04-refcv10-plan", "p9_exit")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
L = F = R = V = None   # bound by _p9geom_modules: the package lives outside stack/, so nothing is imported at module load
# MM 2026-12-06: a stack-only tree (the G-SUITE Thor / dev-box exports) cannot hold the package; skip ONLY then (the imports stay lazy)
pytestmark = pytest.mark.skipif(not os.path.isdir(_PK), reason="P9 EXIT-GEOM: research package outside stack/ is not in this tree: G-SUITE ships stack + taniteval only; the package's own tests run in a full checkout")


@pytest.fixture(autouse=True, scope="module")
def _p9geom_modules():
    global L, F, R, V
    if _PK not in sys.path:
        sys.path.insert(0, _PK)
    import p9geom_lib, p9geom_features, p9geom_run  # noqa: E401
    L, F, R, V = p9geom_lib, p9geom_features, p9geom_run, p9geom_lib.V
    yield


# ---- synthetic logs -------------------------------------------------------------------------------------------
def _log(yaw_fn, T=40.0, v=15.0):
    ts = np.arange(0, T, 0.01); yaw = yaw_fn(ts)
    x = np.cumsum(v * np.cos(yaw)) * 0.01; y = np.cumsum(v * np.sin(yaw)) * 0.01
    return ts, x, y, yaw, np.full_like(ts, v)


def _ramp(t, a, b, deg):
    return np.radians(deg) * np.clip((t - a) / (b - a), 0, 1)


EXIT = lambda t: _ramp(t, 10, 12, 20)                                   # +20 deg then straight
SBEND = lambda t: _ramp(t, 10, 12, 20) - _ramp(t, 12, 14, 20)           # +20 deg and back


def _feat(yaw_fn):
    ts, x, y, yaw, v = _log(yaw_fn)
    return F.event_features(1, 8.0, 10.0, 25.0, ts, x, y, yaw, v)[0]


# ---- checks (raise AssertionError; the mutation tests require that they do) ---------------------------------------
def check_split():
    sh = [hashlib.sha256(str(i).encode()).hexdigest()[:12] for i in range(2000)]
    sp = [L.split_of(s) for s in sh]
    assert 0.4 < sp.count("TUNE") / 2000 < 0.6 and sp == [L.split_of(s) for s in sh]


def check_features():
    fe, fs = _feat(EXIT), _feat(SBEND)
    assert abs(fe[1] - 20.0) < 1.0 and fe[2] < 1.0 and fe[4] == 1.0, fe           # exit: persistent heading, settled, consistent
    assert fs[1] < 2.0 and fs[4] < 0.8, fs                                         # S-bend: heading returns, signs flip


def check_labels():
    n = 100; t = np.arange(n) * 0.1; z = np.zeros(n, bool)
    cl = z.copy(); cl[20:30] = True
    assert L.label_event(1, 22, 40, t, cl, z) == 1
    assert L.label_event(1, 90, 99, t, cl, z) == -1          # CoT exit elsewhere in the clip: not NEG, not POS
    assert L.label_event(1, 22, 40, t, z, z) == 0            # no CoT exit anywhere: NEG
    assert L.label_event(-1, 22, 40, t, cl, z) == -1


def check_turn_exclusion():
    n = 40; t = np.arange(n) * 0.1; th = np.zeros(n); th[5:30] = 20.0
    z = np.zeros(n, bool); blk = np.zeros(n, bool); blk[10:12] = True
    ev, nv2, nd = L.clip_candidates(t, th, np.zeros(n, np.int64), np.zeros(n, np.int64), 1 << 14, 1 << 15, blk)
    assert len(ev) == 0
    ev, *_ = L.clip_candidates(t, th, np.zeros(n, np.int64), np.zeros(n, np.int64), 1 << 14, 1 << 15, z)
    assert len(ev) == 1


def _synth(seed, n=400, flip=False):
    r = np.random.default_rng(seed); y = (r.random(n) < 0.4).astype(int)
    X = r.normal(size=(n, 6)); X[:, 1] += (2.0 if not flip else -2.0) * y
    return X, y


def check_pipeline_uses_tune_only():
    Xt, yt = _synth(1); Xs, ys = _synth(2, flip=True)               # SCORE relation is the OPPOSITE of TUNE's
    folds = np.arange(len(yt)) % 5
    m, mu, sd, thr, _ = R.pipeline(Xt, yt, folds)
    assert R.auc(R.prob(m, mu, sd, Xs), ys) < 0.5                    # a fit/threshold on SCORE would read > 0.5


def check_shuffle_reads_chance():
    Xt, yt = _synth(1); Xs, ys = _synth(3); folds = np.arange(len(yt)) % 5
    _, sa, ok = R.shuffled_arm(Xt, yt, folds, Xs, ys, float(ys.mean()), n=20)
    assert ok and 0.4 <= sa <= 0.6, sa


def check_seal(tmp):
    p = os.path.join(tmp, "P.md"); body = b"# x\nbody\n\n## SEAL\n"
    h = hashlib.sha256(body).hexdigest()
    open(p, "wb").write(body + f"sha256: {h}\n".encode()); open(p.replace(".md", ".sha256"), "w", encoding="utf-8").write(h + "  P.md\n")
    assert L.verify_seal(p) == h
    open(p, "ab").write(b"")                                         # untouched stays valid
    b = open(p, "rb").read().replace(b"body", b"b0dy"); open(p, "wb").write(b)
    L.verify_seal(p)                                                  # must raise on tamper (RuntimeError)


# ---- tests ------------------------------------------------------------------------------------------------
def test_clean_split():            check_split()
def test_clean_features():         check_features()
def test_clean_labels():           check_labels()
def test_clean_turn_exclusion():   check_turn_exclusion()
def test_clean_tune_only():        check_pipeline_uses_tune_only()
def test_clean_shuffle_chance():   check_shuffle_reads_chance()


def test_seal_tamper_refused(tmp_path):
    with pytest.raises(RuntimeError):
        check_seal(str(tmp_path))


def test_mut_split_all_tune(monkeypatch):
    monkeypatch.setattr(L, "split_of", lambda s: "TUNE")
    with pytest.raises(AssertionError): check_split()


def test_mut_net_turn_at_run_end(monkeypatch):
    monkeypatch.setattr(F, "NET_H", 0.0)
    with pytest.raises(AssertionError): check_features()


def test_mut_unsigned_curvature(monkeypatch):
    monkeypatch.setattr(F, "SIGNED_CURV", False)
    with pytest.raises(AssertionError): check_features()


def test_mut_neg_includes_cot_elsewhere(monkeypatch):
    orig = L.label_event
    monkeypatch.setattr(L, "label_event", lambda s, a, b, t, cl, cr: 0 if orig(s, a, b, t, cl, cr) == -1 else orig(s, a, b, t, cl, cr))
    with pytest.raises(AssertionError): check_labels()


def test_mut_turn_exclusion_off(monkeypatch):
    monkeypatch.setattr(V, "EVAL_TURN_EXCLUSION", False)
    with pytest.raises(AssertionError): check_turn_exclusion()


def test_mut_fit_on_score_leak(monkeypatch):
    # the mutant: the pipeline is handed the SCORE data as its "TUNE" set -> AUC on the opposite-relation SCORE reads > 0.5
    Xt, yt = _synth(1); Xs, ys = _synth(2, flip=True); folds = np.arange(len(ys)) % 5
    m, mu, sd, thr, _ = R.pipeline(Xs, ys, folds)
    assert not R.auc(R.prob(m, mu, sd, Xs), ys) < 0.5


def test_mut_shuffle_fed_true_labels():
    Xt, yt = _synth(1); Xs, ys = _synth(3); folds = np.arange(len(yt)) % 5
    _, sa, ok = R.shuffled_arm(Xt, yt, folds, Xs, ys, float(ys.mean()), permute=False, n=4)
    assert not ok and sa > 0.6, sa                                    # true labels must NOT read chance: the G3 gate goes RED
