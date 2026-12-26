"""Tests for headread_ctx.py (ADD177 Q3). Identity control: --ctx 1 reproduces headread.py's banked AXRK result; deliberate regressions must differ.
Run (CPU, about 2 min, needs out_ctx1/AXRK_s0 and out_ctx3/AXRK_s0 from the runs of the card's note):
  C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -B -m pytest -q test_headread_ctx.py -p no:cacheprovider   (from this folder)"""
import json, os, sys
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import pytest
import headread as H
import headread_ctx as C

BANK = HERE + "/out"
J = lambda p: json.load(open(p))


def test_headread_py_unedited():
    assert H.sha(HERE + "/headread.py") == C.HEADREAD_SHA


def test_pseudo_seeds_added_not_changed():
    assert H.PSEUDO["AXRK_s0"] == 9009 and H.PSEUDO["AXRK4_s1"] == 9014 and H.PSEUDO["AXC1_s0"] == 9015 and H.PSEUDO["AXC1_s1"] == 9016


def test_context_out_of_range_refused():
    with pytest.raises(AssertionError):
        C.main(["extract", "AXRK_s0", "--ctx", "4"])


def _model_and_clip(run="AXRK_s0", nclip=2):
    import torch
    H.check_pins()
    sys.path.insert(0, H.WUA)
    import wua_extract as WX
    pp = H.paths(run)
    ij = HERE + "/_test_inputs.json"
    json.dump({"inputs/RH_s%d/ckpt_last.pt" % H.PSEUDO[run]: {"sha256": H.sha(pp["stripped"])}}, open(ij, "w"))
    WX.CK[H.PSEUDO[run]] = pp["stripped"]; WX.INPUTS = ij
    torch.set_num_threads(2)
    m, _ = WX.load(H.PSEUDO[run])
    man = [json.loads(l) for l in open(WX.CACHE + "/eval/manifest.jsonl")]
    clips = sorted(r["clip"] for r in man)[:nclip]
    items = []
    with torch.no_grad():
        for c in clips:
            d = torch.load("%s/eval/clips/%s.pt" % (WX.CACHE, c), map_location="cpu", weights_only=False)
            adapt = m._encode({"feats": d["pool4x10"].float()[None]})[0]
            z1 = m.wm.z1(adapt[None])[0]
            items.append((z1, torch.stack([d["a"].float(), d["yaw_rate"].float()], -1)))
    return WX, m, items, ij


@pytest.fixture(scope="module")
def real():
    pp = H.paths("AXRK_s0")
    if not os.path.exists(pp["stripped"]):
        pytest.skip("AXRK_s0 checkpoint not on this machine")
    WX, m, items, ij = _model_and_clip()
    yield WX, m, items
    os.remove(ij)


def test_ctx1_rollouts_bit_identical_to_pinned_and_ctx3_differs(real):
    WX, m, items = real
    r1, r3, r2 = C.make_rollouts(WX, 1), C.make_rollouts(WX, 3), C.make_rollouts(WX, 2)
    n_same = n_diff = n_2v3 = 0
    for z1, act in items:
        for t in (10, 20):
            ref, a1, a3, a2 = WX.rollouts(m.wm, z1, act, t), r1(m.wm, z1, act, t), r3(m.wm, z1, act, t), r2(m.wm, z1, act, t)
            assert set(ref) == set(a1) == set(a3)
            for k in ref:
                if ref[k] is None:
                    assert a1[k] is None and a3[k] is None; continue
                assert np.array_equal(ref[k], a1[k])                    # identity control: bitwise
                n_same += 1
                if k[1:] in ((1, 10), (2, 5)):
                    n_diff += int(not np.array_equal(ref[k], a3[k]))    # deliberate regression: the training form must change the states
                    n_2v3 += int(not np.array_equal(a2[k], a3[k]))
    assert n_same > 0 and n_diff > 0 and n_2v3 > 0


def test_first_step_equal_between_contexts(real):
    """step h = 0 has one state in the history under any context: a k = 1 roll must be identical (the card's c2 logic on the reader side)."""
    import torch
    WX, m, items = real
    z1, act = items[0]
    a_sc = m.wm.scale_actions(act[10:40])
    with torch.no_grad():
        x1 = m.wm.stack.rollout(1, z1[10][None], a_sc[:1][None], context=1)
        x3 = m.wm.stack.rollout(1, z1[10][None], a_sc[:1][None], context=3)
        y1 = m.wm.stack.rollout(1, z1[10][None], a_sc[:3][None], context=1)
        y3 = m.wm.stack.rollout(1, z1[10][None], a_sc[:3][None], context=3)
    assert torch.equal(x1, x3) and not torch.equal(y1, y3)


def _cmp(a, b, path=""):
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a: _cmp(a[k], b[k], path + "/" + k)
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)): _cmp(x, y, "%s[%d]" % (path, i))
    else:
        assert a == b, (path, a, b)


def test_identity_ctx1_reproduces_banked_headread_axrk_s0():
    p = HERE + "/out_ctx1/AXRK_s0/HEADREAD_AXRK_s0.json"
    if not os.path.exists(p):
        pytest.skip("run: headread_ctx.py all AXRK_s0 --ctx 1 first")
    new, old = J(p), J(BANK + "/AXRK_s0/HEADREAD_AXRK_s0.json")
    for k in ("cells", "controls", "decision_input", "controls_all_pass", "estimator", "bin", "labels_sha256", "beside_a3_ridge"):
        _cmp(new[k], old[k], k)
    assert new["context"] == 1 and new["states"]["tool_sha256"] == old["states"]["tool_sha256"] == C.HEADREAD_SHA
    a, b = np.load(HERE + "/out_ctx1/AXRK_s0/states.npz"), np.load(BANK + "/AXRK_s0/states.npz")
    for k in b.files: assert np.array_equal(a[k], b[k], equal_nan=(b[k].dtype.kind == "f")), k


def test_ctx3_differs_from_banked_headread_axrk_s0():
    p = HERE + "/out_ctx3/AXRK_s0/HEADREAD_AXRK_s0.json"
    if not os.path.exists(p):
        pytest.skip("run: headread_ctx.py all AXRK_s0 --ctx 3 first")
    new, old = J(p), J(BANK + "/AXRK_s0/HEADREAD_AXRK_s0.json")
    assert new["context"] == 3
    assert new["cells"]["L1|k10"]["imag"]["r2"] != old["cells"]["L1|k10"]["imag"]["r2"]
    assert new["cells"]["L1|k10"]["enc_true_future"] == old["cells"]["L1|k10"]["enc_true_future"]     # control (a) is context-free: same encoded states, same head
    assert new["cells"]["L1|k10"]["copy_start"] == old["cells"]["L1|k10"]["copy_start"]               # the copy baseline is context-free too
