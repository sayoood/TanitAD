"""OOF scoring (one trunk pass, every saved step, own-fold model) and the glue into cv5m, on a tiny synthetic C1 + synthetic pool.  CPU, tiny."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import numpy as np
import pytest
import torch

import l2_common as C
import l2_cv as CV
import l2_train as T
import synth
import tiny


def per_token_inputs(model):
    h, w = model.cfg.img_h, model.cfg.img_w

    def get(idx):
        imgs = [np.random.default_rng(1000 + int(i)).random((4, 3, h, w), dtype=np.float32) for i in idx]
        return torch.from_numpy(np.stack(imgs)), None
    return get


@pytest.fixture()
def trained(tmp_path, monkeypatch):
    idx = synth.make_pool_index(tmp_path / "pool", n_logs=10, n_tok=6)
    model = tiny.tiny_model()
    monkeypatch.setattr(C, "load_c1", lambda ckpt, sha, device="cpu", test_cfg=None: (model, {}))
    monkeypatch.setattr(T, "make_get_inputs", lambda pool, hw, calib, mode, threads: per_token_inputs(model))
    monkeypatch.setenv(T.ARM_ENV, "")
    monkeypatch.delenv(T.ARM_ENV)
    argv = ["--index", str(idx), "--ckpt", "d.pt", "--ckpt-sha256", "0" * 64, "--calib-table", "d.json", "--calib", "baked", "--out", str(tmp_path / "run"), "--seed", "0", "--arms", "s0,red",
            "--steps", "2000", "--lr", "0.01", "--warmup", "1", "--weight-decay", "0.01", "--batch", "8", "--gamma", "2.0", "--save-steps", "0,2,4", "--red-seed", "20261127",
            "--trunk-precision", "fp32", "--scorer-precision", "fp32", "--tf32", "off", "--io-threads", "1", "--device", "cpu", "--smoke-steps", "4"]
    assert T.main(argv) == 0
    return {"idx": idx, "model": model, "run": tmp_path / "run", "tmp": tmp_path}


def test_oof_is_the_own_fold_model_and_step0_is_c1(trained):
    model, pool = trained["model"], C.Pool(trained["idx"])
    meta = T.oof_arrays(model, pool, [str(trained["run"])], per_token_inputs(model), oof_batch=7, device="cpu", trunk_precision="fp32", scorer_precision="fp32", out=trained["tmp"] / "oof",
                        steps_wanted={0, 2, 4})
    assert meta["arms"] == ["red", "s0"] and meta["steps"] == [0, 2, 4] and meta["n"] == pool.n
    get = per_token_inputs(model)
    ck = torch.load(trained["run"] / "ckpt" / "step00004.pt", weights_only=False)["models"]
    for i in (0, 7, 23, pool.n - 1):
        f = int(pool.fold[i])
        sc = C.ScorerCopy(model)
        sc.load_state_dict(ck[f"s0/f{f}"])
        sc.eval()
        img, _ = get([i])
        with torch.no_grad():
            ctx = C.trunk_visual_ctx(model, img).float()
            want = sc(torch.from_numpy(pool.props[i:i + 1]), ctx)[0].numpy()
        got = np.load(trained["tmp"] / "oof" / "oof_s0_step00004.npy", mmap_mode="r")[i]
        assert np.abs(got - want).max() < 1e-5, (i, f)
        other = (f + 1) % 5                                                    # a DIFFERENT fold's model scores differently: the choice of fold model matters
        sc2 = C.ScorerCopy(model)
        sc2.load_state_dict(ck[f"s0/f{other}"])
        sc2.eval()
        with torch.no_grad():
            assert np.abs(sc2(torch.from_numpy(pool.props[i:i + 1]), ctx)[0].numpy() - want).max() > 1e-6
    z0 = np.load(trained["tmp"] / "oof" / "oof_s0_step00000.npy")
    with torch.no_grad():
        img, _ = get(list(range(pool.n)))
        ref = model.score_trajectories(torch.from_numpy(pool.props), C.trunk_visual_ctx(model, img).float()).numpy()
    assert np.abs(z0 - ref).max() < 1e-5                                      # CTRL-STEP0 through the OOF path: step 0 == C1
    assert not np.array_equal(np.load(trained["tmp"] / "oof" / "oof_s0_step00004.npy"), z0)


def test_oof_refuses_a_step_without_a_checkpoint(trained):
    model, pool = trained["model"], C.Pool(trained["idx"])
    with pytest.raises(SystemExit, match="no checkpoint"):
        T.oof_arrays(model, pool, [str(trained["run"])], per_token_inputs(model), oof_batch=7, device="cpu", trunk_precision="fp32", scorer_precision="fp32", out=trained["tmp"] / "oof2",
                     steps_wanted={0, 3})


def test_oof_into_cv5m_end_to_end(trained):
    model, pool = trained["model"], C.Pool(trained["idx"])
    T.oof_arrays(model, pool, [str(trained["run"])], per_token_inputs(model), oof_batch=7, device="cpu", trunk_precision="fp32", scorer_precision="fp32", out=trained["tmp"] / "oof",
                 steps_wanted={0, 2, 4})
    for arm in ("s0", "red"):
        oof = CV.load_oof(trained["tmp"] / "oof", arm, pool)
        sel = CV.cv_select_from_oof(pool, {s: np.asarray(v) for s, v in oof.items() if s != 0}, step0_logits=np.asarray(oof[0]))
        assert not sel["step0_recomputed"]["pass"]                             # the synthetic cache's logits were NOT made by this model: the control must say so
        assert sel["ctrl_step0_gain_zero_exactly"] and CV.ctrl_cv(sel, pool)["pass"]
        assert sel["per_step"]["0"]["oof_delta_vs_step0"] == 0.0
    json.dumps(sel)                                                            # serialisable (cv_select.json)
