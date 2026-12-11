"""Tests of note ADD175_N2 tooling (4 x 10 route, i0 / i1 at 4 x 10, the N2 reading rule, byte-identity of the earlier results) on CPU with the tiny stand-in encoder."""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
sys.path.insert(0, HERE)
import numpy as np
import pytest
import torch

import encdist_core as C
import encdist_controls as K
import encdist_reencode as RE
import encdist_reencode4 as R4
import n2_read as N2

E = C.E


class FakeFrames:
    def __call__(self, clip, steps):
        return torch.stack([C.synthetic_frames(1, seed=hash((clip, int(s))) % 100000)[0] for s in steps])


def _sel(n_clips=3, rows=4):
    ci = np.repeat(np.arange(n_clips), rows); t = np.tile(np.arange(10, 10 + rows), n_clips)
    return {"MID_clips": np.array([f"m{j}" for j in range(n_clips)]), "MID_clip_idx": ci, "MID_t": t.astype(np.int16),
            "FAR_clips": np.array([f"f{j}" for j in range(n_clips)]), "FAR_clip_idx": ci, "FAR_t": t.astype(np.int16)}


class Cache4:
    """An independent 4 x 10 reference: the builder's documented formula reshape(gh, 16/gh, gw, 40/gw, D).mean((1, 3)), fp8."""

    def __init__(self, enc, frames):
        self.enc, self.frames = enc, frames

    def __call__(self, clip, steps):
        out = []
        with torch.inference_mode():
            for s in steps:
                f = self.enc.field(self.frames(clip, [s]))[:1].cpu()                  # [1, 640, D]
                D = f.shape[-1]
                out.append(f.reshape(1, 4, 4, 10, 4, D).mean(dim=(2, 4)).reshape(1, 40, D).to(torch.float8_e4m3fn))
        return torch.cat(out)


def test_4x10_route_layout_and_i0_and_8x20_files_untouched(tmp_path):
    enc0 = C.tiny_encoder(seed=0, blocks=3); fr = FakeFrames(); sel = _sel()
    out = tmp_path / "E0"; out.mkdir()
    (out / "DEP2_MID.f16").write_bytes(b"row253"); h = hashlib.sha256(b"row253").hexdigest()
    res = R4.run4(enc0, sel, fr, str(out), "E0", cache_fn=Cache4(enc0, fr), same_device=True)
    for name in ("MID", "FAR"):
        a = np.load(out / f"DEP4_{name}.f16", mmap_mode="r")
        assert a.dtype == np.float16 and a.shape == (12, 40, 16) and np.isfinite(a).all()
    assert res["vs_cache"]["MID"]["max_abs"] == 0.0 and res["vs_cache"]["FAR"]["max_abs"] == 0.0 and res["vs_cache"]["MID"]["frac_equal"] == 1.0
    assert K.i0_check(res["vs_cache"]["MID"] | {"n": 300}, res["vs_cache"]["FAR"] | {"n": 300}, True)["PASS"]
    assert hashlib.sha256((out / "DEP2_MID.f16").read_bytes()).hexdigest() == h and not (out / "DEP2_FAR.f16").exists()        # the 8 x 20 name is never written
    assert (out / "reencode4.json").exists() and not (out / "reencode.json").exists()


def test_4x10_route_uses_the_4x10_pool_not_the_8x20_one(tmp_path):
    enc0 = C.tiny_encoder(seed=0, blocks=3); fr = FakeFrames()
    t4 = RE.encode_fp8(enc0, fr("a", [10, 11]), R4.make_pool(False))
    t8 = RE.encode_fp8(enc0, fr("a", [10, 11]), E.builder_pool_field())
    assert t4.shape == (2, 40, 16) and t8.shape == (2, 160, 16)


def test_i1_4x10_mutation_is_caught_and_blind_route_fails_i1():
    enc0 = C.tiny_encoder(seed=0, blocks=3); fr = FakeFrames(); steps = [10, 11, 12, 13]; clips = ["a", "b"]
    enc = lambda pool: (lambda: [torch.cat([RE.encode_fp8(enc0, fr(c, steps), pool) for c in clips]).float().numpy()] * 2)
    ref = enc(R4.make_pool(False))()
    r = R4.i1_from_encoders(enc(R4.make_pool(False)), enc(R4.make_pool(True)), ref[0], ref[1], True, min_rows=2)
    assert r["i0_clean"]["PASS"] and not r["i0_mutant"]["PASS"] and r["i0_mutant"]["MID"]["max_abs"] > 0.0 and r["PASS"]
    blind = R4.i1_from_encoders(enc(R4.make_pool(False)), enc(R4.make_pool(False)), ref[0], ref[1], True, min_rows=2)      # a "mutant" that changes nothing: not caught
    assert not blind["PASS"]


def test_host_avg_is_the_stored_8x20_averaged_2x2():
    x = torch.randn(2, 160, 8).to(torch.float8_e4m3fn)
    y = R4.host_avg_2x2(x)
    ref = x.float().reshape(2, 4, 2, 10, 2, 8)[:, 1, :, 3, :, :].mean(dim=(1, 2))
    assert y.shape == (2, 40, 8) and torch.allclose(y.float()[:, 1 * 10 + 3], ref.to(torch.float8_e4m3fn).float())


# ------------------------------------------------------------------------------------------------ the reading rule
def _c(delta, lo, hi=None):
    return {f"seed{s}": {"delta": delta, "ci": [lo, hi if hi is not None else delta + 0.1]} for s in (0, 1)}


C8 = {a: _c(0.30, 0.2) for a in N2.E1S}
OK = {a: {"FORGETS": False} for a in N2.E1S}


def test_reading_survives():
    c4 = {"E1_s0": _c(0.25, 0.1), "E1_s1": _c(0.28, 0.1), "E1_s2": _c(0.2, -0.05)}
    r = N2.reading(c4, OK, C8)
    assert r["reading"] == "N2-SURVIVES" and r["counting_seeds_lb_gt0_both_read_seeds"] == ["E1_s0", "E1_s1"]


def test_reading_weakens_below_half_of_the_same_seeds_8x20():
    c4 = {"E1_s0": _c(0.10, 0.02), "E1_s1": _c(0.14, 0.02), "E1_s2": _c(0.05, -0.1)}          # 0.10 and 0.14 < 0.15 = half of 0.30
    assert N2.reading(c4, OK, C8)["reading"] == "N2-WEAKENS"
    c4b = {"E1_s0": _c(0.10, 0.02), "E1_s1": _c(0.20, 0.02), "E1_s2": _c(0.05, -0.1)}         # one counting seed above half: not WEAKENS
    assert N2.reading(c4b, OK, C8)["reading"] == "N2-SURVIVES"


def test_reading_lost_when_fewer_than_two_seeds_and_lb_needs_both_read_seeds():
    c4 = {"E1_s0": _c(0.25, 0.1), "E1_s1": _c(0.2, -0.01), "E1_s2": _c(0.2, -0.01)}
    assert N2.reading(c4, OK, C8)["reading"] == "N2-LOST"
    mixed = {"seed0": {"delta": 0.3, "ci": [0.1, 0.5]}, "seed1": {"delta": 0.3, "ci": [-0.01, 0.5]}}
    c4m = {"E1_s0": mixed, "E1_s1": mixed, "E1_s2": mixed}
    assert N2.reading(c4m, OK, C8)["reading"] == "N2-LOST"


def test_reading_forgetting_blocks_survives():
    c4 = {"E1_s0": _c(0.25, 0.1), "E1_s1": _c(0.28, 0.1), "E1_s2": _c(0.27, 0.1)}
    f = dict(OK); f["E1_s2"] = {"FORGETS": True}
    assert N2.reading(c4, f, C8)["reading"] == "N2-FORGETS"


# ------------------------------------------------------------------------------------------------ assemble: byte identity of the earlier results
def test_assemble_leaves_earlier_results_byte_identical(tmp_path):
    code = ["F:/TanitAD-scratch/v8proof/wua/add171", "F:/TanitAD-scratch/v8proof/wua/add173"]
    run = tmp_path / "run"; refs = tmp_path / "refs"; work = tmp_path / "work"
    for d in (run / "preds4", run / "tokens" / "E0", refs / "add171", work):
        d.mkdir(parents=True)
    rng = np.random.default_rng(0); nc, per = 30, 8; n = nc * per; ci = np.repeat(np.arange(nc), per); y = 30 + 20 * rng.random(n)
    for arm in N2.ARMS:
        P = {s: y + rng.standard_normal(n) * (4 if arm == "E0" else 2) for s in (0, 1)}
        np.savez(run / "preds4" / f"{arm}.npz", P0=P[0], P1=P[1], PE=y * 0, y=y, ci=ci)
        z = {}
        for nme in ("ego_speed", "yaw_rate"):
            yy = rng.standard_normal(n); z[f"{nme}__P"] = yy + 0.1 * rng.standard_normal(n); z[f"{nme}__y"] = yy; z[f"{nme}_r2"] = np.array(0.9)
        np.savez(run / "preds4" / f"{arm}_f1.npz", **z)
    build = {"kL2": True, "kO2": True, "kF_float32_choice": True, "pull_kM2_kE2": True}
    json.dump({"controls": {"add173_build": build, "r1": True, "r2": True, "d1": True}}, open(run / "RESULT_ADD175.json", "w"))
    json.dump({"contrast_vs_E0": {a: _c(0.3, 0.2) for a in N2.E1S}}, open(run / "RESULT_ADD175_N1.json", "w"))
    json.dump({"i0": {"PASS": True}}, open(run / "tokens" / "E0" / "reencode4.json", "w")); json.dump({"PASS": True}, open(run / "tokens" / "E0" / "i1_4x10.json", "w"))
    for b in ("MID-DEP-8x20", "FAR-DEP-8x20"):
        json.dump({"cells": {}}, open(refs / "add171" / f"ARM_{b}.json", "w"))
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    h0 = (sha(run / "RESULT_ADD175.json"), sha(run / "RESULT_ADD175_N1.json"))
    rc = N2.main(["assemble", "--run", str(run), "--work", str(work), "--refs", str(refs), "--code"] + code)
    assert rc == 0
    assert (sha(run / "RESULT_ADD175.json"), sha(run / "RESULT_ADD175_N1.json")) == h0
    r = json.load(open(run / "RESULT_ADD175_N2.json"))
    assert r["earlier_results_sha256"]["byte_identical"] and r["N2"]["reading"] in ("N2-SURVIVES", "N2-WEAKENS", "N2-LOST", "N2-FORGETS")
    assert set(r["contrast_vs_E0_4x10"]) == set(N2.ARMS) - {"E0"}


def test_the_only_json_written_by_n2_read_is_its_own_result():
    src = open(f"{HERE}/n2_read.py", encoding="utf-8").read()
    assert 'RESULT_ADD175_N2.json", "w"' in src and src.count('"w"') == 1 and "ADD175.json\", \"w\"" not in src
