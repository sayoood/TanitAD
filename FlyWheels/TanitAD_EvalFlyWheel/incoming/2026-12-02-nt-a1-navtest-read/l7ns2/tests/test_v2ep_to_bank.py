"""Tests of v2ep_to_bank.py: bit-exactness against an EXTERNAL reference (the r8ns frame bank's own row), a mutation arm, index / rig consistency,
and loading through the REAL ``refcv6_bridge.BankNavtest416`` (the class ``fan_dump.py --bank1-kind navtest`` uses)."""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import navtrain_common as N        # noqa: E402
import v2ep_to_bank as V           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.dirname(HERE)
SMOKE = os.path.join(BUILD, "smoke_data")
REF = os.path.join(SMOKE, "ref")
H, W = 416, 1024


# --------------------------------------------------------------------------------------------------------------------------------
# a synthetic v2ep writer (same keys/dtypes as INTERFACE.md section 4; PNG via the trainer's codec, torchvision.io.encode_png)
# --------------------------------------------------------------------------------------------------------------------------------
def synth_frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:H, 0:W]
    base = np.stack([(x * 255 // W), (y * 255 // H), ((x + y) * 255 // (W + H))], -1).astype(np.int16)
    img = base + rng.integers(-6, 7, size=(H, W, 3), dtype=np.int16) + seed
    return np.clip(img, 0, 255).astype(np.uint8)


def write_v2ep(dirpath, token, log, frame, *, rig="aaaaaaaaaaaaaaaa", obs=0.88, sha=None, clip_id=None, nt_token=None, nt_log=None, codec="png"):
    from torchvision.io import encode_png
    png = encode_png(torch.from_numpy(frame).permute(2, 0, 1).contiguous())
    d = {"jpeg_buf": png.to(torch.uint8), "jpeg_len": torch.tensor([png.numel()], dtype=torch.int64),
         "poses": torch.zeros(60, 4), "actions": torch.zeros(60, 2), "n_stack": 3, "image_size": 256, "episode_id": 1851881076,
         "clip_id": clip_id or f"navtrain-{token}", "quality": 90, "image_h": H, "image_w": W,
         "frame": {"height": H, "width": W, "f_ref": V.F_REF, "projection": "cylindrical"}, "projection_mode": "cylindrical", "codec": codec,
         "frame_index": torch.zeros(30, dtype=torch.int64),
         "nt": {"schema": "nt-e1/1.2", "token": nt_token or token, "log_name": nt_log or log, "t0_frame_sha16": sha or V.sha16(frame), "rig_key": rig,
                "observed_frac": obs, "mean_px": float(frame.mean())}, "nt_frame": "ST"}
    torch.save(d, os.path.join(dirpath, f"navtrain-{token}.v2ep.pt"))


def make_sample(tokens, logs):
    toks = sorted(tokens)
    return {"status": "FIXED", "count": len(toks), "tokens": toks, "sha256_sorted_tokens": N.sha256_tokens(toks),
            "token_log": {t: logs[t] for t in toks}}


@pytest.fixture(scope="module")
def synth_set(tmp_path_factory):
    d = tmp_path_factory.mktemp("v2ep")
    logs, frames = {}, {}
    for i, t in enumerate(["00aa000000000001", "00aa000000000002", "00aa000000000003", "00aa000000000004"]):
        logs[t] = f"log_{i % 2}"
        frames[t] = synth_frame(i)
        write_v2ep(str(d), t, logs[t], frames[t], rig=("aaaaaaaaaaaaaaaa" if i % 2 == 0 else "bbbbbbbbbbbbbbbb"))
    return str(d), make_sample(frames, logs), frames


# --------------------------------------------------------------------------------------------------------------------------------
# bit-exactness
# --------------------------------------------------------------------------------------------------------------------------------
def test_decode_is_bit_exact_on_a_synthetic_roundtrip(synth_set):
    d, sample, frames = synth_set
    for t, fr in frames.items():
        got = V.decode_t0(V.load_v2ep(V.v2ep_path(d, t)))
        assert np.array_equal(got, fr) and got.dtype == np.uint8 and got.shape == (H, W, 3)
    # decoding twice is the same (no hidden state)
    a = V.decode_t0(V.load_v2ep(V.v2ep_path(d, "00aa000000000001")))
    b = V.decode_t0(V.load_v2ep(V.v2ep_path(d, "00aa000000000001")))
    assert np.array_equal(a, b)


@pytest.mark.skipif(not os.path.exists(os.path.join(REF, "bank_head.bin")), reason="external reference not copied")
def test_real_v2ep_t0_equals_the_r8ns_frame_bank_row_bit_for_bit():
    """EXTERNAL reference: Thor frame_bank/frames_s00.npy rows [8..11] of token 006feb5c... (the first 15.3 MB of the 3.8 GB file, `head -c`)
    against the DIFFERENT file nt/k1_sel/navtrain-006feb5c....v2ep.pt written by E1 from the sensor shards.  INTERFACE.md E1-K1a, re-derived here."""
    tok = "006feb5cb5995c6f"
    idx = json.load(open(os.path.join(REF, "bank_index.json")))["tokens"][tok]
    raw = open(os.path.join(REF, "bank_head.bin"), "rb").read()
    assert raw[:6] == b"\x93NUMPY"
    off = 10 + int.from_bytes(raw[8:10], "little")
    fb = H * W * 3
    rows = [np.frombuffer(raw, np.uint8, fb, off + r * fb).reshape(H, W, 3) for r in idx["rows"]]
    assert hashlib.sha256(b"".join(r.tobytes() for r in rows)).hexdigest()[:16] == idx["sha256"]     # the reference itself is intact
    got = V.decode_t0(V.load_v2ep(os.path.join(REF, f"navtrain-{tok}.v2ep.pt")))
    assert np.array_equal(got, rows[3])                                                               # t0 = the last history row
    # MUTATION of the comparison itself: one flipped pixel must break equality (the check can fail)
    bad = got.copy()
    bad[7, 7, 0] ^= 1
    assert not np.array_equal(bad, rows[3])


@pytest.mark.skipif(not os.path.isdir(os.path.join(SMOKE, "v2ep")), reason="smoke v2ep not copied")
def test_all_real_smoke_files_decode_to_their_own_recorded_sha16():
    n = 0
    for fn in sorted(os.listdir(os.path.join(SMOKE, "v2ep"))):
        d = V.load_v2ep(os.path.join(SMOKE, "v2ep", fn))
        assert V.sha16(V.decode_t0(d)) == d["nt"]["t0_frame_sha16"]
        n += 1
    assert n >= 20


# --------------------------------------------------------------------------------------------------------------------------------
# the build, the format, and the bridge's reader
# --------------------------------------------------------------------------------------------------------------------------------
def build(synth_set, out, **kw):
    d, sample, _ = synth_set
    return V.build_bank(sample, d, str(out), progress=lambda *_: None, **kw)


def test_bank_layout_index_and_rig_consistency(synth_set, tmp_path):
    d, sample, frames = synth_set
    rep = build(synth_set, tmp_path / "bank", frames_per_shard=3)            # 4 tokens, 3 per shard -> 2 shards
    assert rep["n_shards"] == 2 and rep["n_tokens_built"] == 4
    idx = json.load(open(tmp_path / "bank" / "index.json"))
    assert set(idx["tokens"]) == set(sample["tokens"])
    assert idx["frame"] == {"h": H, "w": W, "f_ref": V.F_REF, "projection": "cylindrical"}
    for t, r in idx["tokens"].items():
        assert r["rows"] == [r["rows"][0]] * 4 and r["file"] == f"frames_s{r['shard']:02d}.npy"
        assert r["rig_key"] in idx["rigs"] and r["log_name"] == sample["token_log"][t]
        mm = np.load(tmp_path / "bank" / r["file"], mmap_mode="r")
        assert r["rows"][0] < mm.shape[0]
        assert np.array_equal(mm[r["rows"][0]], frames[t])                    # the stored row IS the decoded frame
    assert sum(np.load(tmp_path / "bank" / f"frames_s{i:02d}.npy", mmap_mode="r").shape[0] for i in range(2)) == 4
    done = json.load(open(tmp_path / "bank" / "DONE.json"))
    assert done["index_sha256"] == N.sha256_file(str(tmp_path / "bank" / "index.json")) and done["n_tokens"] == 4
    assert V.verify_bank(str(tmp_path / "bank"), sample["tokens"]) == []


def test_vendored_r8ns_verify_bank_accepts_it_too(synth_set, tmp_path):
    import build_navtrain_frames as BF         # vendored original writer's verifier
    build(synth_set, tmp_path / "bank")
    assert BF.verify_bank(str(tmp_path / "bank"), synth_set[1]["tokens"]) == []


def test_loads_through_the_real_BankNavtest416_and_ST_packing_matches(synth_set, tmp_path):
    for p in (r"E:/Projects/TanitAD/stack",
              r"E:/Projects/TanitAD/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/code"):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    try:
        import refcv6_bridge as R6
    except Exception as e:                                                    # noqa: BLE001
        pytest.skip(f"refcv6_bridge not importable here: {type(e).__name__}")
    build(synth_set, tmp_path / "bank")
    bank = R6.BankNavtest416(str(tmp_path / "bank"))
    for t, fr in synth_set[2].items():
        a, rk, sha = bank.load(t)
        assert a.shape == (4, H, W, 3) and rk in ("aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb")
        assert all(np.array_equal(a[i], fr) for i in range(4))
    # ST slot sources read ONLY index 3: the packed rows equal those of a bank whose history differs but whose t0 is the same
    a, _, _ = bank.load("00aa000000000001")
    src = R6.slot_sources6([-1.5, -1.0, -0.5, 0.0], "ST")
    assert set(src) == {3}
    other = a.copy()
    other[:3] = 255 - other[:3]
    assert torch.equal(R6.pack_rows(a, src), R6.pack_rows(other, src))


# --------------------------------------------------------------------------------------------------------------------------------
# mutation arms: each must be REFUSED / detected
# --------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mut,why", [("flip_pixel", "t0_sha_mismatch")])
def test_MUTATION_one_flipped_pixel_is_refused(synth_set, tmp_path, monkeypatch, mut, why):
    monkeypatch.setattr(V, "MUTATION", mut)
    with pytest.raises(V.Refused) as e:
        build(synth_set, tmp_path / "bank")
    assert e.value.why == why
    assert not (tmp_path / "bank" / "index.json").exists() and not (tmp_path / "bank" / "DONE.json").exists()


def test_MUTATION_sha_check_off_lets_a_wrong_recorded_sha_through_so_the_sha_check_is_the_detector(tmp_path, monkeypatch):
    t = "00ee000000000001"
    f = synth_frame(5)
    write_v2ep(str(tmp_path), t, "L", f, sha="0123456789abcdef")
    s = make_sample({t: f}, {t: "L"})
    monkeypatch.setattr(V, "MUTATION", "no_sha_check")
    V.build_bank(s, str(tmp_path), str(tmp_path / "bank"), progress=lambda *_: None)          # accepted: nothing else looks at the sha
    monkeypatch.setattr(V, "MUTATION", "")
    with pytest.raises(V.Refused):
        V.build_bank(s, str(tmp_path), str(tmp_path / "bank2"), progress=lambda *_: None)


def test_MUTATION_post_build_bit_flip_in_the_npy_is_detected(synth_set, tmp_path):
    build(synth_set, tmp_path / "bank")
    p = tmp_path / "bank" / "frames_s00.npy"
    mm = np.load(p, mmap_mode="r+")
    mm[1, 100, 100, 2] ^= 1
    mm.flush()
    del mm
    probs = V.verify_bank(str(tmp_path / "bank"), synth_set[1]["tokens"])
    assert len(probs) == 1 and "sha256 does not re-derive" in probs[0]


def test_MUTATION_rows_shifted_is_caught_by_the_roundtrip(synth_set, tmp_path, monkeypatch):
    monkeypatch.setattr(V, "MUTATION", "rows_shifted")
    with pytest.raises(V.Refused) as e:
        build(synth_set, tmp_path / "bank")
    assert e.value.why == "bank_does_not_round_trip"


def test_wrong_recorded_sha_in_the_v2ep_is_refused(tmp_path):
    f = synth_frame(9)
    write_v2ep(str(tmp_path), "00bb000000000001", "L", f, sha="0123456789abcdef")
    s = make_sample({"00bb000000000001": f}, {"00bb000000000001": "L"})
    with pytest.raises(V.Refused) as e:
        V.build_bank(s, str(tmp_path), str(tmp_path / "bank"), progress=lambda *_: None)
    assert e.value.why == "t0_sha_mismatch"


@pytest.mark.parametrize("kw,why", [({"clip_id": "navtrain-other"}, "clip_id_mismatch"), ({"nt_token": "ffffffffffffffff"}, "nt_token_mismatch"),
                                    ({"nt_log": "someotherlog"}, "log_name_mismatch")])
def test_identity_fields_must_match_the_sample(tmp_path, kw, why):
    t = "00cc000000000001"
    f = synth_frame(3)
    write_v2ep(str(tmp_path), t, "L", f, **kw)
    with pytest.raises(V.Refused) as e:
        V.build_bank(make_sample({t: f}, {t: "L"}), str(tmp_path), str(tmp_path / "bank"), progress=lambda *_: None)
    assert e.value.why == why


def test_black_frame_refused_kb2(tmp_path):
    t = "00dd000000000001"
    f = np.zeros((H, W, 3), np.uint8)
    write_v2ep(str(tmp_path), t, "L", f)
    with pytest.raises(V.Refused) as e:
        V.build_bank(make_sample({t: f}, {t: "L"}), str(tmp_path), str(tmp_path / "bank"), progress=lambda *_: None)
    assert e.value.why == "all_black_frame_kb2"


def test_missing_v2ep_unfixed_sample_and_rebuild_over_done_are_refused(synth_set, tmp_path):
    d, sample, _ = synth_set
    with pytest.raises(V.Refused) as e:
        V.build_bank(dict(sample, status="UNDERPOWERED"), d, str(tmp_path / "a"), progress=lambda *_: None)
    assert e.value.why == "sample_not_fixed"
    bad = dict(sample, tokens=sample["tokens"] + ["ee00000000000009"], count=5)
    bad["sha256_sorted_tokens"] = N.sha256_tokens(bad["tokens"])
    bad["token_log"] = dict(sample["token_log"], **{"ee00000000000009": "log_0"})
    with pytest.raises(V.Refused) as e:
        V.build_bank(bad, d, str(tmp_path / "b"), progress=lambda *_: None)
    assert e.value.why == "v2ep_missing"
    build(synth_set, tmp_path / "c")
    with pytest.raises(V.Refused) as e:
        build(synth_set, tmp_path / "c")
    assert e.value.why == "bank_already_done"


def test_manifest_cross_check_catches_a_wrong_rig_and_a_wrong_sha(synth_set, tmp_path):
    d, sample, frames = synth_set
    man = {t: {"t0_frame_sha16": V.sha16(frames[t]), "rig_key": ("aaaaaaaaaaaaaaaa" if i % 2 == 0 else "bbbbbbbbbbbbbbbb"),
               "log_name": sample["token_log"][t], "file_sha256": N.sha256_file(V.v2ep_path(d, t))} for i, t in enumerate(sorted(frames))}
    V.build_bank(sample, d, str(tmp_path / "ok"), manifest=man, progress=lambda *_: None)
    t0 = sorted(frames)[0]
    for field, val, why in (("rig_key", "cccccccccccccccc", "manifest_disagrees"), ("file_sha256", "0" * 64, "v2ep_file_sha256_differs_from_manifest")):
        m2 = {k: dict(v) for k, v in man.items()}
        m2[t0][field] = val
        with pytest.raises(V.Refused) as e:
            V.build_bank(sample, d, str(tmp_path / f"bad_{field}"), manifest=m2, progress=lambda *_: None)
        assert e.value.why == why
