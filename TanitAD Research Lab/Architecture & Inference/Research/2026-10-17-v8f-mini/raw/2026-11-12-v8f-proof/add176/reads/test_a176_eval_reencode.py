"""Tests of add176_eval_reencode.py with stand-in encdist modules (no GPU, no weights): the script's own logic -- frame decode and count check, true-size final batch call, only pool4x10 replaced,
resumability, arm/lora guards, the drop-frame deliberate regression, and the queue's identity check on what the script wrote (wrong-encoder cache must read RED).
Run: python -I -m pytest test_a176_eval_reencode.py"""
import json, os, sys, types
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ACFAM_KIT", "F:/TanitAD-scratch/v8proof/rhacc10k/kit")
sys.path.insert(0, HERE); sys.path.insert(0, "F:/TanitAD-scratch/v8proof/add176"); sys.path.insert(0, os.environ["ACFAM_KIT"])
import pytest
import torch

N, T, D = 8, 5, 4                       # clips, frames per clip, token width (stand-in sizes)


def fp8(x):
    return x.to(torch.float8_e4m3fn)


def install_stubs(monkeypatch, shift):
    """encdist_core / encdist_reencode / encdist_reencode4 stand-ins. The 'encoder' maps frame values to tokens = frame mean (so the source cache, built from the same frames, equals it for
    E0), plus ``shift`` for a LoRA arm."""
    E = types.SimpleNamespace(n_cache_frames=lambda o: int(o["frames"].shape[0]), decode_cache_frames=lambda o, idx: o["frames"][idx])
    enc = types.SimpleNamespace(eval=lambda: None)
    C = types.ModuleType("encdist_core"); C.E = E; C.build_encoder = lambda seed, dev, quantize=False: enc
    RE = types.ModuleType("encdist_reencode"); RE.load_lora = lambda e, p: setattr(e, "lora", p)
    calls = []

    def encode_clip_rows(e, frames, clip, steps, pool, cache_fn=None):
        calls.append((clip, len(steps), cache_fn.length(clip)))
        fr = frames(clip, steps).float()                                    # [n, 3, 2, 2]
        base = fr.mean(dim=(1, 2, 3))[:, None, None].expand(len(steps), 2, D).clone()
        return fp8(base + (shift if hasattr(e, "lora") else 0.0))
    RE.encode_clip_rows = encode_clip_rows
    R4 = types.ModuleType("encdist_reencode4"); R4.make_pool = lambda mutant=False: None
    for n, m in (("encdist_core", C), ("encdist_reencode", RE), ("encdist_reencode4", R4)):
        monkeypatch.setitem(sys.modules, n, m)
    return calls


def build_source(tmp):
    src = tmp / "cache"; (src / "eval" / "clips").mkdir(parents=True); v2 = tmp / "v2ep"; v2.mkdir()
    rows = []
    for i in range(N):
        c = "clip%d" % i
        frames = (torch.arange(T * 3 * 2 * 2, dtype=torch.float32).reshape(T, 3, 2, 2) + i).to(torch.uint8)
        torch.save({"frames": frames}, v2 / (c + ".v2ep.pt"))
        pool = fp8(frames.float().mean(dim=(1, 2, 3))[:, None, None].expand(T, 2, D).clone())
        torch.save({"pool4x10": pool, "pool8x20": fp8(torch.zeros(T, 3, D)), "pose_grid": torch.arange(T * 4, dtype=torch.float64).reshape(T, 4), "v": torch.ones(T), "t_ep": 2 * T}, src / "eval" / "clips" / (c + ".pt"))
        p = src / "eval" / "clips" / (c + ".pt")
        import add176_core as K
        rows.append({"clip": c, "md5": K.md5_file(str(p)), "bytes": p.stat().st_size, "n_frames": T})
    (src / "eval" / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n"); (src / "eval" / "meta.json").write_text("{}")
    return str(src), str(v2)


def run(tmp, arm, monkeypatch, shift=0.0, extra=(), out="out"):
    import add176_eval_reencode as S
    calls = install_stubs(monkeypatch, shift)
    src, v2 = build_source(tmp) if not (tmp / "cache").exists() else (str(tmp / "cache"), str(tmp / "v2ep"))
    lora = tmp / "lora.pt"; lora.write_bytes(b"lora")
    a = ["--arm", arm, "--src-cache", src, "--v2ep-dir", v2, "--out-cache", str(tmp / out), "--device", "cpu"]
    if arm != "E0":
        a += ["--lora", str(lora)]
    return S.main(a + list(extra)), calls, str(tmp / out)


def test_e0_reproduces_source_and_writes_only_pool(tmp_path, monkeypatch):
    rc, calls, out = run(tmp_path, "E0", monkeypatch)
    assert rc == 0 and len(calls) == N and all(c[1] == T and c[2] == T for c in calls)     # whole clip per call; T passed so the true-size final batch applies
    r = json.load(open(out + "/ADD176_EVAL_CACHE.json"))
    assert r["pool4x10_vs_source"]["exact"] and r["pool4x10_vs_source"]["rel_l2"] == 0.0 and r["c5_every_field_but_pool4x10_identical"] is True and r["lora_sha256"] is None
    import add176_core as K
    c5 = K.c5_manifest_check(str(tmp_path / "cache/eval/manifest.jsonl"), out + "/eval/manifest.jsonl"); assert c5["ok"]


def test_e1_shifts_pool_only_and_identity_check_green_then_red(tmp_path, monkeypatch):
    import box2_a176_queue as A
    rc, _, out = run(tmp_path, "E1_s0", monkeypatch, shift=30.0)
    assert rc == 0
    r = json.load(open(out + "/ADD176_EVAL_CACHE.json"))
    assert r["pool4x10_vs_source"]["rel_l2"] > 0.1 and not r["pool4x10_vs_source"]["exact"]
    import add176_core as K
    for i in range(N):
        a = K.load_clip("%s/cache/eval/clips/clip%d.pt" % (tmp_path, i)); b = K.load_clip("%s/eval/clips/clip%d.pt" % (out, i))
        assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a if k != "pool4x10" and torch.is_tensor(a[k])) and not torch.equal(a["pool4x10"].float(), b["pool4x10"].float())
    # the queue's identity check: the lora sha in this test is the stand-in file's, not the card's -> WRONG-LORA is the expected RED here; patch the constant to see GREEN
    A.LORA_SHA = r["lora_sha256"]
    assert A.check_eval_cache(out, "E1_s0", n_eval=N) == []
    p = A.check_eval_cache(out, "E0", n_eval=N)                  # the shifted cache presented as the frozen encoder's: RED
    assert any(x.startswith("WRONG-ENCODER") for x in p) and any(x.startswith("E0-NOT-FROZEN") for x in p)


def test_resume_skips_finished_clips(tmp_path, monkeypatch):
    run(tmp_path, "E0", monkeypatch)
    rc, calls, out = run(tmp_path, "E0", monkeypatch)
    assert rc == 0 and calls == []


def test_guards(tmp_path, monkeypatch):
    import add176_eval_reencode as S
    install_stubs(monkeypatch, 0.0)
    src, v2 = build_source(tmp_path)
    assert S.main(["--arm", "E1_s0", "--src-cache", src, "--v2ep-dir", v2, "--out-cache", str(tmp_path / "o1"), "--device", "cpu"]) == 3           # E1_s0 needs a lora
    (tmp_path / "l.pt").write_bytes(b"x")
    assert S.main(["--arm", "E1_s0", "--lora", str(tmp_path / "l.pt"), "--lora-sha256", "0" * 64, "--src-cache", src, "--v2ep-dir", v2, "--out-cache", str(tmp_path / "o2"), "--device", "cpu"]) == 3  # wrong lora sha refuses
    assert run(tmp_path, "E0", monkeypatch, out="o3")[0] == 0
    assert run(tmp_path, "E1_s0", monkeypatch, out="o3")[0] == 3      # a folder that holds another arm's cache is never reused


def test_dropped_frame_fails_the_clip_and_the_cache(tmp_path, monkeypatch):
    import box2_a176_queue as A
    rc, _, out = run(tmp_path, "E0", monkeypatch, extra=["--drop-frame", "clip3:2"])
    assert rc == 2
    r = json.load(open(out + "/ADD176_EVAL_CACHE.json"))
    assert [f["clip"] for f in r["fails"]] == ["clip3"] and r["n_ok"] == N - 1
    assert any(x.startswith("CLIPS") for x in A.check_eval_cache(out, "E0", n_eval=N))
    assert not os.path.exists(out + "/eval/manifest.jsonl")           # no manifest is written for an incomplete cache
