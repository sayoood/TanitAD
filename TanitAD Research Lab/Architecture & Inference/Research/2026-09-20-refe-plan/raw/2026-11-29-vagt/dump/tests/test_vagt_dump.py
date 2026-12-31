"""CPU tests of vagt_dump.py (B2): fixtures only (tiny random REFe trunk, synthetic frames, deterministic stand-in plan outputs; heads are random, NEVER trained).
Run: CUDA_VISIBLE_DEVICES=-1 VAGT_DUMP_FIXTURE=1 python -m pytest vagt/dump/tests -q   (whole file, not -k)"""
import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["VAGT_DUMP_FIXTURE"] = "1"
HERE = Path(__file__).resolve().parent
DUMP = HERE.parent
sys.path.insert(0, str(DUMP))
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import vagt_dump as D  # noqa: E402

AH, VT, _ = D._boot()
C1SHA = "ab" * 32
LOGS = [["logA", ["0000000000000001", "0000000000000002", "0000000000000003"]], ["logB", ["0000000000000004", "0000000000000005"]]]
ALL_TOK = sorted(t for _, tk in LOGS for t in tk)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def make_head(path, seed, fut=8, derange=0, width=64, heads=4, ckpt_sha=C1SHA, update=7, perturb=False):
    """a head saved in the trainer's layout (vagt_train.py:455-458)."""
    cfg = AH.VagtConfig(ctx_dim=256, width=width, heads=heads, depth=2, n_queries=64, fut_steps=fut, seed=seed)
    h = AH.build_head(cfg)
    sd = {k: v.clone() for k, v in h.state_dict().items()}
    if perturb:
        k0 = next(iter(sd))
        sd[k0] = torch.nextafter(sd[k0], torch.full_like(sd[k0], 1e9))
    torch.save({"format": D.FORMAT, "head": sd, "opt": {}, "update": update,
                "meta": {"head_config": dataclasses.asdict(cfg), "weights": {}, "ckpt_sha256": ckpt_sha, "exclude_sha256": "", "include_sha256": "", "tool": "vagt_train/1", "seed": seed,
                         "fut_source": "obs", "label_derange": derange}}, str(path))
    return str(path)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    t = tmp_path_factory.mktemp("vd")
    heads = {"s0": make_head(t / "s0.pt", 0), "s1": make_head(t / "s1.pt", 1), "shuf": make_head(t / "shuf.pt", 0, derange=1)}
    spec = t / "spec.json"
    spec.write_text(json.dumps({"logs": LOGS, "seed": 7}))
    rp = t / "ref_props.npz"
    rt = t / "ref_trk.npz"
    plans = [D.fixture_plan(x) for x in ALL_TOK]
    np.savez(rp, token=np.array(ALL_TOK), logits=np.stack([p[0] for p in plans]), pick=np.array([p[1] for p in plans], np.int64), proposals=np.stack([p[2] for p in plans]))
    np.savez(rt, token=np.array(ALL_TOK), s_plan=np.stack([p[0] for p in plans]), k_ship=np.array([p[1] for p in plans], np.int64))
    return {"t": t, "heads": heads, "spec": str(spec), "rp": str(rp), "rt": str(rt)}


def args(env, out, heads=("s0",), extra=()):
    a = ["dump", "--set", "fixture", "--fixture-spec", env["spec"], "--no-expect", "--device", "cpu", "--c1-sha256", C1SHA, "--out-dir", str(out)]
    for h in heads:
        a += ["--head", f"{h}={env['heads'][h]}"]
    return a + list(extra)


def shard_shas(d):
    return {f: sha(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".npz")}


# ------------------------------------------------------------------------------------------------ the round trip (card 13 item 6)
def test_round_trip_builds_identical_head(env):
    h, info = D.load_vagt_head(env["heads"]["s0"])
    ck = torch.load(env["heads"]["s0"], weights_only=False)
    assert info["round_trip_ok"] and info["state_sha256"] == VT.state_sha256(h) == VT.state_sha256(D._sd_shim(ck["head"]))
    assert not h.training and not any(p.requires_grad for p in h.parameters())
    assert info["cfg"]["fut_steps"] == 8 and info["file_sha256"] == sha(env["heads"]["s0"])


def test_round_trip_refuses_a_head_built_differently(env, monkeypatch):
    """the built head's state differs from the saved tensors by ONE ulp after the load -> REFUSE (the deliberate-regression arm of the round trip)."""
    real = AH.build_head

    def bad(cfg):
        h = real(cfg)
        orig = h.load_state_dict

        def lsd(sd, strict=True):
            r = orig(sd, strict=strict)
            with torch.no_grad():
                p = next(h.parameters())
                p.view(-1)[0] = torch.nextafter(p.view(-1)[0], torch.tensor(1e9))
            return r
        h.load_state_dict = lsd
        return h
    monkeypatch.setattr(AH, "build_head", bad)
    with pytest.raises(D.Refused, match="ROUND TRIP"):
        D.load_vagt_head(env["heads"]["s0"])


def test_refuses_a_different_head(env, tmp_path):
    """a different head (other seed -> other weights) than the one the trainer recorded; a tampered file; a wrong config; a wrong trunk; a wrong update count; a dropped tensor."""
    good = D.load_vagt_head(env["heads"]["s0"])[1]
    with pytest.raises(D.Refused, match="state sha256"):
        D.load_vagt_head(env["heads"]["s1"], {"state_sha256": good["state_sha256"]})
    with pytest.raises(D.Refused, match="file sha256"):
        D.load_vagt_head(env["heads"]["s1"], {"file_sha256": good["file_sha256"]})
    with pytest.raises(D.Refused, match="fut_steps"):
        D.load_vagt_head(make_head(tmp_path / "f0.pt", 0, fut=0), {"cfg": {"fut_steps": 8}})
    with pytest.raises(D.Refused, match="ckpt_sha256"):
        D.load_vagt_head(make_head(tmp_path / "wrongc1.pt", 0, ckpt_sha="cd" * 32), {"meta": {"ckpt_sha256": C1SHA}})
    with pytest.raises(D.Refused, match="update"):
        D.load_vagt_head(env["heads"]["s0"], {"update": 5000})
    ck = torch.load(env["heads"]["s0"], weights_only=False)
    ck["head"].pop(next(iter(ck["head"])))
    torch.save(ck, str(tmp_path / "dropped.pt"))
    with pytest.raises(D.Refused, match="strict"):
        D.load_vagt_head(str(tmp_path / "dropped.pt"))
    torch.save({"format": "other/1", "head": {}, "meta": {}}, str(tmp_path / "fmt.pt"))
    with pytest.raises(D.Refused, match="not a vagt_head/1"):
        D.load_vagt_head(str(tmp_path / "fmt.pt"))


def test_cli_refuses_a_different_head_rc2(env, tmp_path):
    ex = tmp_path / "expect_s0.json"
    good = D.load_vagt_head(env["heads"]["s0"])[1]
    ex.write_text(json.dumps({"state_sha256": good["state_sha256"]}))
    a = args(env, tmp_path / "o", ("s1",))
    a.remove("--no-expect")
    assert D.main(a + ["--expect", f"s1={ex}"]) == 2
    assert not (tmp_path / "o").exists() or not any(f.endswith(".npz") for f in os.listdir(tmp_path / "o"))
    assert D.main(a) == 2                                                     # no expectation for the head and no --no-expect: refused


def test_trainer_save_layout_is_what_the_dump_reads():
    src = open(ART_BUILD + "/vagt_train.py", encoding="utf-8").read()
    assert '"format": FORMAT, "head": sd, "opt": opt.state_dict(), "update": upd' in src and 'FORMAT = "vagt_head/1"' in src and '"head_config": dataclasses.asdict(hcfg)' in src


ART_BUILD = "E:/Projects/TanitAD-artifacts/vagt/build"


# ------------------------------------------------------------------------------------------------ format: the read driver's own loader
def test_format_loads_through_the_read_driver_and_equals_the_head_forward(env, tmp_path):
    out = tmp_path / "d"
    assert D.main(args(env, out, ("s0", "s1", "shuf"))) == 0
    res = D.assemble(str(out), "fixture", str(tmp_path / "a"), expect_tokens=set(ALL_TOK))
    assert res["n_tokens"] == 5 and set(res["out"]) == {"s0", "s1", "shuf"}
    sys.path.insert(0, "E:/Projects/TanitAD-artifacts/vagt/read")
    import vagt_check_run as V
    d = V.HeadDump(res["out"]["s0"])
    assert d.tokens == ALL_TOK and d.z["fut"].shape == (5, 64, 8, 3) and d.z["s_plan"].shape == (5, 64, 6) and d.z["props8"].shape == (5, 64, 8, 3)
    assert d.z["presence_logit"].shape == (5, 64) and d.z["cls_logits"].shape == (5, 64, 4) and d.z["box"].shape == (5, 64, 4) and d.z["yaw_vec"].shape == (5, 64, 2) and d.z["vel"].shape == (5, 64, 2)
    ag = d.agents(ALL_TOK[0], 0.0)
    assert len(ag) == 64 and "fut" in ag[0]
    # the dumped fields are the head's forward on C1's tapped ctx, bit for bit (and s_plan / props8 / k_ship are the planner's)
    src = D.FixtureSource({"logs": LOGS, "seed": 7})
    src.setup("cpu")
    h, _ = D.load_vagt_head(env["heads"]["s0"])
    recs = {r["token"]: r for lg, tk in LOGS for r in src.records(lg, tk, "cpu", [])}
    for i, t in enumerate(d.tokens):
        o = D.run_heads({"s0": h}, recs[t]["ctx"])["s0"]
        for k in ("presence_logit", "cls_logits", "box", "yaw_vec", "vel", "fut"):
            assert np.array_equal(d.z[k][i], o[k]), k
        s, kk, p8 = D.fixture_plan(t)
        assert np.array_equal(d.z["s_plan"][i], s) and int(d.z["k_ship"][i]) == kk and np.array_equal(d.z["props8"][i], p8)
    # the heads differ from each other (three trainings, three outputs), and shuf is its own head
    assert not np.array_equal(d.z["presence_logit"], V.HeadDump(res["out"]["s1"]).z["presence_logit"])


def test_one_c1_pass_serves_all_heads(env, tmp_path, monkeypatch):
    n = {"calls": 0}
    orig = D.FixtureSource.records

    def counting(self, log, toks, device, misses):
        for r in orig(self, log, toks, device, misses):
            n["calls"] += 1
            yield r
    monkeypatch.setattr(D.FixtureSource, "records", counting)
    assert D.main(args(env, tmp_path / "d", ("s0", "s1", "shuf"))) == 0
    assert n["calls"] == 5                                                    # tokens, not tokens x heads


def test_fut0_head_has_no_fut_field(env, tmp_path):
    hp = make_head(tmp_path / "h0.pt", 3, fut=0)
    a = ["dump", "--set", "fixture", "--fixture-spec", env["spec"], "--no-expect", "--device", "cpu", "--c1-sha256", C1SHA, "--out-dir", str(tmp_path / "d"), "--head", f"s0={hp}"]
    assert D.main(a) == 0
    D.assemble(str(tmp_path / "d"), "fixture", str(tmp_path / "a"))
    assert "fut" not in np.load(tmp_path / "a" / "fixture__s0.npz").files


# ------------------------------------------------------------------------------------------------ CTRL-PLAN
def test_ctrl_plan_passes_and_one_ulp_in_a_reference_fails(env, tmp_path):
    ok = args(env, tmp_path / "ok", extra=["--ref-props", env["rp"], "--ref-trk", env["rt"], "--require-bit-identical"])
    assert D.main(ok) == 0
    rep = json.load(open(tmp_path / "ok" / "logA.report.json"))
    assert rep["ctrl_plan"]["pass_bit_identical"] and rep["ctrl_plan"]["props"]["logits"]["n_bit_equal"] == 3
    # one ulp in ONE reference logit (props), then in one proposal, then in the trk reference
    z = dict(np.load(env["rp"]))
    z["logits"] = z["logits"].copy()
    z["logits"][1, 3, 2] = np.nextafter(z["logits"][1, 3, 2], np.float32(1e9))
    np.savez(tmp_path / "ref_props_ulp.npz", **z)
    bad = args(env, tmp_path / "bad", extra=["--ref-props", str(tmp_path / "ref_props_ulp.npz"), "--ref-trk", env["rt"], "--require-bit-identical"])
    assert D.main(bad) == 4
    assert os.path.exists(tmp_path / "bad" / "failed" / "logA.npz") and not os.path.exists(tmp_path / "bad" / "logA.npz")      # a resume does not skip the failed log
    z = dict(np.load(env["rp"]))
    z["proposals"] = z["proposals"].copy()
    z["proposals"][0, 0, 0, 0] = np.nextafter(z["proposals"][0, 0, 0, 0], np.float32(1e9))
    np.savez(tmp_path / "ref_props_ulp2.npz", **z)
    assert D.main(args(env, tmp_path / "bad2", extra=["--ref-props", str(tmp_path / "ref_props_ulp2.npz"), "--ref-trk", env["rt"], "--require-bit-identical"])) == 4
    t = dict(np.load(env["rt"]))
    t["s_plan"] = t["s_plan"].copy()
    t["s_plan"][2, 0, 0] = np.nextafter(t["s_plan"][2, 0, 0], np.float32(-1e9))
    np.savez(tmp_path / "ref_trk_ulp.npz", **t)
    assert D.main(args(env, tmp_path / "bad3", extra=["--ref-props", env["rp"], "--ref-trk", str(tmp_path / "ref_trk_ulp.npz"), "--require-bit-identical"])) == 4
    # without the flag the difference is REPORTED, not fatal
    assert D.main(args(env, tmp_path / "soft", extra=["--ref-props", str(tmp_path / "ref_props_ulp.npz"), "--ref-trk", env["rt"]])) == 0
    assert not json.load(open(tmp_path / "soft" / "logA.report.json"))["ctrl_plan"]["pass_bit_identical"]


def test_ctrl_plan_cannot_be_vacuous(env, tmp_path):
    assert D.main(args(env, tmp_path / "v", extra=["--require-bit-identical"])) == 2                       # no reference at all
    assert D.main(args(env, tmp_path / "m", extra=["--ref-props", str(tmp_path / "nope.npz"), "--require-bit-identical"])) == 2   # a named reference that does not exist
    z = dict(np.load(env["rp"]))
    keep = np.array([str(t) != ALL_TOK[0] for t in z["token"]])
    np.savez(tmp_path / "short.npz", token=z["token"][keep], logits=z["logits"][keep], pick=z["pick"][keep], proposals=z["proposals"][keep])
    assert D.main(args(env, tmp_path / "s", extra=["--ref-props", str(tmp_path / "short.npz"), "--require-bit-identical"])) == 4   # a token absent from the reference counts


# ------------------------------------------------------------------------------------------------ determinism / resume / completeness
def test_two_dumps_are_bit_identical(env, tmp_path):
    assert D.main(args(env, tmp_path / "x", ("s0", "shuf"))) == 0
    assert D.main(args(env, tmp_path / "y", ("s0", "shuf"))) == 0
    assert shard_shas(tmp_path / "x") == shard_shas(tmp_path / "y") and len(shard_shas(tmp_path / "x")) == 2
    ax, ay = D.assemble(str(tmp_path / "x"), "fixture", str(tmp_path / "ax")), D.assemble(str(tmp_path / "y"), "fixture", str(tmp_path / "ay"))
    for h in ("s0", "shuf"):
        assert sha(ax["out"][h]) == sha(ay["out"][h])
    # CTRL-DET shape: the first-N sorted tokens re-dumped agree with the full dump on those rows
    assert D.main(args(env, tmp_path / "det", ("s0",), ["--first-sorted", "2"])) == 0
    full = np.load(ax["out"]["s0"])
    det = D.assemble(str(tmp_path / "det"), "fixture", str(tmp_path / "adet"))
    dz = np.load(det["out"]["s0"])
    assert list(dz["token"]) == ALL_TOK[:2] and np.array_equal(dz["presence_logit"], full["presence_logit"][:2]) and np.array_equal(dz["fut"], full["fut"][:2])


def test_resume_skips_finished_logs_and_refuses_other_heads(env, tmp_path, capsys):
    o = tmp_path / "r"
    assert D.main(args(env, o, ("s0",), ["--limit-logs", "1"])) == 0
    before = shard_shas(o)
    assert D.main(args(env, o, ("s0",))) == 0
    out = capsys.readouterr().out
    assert "skip logA (exists)" in out and shard_shas(o)["logA.npz"] == before["logA.npz"] and "logB.npz" in shard_shas(o)
    assert D.main(args(env, o, ("s1",))) == 2                                  # other head into the same dir: refused


def test_c1_mismatch_between_heads_and_the_dump_refuses(env, tmp_path):
    a = args(env, tmp_path / "c", ("s0",))
    a[a.index("--c1-sha256") + 1] = "cd" * 32
    assert D.main(a) == 2


def test_assemble_requires_the_whole_token_set(env, tmp_path):
    assert D.main(args(env, tmp_path / "d")) == 0
    with pytest.raises(D.Refused, match="missing"):
        D.assemble(str(tmp_path / "d"), "fixture", str(tmp_path / "a"), expect_tokens=set(ALL_TOK) | {"ffffffffffffffff"})
    with pytest.raises(D.Refused, match="extra"):
        D.assemble(str(tmp_path / "d"), "fixture", str(tmp_path / "a2"), expect_tokens=set(ALL_TOK[:-1]))
    lst = tmp_path / "list.txt"
    lst.write_text("".join(f"{lg} {t}\n" for lg, tk in LOGS for t in tk))
    assert D.read_expect_tokens(str(lst)) == set(ALL_TOK)
    with pytest.raises(D.Refused, match="sha256"):
        D.read_expect_tokens(str(lst), "00" * 32)


def test_hc40_card_list_pin():
    toks = D.read_expect_tokens(D.HC40_LIST, D.HC40_LIST_SHA)
    assert len(toks) == 3482


def test_missing_token_or_bad_tap_fails_loud(env, tmp_path, monkeypatch):
    orig = D.FixtureSource.records

    def drop(self, log, toks, device, misses):
        yield from orig(self, log, toks[:-1], device, misses)
    monkeypatch.setattr(D.FixtureSource, "records", drop)
    assert D.main(args(env, tmp_path / "m")) == 1                              # a dump must be complete
    monkeypatch.setattr(D.FixtureSource, "records", orig)
    monkeypatch.setattr(D.FixtureSource, "min_tokens", 10 ** 6)
    assert D.main(args(env, tmp_path / "t")) == 1                              # the tap is not visual_ctx-sized


# ------------------------------------------------------------------------------------------------ the GPU lock protocol (vdt_dump.take_lock, same file)
def test_gpu_lock_is_held_per_log_and_respects_the_chain_active_mark(env, tmp_path, monkeypatch):
    VD = D.load_vdt()
    lock, mark = tmp_path / "gpu.lock", tmp_path / "gpu.chain_active"
    monkeypatch.setattr(VD, "LOCK", str(lock))
    monkeypatch.setattr(VD, "MARK", str(mark))
    seen = []
    orig = D.FixtureSource.records

    def watch(self, log, toks, device, misses):
        seen.append((log, lock.exists(), json.loads(lock.read_text())["job"]))
        yield from orig(self, log, toks, device, misses)
    monkeypatch.setattr(D.FixtureSource, "records", watch)
    src = D.FixtureSource({"logs": LOGS, "seed": 7})
    h, i = D.load_vagt_head(env["heads"]["s0"])
    assert D.dump_set(src, {"s0": h}, {"s0": i}, str(tmp_path / "l"), device="cpu", use_lock=True, jobname="vagt-test") == 0
    assert seen == [("logA", True, "vagt-test"), ("logB", True, "vagt-test")] and not lock.exists()
    # ENS has priority: with the chain_active mark the lock is not taken until the mark is gone
    mark.write_text("x")
    naps = []
    monkeypatch.setattr(VD.time, "sleep", lambda s: (naps.append(s), mark.unlink())[0])
    src2 = D.FixtureSource({"logs": LOGS[:1], "seed": 7})
    assert D.dump_set(src2, {"s0": h}, {"s0": i}, str(tmp_path / "l2"), device="cpu", use_lock=True) == 0 and naps == [60] and not lock.exists()
    # a lock held by someone else is waited on, and never removed by us
    lock.write_text("someone else")
    monkeypatch.setattr(VD.time, "sleep", lambda s: lock.write_text("someone else") if False else (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        D.dump_set(D.FixtureSource({"logs": LOGS[:1], "seed": 7}), {"s0": h}, {"s0": i}, str(tmp_path / "l3"), device="cpu", use_lock=True)
    assert lock.read_text() == "someone else"


# ------------------------------------------------------------------------------------------------ expect (registered argv + done.json)
def test_expect_from_the_registered_argv(tmp_path):
    td = tmp_path / "train_shuf"
    td.mkdir()
    (td / "done.json").write_text(json.dumps({"vagt_head_sha256": "ee" * 32, "trunk_unchanged": True, "synthetic_frames": False}))
    x = D.make_expect("shuf", str(td))
    assert x["file_sha256"] == "ee" * 32 and x["cfg"]["fut_steps"] == 8 and x["cfg"]["depth"] == 2 and x["cfg"]["n_queries"] == 64 and x["update"] == 5000
    assert x["meta"]["label_derange"] == 1 and x["meta"]["ckpt_sha256"] == "f09949e2a5f2f9661ad47457e77ddfd10f49117d64e095487809c1d04f7a34a4"
    assert D.make_expect("s0", str(td))["meta"]["label_derange"] == 0
    (td / "done.json").write_text(json.dumps({"vagt_head_sha256": "ee" * 32, "trunk_unchanged": False}))
    with pytest.raises(D.Refused, match="trunk_unchanged"):
        D.make_expect("s0", str(td))
    (td / "done.json").write_text(json.dumps({"vagt_head_sha256": "ee" * 32, "trunk_unchanged": True, "synthetic_frames": True}))
    with pytest.raises(D.Refused, match="SYNTHETIC"):
        D.make_expect("s0", str(td))


# ------------------------------------------------------------------------------------------------ precision mirrors the trainer
def test_precision_is_read_from_the_trainer_source(monkeypatch):
    p = D.trainer_precision()
    assert p == {"autocast_device_type": "cuda", "dtype": "bfloat16", "only_on_device": "cuda"}
    f, d = D.make_amp("cuda")
    assert d["applied"] and d["dtype"] == "bfloat16"
    assert D.make_amp("cpu")[1]["applied"] is False                          # device-conditional: bf16 on cuda only
    import inspect
    import vagt_train
    real = inspect.getsource
    monkeypatch.setattr(inspect, "getsource", lambda o: real(o).replace("torch.bfloat16", "torch.float16") if o is vagt_train.run else real(o))
    assert D.trainer_precision()["dtype"] == "float16"                       # follows the trainer, not a constant
    monkeypatch.setattr(inspect, "getsource", lambda o: real(o).replace("with amp():", "with nothing():") if o is vagt_train.run else real(o))
    with pytest.raises(D.Refused, match="no longer declares"):
        D.trainer_precision()


def _cpu_bf16(monkeypatch):
    spec = {"autocast_device_type": "cpu", "dtype": "bfloat16", "only_on_device": "cpu"}
    monkeypatch.setattr(D, "make_amp", lambda device: ((lambda: torch.autocast("cpu", dtype=torch.bfloat16)), {**spec, "applied": True, "device": str(device)}))


def test_dump_under_the_trainer_autocast_equals_the_head_forward_and_runmeta_pins_it(env, tmp_path, monkeypatch):
    _cpu_bf16(monkeypatch)
    o = tmp_path / "amp"
    assert D.main(args(env, o)) == 0
    rm = json.load(open(o / "RUNMETA.json"))
    assert rm["precision"]["applied"] and rm["precision"]["dtype"] == "bfloat16"
    res = D.assemble(str(o), "fixture", str(tmp_path / "a"))
    z = np.load(res["out"]["s0"])
    src = D.FixtureSource({"logs": LOGS, "seed": 7})
    src.setup("cpu")
    amp = lambda: torch.autocast("cpu", dtype=torch.bfloat16)   # noqa: E731
    src.amp = amp
    h, _ = D.load_vagt_head(env["heads"]["s0"])
    for i, t in enumerate(z["token"]):
        lg = next(lg for lg, tk in LOGS if str(t) in tk)
        ref = D.run_heads({"s0": h}, src.tap_ctx(lg, str(t)), amp)["s0"]
        for k in ("presence_logit", "cls_logits", "box", "fut"):
            assert np.array_equal(z[k][i], ref[k]), k
    # the fp32 dump of the same head differs (bf16 really ran), and a resume under another precision is refused
    monkeypatch.undo()
    assert D.main(args(env, tmp_path / "fp32")) == 0
    assert not np.array_equal(np.load(D.assemble(str(tmp_path / "fp32"), "fixture", str(tmp_path / "b"))["out"]["s0"])["presence_logit"], z["presence_logit"])
    assert D.main(args(env, o)) == 2


# ------------------------------------------------------------------------------------------------ CTRL-CTX
def ctx_args(env, out, heads=("s0",), extra=()):
    a = ["ctrlctx", "--set", "fixture", "--fixture-spec", env["spec"], "--no-expect", "--device", "cpu", "--out", str(out)]
    for h in heads:
        a += ["--head", f"{h}={env['heads'][h]}"]
    return a + list(extra)


def test_ctrlctx_exact_on_cpu_and_gates_the_dump(env, tmp_path):
    r = tmp_path / "cc.json"
    assert D.main(ctx_args(env, r, ("s0", "s1"))) == 0
    rep = json.load(open(r))
    assert rep["pass"] and rep["mode"] == "exact" and rep["n_tokens"] == 5 and all(v == 0.0 for v in rep["max_abs_diff"].values())
    _, i0 = D.load_vagt_head(env["heads"]["s0"])
    _, i1 = D.load_vagt_head(env["heads"]["s1"])
    prec = D.make_amp("cpu")[1]
    rep["n_tokens"] = D.CTRLCTX_N                                          # the report check wants the pre-registered N=8
    json.dump(rep, open(tmp_path / "cc8.json", "w"))
    D.check_ctrlctx_report(str(tmp_path / "cc8.json"), {"s0": i0, "s1": i1}, prec)
    for bad in ({"s0": i0}, {"s0": i1, "s1": i0}):                          # other heads
        with pytest.raises(D.Refused, match="other heads"):
            D.check_ctrlctx_report(str(tmp_path / "cc8.json"), bad, prec)
    with pytest.raises(D.Refused, match="missing"):
        D.check_ctrlctx_report(str(tmp_path / "nope.json"), {"s0": i0}, prec)
    rep["pass"] = False
    json.dump(rep, open(tmp_path / "ccf.json", "w"))
    with pytest.raises(D.Refused, match="FAILED") as e:
        D.check_ctrlctx_report(str(tmp_path / "ccf.json"), {"s0": i0, "s1": i1}, prec)
    assert e.value.rc == 5


def test_ctrlctx_perturbed_tap_fails(env, tmp_path):
    spec = tmp_path / "spec_flip.json"
    spec.write_text(json.dumps({"logs": LOGS, "seed": 7, "tap_mutate": "flip"}))
    e2 = dict(env, spec=str(spec))
    r = tmp_path / "ccf.json"
    assert D.main(ctx_args(e2, r)) == 5
    rep = json.load(open(r))
    assert not rep["pass"] and rep["max_abs_diff"]["ctx"] > 0


def test_ctrlctx_bf16_bounds_are_the_preregistered_ones(env):
    h, _ = D.load_vagt_head(env["heads"]["s0"])
    base = torch.randn(1, 40, 256, generator=torch.Generator().manual_seed(1))
    same = lambda lg, t: base                                           # noqa: E731
    pairs = [("l", "t")]
    ok = D.ctrl_ctx({"s0": h}, pairs, same, lambda lg, t: base * (1 + 2.0 ** -10), "cuda")      # far inside 2**-7
    assert ok["mode"] == "bf16" and ok["pass"] and ok["tolerance"] == {"ctx_rel": 2.0 ** -7, "field_rel": 2.0 ** -5}
    assert not D.ctrl_ctx({"s0": h}, pairs, same, lambda lg, t: base * 1.1, "cuda")["pass"]        # 10 % off: outside
    assert not D.ctrl_ctx({"s0": h}, pairs, same, lambda lg, t: base * (1 + 2.0 ** -10), "cpu")["pass"]   # exact mode on cpu: any difference fails
    assert not D.ctrl_ctx({"s0": h}, pairs, same, lambda lg, t: base[:, :20], "cuda")["pass"]       # shape mismatch


def test_ctrlctx_tokens_are_fixed_and_from_the_trainers_key_reader(monkeypatch):
    import vagt_train
    keys = [(f"log{i % 3}", f"{i:016x}") for i in range(40)]
    monkeypatch.setattr(vagt_train, "StoreKeyIndex", lambda logs: types_ns(keys))
    a = D.ctrlctx_tokens(["x"])
    assert len(a) == 8 and a == D.ctrlctx_tokens(["x"]) and a == sorted(keys, key=lambda k: hashlib.sha256(f"{k[0]}/{k[1]}".encode()).hexdigest())[:8]


def types_ns(keys):
    import types
    return types.SimpleNamespace(keys=keys)


def test_real_dump_requires_a_passing_ctrlctx_report(env, tmp_path):
    with pytest.raises(D.Refused, match="CTRL-CTX report"):
        D.check_ctrlctx_report(None, {}, {})
