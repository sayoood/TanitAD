"""R10-RL WP-B3: the in-run probe (`stack/scripts/r10rl_inrun_probe.py`) on synthetic dumps and a FAKE subprocess.  Tier T0 machinery; nothing is run on the bridge.

Pins: K4 fires only on two consecutive separated-worse probes; K5 / K6 thresholds (strict); a crashed / timed-out subprocess, a NaN read, a missing column and a sha mismatch
give PROBE-UNEVALUABLE (FAIL-BUILD) and a HALT.json; the probe reads the EMA, not the raw weights (MUTATION); K4's history survives a resume (MUTATION); launch() without
probe flags is refused; the run() -> hist -> ckpt.pt path carries the probe row.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests"), str(STACK.parent / "taniteval")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r10rl_inrun_probe as IP  # noqa: E402

N_LOGS, PER_LOG, K = 12, 4, 9
TOKENS = [f"t{i:03d}" for i in range(N_LOGS * PER_LOG)]
LOGS = [f"log{i // PER_LOG:02d}" for i in range(len(TOKENS))]


def base_cols(seed=0):
    g = np.random.default_rng(seed)
    t = g.uniform(0.3, 0.9, size=(len(TOKENS), K, 5))
    t[..., 0] = 1.0                                   # NC = DAC = 1 so a PDMS delta is exactly (5 dEP + 5 dTTC + 2 dC) / 12
    t[..., 1] = 1.0
    end = g.normal(size=(len(TOKENS), K, 2)) * 3.0
    pd = t[..., 0] * t[..., 1] * (5 * t[..., 2] + 5 * t[..., 4] + 2 * t[..., 3]) / 12
    return {"token": np.asarray(TOKENS), "log_name": np.asarray(LOGS), "pick": np.argmin(pd, axis=1).astype(np.int64),     # the pick is the WORST plan: never the best of the fan
            "fan_terms": t.astype(np.float32), "fan_end_xy": end.astype(np.float32)}


BASE = base_cols()


def rl_cols(*, ttc_down_ep_up=0.0, ep_shift=0.0, spread=1.0, kill_best=False, nan=False, drop_col=None):
    d = {k: v.copy() for k, v in BASE.items()}
    t = d["fan_terms"].astype(np.float64)
    t[..., 2] -= ttc_down_ep_up
    t[..., 4] += ttc_down_ep_up + ep_shift
    if kill_best:                                      # the best plan of every fan is ruined; the pick (not the best) is untouched
        pd = t[..., 0] * t[..., 1] * (5 * t[..., 2] + 5 * t[..., 4] + 2 * t[..., 3]) / 12
        for i in range(len(TOKENS)):
            b = int(np.argmax(pd[i]))
            assert b != d["pick"][i]
            t[i, b, 4] = 0.0
            t[i, b, 2] = 0.0
    d["fan_terms"] = t.astype(np.float32)
    e = d["fan_end_xy"]
    d["fan_end_xy"] = (e.mean(1, keepdims=True) + spread * (e - e.mean(1, keepdims=True))).astype(np.float32)
    if nan:
        d["fan_terms"][3, 2, 1] = np.nan
    if drop_col:
        del d[drop_col]
    return d


def write_base(tmp):
    p = Path(tmp) / "base.npz"
    np.savez(p, **BASE)
    return p


def write_tokens(tmp):
    p = Path(tmp) / "tokens.json"
    p.write_text(json.dumps({"tokens": TOKENS}), encoding="utf-8")
    return p


class Fake:
    """The runner: parses the command, records the ckpt it was handed, writes the dump `provider(update)` returns (or fails)."""

    def __init__(self, provider, rc=0, raise_timeout=False):
        self.provider, self.rc, self.raise_timeout = provider, rc, raise_timeout
        self.cmds, self.ckpts = [], []

    def __call__(self, cmd, env, log_path, timeout_s):
        self.cmds.append(cmd)
        out, ck = None, None
        for i in range(len(cmd) - 1):
            if cmd[i] == "--out":
                out = cmd[i + 1]
            if cmd[i] == "--ckpt":
                ck = cmd[i + 1]
        upd = int(Path(ck).name.split("_")[-1].split(".")[0])
        self.ckpts.append(torch.load(ck, map_location="cpu", weights_only=False))
        if self.raise_timeout:
            raise subprocess.TimeoutExpired(cmd, 1.0)
        if self.rc != 0:
            return self.rc
        os.makedirs(out, exist_ok=True)
        np.savez(os.path.join(out, "part_R8_LEGAL_0000.npz"), **self.provider(upd))
        return 0


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gen = torch.nn.Linear(3, 3)
        self.rank = torch.nn.Linear(3, 3)


def tiny_and_ema():
    m = Tiny()
    for p in m.rank.parameters():
        p.requires_grad_(False)
    from tanitad.train import weight_ema as W
    ema = W.WeightEMA(m, 0.9, exclude=lambda n: not n.startswith("gen."))
    with torch.no_grad():
        for p in m.gen.parameters():
            p.add_(1.0)                               # the raw gen now differs from its EMA shadow
    return m, ema


def mk(tmp, provider, *, total=50, rc=0, raise_timeout=False, **kw):
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    tok, base = write_tokens(tmp), write_base(tmp)
    fake = Fake(provider, rc, raise_timeout)
    pr = IP.InRunProbe(tokens_path=str(tok), tokens_sha256=IP.sha256_file(tok), base_path=str(base), base_sha256=IP.sha256_file(base), code_dir=str(tmp),
                       bridge_argv=["--arm", "R8_LEGAL"], total_updates=total, runner=fake, expect_k=K, n_boot=200, **kw)
    return pr, fake


def call(pr, update, out):
    m, ema = tiny_and_ema()
    return pr(update=update, model=m, ema=ema, out_dir=out)


def rules(h):
    return [x["rule"] for x in h]


# --------------------------------------------------------------------------- K4
def test_k4_fires_only_on_two_consecutive_separated_worse_probes(tmp_path):
    worse = {10: 0.1, 20: 0.0, 30: 0.1, 40: 0.1}       # TTC down / EP up by the same amount: TTC separated worse, PDMS delta 0
    pr, _ = mk(tmp_path, lambda u: rl_cols(ttc_down_ep_up=worse[u]))
    out = tmp_path / "o"
    got = [rules(call(pr, u, out)) for u in (10, 20, 30, 40)]
    assert got == [[], [], [], ["K4"]], got
    rec = json.load(open(out / "probe_40.json", encoding="utf-8"))
    assert rec["halts"][0]["outcome_row"] == "ADVERSE" and rec["row"]["TTC"]["hi"] < 0


def test_k4_any_of_three_terms_counts_across_different_terms(tmp_path):
    pr, _ = mk(tmp_path, lambda u: rl_cols(ttc_down_ep_up=0.1))
    pr.rows = [{"update": 5, "NC": {"hi": -1.0}, "DAC": {"hi": 1.0}, "TTC": {"hi": 1.0}}]   # an earlier probe worse on NC, this one worse on TTC
    assert rules(call(pr, 10, tmp_path / "o")) == ["K4"]


# --------------------------------------------------------------------------- K5, K6
def test_k5_threshold_is_strict_and_needs_hi_below_zero(tmp_path):
    # NC = DAC = 1: PDMS delta = 100 * 5 d / 12 points.  d = -0.0144 -> -0.600, d = -0.0096 -> -0.400
    pr, _ = mk(tmp_path, lambda u: rl_cols(ep_shift=-0.0144 if u == 10 else -0.0096))
    assert rules(call(pr, 10, tmp_path / "o")) == ["K5"]
    assert rules(call(pr, 20, tmp_path / "o")) == []


def test_k6_best_of_fan_drop_and_endpoint_spread(tmp_path):
    cases = {10: rl_cols(kill_best=True), 20: rl_cols(spread=0.5), 30: rl_cols(spread=0.7), 40: rl_cols()}
    pr, _ = mk(tmp_path, lambda u: cases[u])
    got = {u: rules(call(pr, u, tmp_path / "o")) for u in (10, 20, 30, 40)}
    assert got == {10: ["K6"], 20: ["K6"], 30: [], 40: []}, got
    r = json.load(open(tmp_path / "o" / "probe_20.json", encoding="utf-8"))["row"]
    assert abs(r["spread_rl"] / r["spread_base"] - 0.5) < 1e-3


def test_headline_follows_the_outcome_precedence(tmp_path):
    pr, _ = mk(tmp_path, lambda u: rl_cols(ep_shift=-0.03, spread=0.5))     # K5 and K6 both
    h = call(pr, 10, tmp_path / "o")
    assert set(rules(h)) == {"K5", "K6"} and all(x["outcome_row"] == "HALTED" for x in h)


# --------------------------------------------------------------------------- PROBE-UNEVALUABLE
def _assert_unevaluable(h, tmp_path):
    assert rules(h) == ["PROBE-UNEVALUABLE"] and h[0]["outcome_row"] == "FAIL-BUILD" and "FAIL-BUILD" in h[0]["reason"]
    from tanitad.refs import refcv10_rl_train as TR
    out = tmp_path / "halt"
    out.mkdir()
    rec = TR.write_halt(out, h, 10, "rh")
    on_disk = json.load(open(out / "HALT.json", encoding="utf-8"))
    assert on_disk["rule"] == "PROBE-UNEVALUABLE" and "FAIL-BUILD" in on_disk["reason"] and on_disk["step"] == 10 and (out / "STOP").exists() and rec["rule"] == on_disk["rule"]
    import r10rl_read as RR
    assert on_disk["rule"] in RR.FAIL_BUILD_HALT_RULES


def test_a_crashed_subprocess_is_unevaluable_not_no_halt(tmp_path):
    pr, _ = mk(tmp_path, lambda u: rl_cols(), rc=3)
    _assert_unevaluable(call(pr, 10, tmp_path / "o"), tmp_path)


def test_a_timed_out_subprocess_is_unevaluable(tmp_path):
    pr, _ = mk(tmp_path, lambda u: rl_cols(), raise_timeout=True)
    _assert_unevaluable(call(pr, 10, tmp_path / "o"), tmp_path)


def test_a_nan_read_is_unevaluable(tmp_path):
    pr, _ = mk(tmp_path, lambda u: rl_cols(nan=True))
    _assert_unevaluable(call(pr, 10, tmp_path / "o"), tmp_path)


def test_a_dump_without_the_full_fan_columns_is_unevaluable(tmp_path):
    pr, _ = mk(tmp_path, lambda u: rl_cols(drop_col="fan_end_xy"))
    _assert_unevaluable(call(pr, 10, tmp_path / "o"), tmp_path)


def test_a_base_dump_that_no_longer_hashes_is_unevaluable(tmp_path):
    pr, fake = mk(tmp_path, lambda u: rl_cols())
    Path(pr.base_path).write_bytes(b"tampered")
    _assert_unevaluable(call(pr, 10, tmp_path / "o"), tmp_path)
    assert fake.cmds == []                              # refused BEFORE any subprocess


def test_a_missing_token_is_unevaluable(tmp_path):
    def prov(u):
        d = rl_cols()
        return {k: (v[:-1] if hasattr(v, "shape") else v) for k, v in d.items()}
    pr, _ = mk(tmp_path, prov)
    h = call(pr, 10, tmp_path / "o")
    assert rules(h) == ["PROBE-UNEVALUABLE"]


# --------------------------------------------------------------------------- the probe reads the EMA (mutation)
def _ema_check(tmp_path):
    pr, fake = mk(tmp_path, lambda u: rl_cols())
    m, ema = tiny_and_ema()
    pr(update=10, model=m, ema=ema, out_dir=tmp_path / "o")
    ck = fake.ckpts[0]
    assert ck["kind"] == "ema_model_only" and ck["step"] == 10
    for n, v in ck["model"].items():
        if n in ema.shadow:
            assert torch.equal(v, ema.shadow[n]), n                          # the EMA value ...
            assert not torch.equal(v, dict(m.named_parameters())[n].detach()), n   # ... not the raw weight (the raw was moved by +1)
        else:
            assert torch.equal(v, m.state_dict()[n]), n                      # the frozen rank copy as it is


def test_the_probe_reads_the_ema_not_the_raw_weights(tmp_path):
    _ema_check(tmp_path)


def test_MUTATION_a_probe_that_writes_the_raw_weights_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(IP.InRunProbe, "write_ckpt", staticmethod(lambda model, ema, update, pdir: _raw(model, update, pdir)))
    with pytest.raises(AssertionError):
        _ema_check(tmp_path)


def _raw(model, update, pdir):
    path = os.path.join(pdir, f"ckpt_ema_{update}.pt")
    torch.save({"model": model.state_dict(), "step": int(update), "kind": "ema_model_only"}, path)
    return path


# --------------------------------------------------------------------------- K4 history survives a resume (mutation)
def _resume_scenario(tmp_path, restore=None):
    pr1, _ = mk(tmp_path / "a", lambda u: rl_cols(ttc_down_ep_up=0.1), total=50)
    out = tmp_path / "o"
    assert rules(call(pr1, 10, out)) == []
    hist = [{"grad_norm": 1.0}] * 9 + [{"grad_norm": 1.0, "probe": pr1.last_row}]       # what run() leaves in hist[-1] -> ckpt.pt
    json.loads(json.dumps(hist))                                                       # the row is plain JSON
    pr2, _ = mk(tmp_path / "b", lambda u: rl_cols(ttc_down_ep_up=0.1), total=50)      # a fresh process: nothing in memory
    (restore or IP.InRunProbe.restore)(pr2, hist, 10, out)
    return rules(call(pr2, 20, out))


def test_k4_history_survives_a_resume(tmp_path):
    assert _resume_scenario(tmp_path) == ["K4"]


def test_MUTATION_a_resume_that_forgets_the_history_misses_k4(tmp_path):
    def forgetful(self, hist, start, out_dir):
        self.rows, self.last_row = [], None
    assert _resume_scenario(tmp_path, forgetful) == []                               # the mutated restore loses K4 ...
    # ... and the real one does not: that is the pin (test above)


def test_resume_falls_back_to_the_probe_file_and_refuses_a_missing_verdict(tmp_path):
    pr1, _ = mk(tmp_path / "a", lambda u: rl_cols(ttc_down_ep_up=0.1), total=50)
    out = tmp_path / "o"
    call(pr1, 10, out)                                                                # ckpt of update 10 was written BEFORE this probe: hist has no row
    pr2, _ = mk(tmp_path / "b", lambda u: rl_cols(ttc_down_ep_up=0.1), total=50)
    pr2.restore([{"grad_norm": 1.0}] * 10, 10, out)
    assert [r["update"] for r in pr2.rows] == [10]
    pr3, _ = mk(tmp_path / "c", lambda u: rl_cols(), total=50)
    from tanitad.refs import refcv10_rl_train as TR
    with pytest.raises(TR.RlInputError, match="resume REFUSED"):
        pr3.restore([{"grad_norm": 1.0}] * 20, 20, out)                              # past probe point 20 with no verdict anywhere


# --------------------------------------------------------------------------- the command and the launch refusal
def test_the_command_pins_the_instrument_and_the_labeller_backend(tmp_path):
    pr, fake = mk(tmp_path, lambda u: rl_cols(), label_argv=["--label-backend", "pdm", "--label-workers", "10"])
    call(pr, 10, tmp_path / "o")
    c = fake.cmds[0]
    for flag in ("--full-fan", "--mode", "--chains", "--tokens-file", "--ckpt", "--out"):
        assert flag in c
    assert c[c.index("--mode") + 1] == "sample" and c[c.index("--chains") + 1] == "off" and c[c.index("--label-backend") + 1] == "pdm"
    assert c.index("--full-fan") > c.index("--arm")                                   # fixed arguments come last: the sidecar cannot override them


def test_make_probe_refuses_without_the_probe_flags_and_on_a_bad_hash(tmp_path):
    from tanitad.refs import refcv10_rl_train as TR
    a = type("A", (), {"steps": 50})()
    with pytest.raises(TR.RlInputError, match="needs the in-run probe"):
        IP.make_probe(a)
    tok, base = write_tokens(tmp_path), write_base(tmp_path)
    (tmp_path / "r10rl_probe.py").write_text("", encoding="utf-8")
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"argv": ["--r10-rl-split"]}), encoding="utf-8")
    (tmp_path / "probe_bridge.json").write_text(json.dumps({"argv": ["--config", str(cfg)]}), encoding="utf-8")
    a = type("A", (), {"steps": 50, "r10_rl_probe_tokens": str(tok), "r10_rl_probe_tokens_sha256": IP.sha256_file(tok), "r10_rl_probe_base": str(base),
                       "r10_rl_probe_base_sha256": IP.sha256_file(base), "r10_rl_probe_code": str(tmp_path), "r10_label_backend": "synthetic"})()
    pr = IP.make_probe(a)
    assert pr.total_updates == 50 and "--label-backend" in pr.label_argv
    a.r10_rl_probe_base_sha256 = "0" * 64
    with pytest.raises(TR.RlInputError, match="refused"):
        IP.make_probe(a)
    a.r10_rl_probe_base_sha256 = IP.sha256_file(base)
    cfg.write_text(json.dumps({"argv": []}), encoding="utf-8")
    with pytest.raises(TR.RlInputError, match="r10-rl-split"):
        IP.make_probe(a)


# --------------------------------------------------------------------------- the base dump CLI step
def test_base_dump_step_writes_one_npz_with_its_sha(tmp_path):
    (tmp_path / "r10rl_probe.py").write_text("", encoding="utf-8")
    (tmp_path / "probe_bridge.json").write_text(json.dumps({"argv": ["--config", "split.json", "--arm", "R8_LEGAL"]}), encoding="utf-8")
    tok = write_tokens(tmp_path)
    fake = Fake(lambda u: BASE)
    # the fake derives the update from the ckpt name: use a name it can parse
    init = tmp_path / "ckpt_ema_0.pt"
    torch.save({"model": {}}, init)
    r = IP.make_base_dump(code_dir=str(tmp_path), ckpt=str(init), config="unsplit.json", tokens_path=str(tok), tokens_sha256=IP.sha256_file(tok), out_npz=tmp_path / "b.npz",
                          runner=fake, expect_k=K)
    assert r["n"] == len(TOKENS) and r["k"] == K and r["sha256"] == IP.sha256_file(tmp_path / "b.npz")
    c = fake.cmds[0]
    assert [c[i + 1] for i in range(len(c) - 1) if c[i] == "--config"] == ["split.json", "unsplit.json"]   # the init's own config comes last and wins
    z = np.load(tmp_path / "b.npz", allow_pickle=False)
    assert sorted(str(t) for t in z["token"]) == TOKENS and "fan_end_xy" in z.files


# --------------------------------------------------------------------------- through launch(): run() -> hist -> ckpt.pt, and the resume
def _world(tmp_path):
    import test_refcv10_rl_data_ckpt as DC
    rig = DC.T1.Rig()
    return DC, rig, DC.World(rig, tmp_path, steps=2, save_every=1)


def test_launch_refuses_without_probe_flags(tmp_path):
    DC, rig, w = _world(tmp_path)
    with pytest.raises(w.TR.RlInputError, match="needs the in-run probe"):
        w.launch(DC.data_mod(), tmp_path / "o", probe=None)


def test_launch_carries_the_probe_row_into_ckpt_and_k4_halts_the_run(tmp_path):
    DC, rig, w = _world(tmp_path / "w")
    pr, _ = mk(tmp_path / "p", lambda u: rl_cols(ttc_down_ep_up=0.1), total=2)
    out = tmp_path / "o"
    res = w.launch(DC.data_mod(), out, probe=pr)
    assert res["halted"] == "K4" and res["updates_done"] == 2
    h = json.load(open(out / "HALT.json", encoding="utf-8"))
    assert h["rule"] == "K4" and h["step"] == 2 and "K4" in h["reason"]
    ck = DC.data_mod().load_ckpt(out / "ckpt.pt")
    assert ck["history"][0]["probe"]["update"] == 1                                   # update 1's probe row rode in ckpt.pt (written at update 2)
    assert (out / "probe_1.json").exists() and (out / "probe_2.json").exists()


def test_launch_resume_keeps_k4_history(tmp_path):
    DC, rig, w = _world(tmp_path / "w")
    pr, _ = mk(tmp_path / "p", lambda u: rl_cols(ttc_down_ep_up=0.1), total=2)

    def crash_after_probe_1(update, model, ema, out_dir):
        h = pr(update=update, model=model, ema=ema, out_dir=out_dir)
        if update == 1:
            raise DC.Crash("crash right after the probe of update 1 (ckpt 1 was written BEFORE it)")
        return h
    crash_after_probe_1.last_row = None
    out = tmp_path / "o"
    with pytest.raises(DC.Crash):
        w.launch(DC.data_mod(), out, probe=crash_after_probe_1)
    assert (out / "probe_1.json").exists()
    rig.restore()
    rig.perturb(seed=3)
    pr2, _ = mk(tmp_path / "p2", lambda u: rl_cols(ttc_down_ep_up=0.1), total=2)
    res = w.launch(DC.data_mod(), out, probe=pr2)                                      # restore(): probe 1's verdict comes from probe_1.json
    assert res["halted"] == "K4", res["halted"]
