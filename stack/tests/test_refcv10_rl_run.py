"""R10-RL WP-B2 part 2a: the update loop `refcv10_rl_train.run` (CPU, the tiny refcv8-type rig of `test_refcv10_rl_train.py`, a SYNTHETIC labeller, INJECTED batches).  RUN AS A WHOLE FILE.

* a few updates run; every logged row carries the loss key `r10_rl` (launch_gate's LIVE_WEIGHT_RULES) and `r10_kl`, `n_labelled`, the timings;
* the gen tensors change and EVERY other tensor (parameters and buffers) is bit-identical after N updates;
* the `--w-r10-rl 0` control (the plan: gen grads exactly 0.0, parameter change exactly 0.0) leaves gen exactly unchanged, and does not trip K3 by design;
* K1 and K2 write HALT.json (rule, value, threshold, update, step, reason, run_hash) + STOP and stop the loop; a latched out-dir refuses a restart;
* PACE fires on a slow fake clock only from the micro-step window, not on one slow outlier outside it (the literal window is patched to 2..4 here);
* the EMA covers the gen list only; the trainable-set assert catches an unfrozen tensor; the probe hook is called at the planned fractions and its halt latches;
* MUTATIONS (a COPY of the module source with one statement changed; the same check must go RED, the unmutated control GREEN): the HALT write removed, the EMA exclusion removed,
  the gradient clip removed.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_refcv10_rl_train as T1  # noqa: E402  (the tiny rig and the scripted labeller)

ACCUM = 2


class FakeClock:
    """Called once at the start and once per finished micro-step: ``deltas[i]`` seconds before call i+1 (the last one repeats)."""

    def __init__(self, deltas):
        self.deltas, self.t, self.i = list(deltas), 0.0, -1

    def __call__(self):
        if self.i >= 0:
            self.t += self.deltas[min(self.i, len(self.deltas) - 1)]
        self.i += 1
        return self.t


@pytest.fixture(scope="module")
def rig():
    return T1.Rig()


class Env:
    def __init__(self, rig, TR, *, steps=3, w_rl=1.0, kl_beta=0.04, halt_k1=1000.0, halt_k2=0.99, grad_clip=2.0, lr=1e-5, mask=None, ema_decay=0.998):
        rig.restore()
        self.rig, self.TR = rig, TR
        rig.m.eval()
        self.tc = TR.RlTrainConfig(w_rl=w_rl, kl_beta=kl_beta, gamma=0.8, dose="D1", groups=T1.G, k_top=T1.K - 1, k_rand=1, accum=ACCUM, grad_clip=grad_clip, seed=0,
                                   batch=T1.B, halt_k1=halt_k1, halt_k2=halt_k2)
        rig.m._r10rl_cfg = self.tc
        self.args = types.SimpleNamespace(steps=steps, lr=lr, weight_decay=0.0, ema_decay=ema_decay, seed=0, batch=T1.B)
        self.labeller = rig.lab(rig.terms("spread"), mask=mask)
        self.start = {n: p.detach().clone() for n, p in rig.m.named_parameters()}
        self.start_buf = {n: b.detach().clone() for n, b in rig.m.named_buffers()}

    def batches(self):
        return itertools.repeat((self.rig.bt, self.rig.metas))

    def forward(self, m, bt):
        self.rig.R.forward(self.rig.cfg, m, bt)
        return self.rig.out

    def run(self, out_dir, **kw):
        kw.setdefault("halt_window", 2)
        return self.TR.run(self.rig.m, self.args, batches=self.batches(), forward=self.forward, out_dir=out_dir, labeller=self.labeller, human=self.rig.human, **kw)

    def gen(self):
        return set(self.rig.RL.gen_tensor_names(self.rig.m))


def rows(out_dir):
    return [json.loads(x) for x in (Path(out_dir) / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# the checks shared by the tests and the mutation proofs: each returns FAILURE lines ([] = green)                                           #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def check_halt_written(rig, TR, out_dir) -> list:
    env = Env(rig, TR, steps=4, halt_k1=1e-12)
    res = env.run(out_dir)
    bad = []
    if res["halted"] != "K1":
        bad.append(f"K1 did not halt the loop: halted={res['halted']!r}")
    if not (Path(out_dir) / "HALT.json").exists():
        bad.append("no HALT.json written")
    else:
        h = json.loads((Path(out_dir) / "HALT.json").read_text(encoding="utf-8"))
        for k in ("rule", "value", "threshold", "update", "step", "reason", "run_hash", "verdict", "utc"):
            if k not in h:
                bad.append(f"HALT.json lacks {k}")
    if not (Path(out_dir) / "STOP").exists():
        bad.append("no STOP written")
    return bad


def check_ema_gen_only(rig, TR, out_dir) -> list:
    env = Env(rig, TR, steps=3)
    res = env.run(out_dir)
    bad = []
    ema = res["ema"]
    if set(ema.shadow) != env.gen():
        bad.append(f"EMA shadow is not the gen list ({len(set(ema.shadow) ^ env.gen())} differences)")
    return bad


def check_clip(rig, TR, out_dir) -> list:
    env = Env(rig, TR, steps=2, grad_clip=1e-4, halt_k1=1e9)
    env.run(out_dir)
    ups = [r for r in rows(out_dir) if r["kind"] == "update"]
    bad = []
    for r in ups:
        if not r["grad_norm"] > 1e-4:
            bad.append(f"update {r['update']}: the pre-clip norm {r['grad_norm']:.3g} is not above the clip (the check is void)")
        if not r["grad_norm_post_clip"] <= 1e-4 * (1 + 1e-4):
            bad.append(f"update {r['update']}: post-clip norm {r['grad_norm_post_clip']:.3g} above the clip 1e-4")
    return bad


def load_mutant(tmp_path, old: str, new: str):
    src = (STACK / "tanitad" / "refs" / "refcv10_rl_train.py").read_text(encoding="utf-8")
    assert src.count(old) == 1, f"mutation anchor occurs {src.count(old)} times"
    p = Path(tmp_path) / "refcv10_rl_train_mut.py"
    p.write_text(src.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("refcv10_rl_train_mut", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["refcv10_rl_train_mut"] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# the tests                                                                                                                                  #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_run_logs_and_trains(rig, tmp_path):
    env = Env(rig, rig.TR, steps=3)
    res = env.run(tmp_path)
    assert res["halted"] is None and res["updates_done"] == 3
    rs = rows(tmp_path)
    micro = [r for r in rs if r["kind"] == "micro"]
    upd = [r for r in rs if r["kind"] == "update"]
    assert len(micro) == 3 * ACCUM and len(upd) == 3
    for r in rs:
        assert np.isfinite(r["r10_rl"]) and np.isfinite(r["r10_kl"]) and r["n_labelled"] >= 0
    assert all(r["n_labelled"] == T1.B for r in micro)
    assert all("micro_step_s" in r and "propose_s" in r for r in micro)
    assert all(r["grad_norm"] > 0.0 for r in upd), "the gen gradient is dead"
    assert [r["micro"] for r in micro] == list(range(3 * ACCUM))
    # gen moved, nothing else did (parameters AND buffers, bit for bit)
    gen = env.gen()
    cur = dict(rig.m.named_parameters())
    moved = {n for n in gen if not torch.equal(cur[n].detach(), env.start[n])}
    assert moved, "no gen tensor changed"
    assert all(torch.equal(p.detach(), env.start[n]) for n, p in cur.items() if n not in gen), "a non-gen parameter changed"
    assert all(torch.equal(b.detach(), env.start_buf[n]) for n, b in rig.m.named_buffers()), "a buffer changed"


def test_control_w_zero_leaves_gen_exactly(rig, tmp_path):
    env = Env(rig, rig.TR, steps=3, w_rl=0.0)
    res = env.run(tmp_path)
    assert res["halted"] is None and res["updates_done"] == 3          # K3-UNARMED is skipped for the control by design
    upd = [r for r in rows(tmp_path) if r["kind"] == "update"]
    assert all(r["grad_norm"] == 0.0 for r in upd), [r["grad_norm"] for r in upd]
    cur = dict(rig.m.named_parameters())
    assert all(torch.equal(cur[n].detach(), env.start[n]) for n in cur), "a tensor moved at weight 0"
    assert res["history"][-1]["param_delta_norm"] == 0.0
    # control of the control: the same rig at weight 1 does move gen
    env1 = Env(rig, rig.TR, steps=1, w_rl=1.0)
    env1.run(Path(tmp_path) / "w1")
    cur = dict(rig.m.named_parameters())
    assert any(not torch.equal(cur[n].detach(), env1.start[n]) for n in env1.gen())


def test_k1_halt_latches_and_refuses_restart(rig, tmp_path):
    assert check_halt_written(rig, rig.TR, tmp_path) == []
    h = json.loads((tmp_path / "HALT.json").read_text(encoding="utf-8"))
    assert h["rule"] == "K1" and h["update"] == 2 and h["step"] == 2 and h["value"] > h["threshold"] == 1e-12
    assert len(rows(tmp_path)) == 2 * ACCUM + 2, "the loop ran past the halt"
    env = Env(rig, rig.TR, steps=4)
    with pytest.raises(rig.TR.RlTrainError, match="HALT.json exists"):
        env.run(tmp_path)


def test_k2_halt(rig, tmp_path, monkeypatch):
    monkeypatch.setattr(rig.TR.V, "k2_out_of_box_share", lambda u: 0.9)
    env = Env(rig, rig.TR, steps=4, halt_k2=0.1)
    res = env.run(tmp_path)
    assert res["halted"] == "K2" and res["updates_done"] == 2
    h = json.loads((tmp_path / "HALT.json").read_text(encoding="utf-8"))
    assert h["rule"] == "K2" and abs(h["value"] - 0.9) < 1e-9 and h["update"] == 2


def test_pace_stop_inside_the_window_only(rig, tmp_path, monkeypatch):
    monkeypatch.setattr(rig.TR.V, "PACE_FIRST", 2)
    monkeypatch.setattr(rig.TR.V, "PACE_LAST", 4)
    env = Env(rig, rig.TR, steps=4)
    res = env.run(tmp_path / "slow", clock=FakeClock([9.0]))
    assert res["halted"] == "PACE" and res["updates_done"] == 2, res["halted"]
    h = json.loads((tmp_path / "slow" / "HALT.json").read_text(encoding="utf-8"))
    assert h["rule"] == "PACE" and abs(h["value"] - 9.0) < 1e-9 and h["threshold"] == 8.5
    # controls: at the cap (8.0), and one slow outlier OUTSIDE the window (micro-step 1), do not fire
    env = Env(rig, rig.TR, steps=4)
    assert env.run(tmp_path / "ok", clock=FakeClock([8.0]))["halted"] is None
    env = Env(rig, rig.TR, steps=4)
    assert env.run(tmp_path / "outlier", clock=FakeClock([100.0, 8.0]))["halted"] is None


def test_ema_covers_gen_only(rig, tmp_path):
    assert check_ema_gen_only(rig, rig.TR, tmp_path) == []
    env = Env(rig, rig.TR, steps=3)
    res = env.run(tmp_path / "b")
    ema, cur = res["ema"], dict(rig.m.named_parameters())
    assert ema.num_updates == 3 and ema.decay == 0.998
    d_live = sum(float((cur[n].detach() - env.start[n]).pow(2).sum()) for n in env.gen()) ** 0.5
    d_ema = sum(float((ema.shadow[n] - env.start[n]).pow(2).sum()) for n in env.gen()) ** 0.5
    assert 0.0 < d_ema < d_live, (d_ema, d_live)


def test_grad_clip_is_applied(rig, tmp_path):
    assert check_clip(rig, rig.TR, tmp_path) == []


def test_trainable_assert_catches_an_unfrozen_tensor(rig, tmp_path):
    env = Env(rig, rig.TR, steps=2)
    extra = next(n for n, p in rig.m.named_parameters() if n not in env.gen())
    dict(rig.m.named_parameters())[extra].requires_grad_(True)
    try:
        with pytest.raises(rig.TR.RlTrainError, match="trainable set is not the gen list"):
            env.run(tmp_path)
    finally:
        rig.RL.freeze_all_but_gen(rig.m)
    assert not (tmp_path / "metrics.jsonl").exists() or rows(tmp_path) == [], "a micro-step ran on an unfrozen model"


def test_probe_fractions_and_hook(rig, tmp_path):
    assert rig.TR.probe_updates(1422) == (284, 569, 853, 1138, 1422)
    env = Env(rig, rig.TR, steps=5)
    seen = []

    def probe(update, model, ema, out_dir):
        seen.append((update, type(ema).__name__, Path(out_dir) == Path(tmp_path)))
        return None

    res = env.run(tmp_path, probe=probe)
    assert res["halted"] is None and [s[0] for s in seen] == [1, 2, 3, 4, 5] == list(rig.TR.probe_updates(5))
    assert all(s[1] == "WeightEMA" and s[2] for s in seen)
    # a probe verdict latches like any halt
    env = Env(rig, rig.TR, steps=5)
    res = env.run(Path(tmp_path) / "p", probe=lambda update, model, ema, out_dir: [{"rule": "K4", "value": -1.0, "threshold": 0.0, "reason": "K4 test"}] if update == 3 else None)
    assert res["halted"] == "K4" and res["updates_done"] == 3
    assert json.loads((Path(tmp_path) / "p" / "HALT.json").read_text(encoding="utf-8"))["rule"] == "K4"


def test_all_unlabelled_runs_without_loss(rig, tmp_path):
    env = Env(rig, rig.TR, steps=3)
    # every clip unlabelled: the pipe's 2 % stop needs >= 200 sets, so a short run does not latch it; the loop must instead run with no loss and exactly zero gradient
    env.labeller = rig.lab(rig.terms("spread"), mask=[0.0, 0.0, 0.0])
    res = env.run(tmp_path)
    assert res["halted"] is None
    assert all(r["n_labelled"] == 0 and r["r10_rl"] == 0.0 for r in rows(tmp_path) if r["kind"] == "micro")
    assert all(r["grad_norm"] == 0.0 for r in rows(tmp_path) if r["kind"] == "update")


def test_no_batch_source_is_refused(rig, tmp_path):
    env = Env(rig, rig.TR, steps=1)
    with pytest.raises(rig.TR.RlTrainError, match="part 2b"):
        rig.TR.run(rig.m, env.args, batches=None, forward=None, out_dir=tmp_path, labeller=env.labeller, human=rig.human)


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# mutation proofs: the unmutated copy is GREEN, the mutated one RED                                                                          #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
MUTANTS = {
    "halt_write_removed": ("    with open(os.path.join(out_dir, \"HALT.json\"), \"w\", encoding=\"utf-8\") as fh:\n        json.dump(rec, fh, indent=1, default=float)\n",
                           "    pass\n", check_halt_written),
    "ema_exclusion_removed": ("exclude=lambda n: n not in gen_set)         # the shadow holds the gen tensors ONLY", "exclude=None)", check_ema_gen_only),
    "clip_removed": ("gn = float(torch.nn.utils.clip_grad_norm_(gen_params, float(cfg.grad_clip)))",
                     "gn = float(torch.nn.utils.get_total_norm([p.grad for p in gen_params if p.grad is not None]))", check_clip),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutation_goes_red(rig, tmp_path, name):
    old, new, check = MUTANTS[name]
    green = check(rig, rig.TR, tmp_path / "green")
    assert green == [], f"the control (unmutated) is not green: {green}"
    mut = load_mutant(tmp_path, old, new)
    try:
        red = check(rig, mut, tmp_path / "red")
    except Exception as e:                                           # a crash is a RED too
        red = [f"raised {type(e).__name__}: {e}"]
    assert red, f"mutation {name} stayed GREEN: the check does not guard that statement"
