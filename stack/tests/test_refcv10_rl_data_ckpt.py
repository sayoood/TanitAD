"""R10-RL WP-B2 part 2b: the pool data source, the A1X-C warm start, checkpoint / resume and the done-marker (`tanitad.refs.refcv10_rl_data`).  RUN AS A WHOLE FILE.

CPU only, the tiny refcv8-type rig of `test_refcv10_rl_train.py` + the update loop of `test_refcv10_rl_run.py`, a tiny SYNTHETIC V3-like dataset (rows with `index` / `episodes[e].episode_id`,
12 pool rows + 3 rows of one RL-HOLD log), a synthetic labeller.

* batches: never a hold token, the pool covered exactly once per epoch, the same order for the same seed (another order for another seed), a resume position equals the tail of the full order;
* init: an md5 that differs from the file's is REFUSED (nothing loaded); the warm start is exact;
* the KL reference IS the init gen (not the model as built / perturbed), is the same after a resume, and a resume that would re-derive it from the live model is refused (and caught by a test, mutation);
* ckpt round trip: a run crashed after update 1 and resumed ends BIT-IDENTICAL to the uninterrupted run (model, EMA, optimiser, history), with the same next batch; the write is atomic;
* the probe loader's contract (a dict with a "model" that strict-loads into a fresh split build, a config argv carrying `--r10-rl-split`);
* the done-marker `summary.json` `{"done": true, "step": N}` appears only when every update ran;
* MUTATIONS (a COPY of the module source with one statement changed, loaded in-process; the same check must go RED, the unmutated control GREEN): the md5 check removed, the reference rebuilt from the
  live model after the resume (and its sha check off), the per-batch hold guard removed, the resume position ignored.
"""
from __future__ import annotations

import importlib.util
import json
import re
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

import test_refcv10_rl_run as T2  # noqa: E402  (Env: the tiny rig, the config, the scripted labeller)
import test_refcv10_rl_train as T1  # noqa: E402

N_POOL, N_HOLD = 12, 3                                   # 12 pool rows = 4 batches of 3 = 2 updates of accum 2
ARGV = ["--arm", "tiny", "--r10-rl", "--r10-rl-split", "--steps", "2"]


class Crash(RuntimeError):
    pass


@pytest.fixture(scope="module")
def rig():
    return T1.Rig()


def data_mod():
    from tanitad.refs import refcv10_rl_data as D
    return D


class Ep:
    def __init__(self, sid):
        self.episode_id = sid


class TinyDS(torch.utils.data.Dataset):
    """A tiny V3-like dataset: ``index`` = [(episode index, t)], ``episodes[e].episode_id``; item i = one row of the rig batch + its own row number."""

    def __init__(self, bt, n):
        self.bt, self.n = bt, n
        self.index = [(i, 0) for i in range(n)]
        self.episodes = [Ep(1000 + i) for i in range(n)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        e_i, _t = self.index[i]
        item = {k: v[e_i % 3].clone() for k, v in self.bt.items()}
        item["row"] = torch.tensor(e_i)
        return item


class World:
    """Pool / hold / human / row-9 / init files in ``tmp`` (all pinned by sha256 / md5), the dataset, its meta table, the args."""

    def __init__(self, rig, tmp, *, steps=2, save_every=1, **env_kw):
        from tanitad.refs import refcv10_rl_train as TR
        self.rig, self.TR, self.tmp = rig, TR, Path(tmp)
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.env = T2.Env(rig, TR, steps=steps, **env_kw)
        self.pool_tokens = [f"p{i:02d}" for i in range(N_POOL)]
        self.hold_tokens = [f"h{i}" for i in range(N_HOLD)]
        logs = {t: f"logP{i // 3}" for i, t in enumerate(self.pool_tokens)}
        logs.update({t: "logH" for t in self.hold_tokens})
        order = np.random.default_rng(4).permutation(N_POOL + N_HOLD)
        toks = self.pool_tokens + self.hold_tokens
        self.rows = [toks[j] for j in order]                                      # dataset row i -> token (the hold rows are scattered)
        self.logs = logs
        self.ds = TinyDS(rig.bt, len(self.rows))
        D = data_mod()
        self.sid2clip = {1000 + i: f"clip{i}" for i in range(len(self.rows))}
        self.table = {f"clip{i}": {"token": t, "log_name": logs[t]} for i, t in enumerate(self.rows)}
        self.meta = D.build_row_meta(self.ds, D.make_meta_resolver(self.sid2clip, self.table))
        hg = np.random.default_rng(1)
        human = {t: np.cumsum(np.abs(hg.normal(size=(8, 2))), 0) for t in self.pool_tokens}
        rig.human = human                                                         # the env's labeller / state read the rig's plans: the same dict
        self.f = {}
        self.f["pool"] = self._w("pool.json", json.dumps({"tokens": self.pool_tokens}))
        self.f["hold"] = self._w("hold.txt", "\n".join(["logH"]))
        self.f["human"] = self._w("human.json", json.dumps({t: v.tolist() for t, v in human.items()}))
        r9 = self.pool_tokens[:2]
        self.f["row9"] = self._w("row9.json", json.dumps({"tokens": r9}))
        self.f["row9k"] = self._w("row9k.json", json.dumps({t: np.cumsum(np.ones((8, 2)), 0).tolist() for t in r9}))
        sd = {k: v.detach().clone() for k, v in rig.m.state_dict().items() if not k.startswith("core.decoder.rl_rank.")}
        self.init_sd = sd
        self.init_path = self.tmp / "init.pt"
        torch.save({"model": sd, "step": 21837}, self.init_path)
        D = data_mod()
        a = self.env.args
        a.arm, a.save_every = "tiny", save_every
        a.r10_rl_init, a.r10_rl_init_md5 = str(self.init_path), D.md5_file(self.init_path)
        for k in ("pool", "hold", "human", "row9"):
            setattr(a, f"r10_rl_{k}", str(self.f[k]))
            setattr(a, f"r10_rl_{k}_sha256", TR.sha256_file(self.f[k]))
        a.r10_rl_row9_knots, a.r10_rl_row9_knots_sha256 = str(self.f["row9k"]), TR.sha256_file(self.f["row9k"])
        self.rk = {"pool": {"n_expected": N_POOL}, "hold": {"n_expected": 1}, "row9": {"n_expected": 2, "list_sha256": a.r10_rl_row9_sha256}}
        self.args = a

    def _w(self, name, text):
        p = self.tmp / name
        p.write_text(text, encoding="utf-8")
        return p

    def gen_names(self):
        return sorted(self.rig.RL.gen_tensor_names(self.rig.m))

    def launch(self, D, out, **kw):
        opt = self.rig.TR.build_optimizer(self.rig.m, self.args)
        kw.setdefault("halt_window", 2)
        kw.setdefault("probe", lambda update, model, ema, out_dir: None)       # B3: launch() without a probe (and without probe flags) is refused; these tests are not about the probe
        res = D.launch(self.rig.m, self.args, dataset=self.ds, row_meta=self.meta, out_dir=out, opt=opt, argv=ARGV, forward=self.env.forward, labeller=self.env.labeller,
                       reader_kw=self.rk, **kw)
        res["_opt"] = opt
        return res

    def crash_at_1(self, update, model, ema, out_dir):
        if update == 1:
            raise Crash("simulated crash after the update-1 checkpoint")
        return None


def snap(rig, res):
    m = {k: v.detach().clone() for k, v in rig.m.state_dict().items()}
    e = {k: v.clone() for k, v in res["ema"].shadow.items()}
    return m, e, res["_opt"].state_dict()


def same_tensors(a: dict, b: dict) -> list:
    bad = [k for k in a if k not in b or not torch.equal(a[k], b[k])]
    return bad + [k for k in b if k not in a]


def opt_same(o1, o2) -> list:
    bad = []
    if o1["param_groups"] != o2["param_groups"]:
        bad.append("param_groups")
    if set(o1["state"]) != set(o2["state"]):
        return bad + ["state keys"]
    for k in o1["state"]:
        for kk, v in o1["state"][k].items():
            w = o2["state"][k][kk]
            if not (torch.equal(v, w) if torch.is_tensor(v) else v == w):
                bad.append(f"state[{k}][{kk}]")
    return bad


def load_mutant(tmp_path, pairs):
    src = (STACK / "tanitad" / "refs" / "refcv10_rl_data.py").read_text(encoding="utf-8")
    for old, new in pairs:
        assert src.count(old) == 1, f"mutation anchor occurs {src.count(old)} times: {old[:50]!r}"
        src = src.replace(old, new)
    p = Path(tmp_path) / "refcv10_rl_data_mut.py"
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("refcv10_rl_data_mut", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["refcv10_rl_data_mut"] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# the checks shared by the tests and the mutation proofs: each returns FAILURE lines ([] = green)                                           #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def check_md5_refusal(D, rig, tmp) -> list:
    w = World(rig, tmp)
    w.args.r10_rl_init_md5 = "0" * 32
    before = {n: p.detach().clone() for n, p in rig.m.named_parameters()}
    try:
        w.launch(D, tmp / "o")
    except w.TR.RlInputError as e:
        f = [] if "md5" in str(e) else [f"refused for another reason: {e}"]
        if any(not torch.equal(p.detach(), before[n]) for n, p in rig.m.named_parameters()):
            f.append("a weight changed although the md5 was refused")
        return f
    return ["a wrong md5 was accepted"]


def check_hold_guard(D, rig, tmp) -> list:
    """A pool spec and pool rows that wrongly contain a hold-log row: the batch holding it must be refused."""
    w = World(rig, tmp)
    TR = w.TR
    bad_rows = [i for i, t in enumerate(w.rows) if t in set(w.pool_tokens[:11]) | {w.hold_tokens[0]}]                         # 11 pool rows + 1 hold row
    spec = TR.PoolSpec(tokens=tuple(w.rows[i] for i in bad_rows), sorted_sha256="x")
    pb = D.PoolBatches(w.ds, w.meta, bad_rows, spec, frozenset({"logH"}), batch=3, seed=0)
    try:
        for _ in range(pb.n_batches):
            next(pb)
    except TR.RlTrainError as e:
        return [] if "RL-HOLD" in str(e) else [f"refused for another reason: {e}"]
    return ["a batch holding a hold-log token was returned"]


def check_resume_position(D, rig, tmp) -> list:
    w = World(rig, tmp)
    full = D.PoolBatches(w.ds, w.meta, _pool_rows(w), _spec(w), frozenset({"logH"}), batch=3, seed=5)
    rows_full = [b["row"].tolist() for b, _m in full]
    part = D.PoolBatches(w.ds, w.meta, _pool_rows(w), _spec(w), frozenset({"logH"}), batch=3, seed=5, start_batch=2)
    f = []
    got = []
    for b, m in part:
        got.append(b["row"].tolist())
        if [x["token"] for x in m] != [w.rows[i] for i in b["row"].tolist()]:
            f.append("the metas do not belong to the rows of the batch")
    if got != rows_full[2:]:
        f.append(f"a resume at batch 2 does not continue the same permutation: {got} vs {rows_full[2:]}")
    return f


def check_resume_reference(D, rig, tmp) -> list:
    """Crash after update 1, resume: the reference must be the INIT's gen, equal to the one before the crash, while the live gen has moved."""
    w = World(rig, tmp)
    w.args.save_every = 1
    out = tmp / "o"
    try:
        w.launch(D, out, probe=w.crash_at_1)
    except Crash:
        pass
    else:
        return ["the simulated crash never happened"]
    rig.restore()
    rig.perturb(seed=11)
    try:
        res = w.launch(D, out)
    except w.TR.RlInputError as e:
        return [f"the resume was refused: {e}"]
    ref = res["state"].reference
    gn = w.gen_names()
    f = []
    bad = [n for n in gn if not torch.equal(ref.snap[n], w.init_sd[n])]
    if bad:
        f.append(f"the reference differs from the init gen on {len(bad)} tensors (first {bad[0]})")
    if res["reference_sha256"] != D.tensors_sha256({n: w.init_sd[n] for n in gn}):
        f.append("the recorded reference sha256 is not the init gen's")
    cur = dict(rig.m.named_parameters())
    if all(torch.equal(cur[n].detach(), w.init_sd[n]) for n in gn):
        f.append("the live gen did not move: the check is vacuous")
    return f


def _pool_rows(w):
    return [i for i, t in enumerate(w.rows) if t in set(w.pool_tokens)]


def _spec(w):
    from tanitad.refs import refcv10_rl_train as TR
    return TR.PoolSpec(tokens=tuple(w.pool_tokens), sorted_sha256=TR.sorted_tokens_sha256(w.pool_tokens))


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# the tests                                                                                                                                  #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
def test_batches_never_hold_cover_pool_once_same_order(rig, tmp_path):
    D, w = data_mod(), World(rig, tmp_path)
    spec, rows = _spec(w), _pool_rows(w)
    assert len(rows) == N_POOL
    got = [(b["row"].tolist(), [m["token"] for m in ms], [m["log_name"] for m in ms]) for b, ms in D.PoolBatches(w.ds, w.meta, rows, spec, frozenset({"logH"}), batch=3, seed=0)]
    assert len(got) == 4
    toks = [t for _r, ts, _l in got for t in ts]
    assert sorted(toks) == sorted(w.pool_tokens), "the pool is not covered exactly once"
    assert all(lg != "logH" for _r, _t, ls in got for lg in ls), "a hold-log token reached a batch"
    assert all(ts == [w.rows[i] for i in r] for r, ts, _l in got), "metas do not belong to their rows"
    again = [b["row"].tolist() for b, _m in D.PoolBatches(w.ds, w.meta, rows, spec, frozenset({"logH"}), batch=3, seed=0)]
    assert again == [r for r, _t, _l in got], "the same seed gave another order"
    other = [b["row"].tolist() for b, _m in D.PoolBatches(w.ds, w.meta, rows, spec, frozenset({"logH"}), batch=3, seed=1)]
    assert other != again, "another seed gave the same order (the shuffle is void)"
    # drop_last: 12 rows, batch 5 -> 2 batches, 2 clips dropped
    pb = D.PoolBatches(w.ds, w.meta, rows, spec, frozenset({"logH"}), batch=5, seed=0)
    assert (pb.n_batches, pb.n_dropped) == (2, 2)
    with pytest.raises(StopIteration):
        for _ in range(3):
            next(pb)


def test_hold_token_in_a_batch_is_refused(rig, tmp_path):
    assert check_hold_guard(data_mod(), rig, tmp_path) == []


def test_resume_position_continues_the_same_permutation(rig, tmp_path):
    assert check_resume_position(data_mod(), rig, tmp_path) == []


def test_launch_refuses_a_pool_row_in_a_hold_log_and_a_short_epoch(rig, tmp_path):
    D, w = data_mod(), World(rig, tmp_path)
    with pytest.raises(w.TR.RlInputError, match="RL-HOLD"):
        D.assert_pool_clear_of_hold(w.meta, [i for i, t in enumerate(w.rows) if t in set(w.pool_tokens[:11]) | {"h0"}], frozenset({"logH"}))
    D.assert_pool_clear_of_hold(w.meta, _pool_rows(w), frozenset({"logH"}))                           # control: the real pool is clear
    w3 = World(rig, tmp_path / "short", steps=3)
    with pytest.raises(w3.TR.RlInputError, match="need 6"):
        w3.launch(D, tmp_path / "short" / "o")


def test_init_md5_mismatch_refuses_and_a_right_md5_loads_exactly(rig, tmp_path):
    D = data_mod()
    assert check_md5_refusal(D, rig, tmp_path / "bad") == []
    w = World(rig, tmp_path / "ok")
    rig.perturb(seed=3)
    rec = D.load_init(rig.m, str(w.init_path), w.args.r10_rl_init_md5)
    assert rec["verified"] and rec["source_step"] == 21837 and rec["md5"] == w.args.r10_rl_init_md5
    cur = rig.m.state_dict()
    assert all(torch.equal(cur[k], v) for k, v in w.init_sd.items()), "the warm start is not exact"
    from tanitad.refs import refcv10_rl_resume as RR
    assert all(torch.equal(cur[rk], w.init_sd[sk]) for rk, sk in RR.rank_pairs(w.init_sd.keys())), "rank != gen after the warm start"


def test_load_init_sets_the_emission_switch_as_the_deployed_loader_does(rig, tmp_path):
    """D-R10RL-KTRL-DVB-1: the supervised loop set the emission switch per step and the RL launch never runs it; load_init must set it from the INIT checkpoint by
    refcv7_loader's rule (`apply_emit_schedule(model, checkpoint_r8_step(keys, step))`), over a wrong value (the deliberate regression this reads)."""
    from tanitad.train import refcv8_train as R8T
    D = data_mod()
    w = World(rig, tmp_path)
    dec = rig.m.core.decoder
    assert getattr(dec, "r8_cfg", None) is not None, "the rig has no refcv8 emission seam: this test would read nothing"
    r8_step = R8T.checkpoint_r8_step(w.init_sd.keys(), 21837)
    want = R8T.emit_live(r8_step, int(getattr(rig.m.cfg.refcv8, "emit_start", 0) or 0))
    try:
        dec.r8_emit_live = not want
        rec = D.load_init(rig.m, str(w.init_path), w.args.r10_rl_init_md5)
        assert dec.r8_emit_live is want, "load_init left the emission switch where it was: the RL forward emits what the deployed model does not (or vice versa)"
        assert rec["r8_emit"] == {"r8_step": r8_step, "live": want}
    finally:
        dec.r8_emit_live = want


def test_reference_is_the_init_gen_and_the_fresh_start_is_the_init(rig, tmp_path):
    D, w = data_mod(), World(rig, tmp_path)
    rig.perturb(seed=21)                                                           # the model as BUILT is not A1X-C
    res = w.launch(D, tmp_path / "o")
    gn = w.gen_names()
    ref = res["state"].reference
    assert all(torch.equal(ref.snap[n], w.init_sd[n]) for n in gn), "the reference is not the init gen"
    assert res["reference_sha256"] == D.tensors_sha256({n: w.init_sd[n] for n in gn}) == D.reference_sha256(ref)
    cur = dict(rig.m.named_parameters())
    assert any(not torch.equal(cur[n].detach(), w.init_sd[n]) for n in gn), "the live gen did not move off the reference after 2 updates"
    assert w.env.labeller.calls, "the labeller was never called"


def test_resume_reference_stays_the_init_gen(rig, tmp_path):
    assert check_resume_reference(data_mod(), rig, tmp_path) == []


def test_ckpt_roundtrip_is_bit_identical_to_the_uninterrupted_run(rig, tmp_path):
    D = data_mod()
    wa = World(rig, tmp_path / "a")
    ra = wa.launch(D, tmp_path / "a" / "o")
    assert ra["halted"] is None and ra["updates_done"] == 2
    ma, ea, oa = snap(rig, ra)
    ha = list(ra["history"])
    # run B: crash right after the update-1 checkpoint, a FRESH (perturbed) model + optimiser, resume
    wb = World(rig, tmp_path / "b")
    with pytest.raises(Crash):
        wb.launch(D, tmp_path / "b" / "o", probe=wb.crash_at_1)
    ck = D.load_ckpt(tmp_path / "b" / "o" / "ckpt.pt")
    assert ck["update"] == 1 and not (tmp_path / "b" / "o" / "summary.json").exists(), "a crashed run must carry no done-marker"
    rig.restore()
    rig.perturb(seed=17)
    rb = wb.launch(D, tmp_path / "b" / "o")
    assert rb["resumed"]["update"] == 1 and rb["halted"] is None and rb["updates_done"] == 2
    mb, eb, ob = snap(rig, rb)
    assert same_tensors(ma, mb) == [], "the resumed model differs from the uninterrupted one"
    assert same_tensors(ea, eb) == [], "the resumed EMA differs"
    assert opt_same(oa, ob) == [], "the resumed optimiser state differs"
    assert rb["history"] == ha, "the update history differs"
    assert len(rb["micro_step_s"]) == 4
    rows = [json.loads(x) for x in (tmp_path / "b" / "o" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["update"] for r in rows if r["kind"] == "update"] == [1, 2], "metrics.jsonl is not one continuous record"
    assert all(isinstance(r["step"], int) for r in rows if r["kind"] == "update"), "the supervisor reads an integer `step` from metrics.jsonl"


def test_ckpt_write_is_atomic_and_complete(rig, tmp_path, monkeypatch):
    D, w = data_mod(), World(rig, tmp_path)
    res = w.launch(D, tmp_path / "o")
    p = tmp_path / "o" / "ckpt.pt"
    ck = D.load_ckpt(p)
    assert set(D.CKPT_KEYS) <= set(ck) and ck["update"] == ck["step"] == 2
    assert not list((tmp_path / "o").glob("*.tmp")), "a temp file was left behind"
    assert set(ck["ema"]["shadow"]) == set(w.gen_names()) and len(ck["history"]) == 2 and len(ck["micro_step_s"]) == 4
    assert ck["reference_sha256"] == res["reference_sha256"]
    before = p.read_bytes()

    def boom(obj, f, *a, **k):
        f.write(b"torn")
        raise OSError("disk full")

    monkeypatch.setattr(D.torch, "save", boom)
    with pytest.raises(OSError):
        D.save_ckpt(p, model=rig.m, ema=res["ema"], opt=res["_opt"], update=9, history=[], micro_step_s=[], reference_sha256="x", argv=ARGV, rhash="r")
    assert p.read_bytes() == before, "a failed write damaged the previous ckpt.pt"
    assert not list((tmp_path / "o").glob("*.tmp")), "the failed write left its temp file"


def test_resume_is_refused_on_a_reference_or_run_hash_mismatch(rig, tmp_path):
    D = data_mod()
    w = World(rig, tmp_path)
    with pytest.raises(Crash):
        w.launch(D, tmp_path / "o", probe=w.crash_at_1)
    p = tmp_path / "o" / "ckpt.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    ck2 = dict(ck, reference_sha256="0" * 64)
    torch.save(ck2, p)
    rig.restore()
    with pytest.raises(w.TR.RlInputError, match="reference re-derived from the INIT"):
        w.launch(D, tmp_path / "o")
    ck3 = dict(ck, config=dict(ck["config"], run_hash="f" * 64))
    torch.save(ck3, p)
    rig.restore()
    with pytest.raises(w.TR.RlInputError, match="run_hash"):
        w.launch(D, tmp_path / "o")
    torch.save(ck, p)                                                                # control: the genuine checkpoint resumes
    rig.restore()
    assert w.launch(D, tmp_path / "o")["updates_done"] == 2


def test_the_probe_loader_contract(rig, tmp_path):
    """`refcv7_loader.build_model` reads ``ck["model"]`` strictly (+ ``ck.get("step")``) from a config whose argv builds the split model: the saved model strict-loads into a fresh split build."""
    D, w = data_mod(), World(rig, tmp_path)
    w.launch(D, tmp_path / "o")
    ck = D.load_ckpt(tmp_path / "o" / "ckpt.pt")
    assert isinstance(ck, dict) and "--r10-rl-split" in ck["config"]["argv"] and isinstance(ck["step"], int)
    import _refcv8_rig as R
    import _r10rl_digest as DG
    cfg2, m2 = R.build(R.trainer(), True, n_alloc=8, seed=7, extra_argv=["--r10-rl-split"])
    DG.open_model(m2, seed=9)
    res = m2.load_state_dict(ck["model"], strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    cur = rig.m.state_dict()
    assert all(torch.equal(cur[k], v) for k, v in m2.state_dict().items()), "the loaded model is not the trained one"
    # an UNSPLIT build refuses the checkpoint (the loader needs --r10-rl-split in the config argv)
    _c3, m3 = R.build(R.trainer(), True, n_alloc=8, seed=7)
    with pytest.raises(RuntimeError, match="rl_rank"):
        m3.load_state_dict(ck["model"], strict=True)


def test_done_marker_only_when_every_update_ran(rig, tmp_path):
    D = data_mod()
    w = World(rig, tmp_path / "ok")
    res = w.launch(D, tmp_path / "ok" / "o")
    mp = tmp_path / "ok" / "o" / "summary.json"
    assert res["done_marker"] == str(mp) and mp.exists()
    txt = mp.read_text(encoding="utf-8")
    assert re.search(r'"done"\s*:\s*true', txt), txt                                      # what sup_refcv7.sh greps for
    rec = json.loads(txt)
    assert rec["done"] is True and rec["step"] == 2 and rec["arm"] == "tiny" and rec["r10_rl"]["reference_sha256"] == res["reference_sha256"]
    wh = World(rig, tmp_path / "halt", halt_k1=1e-12)                                    # K1 fires at update 2: halted, no marker
    rh = wh.launch(D, tmp_path / "halt" / "o")
    assert rh["halted"] == "K1" and rh["done_marker"] is None and not (tmp_path / "halt" / "o" / "summary.json").exists()
    # a crash AFTER the final checkpoint but before the marker: the resume writes the marker and runs nothing
    wc = World(rig, tmp_path / "late")
    rc = wc.launch(D, tmp_path / "late" / "o")
    (tmp_path / "late" / "o" / "summary.json").unlink()
    rig.restore()
    rd = wc.launch(D, tmp_path / "late" / "o")
    assert rd["updates_done"] == 2 and (tmp_path / "late" / "o" / "summary.json").exists() and rd["resumed"]["update"] == 2
    assert rc["reference_sha256"] == rd["reference_sha256"]


def test_make_forward_taps_the_model_output_and_refuses_train_mode_and_a_missing_stamp(rig, tmp_path):
    D = data_mod()
    rig.restore()
    m = rig.m
    m.eval()
    fwd = D.make_forward(lambda mm, bt: rig.R.forward(rig.cfg, mm, bt))
    out = fwd(m, rig.bt)
    assert out is not None and "forward" not in m.__dict__, "the tap was not removed"
    assert out is not rig.out
    m.train()
    with pytest.raises(rig.TR.RlTrainError, match="train mode"):
        fwd(m, rig.bt)
    m.eval()
    m._r8_legal_row = False
    with pytest.raises(rig.TR.RlTrainError, match="LEGAL"):
        fwd(m, rig.bt)
    m._r8_legal_row = True
    with pytest.raises(rig.TR.RlTrainError, match="never called"):
        D.tap_output(m, lambda: None)
    assert "forward" not in m.__dict__


def test_the_trainer_dispatch_reaches_the_data_source():
    """Reachability from the real caller: train() calls `_rldata.launch` (not the injected-batch stub) and the supervised resume is bypassed for the RL ckpt."""
    src = (STACK / "scripts" / "refc_v3_train.py").read_text(encoding="utf-8")
    assert "batches=None, forward=None" not in src
    assert src.count("_rldata.launch(model, args, dataset=ds") == 1
    assert "if ck.exists() and not _rlt.is_on(args):" in src
    assert "from tanitad.refs import refcv10_rl_data as _rldata" in src


# ----------------------------------------------------------------------------------------------------------------------------------------- #
# mutations: the SAME check on a COPY of the module with one statement changed must go RED; the unmutated control is GREEN                   #
# ----------------------------------------------------------------------------------------------------------------------------------------- #
MD5_OLD = "    if got != str(md5).lower():\n"
HOLD_OLD = '        TR.check_batch_tokens([m["token"] for m in metas], self.pool, self.token_to_log, self.hold_logs)       # the second RL-HOLD guard\n'
POS_OLD = "batch_sampler=_ListSampler(self.index_batches[self.pos:])"
REF_LOAD_OLD = '        model.load_state_dict(st["model"], strict=True)\n'
REF_CHECK_OLD = '        if str(st["reference_sha256"]) != ref_sha:\n'


def test_mutation_md5_check_removed_goes_red(rig, tmp_path):
    D = data_mod()
    assert check_md5_refusal(D, rig, tmp_path / "ctl") == []
    mut = load_mutant(tmp_path, [(MD5_OLD, "    if False:\n")])
    assert check_md5_refusal(mut, rig, tmp_path / "mut") != []


def test_mutation_hold_guard_removed_goes_red(rig, tmp_path):
    D = data_mod()
    assert check_hold_guard(D, rig, tmp_path / "ctl") == []
    mut = load_mutant(tmp_path, [(HOLD_OLD, "        pass\n")])
    assert check_hold_guard(mut, rig, tmp_path / "mut") != []


def test_mutation_resume_position_ignored_goes_red(rig, tmp_path):
    D = data_mod()
    assert check_resume_position(D, rig, tmp_path / "ctl") == []
    mut = load_mutant(tmp_path, [(POS_OLD, "batch_sampler=_ListSampler(self.index_batches)")])
    assert check_resume_position(mut, rig, tmp_path / "mut") != []


def test_mutation_reference_rebuilt_from_the_live_model_after_resume_goes_red(rig, tmp_path):
    """The defect of the plan (B4): a reference built from the model AFTER `ckpt.pt` is loaded re-anchors the KL at every relaunch.  With the sha guard off, only the reference check sees it."""
    D = data_mod()
    assert check_resume_reference(D, rig, tmp_path / "ctl") == []
    mut = load_mutant(tmp_path, [(REF_LOAD_OLD, REF_LOAD_OLD + "        reference = LS.GenReference(model)\n        ref_sha = reference_sha256(reference)\n"), (REF_CHECK_OLD, "        if False:\n")])
    assert check_resume_reference(mut, rig, tmp_path / "mut") != []
