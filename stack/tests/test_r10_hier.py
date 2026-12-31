"""refcv10 S3 WP3: `refcv10_hier.py` (the R10-F feed switch + maneuver teacher forcing) and `scripts/build_r10_hier_const.py` (the const-table builder).

SPEC_REFCV10_S3.md sec. 2.2 (tests B-1..B-3) and sec. 2.4 (tests D-1..D-4), on SYNTHETIC dicts and a toy planner (the real RefCV3Model wiring is WP7). Every claim has its control:
  * D-1  in `const` the plan is bit-identical when every tactical parameter is scaled x2 (and when the teacher changes); in `live` the same intervention moves it
  * D-2  RED per feed: each const transform mutated back to live makes D-1 fail, and the failing feed is the mutated one
  * D-3  parameter set identical H == F          * D-4  random draws identical H == F (and OFF draws nothing)
  * B-1  phi's logp columns are the GT one-hot on coin rows and the prediction elsewhere   * B-2 RED: a coin-ignoring mutation fails B-1   * B-3 const overrides man-TF, coin still drawn
  * exact-zero gradient control where the feed is const, non-zero where live; OFF (default flags) changes nothing.
The toy planner reads the feeds WITHOUT detaching them (the real feeds are detached, `refcv6_tactical.planner_feeds`): that exposes the graph, so "const" can be shown to cut it.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_r10_hier_const as B  # noqa: E402
from tanitad.data import v9_labels as V9  # noqa: E402
from tanitad.refs import refcv10_hier as H  # noqa: E402
from tanitad.refs import refcv8_conditioning as r8c  # noqa: E402

D, K, BATCH = 12, 10, 16
#: sha256 of the canonical table schema (key -> shape). A change is a different table: bump H.SCHEMA with it.
SCHEMA_PIN = "609cdad6c0a00cb0393cf5362673961952dfaf2ce48257e8bd822a2fbd2daedd"


# ------------------------------------------------------------------------------------------------------------------------------ synthetic release
def make_release(n=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = {"lat_v7id_a": rng.choice([0, 6, 7, 1, -1], size=n, p=[0.5, 0.15, 0.15, 0.1, 0.1]), "lon_v7id": rng.choice([0, 1, 3, 4, 5, 7], size=n),
            "goal_y": rng.integers(0, 2 ** 22, size=n), "goal_w": rng.integers(0, 2 ** 22, size=n)}
    aux = {"gt_lat3": rng.choice([0, 1, 2, -1], size=n, p=[0.6, 0.15, 0.15, 0.1]), "gt_lon6": rng.choice([0, 1, 2, 3, 4, 5, -1], size=n),
           "goal2s_xy": rng.normal(size=(n, 2)) * 3.0 + np.array([10.0, 0.5]), "goal2s_valid": rng.random(n) < 0.9,
           "cons_lat_t": rng.normal(size=(n, 2)), "cons_lon_t": rng.normal(size=(n, 2))}
    aux["cons_lat_t"][::7] = np.nan
    return rows, aux


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    rows, aux = make_release()
    arrays, meta = B.build_table(rows, aux)
    p = tmp_path_factory.mktemp("hier") / "table.json"
    md5 = B.write_table(p, arrays, meta)
    return H.load_table(p, md5)


# ------------------------------------------------------------------------------------------------------------------------------ the toy: tactical layer + planner
class Tac(nn.Module):
    """Tactical side. `trunk` and every head are SCALED by D-1 (the spec's 'every tactical-head parameter'); `latent_proj` is the F4 projection (Q-B) and is not."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.trunk = nn.Linear(D, D)
        self.lat, self.lon, self.goal = nn.Linear(D, 8), nn.Linear(D, 8), nn.Linear(D, H.N_BEHAV)
        self.cl, self.co, self.g2, self.tgp = nn.Linear(D, 16), nn.Linear(D, 16), nn.Linear(D, 2), nn.Linear(D, 3)
        self.latent_proj = nn.Linear(D, D)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.weight.data = torch.randn(m.weight.shape, generator=g) * 0.6
                m.bias.data = torch.randn(m.bias.shape, generator=g) * 0.3

    def scaled_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith("latent_proj")]


class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(2)
        self.w_lat, self.w_lon = nn.Linear(8, K), nn.Linear(8, K)
        self.gate = nn.Linear(H.N_BEHAV, K, bias=False)
        self.w_post, self.w_cons = nn.Linear(9, K), nn.Linear(32, K)
        self.w_force = nn.Linear(r8c.N_HYP, K, bias=False)
        self.w_latent, self.w_g2, self.w_tgp = nn.Linear(D, K), nn.Linear(2, K), nn.Linear(3, K)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                m.weight.data = torch.randn(m.weight.shape, generator=g) * 0.5


def forward(tac, pl, z, hyp, coin, tf_coin, mode, table, detach=False, ret=False):
    """A toy 'refc plan': every feed of the spec's F1..F7 table enters through its consumer. `coin` = the man-TF coin (None = OFF), `tf_coin` = A1's refcv8 teacher coin."""
    d = (lambda t: t.detach()) if detach else (lambda t: t)
    h = torch.tanh(tac.trunk(z))
    lat_l, lon_l = tac.lat(h), tac.lon(h)
    lat_lp, lon_lp = F.log_softmax(lat_l, -1), F.log_softmax(lon_l, -1)
    la = F.log_softmax(lat_l[:, list(r8c.LAT3_V7_IDS)], -1).clamp_min(H.LOGP_FLOOR)
    lo = F.log_softmax(lon_l[:, list(r8c.LON6_V7_IDS)], -1).clamp_min(H.LOGP_FLOOR)
    r8 = {"logp_lat3": d(la), "logp_lon6": d(lo), "cons_lat8": d(tac.cl(h).reshape(-1, 8, 2)), "cons_lon8": d(tac.co(h).reshape(-1, 8, 2)), "rc": z[:, :4].detach(),
          "force_hyp": hyp, "force_cons": torch.zeros(z.shape[0], 4), "force_tf": tf_coin, "force_min": 4}
    vb = d(torch.sigmoid(tac.goal(h)))
    latent_live = tac.latent_proj(d(h))
    latent_const = tac.latent_proj(torch.zeros_like(h))
    g2 = d(tac.g2(h))
    tgp = {"mu": d(tac.tgp(h)[:, :2]), "valid": d(torch.sigmoid(tac.tgp(h)[:, 2:]))}
    # the feeds, each through its own transform (looked up on the module at call time, so a mutation can patch exactly one)
    lat_lp, lon_lp = H.feed_tac8(d(lat_lp), d(lon_lp), mode, table)
    vb = H.feed_behaviour(vb, mode, table)
    r8 = H.feed_r8(r8, mode, table)
    lat_ = H.feed_target_latent(latent_live, mode, latent_const)
    g2 = H.feed_goal2s(g2, mode, table)
    tgp = H.feed_tgp(tgp, mode)
    r8, t8 = H.man_tf_posterior(r8, hyp, coin, training=True, mode=mode, tac8=(lat_lp, lon_lp))
    if t8 is not None:
        lat_lp, lon_lp = t8
    s = pl.w_lat(lat_lp) + pl.w_lon(lon_lp) + pl.gate(vb) + pl.w_post(torch.cat([r8["logp_lat3"], r8["logp_lon6"]], -1)) \
        + pl.w_cons(torch.cat([r8["cons_lat8"].flatten(1), r8["cons_lon8"].flatten(1)], -1)) + pl.w_latent(lat_) + pl.w_g2(g2) \
        + pl.w_tgp(torch.cat([tgp["mu"], tgp["valid"]], -1))
    if "force_hyp" in r8:                                   # the allocation floor (F3t): a teacher-forced hypothesis shifts the plan
        s = s + pl.w_force(F.one_hot(r8["force_hyp"].clamp_min(0), r8c.N_HYP).float() * r8["force_tf"].float()[:, None])
    return (s, s.argmax(-1)) if ret else s


def inputs(seed=3):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(BATCH, D, generator=g)
    hyp = torch.randint(0, r8c.N_HYP, (BATCH,), generator=g)
    hyp[::5] = -1
    coin = torch.rand(BATCH, generator=g) < 0.5
    tf_coin = torch.rand(BATCH, generator=g) < 0.5
    return z, hyp, coin, tf_coin


def delta(mode, table, patch=None, monkeypatch=None):
    """-> (max |plan - plan| under 'scale every tactical parameter x2', same under a CHANGED teacher (hyp / coins), whether the argmax moved). Fresh toy per call."""
    tac, pl = Tac(), Planner()
    z, hyp, coin, tf_coin = inputs()
    if patch is not None:
        patch(monkeypatch)
    with torch.no_grad():
        base, sel0 = forward(tac, pl, z, hyp, coin, tf_coin, mode, table, detach=True, ret=True)
        hyp2 = (hyp + 5) % r8c.N_HYP
        hyp2[::5] = -1
        t_alt = forward(tac, pl, z, hyp2, ~coin, ~tf_coin, mode, table, detach=True)
        for p in tac.scaled_params():
            p.mul_(2.0)
        scaled, sel1 = forward(tac, pl, z, hyp, coin, tf_coin, mode, table, detach=True, ret=True)
    return float((scaled - base).abs().max()), float((t_alt - base).abs().max()), bool((sel0 != sel1).any())


# ------------------------------------------------------------------------------------------------------------------------------ table builder
def test_table_values_match_the_release_by_hand(table):
    rows, aux = make_release()
    lat = rows["lat_v7id_a"]
    c = np.array([(lat == i).sum() for i in range(8)], float) + 1.0
    np.testing.assert_allclose(table.arrays["tac8_lat_logp"], np.log(c / c.sum()), atol=1e-12)
    w3, y3 = (rows["goal_w"] >> 3) & 1, (rows["goal_y"] >> 3) & 1
    pos, neg = int((w3 & y3).sum()), int((w3 & (1 - y3)).sum())
    assert table.arrays["behaviour_valid"][3] == pytest.approx((pos + 1) / (pos + neg + 2))
    g = aux["gt_lat3"]
    n3 = np.array([(g == i).sum() for i in range(3)], float) + 1.0
    np.testing.assert_allclose(table.arrays["logp_lat3"], np.maximum(np.log(n3 / n3.sum()), H.LOGP_FLOOR), atol=1e-12)
    ok = aux["goal2s_valid"]
    np.testing.assert_allclose(table.arrays["goal2s_xy"], aux["goal2s_xy"][ok].mean(0), atol=1e-12)
    m = lat == 0
    v = aux["cons_lat_t"][m][:, 0]
    assert table.arrays["cons_lat8"][0, 0] == pytest.approx(float(np.median(v[np.isfinite(v)])))
    assert table.arrays["cons_lat8"][3, 0] == 0.0 or (lat == 3).any()      # a class with no row reads 0
    assert table.meta["schema"] == H.SCHEMA and table.meta["n_rows"] == 400


def test_schema_pinned_and_vocabulary_derived_not_typed():
    assert H.N_BEHAV == len(V9.GOAL22) and H.N_TAC8 == len(V9.LAT7) == len(V9.LON7) and H.N_CONS == r8c.C_LAT == r8c.C_LON
    canon = json.dumps({k: list(v) for k, v in sorted(H.TABLE_SHAPES.items())}, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canon.encode()).hexdigest() == SCHEMA_PIN, "the table schema changed: a different table, bump SCHEMA and re-pin"


def test_table_bytes_deterministic_and_md5_sidecar(tmp_path):
    rows, aux = make_release()
    a, m = B.build_table(rows, aux)
    md5a = B.write_table(tmp_path / "a.json", a, m)
    md5b = B.write_table(tmp_path / "b.json", *B.build_table(*make_release()))
    assert md5a == md5b == H.table_md5(tmp_path / "a.json")
    assert (tmp_path / "a.json.md5").read_text().strip() == md5a
    rows2, aux2 = make_release(seed=1)
    assert B.write_table(tmp_path / "c.json", *B.build_table(rows2, aux2)) != md5a          # control: a different release is a different md5


def test_loader_refusals(tmp_path, table):
    rows, aux = make_release()
    arrays, meta = B.build_table(rows, aux)
    p = tmp_path / "t.json"
    md5 = B.write_table(p, arrays, meta)
    with pytest.raises(SystemExit, match="binds"):
        H.load_table(p, "0" * 32)
    doc = json.loads(p.read_text())
    for name, mut in (("schema", lambda d: d.update(schema="tanitad.r10_hier_const/0")), ("shape", lambda d: d["arrays"].update(goal2s_xy=[1.0])),
                      ("extra", lambda d: d["arrays"].update(bogus=[0.0])), ("missing", lambda d: d["arrays"].pop("logp_lon6")),
                      ("floor", lambda d: d["arrays"].update(logp_lat3=[-50.0, -0.1, -0.1])), ("nan", lambda d: d["arrays"].update(goal2s_xy=[0.0, float("nan")]))):
        d2 = json.loads(json.dumps(doc))
        mut(d2)
        q = tmp_path / f"bad_{name}.json"
        q.write_text(json.dumps(d2))
        with pytest.raises(SystemExit):
            H.load_table(q, H.table_md5(q))
    assert H.load_table(p, md5).md5 == md5                                                  # control: the untouched file loads


def test_builder_refuses_misaligned_aux_and_cli_roundtrip(tmp_path):
    rows, aux = make_release()
    bad = dict(aux)
    bad["gt_lat3"] = aux["gt_lat3"][:-1]
    with pytest.raises(ValueError, match="row-aligned"):
        B.build_table(rows, bad)
    np.savez(tmp_path / "rows.npz", **rows)
    np.savez(tmp_path / "aux.npz", **aux)
    out = tmp_path / "cli.json"
    assert B.main(["--rows-npz", str(tmp_path / "rows.npz"), "--aux", str(tmp_path / "aux.npz"), "--out", str(out)]) == 0
    t = H.load_table(out, out.with_suffix(".json.md5").read_text().strip())
    assert t.meta["source"]["rows"] == "rows.npz" and len(t.meta["source"]["aux_md5"]) == 32
    np.testing.assert_allclose(t.arrays["logp_lon6"], B.build_table(rows, aux)[0]["logp_lon6"], atol=1e-12)


# ------------------------------------------------------------------------------------------------------------------------------ argv contract, OFF
def _parser():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--refcv8", action="store_true")
    H.add_arguments(ap.add_argument_group("r10-hier"))
    return ap


def test_defaults_are_disabled_and_off_changes_nothing(table):
    ns = _parser().parse_args([])
    assert (ns.r10_hier_feed, ns.r10_hier_const, ns.r10_hier_const_md5, ns.r10_man_tf) == (None, None, None, None)
    H.pin_args(ns)
    m = nn.Module()
    assert H.attach(m, ns) is None and not any(hasattr(m, a) for a in (H.FEED_ATTR, H.TABLE_ATTR, H.TF_ATTR)) and H.stamp(m, ns) is None
    assert H.dvb_check(m, ns) == [] and H.dvb_check_tf(m, ns) == []
    # the transforms return the very objects they were given (identity), for OFF AND for live
    x = [torch.randn(3, 8), torch.randn(3, 8)]
    for mode in (None, H.LIVE):
        a, b = H.feed_tac8(x[0], x[1], mode, None)
        assert a is x[0] and b is x[1]
        assert H.feed_behaviour(x[0], mode, None) is x[0] and H.feed_goal2s(x[0], mode, None) is x[0] and H.feed_target_latent(x[0], mode, None) is x[0]
        r8 = {"logp_lat3": x[0]}
        assert H.feed_r8(r8, mode, None) is r8
        tg = {"mu": x[0]}
        assert H.feed_tgp(tg, mode) is tg
        assert H.man_tf_posterior(r8, torch.zeros(3, dtype=torch.long), None, training=True, mode=mode, tac8=None) == (r8, None)
    # a whole plan with mode None == the plan computed with NO call into the module at all
    tac, pl = Tac(), Planner()
    z, hyp, coin, tf_coin = inputs()
    with torch.no_grad():
        ref = forward(tac, pl, z, hyp, None, tf_coin, None, None)
        live = forward(tac, pl, z, hyp, None, tf_coin, H.LIVE, None)
    assert torch.equal(ref, live)


def test_pin_args_refuses_both_directions(tmp_path, table):
    P = _parser().parse_args
    H.pin_args(P(["--r10-hier-feed", "live"]))
    H.pin_args(P(["--r10-hier-feed", "const", "--r10-hier-const", str(tmp_path / "x"), "--r10-hier-const-md5", "m"]))
    H.pin_args(P(["--refcv8", "--r10-man-tf", "0.5,0.0"]))
    for argv, why in ((["--r10-hier-feed", "const"], "without"), (["--r10-hier-feed", "const", "--r10-hier-const", "x"], "MD5|md5|table"),
                      (["--r10-hier-feed", "live", "--r10-hier-const", "x", "--r10-hier-const-md5", "m"], "dead flag"), (["--r10-hier-const", "x"], "dead flag"),
                      (["--r10-man-tf", "0.5,0.0"], "needs --refcv8"), (["--refcv8", "--r10-man-tf", "0.5"], "START,END"), (["--refcv8", "--r10-man-tf", "1.5,0"], "ratios")):
        with pytest.raises(SystemExit, match=why):
            H.pin_args(P(argv))


def test_attach_stamp_and_dvb_checks(tmp_path):
    rows, aux = make_release()
    p = tmp_path / "t.json"
    md5 = B.write_table(p, *B.build_table(rows, aux))
    ns = _parser().parse_args(["--refcv8", "--r10-hier-feed", "const", "--r10-hier-const", str(p), "--r10-hier-const-md5", md5, "--r10-man-tf", "0.5,0.0"])
    m = nn.Module()
    H.attach(m, ns)
    assert m._r10_hier_feed == "const" and m._r10_man_tf == (0.5, 0.0) and m._r10_hier_table.md5 == md5
    st = H.stamp(m, ns)
    assert st["table_md5"] == md5 and st["man_tf"] == [0.5, 0.0] and st["feed"] == "const" and st["declared"]["md5"] == md5
    assert H.dvb_check(m, ns) == [] and H.dvb_check_tf(m, ns) == []
    # controls: each disagreement is reported
    m._r10_hier_feed = "live"
    assert [x.lever for x in H.dvb_check(m, ns)] == ["r10_hier_feed"]
    m._r10_hier_feed = "const"
    m._r10_hier_table.md5 = "0" * 32
    assert [x.lever for x in H.dvb_check(m, ns)] == ["r10_hier_const_md5"]
    m._r10_man_tf = None
    assert [x.lever for x in H.dvb_check_tf(m, ns)] == ["r10_man_tf"]
    reg = {}
    H.register_dvb_levers(lambda dest, kind, fn=None, reason=None: reg.__setitem__(dest, kind))
    assert reg == {"r10_hier_feed": "built", "r10_hier_const": "elsewhere", "r10_hier_const_md5": "elsewhere", "r10_man_tf": "built"}
    bad = _parser().parse_args(["--r10-hier-feed", "const", "--r10-hier-const", str(p), "--r10-hier-const-md5", "0" * 32])
    with pytest.raises(SystemExit, match="binds"):
        H.attach(nn.Module(), bad)


def test_man_tf_schedule_and_coin_draw_rules():
    assert H.parse_man_tf("0.5,0.1") == (0.5, 0.1) and H.parse_man_tf(None) is None
    assert H.man_tf_ratio((0.5, 0.1), 0, 100) == 0.5 and H.man_tf_ratio((0.5, 0.1), 100, 100) == pytest.approx(0.1) and H.man_tf_ratio((0.5, 0.1), 50, 100) == pytest.approx(0.3)
    assert H.man_tf_ratio((0.5, 0.1), 999, 100) == pytest.approx(0.1) and H.man_tf_ratio(None, 5, 100) == 0.0
    g = torch.Generator().manual_seed(0)
    s0 = g.get_state()
    assert H.draw_man_tf_coin(lambda s, dv: torch.rand(s, generator=g), 8, "cpu", None) is None and torch.equal(g.get_state(), s0)     # OFF: no draw
    H.draw_man_tf_coin(lambda s, dv: torch.rand(s, generator=g), 8, "cpu", 0.0)
    s1 = g.get_state()
    assert not torch.equal(s1, s0)                                                                                                    # ratio 0.0 STILL draws
    with pytest.raises(ValueError, match="eval"):
        H.man_tf_posterior({"logp_lat3": torch.zeros(2, 3), "logp_lon6": torch.zeros(2, 6)}, torch.zeros(2, dtype=torch.long), torch.ones(2, dtype=torch.bool), training=False)


# ------------------------------------------------------------------------------------------------------------------------------ B-1..B-3
def _b1(mutation_ok=None):
    """True iff phi's logp columns equal the GT one-hot on coin rows and the prediction on the others."""
    g = torch.Generator().manual_seed(7)
    b, n = 12, 5
    pred_l = F.log_softmax(torch.randn(b, 3, generator=g), -1).clamp_min(H.LOGP_FLOOR)
    pred_o = F.log_softmax(torch.randn(b, 6, generator=g), -1).clamp_min(H.LOGP_FLOOR)
    hyp = torch.randint(0, r8c.N_HYP, (b,), generator=g)
    hyp[3] = -1
    coin = torch.zeros(b, dtype=torch.bool)
    coin[[0, 1, 3, 6]] = True
    r8, _ = H.man_tf_posterior({"logp_lat3": pred_l, "logp_lon6": pred_o, "rc": None}, hyp, coin, training=True)
    lat3 = torch.randint(0, 3, (b, n), generator=g)
    lon6 = torch.randint(0, 6, (b, n), generator=g)
    lat3[:, 0], lon6[:, 0] = r8c.split_joint(hyp.clamp_min(0))                       # candidate 0 IS the GT hypothesis
    phi = r8c.build_phi(lat3, lon6, r8["logp_lat3"], r8["logp_lon6"], None, None, torch.zeros(b, n, dtype=torch.bool))
    phi_pred = r8c.build_phi(lat3, lon6, pred_l, pred_o, None, None, torch.zeros(b, n, dtype=torch.bool))
    col_l, col_o = r8c.N_LAT3 + r8c.N_LON6, r8c.N_LAT3 + r8c.N_LON6 + 1
    ok = True
    for i in range(b):
        if bool(coin[i]) and int(hyp[i]) >= 0:
            gl, go = (int(x) for x in r8c.split_joint(hyp[i:i + 1].clamp_min(0)))
            gt_l, gt_o = torch.full((3,), H.LOGP_FLOOR), torch.full((6,), H.LOGP_FLOOR)
            gt_l[gl], gt_o[go] = 0.0, 0.0
            ok &= torch.equal(r8["logp_lat3"][i], gt_l) and torch.equal(r8["logp_lon6"][i], gt_o)
            ok &= float(phi[i, 0, col_l]) == 0.0 and float(phi[i, 0, col_o]) == 0.0           # the GT candidate reads log p = 0
            ok &= bool((phi[i, 1:, col_l] <= 0.0).all()) and float(phi[i, 0, col_l]) >= float(phi[i, 1:, col_l].max())
        else:
            ok &= torch.equal(r8["logp_lat3"][i], pred_l[i]) and torch.equal(r8["logp_lon6"][i], pred_o[i]) and torch.equal(phi[i], phi_pred[i])
    return bool(ok)


def test_B1_coin_rows_are_the_gt_one_hot_and_other_rows_the_prediction():
    assert _b1()


def test_B2_red_a_coin_ignoring_mutation_fails_B1(monkeypatch):
    assert _b1()                                                                           # control: green unmutated
    monkeypatch.setattr(H, "_rows", lambda mask, a, b: b)                                 # the coin is ignored: always the prediction
    assert not _b1()
    monkeypatch.setattr(H, "_rows", lambda mask, a, b: a)                                 # the coin is ignored the other way: always the GT
    assert not _b1()


def test_B2_tac8_prior_is_forced_with_the_same_rows():
    b = 6
    hyp = torch.tensor([0, 7, 17, -1, 4, 9])
    coin = torch.tensor([True, True, False, True, True, False])
    lat8, lon8 = F.log_softmax(torch.randn(b, 8), -1), F.log_softmax(torch.randn(b, 8), -1)
    _, (la, lo) = H.man_tf_posterior({"logp_lat3": torch.zeros(b, 3), "logp_lon6": torch.zeros(b, 6)}, hyp, coin, training=True, tac8=(lat8, lon8))
    gl, go = r8c.split_joint(hyp.clamp_min(0))
    for i in range(b):
        if bool(coin[i]) and int(hyp[i]) >= 0:
            assert int(la[i].argmax()) == r8c.LAT3_V7_IDS[int(gl[i])] and int(lo[i].argmax()) == r8c.LON6_V7_IDS[int(go[i])]
            assert float((la[i] == H.LOGP_FLOOR).sum()) == 7                                # the masked classes read the floor too
        else:
            assert torch.equal(la[i], lat8[i]) and torch.equal(lo[i], lon8[i])


def test_B3_const_overrides_man_tf_while_the_coin_is_still_drawn(table):
    tac, pl = Tac(), Planner()
    z, hyp, coin, tf_coin = inputs()
    with torch.no_grad():
        a = forward(tac, pl, z, hyp, coin, tf_coin, H.CONST, table)
        b = forward(tac, pl, z, hyp, ~coin, tf_coin, H.CONST, table)
        c = forward(tac, pl, z, hyp, None, tf_coin, H.CONST, table)
    assert torch.equal(a, b) and torch.equal(a, c)                                         # the plan does not read the coin in const
    with torch.no_grad():
        l1 = forward(tac, pl, z, hyp, coin, tf_coin, H.LIVE, table)
        l2 = forward(tac, pl, z, hyp, ~coin, tf_coin, H.LIVE, table)
    assert not torch.equal(l1, l2)                                                         # control: in live it does
    ra, _ = H.man_tf_posterior({"logp_lat3": torch.zeros(4, 3), "logp_lon6": torch.zeros(4, 6)}, torch.zeros(4, dtype=torch.long), torch.ones(4, dtype=torch.bool),
                               training=True, mode=H.CONST)
    assert torch.equal(ra["logp_lat3"], torch.zeros(4, 3))                                 # const: man-TF returns its input untouched


# ------------------------------------------------------------------------------------------------------------------------------ D-1..D-4
def test_D1_const_is_decorative_by_construction_and_live_is_not(table):
    s, t, sel = delta(H.CONST, table)
    assert s == 0.0 and t == 0.0 and not sel                                               # bit-identical under x2 AND under a changed teacher
    s, t, _ = delta(H.LIVE, table)
    assert s > 1e-3 and t > 1e-3                                                           # control: the same interventions move a live plan


def _identity_feed(name):
    return {
        "F1": ("feed_tac8", lambda lat, lon, mode, table: (lat, lon)),
        "F2": ("feed_behaviour", lambda vb, mode, table: vb),
        "F4": ("feed_target_latent", lambda lat, mode, c: lat),
        "F5": ("feed_goal2s", lambda g2, mode, table: g2),
        "F6": ("feed_tgp", lambda tgp, mode, no_goal=None: tgp),
    }[name]


def _mut_f3(mp):
    orig = H.feed_r8
    mp.setattr(H, "feed_r8", lambda r8, mode, table: {**orig(r8, mode, table), **{k: r8[k] for k in H.R8_CONST_KEYS}})


def _mut_f3t(mp):
    orig = H.feed_r8
    mp.setattr(H, "feed_r8", lambda r8, mode, table: {**orig(r8, mode, table), **{k: r8[k] for k in H.TEACHER_KEYS if k in r8}})


def _mut_f7(mp):
    orig = H.man_tf_posterior
    mp.setattr(H, "man_tf_posterior", lambda r8, hyp, coin, *, training, mode=None, tac8=None: orig(r8, hyp, coin, training=training, mode=None, tac8=tac8))


def _patch_for(name):
    if name == "F3":
        return _mut_f3
    if name == "F3t":
        return _mut_f3t
    if name == "F7":
        return _mut_f7
    attr, fn = _identity_feed(name)
    return lambda mp: mp.setattr(H, attr, fn)


@pytest.mark.parametrize("feed", H.FEED_NAMES)
def test_D2_red_each_const_transform_mutated_back_to_live_fails_D1_and_names_the_feed(feed, table, monkeypatch):
    # control: unmutated const is clean (so the failure below is the mutation's, not the rig's)
    assert delta(H.CONST, table)[:2] == (0.0, 0.0)
    s, t, _ = delta(H.CONST, table, _patch_for(feed), monkeypatch)
    by_teacher = feed in ("F3t", "F7")                                                      # the GT-label feeds are caught by the teacher intervention, the rest by x2 scaling
    assert (t > 1e-3) if by_teacher else (s > 1e-3), f"mutating {feed} back to live did not break D-1 (scaled {s}, teacher {t})"
    if by_teacher:
        assert s == 0.0                                                                     # a label feed does not depend on the tactical parameters: only the teacher check can name it
    # naming: no OTHER feed's mutation is needed to explain it -- every mutation above patches exactly one transform
    assert sum(1 for n in H.FEED_NAMES if n == feed) == 1


def test_D3_parameter_set_identical_H_vs_F(table, tmp_path):
    p = tmp_path / "t.json"
    md5 = B.write_table(p, *B.build_table(*make_release()))
    def mk(mode, extra):
        torch.manual_seed(0)                                                                  # the toy's biases draw from the global stream: same init for both arms
        m = nn.Sequential(Tac(), Planner())
        H.attach(m, _parser().parse_args(["--refcv8", "--r10-hier-feed", mode, "--r10-man-tf", "0.5,0.0"] + extra))
        return m
    mh, mf = mk("live", []), mk("const", ["--r10-hier-const", str(p), "--r10-hier-const-md5", md5])
    sh, sf = mh.state_dict(), mf.state_dict()
    assert list(sh) == list(sf) and sum(v.numel() for v in sh.values()) == sum(v.numel() for v in sf.values())
    assert all(torch.equal(sh[k], sf[k]) for k in sh)                                       # same init (the toy seeds its own generator; attach consumes none)
    assert not any("r10" in k for k in sf)                                                  # the lever adds no parameter and no buffer to either arm


def _run_steps(mode, table, ratio, n_steps=6):
    """A mini training loop: A1's tf coin from the decoder generator, then the man-TF coin from the SAME generator, then a plan. -> (generator state, coins, plans)."""
    g = torch.Generator().manual_seed(11)
    rand = lambda s, dv: torch.rand(s, generator=g)
    tac, pl = Tac(), Planner()
    coins, plans = [], []
    for step in range(n_steps):
        z, hyp, _, _ = inputs(100 + step)
        tf = rand((BATCH,), "cpu") < 0.5
        coin = H.draw_man_tf_coin(rand, BATCH, "cpu", None if ratio is None else H.man_tf_ratio((0.6, 0.1), step, n_steps))
        coins.append(coin)
        with torch.no_grad():
            plans.append(forward(tac, pl, z, hyp, coin, tf, mode, table))
    return g.get_state(), coins, plans


def test_D4_random_draws_identical_H_vs_F_and_off_draws_nothing(table):
    sh, ch, ph = _run_steps(H.LIVE, table, 1.0)
    sf, cf, pf = _run_steps(H.CONST, table, 1.0)
    assert torch.equal(sh, sf) and all(torch.equal(a, b) for a, b in zip(ch, cf))          # common random numbers: same state, same coins
    assert not all(torch.equal(a, b) for a, b in zip(ph, pf))                              # control: the two arms' PLANS differ (the comparison is not vacuous)
    s_off, c_off, _ = _run_steps(None, None, None)
    assert all(c is None for c in c_off) and not torch.equal(s_off, sh)                    # OFF: no man-TF draw, a different (shorter) stream than ON
    g = torch.Generator().manual_seed(11)
    for _ in range(6):
        torch.rand((BATCH,), generator=g)
    assert torch.equal(s_off, g.get_state())                                               # ... exactly the baseline's own draws
    tt = H.ConstTable(table.arrays, {})
    g1 = torch.get_rng_state()
    H.feed_tac8(torch.zeros(2, 8), torch.zeros(2, 8), H.CONST, tt)
    H.feed_r8({"logp_lat3": torch.zeros(2, 3), "logp_lon6": torch.zeros(2, 6), "cons_lat8": torch.zeros(2, 8, 2), "cons_lon8": torch.zeros(2, 8, 2)}, H.CONST, tt)
    H.man_tf_posterior({"logp_lat3": torch.zeros(2, 3), "logp_lon6": torch.zeros(2, 6)}, torch.zeros(2, dtype=torch.long), torch.ones(2, dtype=torch.bool), training=True)
    assert torch.equal(g1, torch.get_rng_state())                                          # the transforms never touch the global stream


# ------------------------------------------------------------------------------------------------------------------------------ gradients
def test_gradient_exact_zero_where_const_and_nonzero_where_live(table):
    def grads(mode):
        tac, pl = Tac(), Planner()
        z, hyp, coin, tf_coin = inputs()
        z = z.clone().requires_grad_(True)
        s = forward(tac, pl, z, hyp, coin, tf_coin, mode, table, detach=False)
        names = ["trunk.weight", "lat.weight", "goal.weight", "cl.weight", "g2.weight", "tgp.weight"]
        params = [dict(tac.named_parameters())[n] for n in names]
        gz = torch.autograd.grad(s.sum(), [z] + params, allow_unused=True, materialize_grads=True)
        gp = torch.autograd.grad(forward(tac, pl, z.detach(), hyp, coin, tf_coin, mode, table).sum(), list(pl.parameters()), allow_unused=True, materialize_grads=True)
        return gz, gp
    gz_c, gp_c = grads(H.CONST)
    gz_l, gp_l = grads(H.LIVE)
    assert all(float(g.abs().max()) == 0.0 for g in gz_c), "const: a tactical parameter or the input still receives gradient from the plan"
    assert all(float(g.abs().max()) > 0.0 for g in gz_l)                                    # control: the probe reads non-zero where the feeds are live
    names = list(dict(Planner().named_parameters()))
    for n, x in zip(names, gp_c):
        if n in ("w_force.weight", "w_tgp.weight"):         # const: the force keys are removed; the no-goal TGP row is all zeros, so its weight sees exactly 0
            continue
        assert float(x.abs().max()) > 0.0, f"planner weight {n} receives no gradient in const"
    # the consumer of the teacher-forced allocation is cut in const (no force key reaches the plan): in live it trains
    i = names.index("w_force.weight")
    assert float(gp_c[i].abs().max()) == 0.0 and float(gp_l[i].abs().max()) > 0.0


def test_man_tf_gradient_into_the_prediction_is_exactly_zero_on_coin_rows_only():
    b = 8
    logits = torch.randn(b, 3, requires_grad=True)
    lat = F.log_softmax(logits, -1).clamp_min(H.LOGP_FLOOR)
    lon = F.log_softmax(torch.randn(b, 6), -1)
    hyp = torch.arange(b) % r8c.N_HYP
    coin = torch.tensor([True, False] * (b // 2))
    r8, _ = H.man_tf_posterior({"logp_lat3": lat, "logp_lon6": lon}, hyp, coin, training=True)
    (g,) = torch.autograd.grad((r8["logp_lat3"] * torch.randn(b, 3)).sum(), logits, materialize_grads=True)
    assert float(g[coin].abs().max()) == 0.0 and float(g[~coin].abs().max()) > 0.0
