"""refcv10 S3 / WP4 / L8-C: the strategic label store + loss (`tanitad/refs/refcv10_str.py`, `scripts/build_r10_str_labels.py`), tests C-3 / C-4 of SPEC_REFCV10_S3.md sec. 2.3 plus the brief's arms.

The module is not wired into the real model (WP7/WP8), so the model-side tests drive it through a TOY hook that reproduces, line for line, the pieces of `refc_v3.py:1739-1775` the lever touches:
`g = str_goal_head(ctx)`, the bearing normalise + tanh, the E4 FiLM on `g_str.detach()`, and the bypass split taken from `R.bypass_split`. Every claim carries its control:
  * reachability: a NON-ZERO gradient on `str_goal_head` from the new loss AND a control that must read EXACTLY 0.0 (flag off / every row masked);
  * the store's md5: a mutated store is REFUSED (RED), the unmutated one loads (control);
  * the strategic output reaches the plan ONLY through z_tac: a leaky toy (the planner reads `g_str`) must trip the same probe (RED);
  * the builder runs on a SYNTHETIC OpenScene-shaped log with analytic answers (no real data on this box).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_r10_str_labels as B  # noqa: E402
from tanitad.refs import refc_v3 as v3  # noqa: E402
from tanitad.refs import refcv10_str as R  # noqa: E402
from tanitad.train import declared_vs_built as D  # noqa: E402

DT = 0.5


# =========================================================================== #
# a synthetic OpenScene-shaped log                                            #
# =========================================================================== #
def straight_log(n=60, v=5.0, h=0.7, x0=100.0, y0=-40.0):
    return [(x0 + v * DT * i * math.cos(h), y0 + v * DT * i * math.sin(h), h) for i in range(n)]


def arc_log(n=60, v=5.0, w=0.05, h0=-1.0):
    """constant speed, constant yaw rate (left turn for w > 0): the exact circle."""
    x, y, h, out = 10.0, 20.0, h0, []
    for _ in range(n):
        out.append((x, y, h))
        # exact circular step
        if w:
            x += v / w * (math.sin(h + w * DT) - math.sin(h))
            y += -v / w * (math.cos(h + w * DT) - math.cos(h))
        h += w * DT
    return out


class FakeLoader:
    """What the devkit's SceneLoader does for the builder: a scene exists for token t0 only if num_history - 1 frames precede it AND `num_future` frames follow it in the log."""

    def __init__(self, poses, log, tokens, num_future, history=4):
        self.poses, self.nf, self.h, self.log = poses, int(num_future), history, log
        self.tokens = [t for t in tokens if self._ok(self._i0(t))]

    def _i0(self, tok):
        return int(tok.rsplit("-", 1)[1])

    def _ok(self, i0):
        return i0 - (self.h - 1) >= 0 and i0 + self.nf < len(self.poses)

    def get_scene_from_token(self, tok):
        i0 = self._i0(tok)
        fr = [SimpleNamespace(ego_status=SimpleNamespace(ego_pose=self.poses[j]), timestamp=int(round(j * DT * 1e6))) for j in range(i0 - self.h + 1, i0 + self.nf + 1)]
        return SimpleNamespace(scene_metadata=SimpleNamespace(num_history_frames=self.h), frames=fr)


def factory(logs):
    return lambda logs_dir, blobs_dir, log_name, tokens, num_future: FakeLoader(logs[log_name], log_name, tokens, num_future)


def table(tmp_path, spec):
    rows = [{"clip_id": f"clip-{lg}-{i}", "token": f"{lg}-{i}", "log_name": lg} for lg, idx in spec.items() for i in idx]
    p = tmp_path / "token_table_nt.json"
    p.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    return p, rows


LOGS = {"logS": straight_log(), "logA": arc_log()}
SPEC = {"logS": [10, 39, 40, 55], "logA": [12, 30]}          # 39: t0 + 20 = 59 = the last frame (ok); 40, 55: the log ends first (masked)


def build_store(tmp_path, name="s.zip", logs=LOGS, spec=SPEC, now_row=9, **kw):
    p, rows = table(tmp_path, spec)
    out = tmp_path / name
    info, code = B.build(rows, "/nowhere", out, now_row=now_row, loader_factory=factory(logs), token_table=p, **kw)
    return out, info, code, rows


# =========================================================================== #
# the label (C-4)                                                              #
# =========================================================================== #
def test_label_straight_and_arc_match_the_analytic_answer():
    xy, ok = R.label_from_poses(LOGS["logS"], 10)
    assert ok and xy == pytest.approx((50.0, 0.0), abs=1e-9)                   # 5 m/s * 10 s straight ahead, whatever the global heading
    v, w, T = 5.0, 0.05, R.T_S
    xy, ok = R.label_from_poses(LOGS["logA"], 12)
    r = v / w
    assert ok and xy == pytest.approx((r * math.sin(w * T), r * (1 - math.cos(w * T))), abs=1e-6)   # a LEFT turn is +y in the t0 ego frame
    xy_r, _ = R.label_from_poses(arc_log(w=-0.05), 12)
    assert xy_r[1] < 0 < xy[1]


def test_masking_at_the_log_end_is_exact_and_never_extrapolates():
    n = len(LOGS["logS"])
    assert R.label_from_poses(LOGS["logS"], n - 1 - R.K_FUT)[1] is True                 # t0 + 20 = the last frame: unmasked
    xy, ok = R.label_from_poses(LOGS["logS"], n - R.K_FUT)                              # one frame short
    assert ok is False and xy == (0.0, 0.0)
    ts = [int(i * DT * 1e6) for i in range(n)]
    ts[30] += 400_000                                                                     # a 0.4 s hole inside t0 .. t0 + T_s
    assert R.label_from_poses(LOGS["logS"], 10, ts)[1] is False
    assert R.label_from_poses(LOGS["logS"], 10, [int(i * DT * 1e6) for i in range(n)])[1] is True


def test_derive_targets_bearing_distance_and_the_standing_ego():
    xy = np.array([[30.0, 40.0], [0.0, 0.0], [1.0, 1.0], [-50.0, 0.0], [9.0, 9.0]])
    ok = np.array([1, 1, 1, 1, 0])
    tgt, bv, dv = R.derive_targets(xy, ok)
    assert list(dv) == [1, 1, 1, 1, 0] and list(bv) == [1, 0, 0, 1, 0]                  # |(1,1)| = 1.41 < 2 m: no defined bearing; a masked log row: nothing
    assert tgt[0] == pytest.approx([0.6, 0.8, math.tanh(50.0 / R.DIST_SCALE_M)], abs=1e-6)
    assert tgt[3, :2] == pytest.approx([-1.0, 0.0]) and tgt[1].tolist() == [0.0, 0.0, 0.0]   # standing: distance 0 is a defined target, the bearing is not
    assert tgt[4].tolist() == [0.0, 0.0, 0.0]
    assert np.allclose(np.hypot(tgt[bv.astype(bool), 0], tgt[bv.astype(bool), 1]), 1.0, atol=1e-6)


# =========================================================================== #
# the builder dry run on a synthetic log (C-4)                                #
# =========================================================================== #
def test_builder_dry_run_on_a_synthetic_log(tmp_path):
    out, info, code, rows = build_store(tmp_path)
    assert code == 0 and info["n_tokens"] == 6 and info["n_ok"] == 4 and info["n_masked"] == 2 and info["masked_by_short_log"] == 2 and info["n_failed"] == 0
    store = R.StrStore(out, info["md5"])
    assert store.now_row == 9 and len(store) == 6 and store.meta["t_s"] == 10.0 and store.meta["builder"]["masked_by_short_log"] == 2
    by = {r["token"]: r["clip_id"] for r in rows}
    xy_s, _ = R.label_from_poses(LOGS["logS"], 10)
    tgt, bv, dv = store.row(by["logS-10"])
    assert dv and bv and tgt[:2] == pytest.approx([1.0, 0.0], abs=1e-6) and tgt[2] == pytest.approx(math.tanh(50.0 / 100.0), abs=1e-6)
    for tok in ("logS-40", "logS-55"):                                                    # the log ends first: MASKED, kept as a record, never dropped
        assert store.has(by[tok]) and store.row(by[tok])[1:] == (False, False) and not store.row(by[tok])[0].any()
    assert store.row(by["logS-39"])[2] is True                                            # the last frame boundary is a label
    assert (out.parent / (out.name + ".build.json")).exists()
    assert json.loads((out.parent / (out.name + ".build.json")).read_text(encoding="utf-8"))["failures"] == []


def test_builder_is_deterministic_to_the_byte(tmp_path):
    a, ia, _, _ = build_store(tmp_path, "a.zip")
    b, ib, _, _ = build_store(tmp_path, "b.zip", spec={"logA": SPEC["logA"], "logS": SPEC["logS"]})        # a different row order in the table
    assert ia["md5"] == ib["md5"] and a.read_bytes() == b.read_bytes()


def test_builder_lists_an_unbuildable_token_and_exits_nonzero(tmp_path):
    p, rows = table(tmp_path, SPEC)
    rows.append({"clip_id": "clip-ghost", "token": "logS-7777", "log_name": "logS"})                        # a token the log does not hold
    out = tmp_path / "f.zip"
    info, code = B.build(rows, "/x", out, loader_factory=factory(LOGS), token_table=p)
    assert code == 2 and info["n_failed"] == 1
    assert [f[0] for f in json.loads((tmp_path / "f.zip.build.json").read_text(encoding="utf-8"))["failures"]] == ["clip-ghost"]
    _, code2 = B.build(rows, "/x", tmp_path / "g.zip", allow_failures=1, loader_factory=factory(LOGS), token_table=p)
    assert code2 == 0


def test_main_cli_entry_runs_on_the_synthetic_log(tmp_path):
    p, _ = table(tmp_path, SPEC)
    rc = B.main(["--token-table", str(p), "--logs-dir", "/x", "--out", str(tmp_path / "m.zip"), "--workers", "1"], loader_factory=factory(LOGS))
    assert rc == 0 and (tmp_path / "m.zip").exists()


def test_the_modules_have_no_top_level_torch_import():
    import ast
    for path in (ROOT / "tanitad" / "refs" / "refcv10_str.py", ROOT / "scripts" / "build_r10_str_labels.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        names = [a.name for n in top for a in n.names] + [n.module or "" for n in top if isinstance(n, ast.ImportFrom)]
        assert not any(x == "torch" or x.startswith("torch.") for x in names), path.name   # (the package __init__ imports torch regardless: this pins OUR files, as the wps builder)
    assert "import torch" in (ROOT / "tanitad" / "refs" / "refcv10_str.py").read_text(encoding="utf-8")                # control: the lazy import exists


# =========================================================================== #
# the md5-bound store: a mutated store is REFUSED                              #
# =========================================================================== #
def test_RED_mutated_store_is_refused_and_the_unmutated_one_loads(tmp_path):
    out, info, _, _ = build_store(tmp_path)
    assert R.StrStore(out, info["md5"]).md5 == info["md5"]                               # control: the bound file loads
    raw = bytearray(out.read_bytes())
    mid = len(raw) // 2
    raw[mid] ^= 0x01                                                                      # ONE flipped bit
    bad = tmp_path / "mutated.zip"
    bad.write_bytes(bytes(raw))
    with pytest.raises(SystemExit, match="md5 mismatch"):
        R.StrStore(bad, info["md5"])
    with pytest.raises(SystemExit, match="md5 is not set"):
        R.StrStore(out, None)
    with pytest.raises(SystemExit, match="md5 mismatch"):
        R.StrStore(out, "0" * 32)


def test_store_refuses_a_different_label_definition_an_empty_or_all_masked_store(tmp_path, monkeypatch):
    mp = monkeypatch
    rows = [("t0", "c0", (30.0, 40.0), 1), ("t1", "c1", (50.0, 0.0), 1)]
    def w(name, rr, **meta):
        return R.write_store(tmp_path / name, [r[0] for r in rr], [r[1] for r in rr], [r[2] for r in rr], [r[3] for r in rr], meta)
    ok = w("ok.zip", rows)
    assert R.StrStore(ok["path"], ok["md5"]).meta["dist_scale_m"] == R.DIST_SCALE_M
    masked = w("masked.zip", [(t, c, xy, 0) for t, c, xy, _ in rows])
    with pytest.raises(SystemExit, match="no unmasked row"):
        R.StrStore(masked["path"], masked["md5"])
    standing = w("standing.zip", [(t, c, (0.5, 0.0), 1) for t, c, _, _ in rows])
    with pytest.raises(SystemExit, match="no row with a defined bearing"):
        R.StrStore(standing["path"], standing["md5"])
    with pytest.raises(SystemExit, match="appears twice"):
        w("dup.zip", [("t0", "c0", (1.0, 1.0), 1), ("t0", "c1", (1.0, 1.0), 1)])
    # a store written under another horizon is a different experiment: edit the header, re-bind the md5, and the READER still refuses it
    mp.setattr(R, "T_S", 5.0)
    other = w("t5.zip", rows)
    mp.undo()
    with pytest.raises(SystemExit, match="t_s"):
        R.StrStore(other["path"], other["md5"])


# =========================================================================== #
# the dataset side                                                             #
# =========================================================================== #
W_WIN, OFF = 4, 6                                   # raw row of t0 = 0 + 4 - 1 + 6 = 9 = the store's now_row


def fake_ds(clip_by_sid, t_list=None):
    eps = [SimpleNamespace(episode_id=sid) for sid in clip_by_sid]
    idx = [(i, 0) for i in range(len(eps))] if t_list is None else [(i, t) for i, t in enumerate(t_list)]
    return SimpleNamespace(window=W_WIN, index=idx, episodes=eps, _raw_offset=lambda ep: OFF)


def ns(store_info, **kw):
    return argparse.Namespace(r10_strategic_tac=True, r10_str_labels=store_info["path"], r10_str_labels_md5=store_info["md5"], **kw)


def test_attach_dataset_joins_every_window_masked_rows_are_legal(tmp_path):
    out, info, _, rows = build_store(tmp_path)
    sid2clip = {100 + i: r["clip_id"] for i, r in enumerate(rows)}
    ds = fake_ds(list(sid2clip))
    stats = R.attach_dataset(ds, ns(info), sid2clip)
    assert stats["n_windows"] == stats["n_labelled"] == 6 and stats["frac"] == 1.0 and stats["n_dvalid"] == 4 and stats["frac_dvalid"] == pytest.approx(4 / 6)
    assert stats["md5"] == info["md5"] and stats["t_s"] == 10.0
    first = R.item_fields(ds._r10_str, 100, 9)                                            # logS-10: unmasked
    assert set(first) == set(R.BATCH_KEYS) and bool(first["r10_str_label"]) and bool(first["r10_str_dvalid"]) and first["r10_str_tgt"].dtype == torch.float32
    assert torch.allclose(first["r10_str_tgt"][:2], torch.tensor([1.0, 0.0]), atol=1e-6)
    masked = R.item_fields(ds._r10_str, 102, 9)                                           # logS-40: a record, masked
    assert bool(masked["r10_str_label"]) and not bool(masked["r10_str_dvalid"]) and not bool(masked["r10_str_bvalid"]) and float(masked["r10_str_tgt"].abs().sum()) == 0.0
    assert R.attach_dataset(fake_ds([1]), argparse.Namespace(r10_strategic_tac=False), {}) == {}


def test_RED_attach_dataset_refuses_a_gap_a_wrong_instant_and_a_wrong_md5(tmp_path):
    out, info, _, rows = build_store(tmp_path)
    sid2clip = {100 + i: r["clip_id"] for i, r in enumerate(rows)}
    ds = fake_ds(list(sid2clip))
    gap = dict(sid2clip)
    gap[999] = "clip-not-in-the-store"
    with pytest.raises(SystemExit, match="covers"):
        R.attach_dataset(fake_ds(list(gap)), ns(info), gap)
    st5, _, _, _ = build_store(tmp_path, "r3.zip", now_row=3)
    with pytest.raises(SystemExit, match="not at the label's instant"):
        R.attach_dataset(ds, ns({"path": str(st5), "md5": R.file_md5(st5)}), sid2clip)
    with pytest.raises(SystemExit, match="md5 mismatch"):
        R.attach_dataset(ds, ns({"path": info["path"], "md5": "1" * 32}), sid2clip)


def test_item_fields_for_an_unlabelled_window_is_empty_and_false(tmp_path):
    out, info, _, rows = build_store(tmp_path)
    src = R.LabelSource(R.StrStore(out, info["md5"]), {1: rows[0]["clip_id"]})
    for sid, row in ((2, 9), (1, 10)):                                                    # no clip / the wrong instant
        it = R.item_fields(src, sid, row)
        assert set(it) == set(R.BATCH_KEYS) and not bool(it["r10_str_label"]) and not bool(it["r10_str_dvalid"]) and float(it["r10_str_tgt"].abs().sum()) == 0.0


# =========================================================================== #
# the loss, the toy hook, reachability (C-3)                                   #
# =========================================================================== #
D_CTX, D_TAC, D_G, BATCH = 12, 8, 6, 16


class ToyStr(nn.Module):
    """The strategic half of `RefCV3Model`'s hook (refc_v3.py:1170-1177, 1742-1775) plus a planner that reads ONLY z_tac and the image feature."""

    def __init__(self, leaky=False, no_strategic=True):
        super().__init__()
        self.cfg = SimpleNamespace(core=SimpleNamespace(no_strategic=no_strategic))
        self.trunk = nn.Linear(10, D_CTX)
        self.str_goal_head = nn.Linear(D_CTX, 3)
        self.gstr_embed = nn.Linear(3, D_G)
        self.gstr_film = nn.Linear(D_G, 2 * D_TAC)
        nn.init.zeros_(self.gstr_film.weight)
        nn.init.zeros_(self.gstr_film.bias)
        self.phi = nn.Linear(10, D_TAC)
        self.planner = nn.Linear(D_TAC + 10 + (3 if leaky else 0), 4)
        self.leaky = leaky

    def forward(self, x, ctx_delta=0.0, ztac_override=None, detach_pool=True):
        pooled = R.strategic_input(self.trunk(x)) if detach_pool else self.trunk(x)
        ctx = pooled + ctx_delta * torch.linspace(-1.0, 1.0, D_CTX)
        g = self.str_goal_head(ctx)
        bearing = g[:, :2] / torch.linalg.vector_norm(g[:, :2], dim=-1, keepdim=True).clamp_min(1e-6)
        g_str = torch.cat([bearing, torch.tanh(g[:, 2:3])], dim=-1)
        z_raw = self.phi(x)
        bypass_ctx, bypass_tac = R.bypass_split(bool(self.cfg.core.no_strategic), bool(getattr(self, "_r10_strategic_tac", False)))
        if bypass_tac:
            z_tac = z_raw
        else:
            gamma, beta = self.gstr_film(self.gstr_embed(g_str.detach())).chunk(2, dim=-1)
            z_tac = z_raw * (1.0 + gamma) + beta
        if ztac_override is not None:
            z_tac = ztac_override
        feats = [z_tac, x] + ([g_str] if self.leaky else [])
        return {"g_str": g_str, "z_tac": z_tac, "plan": self.planner(torch.cat(feats, -1))}


def flag_args(on=True, w=0.5, **kw):
    a = dict(r10_strategic_tac=on, w_r10_str=w if on else 0.0, r10_str_labels="/x/l.zip" if on else None, r10_str_labels_md5="0" * 32 if on else None, no_strategic=True, v2_cache="/x/c")
    a.update(kw)
    return argparse.Namespace(**a)


def toy(on=True, seed=0, **kw):
    torch.manual_seed(seed)
    m = ToyStr(**kw)
    R.attach(m, flag_args(on))
    return m


def make_batch(b=BATCH, seed=3, mask_all=False, n_masked=0):
    g = torch.Generator().manual_seed(seed)
    ang = torch.rand(b, generator=g) * 6.2
    tgt = torch.stack([torch.cos(ang), torch.sin(ang), torch.rand(b, generator=g)], -1)
    bv = torch.ones(b, dtype=torch.bool)
    dv = torch.ones(b, dtype=torch.bool)
    if n_masked:
        bv[-n_masked:] = False
        dv[-n_masked:] = False
        tgt[-n_masked:] = 0.0
    if mask_all:
        bv[:] = False
        dv[:] = False
        tgt[:] = 0.0
    return {"r10_str_tgt": tgt, "r10_str_bvalid": bv, "r10_str_dvalid": dv, "r10_str_label": torch.ones(b, dtype=torch.bool)}, torch.randn(b, 10, generator=g)


def plan_loss(out):
    return (out["plan"] - 1.0).pow(2).mean()


def grads(m, names):
    return {n: sum(float(p.grad.abs().sum()) if p.grad is not None else 0.0 for p in getattr(m, n).parameters()) for n in names}


def test_loss_equals_the_refc_v3_form_when_the_masks_are_equal():
    g = torch.randn(9, 3)
    g = torch.cat([g[:, :2] / g[:, :2].norm(dim=-1, keepdim=True), torch.tanh(g[:, 2:])], -1)
    tgt = torch.randn(9, 3)
    tgt = torch.cat([tgt[:, :2] / tgt[:, :2].norm(dim=-1, keepdim=True), torch.tanh(tgt[:, 2:])], -1)
    valid = torch.tensor([1, 1, 0, 1, 1, 0, 1, 1, 1], dtype=torch.bool)
    ours, _, _ = R.strategic_loss(g, tgt, valid, valid)
    ref = v3.strategic_goal_loss(g, tgt[:, :2], tgt[:, 2], valid)
    assert torch.equal(ours, ref)


def test_nonzero_gradient_on_the_strategic_head_and_an_exact_zero_control():
    batch, x = make_batch()
    # ON: the strategic loss ALONE is the only road into str_goal_head (g_str enters the FiLM detached); the plan loss reaches the FiLM, not the head
    m = toy(True)
    out = m(x)
    extra = {}
    term = R.loss_term(m, out, batch, "cpu", extra)
    assert float(term.detach()) > 0.0 and extra["r10_str_n_labelled"] == BATCH and extra["r10_str_n_dvalid"] == BATCH
    term.backward()
    g_on = grads(m, ("str_goal_head", "gstr_film", "trunk"))
    assert g_on["str_goal_head"] > 0.0 and g_on["gstr_film"] == 0.0 and g_on["trunk"] == 0.0     # the loss trains the strategic head only (pooled DETACHED); the FiLM is the plan's
    m.zero_grad(set_to_none=True)
    plan_loss(m(x)).backward()
    g_plan = grads(m, ("str_goal_head", "gstr_embed", "gstr_film"))
    assert g_plan["str_goal_head"] == 0.0 and g_plan["gstr_film"] > 0.0 and g_plan["gstr_embed"] == 0.0   # zero-init FiLM weight => embed's gradient is exactly 0 at step 0, the film's is not
    # CONTROL 1: flag OFF -> no term, the head reads EXACTLY 0.0 and the FiLM is closed (also exactly 0.0)
    m0 = toy(False)
    assert R.loss_term(m0, m0(x), batch, "cpu", {}) is None
    plan_loss(m0(x)).backward()
    g_off = grads(m0, ("str_goal_head", "gstr_embed", "gstr_film"))
    assert g_off == {"str_goal_head": 0.0, "gstr_embed": 0.0, "gstr_film": 0.0}
    # CONTROL 2: every row masked -> the term is attached and exactly 0.0, and so is every gradient
    m2 = toy(True)
    b2, x2 = make_batch(mask_all=True)
    t2 = R.loss_term(m2, m2(x2), b2, "cpu", {})
    assert float(t2) == 0.0
    t2.backward()
    assert grads(m2, ("str_goal_head", "trunk")) == {"str_goal_head": 0.0, "trunk": 0.0}
    # CONTROL 3: a masked row's own gradient is exactly 0.0 (the mask multiplies the summand)
    m3 = toy(True)
    b3, x3 = make_batch(n_masked=4)
    x3 = x3.clone().requires_grad_(True)
    R.loss_term(m3, m3(x3), b3, "cpu", {}).backward()
    # the trunk is detached (v1), so probe the head's INPUT instead: perturbing ctx rows
    m3.zero_grad(set_to_none=True)
    o = m3(x3)
    ctx_leaf = torch.zeros(BATCH, 3, requires_grad=True)
    g_ = o["g_str"] + ctx_leaf
    R.strategic_loss(g_, b3["r10_str_tgt"], b3["r10_str_bvalid"], b3["r10_str_dvalid"])[0].backward()
    assert float(ctx_leaf.grad[-4:].abs().sum()) == 0.0 and float(ctx_leaf.grad[:-4].abs().sum()) > 0.0


def test_the_trunk_is_detached_and_the_probe_has_teeth():
    batch, x = make_batch()
    m = toy(True)
    R.loss_term(m, m(x, detach_pool=True), batch, "cpu", {}).backward()
    assert grads(m, ("trunk",))["trunk"] == 0.0
    m.zero_grad(set_to_none=True)
    R.loss_term(m, m(x, detach_pool=False), batch, "cpu", {}).backward()                    # the CONTROL: attach the trunk and the probe must read non-zero
    assert grads(m, ("trunk",))["trunk"] > 0.0


def test_loss_term_refuses_instead_of_skipping_and_is_training_only():
    batch, x = make_batch()
    m = toy(True)
    out = m(x)
    with pytest.raises(SystemExit, match="no \\['r10_str_tgt'\\]"):
        R.loss_term(m, out, {k: v for k, v in batch.items() if k != "r10_str_tgt"}, "cpu", {})
    with pytest.raises(SystemExit, match="no `g_str`"):
        R.loss_term(m, {"plan": out["plan"]}, batch, "cpu", {})
    m.eval()
    assert R.loss_term(m, out, batch, "cpu", {}) is None                                    # an eval forward never carries the term


# =========================================================================== #
# the strategic output feeds ONLY the tactical layer (C-1 / C-2)               #
# =========================================================================== #
def probe_run(m, x):
    def run(ctx_delta, ztac_override):
        o = m(x, ctx_delta=ctx_delta, ztac_override=ztac_override)
        return {"z_tac": o["z_tac"], "plan": o["plan"]}
    return run


def opened(m):
    with torch.no_grad():
        for p in (m.gstr_film.weight, m.gstr_film.bias, m.gstr_embed.weight, m.str_goal_head.weight):
            p.copy_(torch.randn_like(p) * 0.5)
    return m


def test_C1_strategic_context_reaches_the_plan_only_through_z_tac():
    _, x = make_batch()
    m = opened(toy(True))
    rec = R.assert_strategic_via_tactical_only(probe_run(m, x))
    assert rec["z_tac_moved"] > 0 and rec["plan_moved"] > 0 and rec["plan_leak_with_ztac_pinned"] == 0.0


def test_RED_C2_a_planner_that_reads_g_str_directly_trips_the_probe():
    _, x = make_batch()
    m = opened(toy(True, leaky=True))
    with pytest.raises(R.StrategicLeakError, match="another road than z_tac"):
        R.assert_strategic_via_tactical_only(probe_run(m, x))


def test_RED_C2_the_closed_edge_is_reported_dead_not_clean():
    _, x = make_batch()
    m = opened(toy(False))                                                                  # flag OFF under no_strategic: the FiLM is bypassed
    with pytest.raises(AssertionError, match="does not reach the tactical layer"):
        R.assert_strategic_via_tactical_only(probe_run(m, x))


def test_bypass_split_is_the_one_definition():
    assert R.bypass_split(True, False) == (True, True)         # today's --no-strategic: everything cut
    assert R.bypass_split(True, True) == (True, False)         # the lever: ctx_dec / route prior / E15 still cut, the E4 FiLM runs
    assert R.bypass_split(False, False) == (False, False)      # strategic ON: nothing bypassed
    with pytest.raises(ValueError, match="requires --no-strategic"):
        R.bypass_split(False, True)


# =========================================================================== #
# OFF changes nothing; argv; G-DVB; stamp                                      #
# =========================================================================== #
def parser():
    ap = argparse.ArgumentParser()
    R.add_arguments(ap.add_argument_group("r10-str"))
    return ap


def test_OFF_default_flags_build_and_change_nothing():
    a = parser().parse_args([])
    assert (a.r10_strategic_tac, a.w_r10_str, a.r10_str_labels, a.r10_str_labels_md5) == (False, 0.0, None, None)
    torch.manual_seed(0)
    m = ToyStr()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    attrs = set(vars(m))
    R.pin_args(a)
    cfg = R.attach(m, a)
    assert cfg == R.R10StrConfig() and not cfg.enabled
    assert set(vars(m)) == attrs and not hasattr(m, R.FLAG_ATTR) and not hasattr(m, R.WEIGHT_ATTR)
    assert set(m.state_dict()) == set(before) and all(torch.equal(v, m.state_dict()[k]) for k, v in before.items())
    assert R.stamp(m, a) is None and R.declared_prefixes(a) == () and R.attach_dataset(fake_ds([1]), a, {}) == {}
    batch, x = make_batch()
    assert R.loss_term(m, m(x), batch, "cpu", {}) is None
    assert R.dvb_check(m, a) == [] and R.dvb_check_weight(m, a) == []
    out_off = m(x)["plan"]
    m_on = toy(True)
    m_on.load_state_dict(m.state_dict())
    assert torch.equal(out_off, m_on(x)["plan"])                                            # step 0: the zero-init FiLM makes the ON forward the OFF forward bit for bit


@pytest.mark.parametrize("override,frag", [
    (dict(w_r10_str=0.0), "never be trained"),
    (dict(r10_str_labels=None), "no labels"),
    (dict(r10_str_labels_md5=None), "exact label file"),
    (dict(no_strategic=False), "--no-strategic is not set"),
    (dict(v2_cache=None), "--v2-cache"),
])
def test_pin_args_refuses_an_incomplete_arm(override, frag):
    with pytest.raises(SystemExit, match=frag):
        R.pin_args(flag_args(True, **override))
    R.pin_args(flag_args(True))


def test_pin_args_refuses_an_orphan_flag():
    for orphan in (dict(w_r10_str=1.0), dict(r10_str_labels="/x"), dict(r10_str_labels_md5="0" * 32)):
        with pytest.raises(SystemExit, match="dead flag"):
            R.pin_args(flag_args(False, **orphan))
    R.pin_args(flag_args(False))


def test_attach_refuses_a_model_that_cannot_carry_the_edge():
    m = ToyStr(no_strategic=False)
    with pytest.raises(SystemExit, match="not built with no_strategic"):
        R.attach(m, flag_args(True))
    m2 = ToyStr()
    del m2.gstr_film
    with pytest.raises(SystemExit, match="gstr_film"):
        R.attach(m2, flag_args(True))
    m3 = toy(True)
    with pytest.raises(SystemExit, match="already attached"):
        R.attach(m3, flag_args(True))


def test_GDVB_entries_and_the_mismatch_arms():
    seen = {}
    R.register_dvb_levers(lambda dest, kind, check=None, reason="": seen.__setitem__(dest, (kind, check is not None, bool(reason))))
    assert seen == {"r10_strategic_tac": ("built", True, False), "w_r10_str": ("loss", True, False), "r10_str_labels": ("elsewhere", False, True), "r10_str_labels_md5": ("elsewhere", False, True)}
    m_on, m_off = toy(True), toy(False)
    assert R.dvb_check(m_on, flag_args(True)) == [] and R.dvb_check(m_off, flag_args(False)) == []
    assert R.dvb_check(m_off, flag_args(True)) and R.dvb_check(m_on, flag_args(False))       # declared <-> built, both directions
    assert R.dvb_check_weight(m_on, flag_args(True)) == [] and R.dvb_check_weight(m_on, flag_args(True, w=2.0))
    m_on.cfg.core.no_strategic = False                                                       # the layer is no longer bypassed: ctx_dec would be live
    assert any("ctx_dec" in str(x) for x in R.dvb_check(m_on, flag_args(True)))
    m_on.cfg.core.no_strategic = True
    del m_on.gstr_film
    assert any("gstr_film" in str(x) for x in R.dvb_check(m_on, flag_args(True)))
    m_w = toy(False)
    assert R.dvb_check_weight(m_w, flag_args(True))                                          # a weight with the edge closed multiplies nothing
    assert D.Mismatch is not None


def test_stamp_reads_the_built_edge_and_no_new_keys_exist():
    m = toy(True)
    keys0 = set(ToyStr().state_dict())
    assert set(m.state_dict()) == keys0 and R.declared_prefixes(flag_args(True)) == () and R.KEY_PREFIXES == ()
    s = R.stamp(m, flag_args(True))
    assert s["built"] and s["bypass_ctx"] is True and s["bypass_tac"] is False and s["new_state_dict_keys"] == 0 and s["t_s"] == 10.0 and s["declared"]["w"] == 0.5
    assert s["n_params_trained"] == sum(p.numel() for n in ("str_goal_head", "gstr_embed", "gstr_film") for p in getattr(m, n).parameters())
    assert "DETACHED" in s["input"] and "ONLY through z_tac" in s["reaches"]


def test_horizon_is_inside_the_pi_strategic_band_and_on_a_frame():
    assert R.BAND_LO_S <= R.T_S <= R.BAND_HI_S and R.K_FUT == 20 and abs(R.K_FUT * R.DT_FRAME_S - R.T_S) < 1e-12
