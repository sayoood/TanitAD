"""fan_dump: a FAKE refcv8_bridge / run_bridge8 pair (same call structure as the banked ones: ``B.load_refcv8``, ``B.scene_seed`` then ``B.run_model8``
per token, rows jsonl + seam npz) around a tiny REAL ``torch.nn.Module`` whose raw output dict carries the refc fan keys.  Run the WHOLE file.

What is proven here:  (a) the tap reaches the fan through the real module-attribute patching path (``fan_dump.main`` end to end);
(b) dump on == dump off, bit for bit, on the seam and the rows (the pod's SMOKE identity, CPU analogue);
(c) every control has a deliberate-regression arm that goes RED: tap unreachable, broken token pairing, dump != emitted plan, tampered rows;
(d) resume.   What is NOT proven here: that the real refc model emits ``anchor_traj`` in the bridge's forward (pod smoke, see pod_fanhead.sh)."""
import hashlib
import json
import os
import sys
import types

import numpy as np
import pytest
import torch

import fan_dump as FD

N = 149


class FakeFan(torch.nn.Module):
    def __init__(self, break_traj=False, drop=None, extra_noise=False):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.break_traj, self.drop, self.extra_noise = break_traj, drop, extra_noise

    def forward(self, fr, **kw):
        fan = torch.cumsum(torch.randn(1, N, 8, 2) * 0.3 + torch.tensor([2.0, 0.0]), dim=2)
        score = torch.randn(1, N)
        sel = score.argmax(1)
        traj = fan[torch.arange(1), sel]
        if self.break_traj:
            traj = traj + 1e-3
        out = {"anchor_traj": fan, "sel_idx": sel, "traj": traj, "sel_score": score, "refined_logits": score * 2,
               "anchor_logits": torch.randn(1, 117), "reach_keep": score > 0}
        if self.drop:
            out.pop(self.drop)
        return out


def make_modules(model_kw=None, tokens=tuple("t%02d" % i for i in range(7))):
    tokens = list(tokens)
    B = types.ModuleType("refcv8_bridge")

    def load_refcv8(ckpt, config, device="cpu", precision="auto"):
        return FakeFan(**(model_kw or {})), None, None, {}, {}

    def scene_seed(arm_seed, tok):
        return int(hashlib.sha256(f"{arm_seed}/{tok}".encode()).hexdigest()[:7], 16)

    def declare8(ego, arm):
        return {"_arm": arm}

    def run_model8(model, rows_u8, decl, nav, vmax, hist_poses, grid, valid, steps, seed, device, r8_nav=None):
        torch.manual_seed(int(seed))
        with torch.no_grad():
            out = model(None, nav=nav)
        traj32 = out["traj"].float()[0].cpu().numpy().astype(np.float32)
        return {"traj": traj32.astype(np.float64), "traj_f32": traj32, "diag": {"sel_idx": int(out["sel_idx"][0])}}

    B.load_refcv8, B.scene_seed, B.declare8, B.run_model8 = load_refcv8, scene_seed, declare8, run_model8
    R = types.ModuleType("run_bridge8")

    def main(argv):
        out = argv[argv.index("--out") + 1]
        arms = argv[argv.index("--arms") + 1].split(",")
        limit = int(argv[argv.index("--limit") + 1]) if "--limit" in argv else len(tokens)
        os.makedirs(out, exist_ok=True)
        model = B.load_refcv8("c", "c", "cpu", "auto")[0]
        for arm in arms:
            rp = os.path.join(out, f"rows_{arm}.jsonl")
            done = {json.loads(ln)["token"] for ln in open(rp)} if os.path.exists(rp) else set()
            with open(rp, "a") as fh:
                for tok in tokens[:limit]:
                    if tok in done:
                        continue
                    decl = B.declare8([], arm)
                    seed = B.scene_seed(0 if arm == "R8_LEGAL" else 1, tok)
                    res = B.run_model8(model, None, decl, None, None, None, None, None, 8, seed, "cpu", r8_nav=None)
                    fh.write(json.dumps({"token": tok, "source": "refcv8", "seed": seed, "knots": res["traj"].tolist(), "diag": res["diag"]}) + "\n")
            rows = [json.loads(ln) for ln in open(rp)]
            np.savez(os.path.join(out, f"seam_{arm}.npz"), token=np.asarray([r["token"] for r in rows]),
                     knots=np.stack([np.asarray(r["knots"], np.float32) for r in rows]), arm=np.asarray(arm))
        return 0

    R.main = main
    return B, R


@pytest.fixture()
def fake(monkeypatch):
    def _make(**kw):
        B, R = make_modules(**kw)
        monkeypatch.setitem(sys.modules, "refcv8_bridge", B)
        monkeypatch.setitem(sys.modules, "run_bridge8", R)
        return B, R
    return _make


def run_main(out, flag, extra=(), arms="R8_LEGAL,R8_LEGAL_s1"):
    return FD.main(["code", "--fan-dump", flag, "--part-every", "3", "--", "--out", str(out), "--arms", arms, *extra])


def test_dump_on_end_to_end(fake, tmp_path):
    fake()
    assert run_main(tmp_path, "on") == 0
    rec = json.load(open(tmp_path / FD.RECORD_NAME))
    assert rec["verdict"] == "OK"
    for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
        z = np.load(tmp_path / f"fan_{arm}.npz")
        assert z["anchor_traj"].shape == (7, N, 8, 2) and z["anchor_traj"].dtype == np.float32
        assert sorted(str(t) for t in z["token"]) == ["t%02d" % i for i in range(7)]
        for k in ("sel_idx", "traj", "sel_score", "refined_logits", "anchor_logits", "reach_keep", "seed"):
            assert k in z.files, k
        # I4 on disk, and the dump equals the roll's own rows bit for bit
        rows = {json.loads(ln)["token"]: json.loads(ln) for ln in open(tmp_path / f"rows_{arm}.jsonl")}
        for i, t in enumerate(z["token"]):
            assert np.array_equal(z["anchor_traj"][i, z["sel_idx"][i]], z["traj"][i])
            assert np.array_equal(np.asarray(rows[str(t)]["knots"], np.float32), z["traj"][i])
        assert rec["arms"][arm]["rows_crosscheck"]["status"] == "PASS"
    assert not list(tmp_path.glob("*.part*.npz")), "parts must be merged and removed"
    # the two seeds really produced different fans (the seed reaches the forward)
    a = np.load(tmp_path / "fan_R8_LEGAL.npz")["anchor_traj"]
    b = np.load(tmp_path / "fan_R8_LEGAL_s1.npz")["anchor_traj"]
    assert not np.array_equal(a, b)


def test_identity_dump_on_equals_dump_off(fake, tmp_path):
    """The SMOKE identity: seam and rows with the dump ON are bit-identical to the dump OFF run."""
    fake()
    assert run_main(tmp_path / "off", "off") == 0
    fake()
    assert run_main(tmp_path / "on", "on") == 0
    for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
        a, b = np.load(tmp_path / "off" / f"seam_{arm}.npz"), np.load(tmp_path / "on" / f"seam_{arm}.npz")
        assert np.array_equal(a["knots"], b["knots"]) and list(a["token"]) == list(b["token"])
        assert open(tmp_path / "off" / f"rows_{arm}.jsonl").read() == open(tmp_path / "on" / f"rows_{arm}.jsonl").read()
    assert not list((tmp_path / "off").glob("fan_*.npz"))


def test_identity_comparison_goes_red_when_the_tap_perturbs_the_plan(fake, tmp_path, monkeypatch):
    """Deliberate regression of the identity control: a tap that nudges the model's own output in place passes the in-roll invariants (the dump
    sees the nudged plan too) but the on-vs-off seam comparison MUST see it."""
    fake()
    run_main(tmp_path / "off", "off")
    fake()
    real = FD.FanDumper.on_forward

    def bad(self, out):
        out["traj"].add_(1e-3)
        out["anchor_traj"].add_(1e-3)
        return real(self, out)

    monkeypatch.setattr(FD.FanDumper, "on_forward", bad)
    assert run_main(tmp_path / "on", "on") == 0             # the roll itself raises nothing ...
    a, b = np.load(tmp_path / "off" / "seam_R8_LEGAL.npz")["knots"], np.load(tmp_path / "on" / "seam_R8_LEGAL.npz")["knots"]
    assert not np.array_equal(a, b)                         # ... and the identity comparison is what catches it


def test_tap_unreachable_is_refused(fake, tmp_path):
    """RED arm: if the forward tap is not installed (the unreachable-caller defect) the first token is REFUSED, never an empty dump."""
    B, R = fake()
    d = FD.FanDumper(str(tmp_path))
    FD.install(B, d, tap_model=False)
    with pytest.raises(FD.DumpRefused, match="fired 0 times"):
        R.main(["--out", str(tmp_path), "--arms", "R8_LEGAL"])


def test_tap_reachable_green_twin(fake, tmp_path):
    B, R = fake()
    d = FD.FanDumper(str(tmp_path))
    FD.install(B, d)
    R.main(["--out", str(tmp_path), "--arms", "R8_LEGAL"])
    assert d.n_total["R8_LEGAL"] == 7 and d.model_tapped


def test_pairing_broken_is_refused(fake, tmp_path):
    B, R = fake()
    d = FD.FanDumper(str(tmp_path))
    FD.install(B, d)
    model = B.load_refcv8("c", "c")[0]
    decl = B.declare8([], "R8_LEGAL")
    B.scene_seed(0, "t00")
    with pytest.raises(FD.DumpRefused, match="pairing is broken"):
        B.run_model8(model, None, decl, None, None, None, None, None, 8, 12345, "cpu")        # a seed scene_seed never returned
    d2 = FD.FanDumper(str(tmp_path))
    B2, _ = make_modules()
    FD.install(B2, d2)
    m2 = B2.load_refcv8("c", "c")[0]
    with pytest.raises(FD.DumpRefused, match="without a preceding scene_seed"):
        B2.run_model8(m2, None, decl, None, None, None, None, None, 8, 1, "cpu")


def test_dump_must_equal_emitted_plan(fake, tmp_path):
    B, R = fake(model_kw={"break_traj": True})            # emitted traj != anchor_traj[sel_idx]
    d = FD.FanDumper(str(tmp_path))
    FD.install(B, d)
    with pytest.raises(FD.DumpRefused, match="I4"):
        R.main(["--out", str(tmp_path), "--arms", "R8_LEGAL"])


def test_missing_required_key_is_refused(fake, tmp_path):
    B, R = fake(model_kw={"drop": "anchor_traj"})
    d = FD.FanDumper(str(tmp_path))
    FD.install(B, d)
    with pytest.raises(FD.DumpRefused, match="anchor_traj"):
        R.main(["--out", str(tmp_path), "--arms", "R8_LEGAL"])


def test_wrong_fan_size_is_refused():
    out = {"anchor_traj": torch.zeros(1, 117, 8, 2), "sel_idx": torch.zeros(1, dtype=torch.long), "traj": torch.zeros(1, 8, 2)}
    with pytest.raises(FD.DumpRefused, match="anchor_traj"):
        FD.row_from_output(out)
    assert FD.row_from_output(out, n_expected=117)["anchor_traj"].shape == (117, 8, 2)


def test_tampered_rows_fail_the_crosscheck(fake, tmp_path):
    fake()
    assert run_main(tmp_path, "on", arms="R8_LEGAL") == 0
    rp = tmp_path / "rows_R8_LEGAL.jsonl"
    rows = [json.loads(ln) for ln in open(rp)]
    rows[2]["knots"][0][0] += 1e-3
    rp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert FD.verify_against_rows(str(tmp_path), "R8_LEGAL")["status"] == "FAIL"


def test_resume_reports_tokens_without_fan(fake, tmp_path):
    fake()
    assert run_main(tmp_path, "off", extra=("--limit", "3"), arms="R8_LEGAL") == 0           # 3 rows, no fan
    fake()
    assert run_main(tmp_path, "on", arms="R8_LEGAL") == 0                                    # resumes: 4 new tokens get a fan
    z = np.load(tmp_path / "fan_R8_LEGAL.npz")
    assert len(z["token"]) == 4
    cc = json.load(open(tmp_path / FD.RECORD_NAME))["arms"]["R8_LEGAL"]["rows_crosscheck"]
    assert cc["status"] == "PASS" and cc["n_refcv8_rows"] == 7 and cc["n_model_rows_without_fan"] == 3


def test_second_launch_merges_into_existing_file(fake, tmp_path):
    fake()
    assert run_main(tmp_path, "on", extra=("--limit", "4"), arms="R8_LEGAL") == 0
    fake()
    assert run_main(tmp_path, "on", arms="R8_LEGAL") == 0
    assert len(np.load(tmp_path / "fan_R8_LEGAL.npz")["token"]) == 7
    assert FD.verify_against_rows(str(tmp_path), "R8_LEGAL")["n_model_rows_without_fan"] == 0


def test_merge_refuses_conflicting_duplicates(tmp_path):
    row = FD.row_from_output({"anchor_traj": torch.randn(1, N, 8, 2), "sel_idx": torch.zeros(1, dtype=torch.long), "traj": torch.zeros(1, 8, 2)})
    row["anchor_traj"][0] = 0
    row2 = dict(row, anchor_traj=row["anchor_traj"] + 1)
    FD._save_items(str(tmp_path / "fan_A.part0000.npz"), "A", [("tok", 1, row)])
    FD._save_items(str(tmp_path / "fan_A.part0001.npz"), "A", [("tok", 1, row2)])
    with pytest.raises(FD.DumpRefused, match="twice"):
        FD.merge_parts(str(tmp_path), "A")


def test_flag_is_mandatory():
    assert FD.main(["code", "--", "--out", "x"]) == 2
    assert FD.main(["code", "--fan-dump", "maybe", "--", "--out", "x"]) == 2
    assert FD.main(["code", "--fan-dump", "on"]) == 2


def test_failed_crosscheck_makes_main_nonzero(fake, tmp_path, monkeypatch):
    fake()
    monkeypatch.setattr(FD, "verify_against_rows", lambda d, a: {"status": "FAIL", "bad": [("x", "knots != traj")]})
    assert run_main(tmp_path, "on", arms="R8_LEGAL") == 4
