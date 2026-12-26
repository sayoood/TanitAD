"""refcv10 S3 L8: the box-overfit harness replay builds the L8 parts the argv declares (the TGP head, the hierarchy feed, the man-TF schedule, the re-opened strategic edge),
as train() and the eval loader do.

WHY (MEASURED on Thor 2026-12-15 01:15Z, bind of nt-r10s3h-s0 at launch commit d766263e): the harness refused at its build check with 17 rows, among them
``r10_tgp: declared True but BUILT False (read from model.r10_tgp)``, ``r10_hier_feed: declared 'live' but BUILT None``, ``r10_strategic_tac: declared True but BUILT
False`` and ``grad_unreachable[core.strategic.gru]: declared 'not declared (argv: reached)' but BUILT 'declared'``. train() calls ``model.r10_attach(args)`` right after
the R10-SCR attach (refc_v3_train.py, "refcv10 S3 L8"); the eval loader replays that call (refcv7_loader.py, same comment); the harness never did.

* (a) the harness replay of a tiny refcv8 + S3 (R10-H, live feed) rig builds the TGP head, sets the feed and the man-TF schedule, opens the strategic edge,
  is G-DVB clean and stamps the record;
* (b) MUTATION: with ``r10_attach`` a no-op the build REFUSES with "NOT the declared launch model" and the MEASURED rows; the real attach then builds it clean;
* (c) CONTROL: without the L8 flags nothing is built or stamped;
* (d) the L8 flag NAMES used here are the real R10-H launch argv's (its label path / md5 values are filled at launch and are not read by the build).

The strategic LABEL join (``_build_items``: ``_r10str.attach_dataset``) needs the NT train cache and the label store, so it is not exercised here: it is MEASURED by the
Thor trial of the patched harness on the real filled argv (MM 4a3d05, 2026-12-15) and by the binding run itself.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_g_box_overfit_near_lift as NL                          # noqa: E402  (tiny K0 rig + harness helpers)
from tanitad.refs import refc_v3 as v3                             # noqa: E402

GBO_PATH = STACK / "scripts" / "g_box_overfit.py"
TRAINER_PATH = STACK / "scripts" / "refc_v3_train.py"
RUNS = STACK / "ops" / "runs.d"
#: the refcv8 block of test_g_box_overfit_r10scr_build (the real argv's refcv8 block, minus the flags that need host data)
REFCV8 = ["--refcv8", "--w-r8-cons", "0.05", "--r8-n-alloc", "32", "--r8-alloc-emit", "--r8-alloc-emit-start", "1000", "--w-r8-alloc-l1", "1.0",
          "--w-r8-listwise", "0.0", "--w-r8-sat", "0.1", "--w-r8-subscore", "0.5", "--r8-lat-prior-dropout", "0.3", "--r8-no-rc", "--r8-speed-input", "label",
          "--join-defect-masks", str(STACK / "tanitad" / "configs" / "refcv8_join_label_defects_train4572.json")]
#: the R10-H L8 block (live feed); the label path / md5 are stand-ins (the build does not read the store: `attach_dataset` does)
L8_H = ["--r10-tgp", "--w-r10-tgp", "0.5", "--r10-tgp-t", "4.0", "--r10-tgp-tf", "1.0,0.5", "--r10-tgp-drop", "0.1", "--r10-man-tf", "0.5,0.25",
        "--r10-strategic-tac", "--w-r10-str", "0.1", "--r10-str-labels", "labels_nt.zip", "--r10-str-labels-md5", "0" * 32,
        "--r10-hier-feed", "live", "--uplink-grad", "on"]
SIX = ("core.strategic.gru", "core.strategic.proj", "nav_to_str", "str_goal_head", "gstr_embed", "gstr_film")


def _flag_names(av) -> list:
    return [str(x) for x in av if str(x).startswith("--r10-") or str(x).startswith("--w-r10-") or str(x) == "--uplink-grad"]


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    d = tmp_path_factory.mktemp("gbo_r10s3_build")
    NL._synth_inputs(d)
    base = NL._argv(d) + REFCV8
    T = NL._load("refc_v3_train_r10s3_gbo_ref", TRAINER_PATH)
    G = NL._load("g_box_overfit_r10s3_build_t", GBO_PATH)
    return types.SimpleNamespace(d=d, T=T, G=G, base=base, on=base + L8_H)


def test_the_L8_flag_names_used_here_are_the_real_R10_H_launch_argvs():
    real = [str(x) for x in json.loads((RUNS / "nt-r10s3h-s0.argv.json").read_text(encoding="utf-8"))["argv"]]
    assert _flag_names(real) == _flag_names(L8_H)
    for flag in ("--w-r10-tgp", "--r10-tgp-t", "--r10-tgp-tf", "--r10-tgp-drop", "--r10-man-tf", "--w-r10-str", "--r10-hier-feed", "--uplink-grad"):
        assert real[real.index(flag) + 1] == L8_H[L8_H.index(flag) + 1], flag     # the values the build reads are the launch values


def test_the_harness_replay_builds_the_L8_parts_and_stamps_the_record(rig):
    m, ad = NL._harness_model(rig.G, rig.T, rig.on)
    assert ad.dvb_mismatches == []                                                      # G-DVB clean (17 rows before the fix)
    assert getattr(m, "r10_tgp", None) is not None and float(m._w_r10_tgp) == 0.5
    assert m._r10_hier_feed == "live" and m._r10_strategic_tac is True and float(m._w_r10_str) == 0.1
    assert m._r10_step == 0 and m._r10_steps == int(ad.args.steps)
    seen = 0
    for name in SIX:                                                                    # the re-opened edge is trainable again (the modules this rig builds)
        try:
            mod = m.get_submodule(name)
        except AttributeError:
            continue
        seen += 1
        assert any(p.requires_grad for p in mod.parameters()), name
    assert seen >= 2
    st = ad.r10_l8_stamp
    assert st is not None and set(st) == {"tgp", "hier", "str"}


def test_RED_without_r10_attach_the_harness_refuses_with_the_MEASURED_rows(rig, monkeypatch):
    G = NL._load("g_box_overfit_r10s3_red_t", GBO_PATH)
    T = NL._load("refc_v3_train_r10s3_red_ref", TRAINER_PATH)
    monkeypatch.setattr(v3.RefCV3Model, "r10_attach", lambda self, args: {})          # the pre-fix replay: nothing attached
    with pytest.raises(SystemExit) as e:
        NL._harness_model(G, T, rig.on)
    msg = str(e.value)
    assert msg.startswith("[gbo] the replayed build is NOT the declared launch model:")
    assert "r10_tgp: declared True but BUILT False (read from model.r10_tgp)" in msg
    assert "r10_strategic_tac: declared True but BUILT False" in msg
    monkeypatch.undo()                                                                  # control: the real attach builds it clean
    assert NL._harness_model(G, T, rig.on)[1].dvb_mismatches == []


def test_CONTROL_without_the_L8_flags_nothing_is_built_or_stamped(rig):
    m, ad = NL._harness_model(rig.G, rig.T, rig.base)
    assert ad.dvb_mismatches == []
    assert getattr(m, "r10_tgp", None) is None and ad.r10_l8_stamp is None
    assert not hasattr(m, "_r10_step")
