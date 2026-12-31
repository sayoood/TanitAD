"""BOX1-LEVER (PREREG_BOX1_LEVER_2026-11-30, H-R9-BOX1-LEVER-1): the four BX arms' ARGV, GATE CLASSIFICATION and G-DVB (0 GPU, no data).

The arms (each C0's argv + ONE de-duplication lever, seed 0, 4,000 steps; named without a hyphen because `r9e1_bind.sh` refuses one):
  BXDN = `--r9-box-dn`   BXL6 = `--r9-box-layers 6`   BXDNL6 = both   BXQ = `--r9-box-quality` (the attribution control)

* ARGV: the committed `stack/ops/runs.d/r9e1_BX*.argv.json` are what `r9_e1_make_argv.py --box-arm` emits from C0's; they differ from C0 in the lever tokens + `--out` ONLY,
  and from B3's argv in the box flags + `--out` ONLY; the trainer's parser, the rig pin, `box_b3_flag.pin_args` and `box_c5_flag.pin_args` accept them; `BOX_ARMS` is still {B3, B3p}.
* GATE: every BX flag is classified (`E1_BOX_OWN_FLAGS`, `_R9F_ATTACH`, the harness's `B3_FLAGS`; no `E1-BOX-UNKNOWN-LEVER`), the own-record row demands a record stamped with exactly
  the argv's own-head set (a BXDN record never closes BXDNL6 and the reverse), and the registry count is unchanged (no new flag).
* G-DVB (CPU, tiny rig, the trainer's own `train()` captured before any data is read -- the launch gate's mechanism): for each arm the BUILT model equals the argv's declaration
  (0 mismatches), the harness replay IS train()'s model (same keys, same fresh-init digests), `--r9-box-layers 6` BUILDS a 6-layer decoder, and RED: the arm's argv judged against an
  OFF-built model is refused BY NAME for exactly its lever.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest
import torch

STACK = Path(__file__).resolve().parents[1]
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import launch_gate as LG                                           # noqa: E402
import r9_e1_make_argv as MK                                       # noqa: E402
import g_box_overfit as G                                          # noqa: E402
import test_g_box_overfit_near_lift as NL                          # noqa: E402  (its tiny rig, inputs, adapter helpers)
import test_g_box_overfit_rig as RG                                # noqa: E402  (the E1 rig argv at tiny size)
import test_launch_gate_e1rig_e1rec2 as TL                         # noqa: E402  (the synthetic box record + its close check)

RUNS = STACK / "ops" / "runs.d"
RIG = LG.PROFILES["refcv9-e1rig"]
BX = ("BXDN", "BXL6", "BXDNL6", "BXQ")
EXPECT = {"BXDN": ["--r9-box-dn"], "BXL6": ["--r9-box-layers", "6"], "BXDNL6": ["--r9-box-dn", "--r9-box-layers", "6"], "BXQ": ["--r9-box-quality"]}
OWN_HEADS = {"BXDN": ["--r9-box-dn"], "BXL6": ["--r9-box-layers"], "BXDNL6": ["--r9-box-dn", "--r9-box-layers"], "BXQ": ["--r9-box-quality"]}
LEVER_TOKENS = {"--r9-box-quality", "--r9-box-dn", "--r9-box-class-sqrt", "--r9-box-layers", "6"}
GBO_PATH = STACK / "scripts" / "g_box_overfit.py"
TRAINER_PATH = STACK / "scripts" / "refc_v3_train.py"


def _rec(name):
    return json.loads((RUNS / f"r9e1_{name}.argv.json").read_text(encoding="utf-8"))


def _argv(name):
    return _rec(name)["argv"]


C0, B3 = _argv("C0"), _argv("B3")


# ===================================================================================================== 1. the argv
@pytest.mark.parametrize("arm", BX)
def test_argv_differs_from_C0_in_exactly_the_lever_tokens_and_out(arm):
    argv = _argv(arm)
    assert [t for t in argv if t.startswith("--r9-box-")] == [t for t in EXPECT[arm] if t.startswith("--")]
    # C0's tokens in order, with the lever tokens inserted right after `--slot-query-select learned_ref` and `--out` rewritten: nothing else
    i = C0.index("--slot-query-select") + 2
    want = C0[:i] + EXPECT[arm] + C0[i:]
    want[want.index("--out") + 1] = f"/home/nvidia/r8ns/r9e1/runs/r9e1-{arm}"
    assert argv == want
    d, c = dict(LG.flag_pairs(argv)), dict(LG.flag_pairs(C0))
    assert {f for f in set(d) | set(c) if d.get(f) != c.get(f)} == {f for f in EXPECT[arm] if f.startswith("--")} | {"--out"}
    assert d["--seed"] == ["0"] and d["--steps"] == ["4000"] and d["--init-from"] == ["/home/nvidia/r8ns/ckpt/ckpt_ema_48852.pt"]


@pytest.mark.parametrize("arm", BX)
def test_argv_differs_from_B3_in_the_box_flags_and_out_only(arm):
    a, b = _argv(arm), B3
    strip = lambda av: [t for t in av if t not in LEVER_TOKENS]               # noqa: E731
    sa, sb = strip(a), strip(b)
    ia, ib = sa.index("--out"), sb.index("--out")
    assert sa[:ia] == sb[:ib] and sa[ia + 1] == f"/home/nvidia/r8ns/r9e1/runs/r9e1-{arm}" and sb[ib + 1].endswith("r9e1-B3")
    assert sa[ia + 2:] == sb[ib + 2:]                                          # everything after --out (none) and before it is B3's


@pytest.mark.parametrize("arm", BX)
def test_file_record_shape_and_provenance(arm):
    raw = (RUNS / f"r9e1_{arm}.argv.json").read_bytes()
    assert b"\r" not in raw and raw.endswith(b"}\n")
    rec = json.loads(raw)
    assert rec["schema"] == "r9e1-argv-v1" and rec["arm"] == f"r9e1_{arm}" and rec["seed"] == 0 and rec["steps"] == 4000 and rec["derived_from"] == "r9e1_C0"
    assert rec["base_sha256"] == _rec("B3")["base_sha256"]                      # the same C0 file B3 was derived from
    assert rec["lever"]["flags"] == [t for t in EXPECT[arm] if t.startswith("--")] and rec["lever"]["prereg_name"] == {v: k for k, v in MK.BX_ALIASES.items()}[arm]
    assert ("box_layers" in rec["lever"]) == ("--r9-box-layers" in EXPECT[arm]) and rec["lever"].get("box_layers", 6) == 6


@pytest.mark.parametrize("arm", BX)
def test_emitter_reproduces_the_committed_file_byte_for_byte_and_the_pins_accept_it(arm, tmp_path):
    assert MK.box_arm_argv(C0, arm) == _argv(arm)
    MK.check_bx_arm_pins(_argv(arm), arm)                                      # parser + rig pin + box_b3_flag.pin_args + box_c5_flag.pin_args + the arm's exact lever set
    out = tmp_path / "emitted.json"
    base = RUNS / "r9e1_C0.argv.json"
    for spelling in (arm, {v: k for k, v in MK.BX_ALIASES.items()}[arm]):      # the prereg's `BX-DN` spelling emits the same file
        assert MK.main(["--box-arm", spelling, "--base", str(base), "--out", f"/home/nvidia/r8ns/r9e1/runs/r9e1-{arm}", "--write", str(out)]) == 0
        assert out.read_bytes() == (RUNS / f"r9e1_{arm}.argv.json").read_bytes()
        out.unlink()


def test_box_arms_is_unchanged_and_bx_arms_are_a_sibling():
    assert set(MK.BOX_ARMS) == {"B3", "B3p"} and set(MK.AUX_ARMS) == {"B1", "B2", "B2c"} and set(MK.BX_ARMS) == set(BX)
    assert {k: list(v) for k, v in MK.BX_ARMS.items()} == EXPECT
    assert MK.BX_ALIASES == {"BX-DN": "BXDN", "BX-L6": "BXL6", "BX-DNL6": "BXDNL6", "BX-Q": "BXQ"} and MK.BX_DEPTH == 6
    assert all(a.replace("_", "").isalnum() for a in BX)                         # r9e1_bind.sh: [A-Za-z0-9_] only


def test_emitter_refusals():
    with pytest.raises(SystemExit):
        MK.box_arm_argv(C0, "BX-DN")                                            # the alias is a CLI spelling; the function takes the arm name
    with pytest.raises(SystemExit):
        MK.box_arm_argv(B3, "BXDN")                                             # derive from C0 only (B3's argv already carries --r9-box-*)
    with pytest.raises(SystemExit):
        MK.box_arm_argv(_argv("BXDN"), "BXL6")
    with pytest.raises(SystemExit):
        MK.box_arm_argv([t for t in C0 if t not in ("--slot-query-select", "learned_ref")], "BXDN")
    # the pin check is a real check: the arm's exact lever set, depth, and the box flags' own refusals
    with pytest.raises(SystemExit, match="B3-family levers"):
        MK.check_bx_arm_pins(_argv("BXDN"), "BXQ")                               # right argv, wrong arm
    with pytest.raises(SystemExit, match="B3-family levers"):
        MK.check_bx_arm_pins(_argv("BXDN") + ["--r9-box-class-sqrt"], "BXDN")    # an extra lever
    with pytest.raises(SystemExit, match="parsed as 5, expected 6"):
        MK.check_bx_arm_pins([("5" if t == "6" else t) for t in _argv("BXL6")], "BXL6")
    with pytest.raises(SystemExit, match="parsed as 6, expected 0"):
        MK.check_bx_arm_pins(_argv("BXQ") + ["--r9-box-layers", "6"], "BXQ")
    with pytest.raises(SystemExit):
        MK.check_bx_arm_pins([t for t in _argv("BXDN") if t not in ("--slot-presence-loss", "focal")], "BXDN")   # box_b3_flag.pin_args: DN needs the focal presence loss
    with pytest.raises(SystemExit):
        MK.check_bx_arm_pins(_argv("BXL6") + ["--w-box3d", "0"], "BXL6")        # a depth lever on a decoder-less run is a dead flag (box_c5_flag.pin_args / the B3 pin)
    with pytest.raises(SystemExit, match="not a BX arm"):
        MK.check_bx_arm_pins(_argv("BXDN"), "B3")


# ===================================================================================================== 2. the gate classification
def test_every_bx_flag_is_classified_in_the_three_gate_tables_and_nothing_new_is_registered():
    own = set(LG.E1_BOX_OWN_FLAGS)
    assert {"--r9-box-dn", "--r9-box-layers", "--r9-box-quality"} <= own and own.isdisjoint(LG.E1_BOX_AUX_FLAGS)
    assert tuple(G.B3_FLAGS) == tuple(LG.E1_BOX_OWN_FLAGS) or set(G.B3_FLAGS) == own            # the harness's own-head set is the gate's (pinned by test_launch_gate_e1rig_e1rec2)
    assert LG._R9F_ATTACH["--r9-box-dn"] == LG._R9F_ATTACH["--r9-box-quality"] == "_bbf.attach(model, args)"
    assert LG._R9F_ATTACH["--r9-box-layers"] == "_bc5.attach(model, args)"                       # NOT B3's attach: a layers-only argv is a no-op for _bbf.attach (box_b3_flag.is_any)
    from tanitad.train import declared_vs_built as D
    from tanitad.train import box_b3_flag as BF, box_c5_flag as C5
    T = NL._load("refc_v3_train_bx_reg", TRAINER_PATH)
    assert len(D.REGISTRY) == 423   # R10-RL veto-only arm (MM 2026-12-22): +1 (r10_rl_veto_only `built`, registered in declared_vs_built) on 422. Earlier: R10-RL WP-B2 part 1 (MM 2026-12-15): +29 (the trainer-mode flags, registered in declared_vs_built: r10_rl `built`, w_r10_rl `loss`, r10_rl_kl_beta / r10_rl_gamma / r10_rl_dose / r10_rl_groups / r10_rl_k_top / r10_rl_k_rand / r10_rl_accum / r10_rl_grad_clip / halt_k1 / halt_k2 `built`, and 17 `elsewhere`: r10_rl_init / _init_md5 / _pool / _pool_sha256 / _hold / _hold_sha256 / _human / _human_sha256 / _row9 / _row9_sha256 / _row9_knots / _row9_knots_sha256 / _probe_tokens / _probe_tokens_sha256 / _probe_base / _probe_base_sha256 / _probe_code) on 393. Earlier: R10-RL WP-A1 (MM 2026-12-15): +1 (r10_rl_split `built`, registered in declared_vs_built; listed by test_declared_vs_built; not BX's) on 392. Before: refcv10 S3 WP8 (MM 2026-12-11): +16 L8 levers (TGP / hier feed + const / man-TF / strategic-tac + labels / uplink-grad / reseed / stop-at-step, registered by WP8 in declared_vs_built; listed by test_declared_vs_built) on 376. Before: PR-S (refcv9 progress residual V2, MM 2026-12-07): +3 (r9_prog_joint / r9_prog_ztac_grad / r9_prog_scalar_only, registered by refcv9_progress.register_dvb_levers; not BX's) on 373. Before: refcv10 P4 dose: +5 (r10_dose_terms / r10_dose_band / r10_dose_every / r10_dose_w_hi / r10_dose_damping, all `built`, registered by r10_dose_wire.register_dvb_levers) on 368. Earlier: refcv10 P7(b)+(c) R10-REDHOLD: +3 (r10_redhold_labels `built`, r10_redhold_oversample `built`, r10_redhold_labels_md5 `elsewhere`, registered by refcv10_redhold.register_dvb_levers) on 365. Earlier: refcv10 P1 R10-WPS: +4 (r10_wps `built`, w_r10_wps `loss`, r10_wps_labels / r10_wps_labels_md5 `elsewhere`, registered by refcv10_wps.register_dvb_levers) on 361. Earlier: refcv10 P7(d): +2 (R10-LIGHT) on 359. R10 stack merge: 342 + 9 (R10-SCR) + 4 (R10-BEV head) + 4 (R10-BEV dose controller)
    # (the BX arms register nothing of their own)                                                             # BX added NO flag (336 at its land); F1 (hold_r9_f1_land) added 3: --r9-map-fpn, --r9-map-pv-aux, --w-map-pv-aux; FAM-1 (hold_r9_fam1_build) added 3: --r9-map-hires-detach-trunk, --w-trunk-l2sp, --r9-trunk-l2sp-ref
    assert "r10_rl_split" in D.REGISTRY and D.REGISTRY["r10_rl_split"].kind == "built"            # the +1 is R10-RL WP-A1's
    assert not ({"r9_prog_joint", "r9_prog_ztac_grad", "r9_prog_scalar_only"} - set(D.REGISTRY))      # the +3 are PR-S's
    assert not ({"r9_map_fpn", "r9_map_pv_aux", "w_map_pv_aux"} - set(D.REGISTRY))                # the 3 new levers are F1's, so the BX arms still register nothing of their own
    for d in ("r9_box_dn", "r9_box_quality", "r9_box_layers"):
        assert D.REGISTRY[d].kind == "built", d
    assert set(BF.DESTS.values()) | set(C5.DESTS.values()) <= set(D.REGISTRY)
    assert {a.dest for a in T.build_parser()._actions if a.dest.startswith("r9_box_")} >= {"r9_box_dn", "r9_box_quality", "r9_box_layers"}


@pytest.mark.parametrize("arm", BX)
def test_gate_reads_each_bx_argv_as_an_own_head_arm_with_no_unknown_lever(arm):
    argv = _argv(arm)
    heads = [f for f, _ in LG.flag_pairs(argv) if f.startswith("--r9-box-")]
    assert heads == OWN_HEADS[arm] and set(heads) <= set(LG.E1_BOX_OWN_FLAGS)                    # `--r9-box-layers 6` is read by its HEAD (flag_pairs strips the value)
    ids = [x.split(":")[0] for x in LG.open_item_reasons(RIG, argv)]
    assert ids == ["OPEN ITEM E1-BOX-OWN-RECORD"], ids                                           # the own record is demanded; no UNKNOWN-LEVER, no R9F-UNCLASSIFIED
    assert LG.own_record_row(RIG, argv, "G-BOX-OVERFIT")["item"] == "E1-BOX-OWN-RECORD"
    assert G.b3_record_fields(argv)["b3"]["flags"] == [f for f in G.B3_FLAGS if f in OWN_HEADS[arm]]   # the harness stamps the same set (and refuses no token)
    assert LG.own_record_row(RIG, C0, "G-BOX-OVERFIT") is None                                   # C0 untouched


@pytest.mark.parametrize("arm", BX)
def test_a_record_made_for_exactly_this_argv_closes_the_item_and_no_other_arms_does(arm, tmp_path):
    argv = _argv(arm)
    rec = TL._box_record(argv)
    assert TL._box_closes(tmp_path, rec, argv) == (True, [])                                      # GREEN
    for other in BX + ("B3",):
        if other == arm:
            continue
        ok, reasons = TL._box_closes(tmp_path, TL._box_record(_argv(other)), argv)
        assert not ok and reasons, (arm, other)                                                   # RED: another arm's record (another argv sha and another flag set) never closes this one


def test_a_record_stamped_for_the_wrong_own_head_set_is_refused_even_on_the_right_argv(tmp_path):
    argv = _argv("BXDNL6")
    for wrong in (["--r9-box-dn"], ["--r9-box-layers"], ["--r9-box-dn", "--r9-box-quality"]):
        rec = TL._box_record(argv)
        rec["b3"] = dict(rec["b3"], flags=wrong)
        ok, reasons = TL._box_closes(tmp_path, rec, argv)
        assert not ok and "the record was made for" in " ".join(reasons), wrong


def test_the_unknown_box_flag_rule_still_fires_for_a_flag_outside_the_tables():
    a = LG.set_flag(_argv("BXDN"), "--r9-box-foo", [])
    ids = [x.split(":")[0] for x in LG.open_item_reasons(RIG, a)]
    assert "OPEN ITEM E1-BOX-UNKNOWN-LEVER" in ids and "OPEN ITEM E1-BOX-OWN-RECORD" in ids       # the BX classification did not weaken the guard


# ===================================================================================================== 3. G-DVB on the built model (CPU, tiny rig)
@pytest.fixture(scope="module")
def rigs(tmp_path_factory):
    d = tmp_path_factory.mktemp("bx_dvb")
    NL._synth_inputs(d)
    base = RG._rig_argv(d)
    argvs = {"off": base, **{a: base + EXPECT[a] for a in BX}}
    T = NL._load("refc_v3_train_bx_ref", TRAINER_PATH)
    refs = {k: LG.run_trainer_until(T, v, "model")["model"] for k, v in argvs.items()}            # the REFERENCES: the real train(), before any data is read
    Gm = NL._load("g_box_overfit_bx_t", GBO_PATH)
    from tanitad.train import declared_vs_built as D
    return types.SimpleNamespace(d=d, T=T, G=Gm, D=D, argvs=argvs, ref=refs)


def _dvb(rigs, model, argv):
    p = rigs.T.build_parser()
    return rigs.D.check(model, p.parse_args(argv), p)


@pytest.mark.parametrize("arm", BX)
def test_GDVB_the_built_model_equals_the_declaration_with_zero_mismatches(rigs, arm):
    got = _dvb(rigs, rigs.ref[arm], rigs.argvs[arm])
    assert [str(x) for x in got] == [], arm                                                        # PASS: 0 mismatches from the trainer's own build
    m = rigs.ref[arm]
    dec = m._perception.box_dec
    cfg = getattr(m, "_r9_box_b3", None)
    has_b3 = arm in ("BXDN", "BXDNL6", "BXQ")
    assert (cfg is not None) == has_b3
    if has_b3:
        assert cfg.as_dict() == {"quality": arm == "BXQ", "dn": arm in ("BXDN", "BXDNL6"), "class_sqrt": False, "inloss_nms": False}
    assert (getattr(dec, "dn_embed", None) is not None) == (arm in ("BXDN", "BXDNL6")) and dec.b3_nms_tau is None
    assert len(dec.blocks.layers) == (6 if arm in ("BXL6", "BXDNL6") else 3)
    assert not hasattr(m, "_r9_box_cls_weight")                                                    # class-sqrt is NOT on in a BX arm


@pytest.mark.parametrize("arm", BX)
def test_GDVB_the_harness_replay_IS_the_launch_model(rigs, arm):
    m, ad = NL._harness_model(rigs.G, rigs.T, rigs.argvs[arm])
    ref = rigs.ref[arm]
    assert ad.dvb_mismatches == []
    kt, kh = set(ref.state_dict()), set(m.state_dict())
    assert sorted(kt ^ kh) == []
    dt, dh = LG.state_digests(ref.state_dict()), LG.state_digests(m.state_dict())
    assert [k for k in dt if dt[k] != dh[k]] == []                                                  # same seed, same build order: the harness init IS the launch init
    assert len(m._perception.box_dec.blocks.layers) == len(ref._perception.box_dec.blocks.layers)


def test_GDVB_layers6_adds_exactly_three_layers_and_stays_under_the_d2_cap(rigs):
    from tanitad.models.box3d_head import BOX3D_PARAM_CAP
    n3 = sum(p.numel() for p in rigs.ref["off"]._perception.box_dec.parameters())
    n6 = sum(p.numel() for p in rigs.ref["BXL6"]._perception.box_dec.parameters())
    per = sum(p.numel() for p in rigs.ref["off"]._perception.box_dec.blocks.layers[0].parameters())
    assert n6 - n3 == 3 * per and n6 <= BOX3D_PARAM_CAP
    new = [k for k in rigs.ref["BXL6"].state_dict() if k not in rigs.ref["off"].state_dict()]
    assert new and all(k.startswith("_perception.box_dec.blocks.layers.") and k.split(".")[4] in ("3", "4", "5") for k in new)   # the keys the warm start names (box_c5_exemptions)
    from tanitad.refs import refcv9_perc_rig as rig
    assert rig.box_c5_exemptions(rigs.ref["BXL6"]) == tuple(f"_perception.box_dec.blocks.layers.{i}." for i in (3, 4, 5)) and rig.box_c5_exemptions(rigs.ref["off"]) == ()
    # the new layers are deep copies of layer 0 as BUILT (box3d_head.extend_depth), at BUILD time, before any warm start overwrites layers 0-2
    L = rigs.ref["BXL6"]._perception.box_dec.blocks.layers
    assert all(L[i] is not L[0] for i in (3, 4, 5))


@pytest.mark.parametrize("arm,dests", [("BXDN", {"r9_box_dn"}), ("BXQ", {"r9_box_quality"}), ("BXL6", {"r9_box_layers"}), ("BXDNL6", {"r9_box_dn", "r9_box_layers"})])
def test_RED_an_off_built_model_judged_against_the_arms_argv_is_refused_by_name(rigs, arm, dests):
    got = _dvb(rigs, rigs.ref["off"], rigs.argvs[arm])                                              # the declaration says the lever is on; the model was built without it
    assert {x.lever for x in got} == dests, [str(x) for x in got]
    assert _dvb(rigs, rigs.ref[arm], rigs.argvs["off"]) != []                                        # and the reverse: a built lever the argv does not declare
