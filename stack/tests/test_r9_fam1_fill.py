"""FAM-1 FL1 / FL2 argv FILL mode of ``r9_fam1_make_argv.py`` (hold_r9_fam1_fill).

The templates carry ``@@FILL:<name>@@`` and a hand edit breaks ``--check``; the fill mode writes a SEPARATE ``*_filled.argv.json`` from the measured records and refuses inconsistent ones.

  1. FL1 / FL2: a filled doc = the regenerated template with the token replaced by the record's LITERAL, differing ONLY at that token, plus ``placeholders: []`` and ``filled``;
  2. the templates and ``--check`` stay byte-identical (the fill never writes a template);
  3. every refusal: reached false, at != 60500, a bad / non-positive / non-finite value, a ckpt sha256 mismatch, anchor_absent not true, in_force step != 60500, the cross-instrument w_map check,
     a template that fails --check;
  4. the gate: ``fill_placeholder_reasons`` / ``profile_argv_rules`` refuse the template and add no FILL-PLACEHOLDER refusal to the filled doc;
  5. MUTATION: with the cross-instrument check skipped the mismatch test goes RED (``test_MUTATION_*`` keeps that fact green in the normal suite).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import r9_fam1_make_argv as MK  # noqa: E402

RUNS = ROOT / "ops" / "runs.d"
SHA = "ab" * 32
OTHER_SHA = "cd" * 32


def _d1():
    b = (RUNS / "r9e3_K2DC02_d1.argv.json").read_bytes()
    return b, json.loads(b.decode("utf-8"))


def _write(p: Path, obj) -> str:
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj, indent=1), encoding="utf-8", newline="\n")
    return str(p)


def _wmap(**kw):
    r = {"at": 60500, "last_step": 73280, "reached": True, "fire_step": 58000, "w_eff": 3.17, "w_before": 3.0, "n_fire_rows": 9}
    r.update(kw)
    return r


def _cal(**kw):
    r = {"schema": "r9-l2sp-calibration-v1", "target_share": 0.02, "lambda": 0.21433, "literal": 0.2143, "literal_text": "0.2143", "model_ckpt": "/nonexistent/ckpt.pt", "model_ckpt_sha256": SHA}
    r.update(kw)
    return r


def _prov(**kw):
    r = {"schema": "r9-l2sp-grad-provider-v1", "ckpt_sha256": SHA, "anchor_absent": True, "model_equals_source": True,
         "in_force": {"step": 60500, "w_map_hires": 3.17, "dose_w_eff": 3.17, "lr": [1e-5]}, "argv_sha256": hashlib.sha256((RUNS / "r9e3_K2DC02_fl2.argv.json").read_bytes()).hexdigest()}
    r.update(kw)
    return r


def _templates(tmp_path):
    """Copies of the committed templates in a scratch dir (so a fill's default output lands there, never in the repo)."""
    out = {}
    for w in ("fl1", "fl2"):
        p = tmp_path / ("r9e3_K2DC02_%s.argv.json" % w)
        p.write_bytes((RUNS / ("r9e3_K2DC02_%s.argv.json" % w)).read_bytes())
        out[w] = p
    return out


def _run_fill(tmp_path, *extra, which="fl1"):
    tp = _templates(tmp_path)
    d1 = tmp_path / "d1.argv.json"
    d1.write_bytes((RUNS / "r9e3_K2DC02_d1.argv.json").read_bytes())
    args = ["--d1", str(d1), "--fl1-template", str(tp["fl1"]), "--fl2-template", str(tp["fl2"]), *extra]
    return MK.main(args), tp


# ------------------------------------------------------------------------------------------------ FL1 -- the filled doc
def test_FL1_filled_doc_is_the_template_with_the_literal_at_the_one_token(tmp_path):
    w = _write(tmp_path / "w.json", json.dumps(_wmap(w_eff=3.17)) + "\n")
    rc, tp = _run_fill(tmp_path, "--fill-fl1", "--w-map-record", w)
    assert rc == 0
    out = tmp_path / "r9e3_K2DC02_fl1_filled.argv.json"
    filled, tpl = json.loads(out.read_text(encoding="utf-8")), json.loads(tp["fl1"].read_text(encoding="utf-8"))
    i = tpl["argv"].index("@@FILL:W_MAP_HIRES_AT_60500@@")
    assert tpl["argv"][i - 1] == "--w-map-hires" and filled["argv"][i] == "3.17" and filled["argv"][i - 1] == "--w-map-hires"
    assert filled["argv"][:i] == tpl["argv"][:i] and filled["argv"][i + 1:] == tpl["argv"][i + 1:]                  # nothing else in the argv moved
    assert filled["placeholders"] == [] and tpl["placeholders"] == ["@@FILL:W_MAP_HIRES_AT_60500@@"]
    e = filled["filled"]["W_MAP_HIRES_AT_60500"]
    assert e["value"] == "3.17" and e["record_path"] == w and e["record_sha256"] == hashlib.sha256(Path(w).read_bytes()).hexdigest() and e["rule"]
    rest_f = {k: v for k, v in filled.items() if k not in ("placeholders", "filled")}
    rest_t = {k: v for k, v in json.loads(json.dumps(tpl).replace("@@FILL:W_MAP_HIRES_AT_60500@@", "3.17")).items() if k != "placeholders"}
    assert rest_f == rest_t                                                                                           # every other key / string is the template's, token substituted
    assert "@@FILL" not in out.read_text(encoding="utf-8")


def test_FL1_the_literal_is_the_one_written_in_the_record_not_a_reprint(tmp_path):
    w = _write(tmp_path / "w.json", '{"at": 60500, "last_step": 73280, "reached": true, "fire_step": 58000, "w_eff": 3.1700, "n_fire_rows": 1}')
    rc, _ = _run_fill(tmp_path, "--fill-fl1", "--w-map-record", w)
    assert json.loads((tmp_path / "r9e3_K2DC02_fl1_filled.argv.json").read_text(encoding="utf-8"))["filled"]["W_MAP_HIRES_AT_60500"]["value"] == "3.1700"


def test_FL1_the_reader_output_with_its_human_line_is_accepted(tmp_path):
    w = _write(tmp_path / "w.txt", json.dumps(_wmap(w_eff=0.8125)) + "\nW_MAP_HIRES_AT_60500 0.8125  (firing row step 58000, log reaches 73280)\n")
    rc, _ = _run_fill(tmp_path, "--fill-fl1", "--w-map-record", w)
    assert rc == 0


# ------------------------------------------------------------------------------------------------ FL2 -- the filled doc
def test_FL2_filled_doc_is_the_template_with_lambda_at_the_one_token(tmp_path):
    w, c, p = (_write(tmp_path / "w.json", _wmap()), _write(tmp_path / "cal.json", _cal()), _write(tmp_path / "grads.pt.json", _prov()))
    rc, tp = _run_fill(tmp_path, "--fill-fl2", "--w-map-record", w, "--l2sp-record", c, "--provider-record", p)
    assert rc == 0
    filled, tpl = json.loads((tmp_path / "r9e3_K2DC02_fl2_filled.argv.json").read_text(encoding="utf-8")), json.loads(tp["fl2"].read_text(encoding="utf-8"))
    i = tpl["argv"].index("@@FILL:L2SP_LAMBDA@@")
    assert filled["argv"][i - 1] == "--w-trunk-l2sp" and filled["argv"][i] == "0.2143"
    assert filled["argv"][:i] == tpl["argv"][:i] and filled["argv"][i + 1:] == tpl["argv"][i + 1:]
    assert filled["placeholders"] == []
    e = filled["filled"]["L2SP_LAMBDA"]
    assert e["value"] == "0.2143" and e["record_sha256"] == hashlib.sha256(Path(c).read_bytes()).hexdigest() and e["provider_record_sha256"] == hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert e["ckpt_sha256"] == SHA and e["w_map_record_sha256"] == hashlib.sha256(Path(w).read_bytes()).hexdigest()
    rest_t = {k: v for k, v in json.loads(json.dumps(tpl).replace("@@FILL:L2SP_LAMBDA@@", "0.2143")).items() if k != "placeholders"}
    assert {k: v for k, v in filled.items() if k not in ("placeholders", "filled")} == rest_t


def test_FL2_float32_rounding_of_the_restored_weight_is_accepted(tmp_path):
    import struct
    f32 = struct.unpack("f", struct.pack("f", 3.17))[0]                                        # what a float32 tensor holds
    assert f32 != 3.17
    prov = _prov(in_force={"step": 60500, "w_map_hires": f32})
    rc, _ = _run_fill(tmp_path, "--fill-fl2", "--w-map-record", _write(tmp_path / "w.json", _wmap()), "--l2sp-record", _write(tmp_path / "c.json", _cal()), "--provider-record", _write(tmp_path / "p.json", prov))
    assert rc == 0


# ------------------------------------------------------------------------------------------------ the templates and --check stay as they are
def test_the_templates_and_CHECK_are_untouched_by_a_fill(tmp_path, capsys):
    w = _write(tmp_path / "w.json", _wmap())
    _, tp = _run_fill(tmp_path, "--fill-fl1", "--w-map-record", w)
    for k in ("fl1", "fl2"):
        assert tp[k].read_bytes() == (RUNS / ("r9e3_K2DC02_%s.argv.json" % k)).read_bytes()
    d1 = RUNS / "r9e3_K2DC02_d1.argv.json"
    rc = MK.main(["--d1", str(d1), "--write-fl1", str(RUNS / "r9e3_K2DC02_fl1.argv.json"), "--write-fl2", str(RUNS / "r9e3_K2DC02_fl2.argv.json"), "--check"])
    assert rc == 0 and capsys.readouterr().out.count("BYTE-EQUAL") == 2


def test_a_fill_never_overwrites_a_template(tmp_path):
    w = _write(tmp_path / "w.json", _wmap())
    tp = _templates(tmp_path)
    d1 = tmp_path / "d1.argv.json"
    d1.write_bytes((RUNS / "r9e3_K2DC02_d1.argv.json").read_bytes())
    with pytest.raises(SystemExit, match="refusing to write over|must end in"):
        MK.main(["--d1", str(d1), "--fl1-template", str(tp["fl1"]), "--fill-fl1", "--w-map-record", w, "--write-fl1-filled", str(tp["fl1"])])


# ------------------------------------------------------------------------------------------------ the refusals
@pytest.mark.parametrize("bad,why", [
    ({"reached": False}, "reached"),
    ({"reached": None}, "reached"),
    ({"at": 60000}, "at = 60000"),
    ({"last_step": 60000}, "last_step"),
    ({"fire_step": 61000}, "fire_step"),
    ({"fire_step": None, "w_eff": None}, "fire_step"),
    ({"w_eff": None}, "not a number"),
    ({"w_eff": 0}, "strictly positive"),
    ({"w_eff": -1.5}, "plain decimal|strictly positive"),
    ({"w_eff": "nan"}, "plain decimal"),
    ({"w_eff": True}, "bool"),
])
def test_FL1_refuses_an_unreached_wrong_step_or_bad_value(tmp_path, bad, why):
    w = _write(tmp_path / "w.json", _wmap(**bad))
    with pytest.raises(SystemExit, match=why):
        _run_fill(tmp_path, "--fill-fl1", "--w-map-record", w)
    assert not (tmp_path / "r9e3_K2DC02_fl1_filled.argv.json").exists()


def test_FL1_refuses_nonfinite_literals_written_as_json_extensions(tmp_path):
    for lit in ("NaN", "Infinity", "-Infinity"):
        w = _write(tmp_path / "w.json", '{"at": 60500, "last_step": 73280, "reached": true, "fire_step": 58000, "w_eff": %s}' % lit)
        with pytest.raises(SystemExit):
            _run_fill(tmp_path, "--fill-fl1", "--w-map-record", w)


def _fl2(tmp_path, cal=None, prov=None, wmap=None, *extra):
    return _run_fill(tmp_path, "--fill-fl2", "--w-map-record", _write(tmp_path / "w.json", wmap or _wmap()), "--l2sp-record", _write(tmp_path / "c.json", cal or _cal()),
                     "--provider-record", _write(tmp_path / "p.json", prov or _prov()), *extra)


@pytest.mark.parametrize("kind,args,why", [
    ("cal", {"literal_text": "nan"}, "plain decimal"),
    ("cal", {"literal_text": "0"}, "strictly positive"),
    ("cal", {"literal_text": "-0.2"}, "plain decimal"),
    ("cal", {"literal_text": None}, "not a number"),
    ("cal", {"literal_text": "0.5"}, "disagree"),
    ("cal", {"schema": "other"}, "schema"),
    ("cal", {"model_ckpt_sha256": OTHER_SHA}, "CKPT-SHA"),
    ("prov", {"ckpt_sha256": OTHER_SHA}, "CKPT-SHA"),
    ("prov", {"anchor_absent": False}, "anchor_absent"),
    ("prov", {"anchor_absent": None}, "anchor_absent"),
    ("prov", {"in_force": {"step": 0, "w_map_hires": 3.17}}, "in_force.step"),
    ("prov", {"in_force": {"step": 60501, "w_map_hires": 3.17}}, "in_force.step"),
    ("prov", {"in_force": {"step": 60500, "w_map_hires": 25.0}}, "W-MAP-CROSS-CHECK"),                 # the argv's initial weight (the plain-smoke failure)
    ("prov", {"in_force": {"step": 60500, "w_map_hires": 3.1701}}, "W-MAP-CROSS-CHECK"),
    ("prov", {"in_force": {"step": 60500, "w_map_hires": None}}, "w_map_hires"),
    ("prov", {"model_equals_source": False}, "model_equals_source"),
    ("prov", {"argv_sha256": "00" * 32}, "argv_sha256"),
    ("wmap", {"reached": False}, "reached"),
])
def test_FL2_refusals(tmp_path, kind, args, why):
    cal, prov, wm = _cal(), _prov(), _wmap()
    {"cal": cal, "prov": prov, "wmap": wm}[kind].update(args)
    with pytest.raises(SystemExit, match=why):
        _fl2(tmp_path, cal, prov, wm)
    assert not (tmp_path / "r9e3_K2DC02_fl2_filled.argv.json").exists()


def test_FL2_unprovable_ckpt_identity_is_refused_and_a_given_sha_is_checked(tmp_path):
    cal = _cal()
    del cal["model_ckpt_sha256"]
    with pytest.raises(SystemExit, match="cannot be read here"):
        _fl2(tmp_path, cal)
    with pytest.raises(SystemExit, match="CKPT-SHA"):
        _fl2(tmp_path, cal, None, None, "--model-ckpt-sha256", OTHER_SHA)
    rc, _ = _fl2(tmp_path, cal, None, None, "--model-ckpt-sha256", SHA)
    assert rc == 0


def test_FL2_the_calibrations_ckpt_file_is_hashed_when_it_is_readable(tmp_path):
    ck = tmp_path / "ckpt.pt"
    ck.write_bytes(b"step-60500")
    sha = hashlib.sha256(b"step-60500").hexdigest()
    cal = _cal(model_ckpt=str(ck))
    del cal["model_ckpt_sha256"]
    assert _fl2(tmp_path, cal, _prov(ckpt_sha256=sha))[0] == 0
    ck.write_bytes(b"changed")
    with pytest.raises(SystemExit, match="CKPT-SHA"):
        _fl2(tmp_path, cal, _prov(ckpt_sha256=sha))


def test_a_template_that_fails_CHECK_is_refused(tmp_path):
    w = _write(tmp_path / "w.json", _wmap())
    tp = _templates(tmp_path)
    d1 = tmp_path / "d1.argv.json"
    d1.write_bytes((RUNS / "r9e3_K2DC02_d1.argv.json").read_bytes())
    for how in ("filled-by-hand", "reordered"):
        doc = json.loads(tp["fl1"].read_text(encoding="utf-8"))
        if how == "filled-by-hand":
            doc["argv"] = ["3.17" if t == "@@FILL:W_MAP_HIRES_AT_60500@@" else t for t in doc["argv"]]
            doc["placeholders"] = []
        else:
            doc["argv"][0], doc["argv"][1] = doc["argv"][1], doc["argv"][0]
        _write(tmp_path / "edited.argv.json", doc)
        with pytest.raises(SystemExit, match="does NOT regenerate byte-equal"):
            MK.main(["--d1", str(d1), "--fl1-template", str(tmp_path / "edited.argv.json"), "--fill-fl1", "--w-map-record", w])


def test_fill_flags_need_their_records(tmp_path):
    d1 = tmp_path / "d1.argv.json"
    d1.write_bytes((RUNS / "r9e3_K2DC02_d1.argv.json").read_bytes())
    with pytest.raises(SystemExit, match="needs"):
        MK.main(["--d1", str(d1), "--fill-fl1"])
    with pytest.raises(SystemExit, match="needs"):
        MK.main(["--d1", str(d1), "--fill-fl2", "--w-map-record", _write(tmp_path / "w.json", _wmap())])


# ------------------------------------------------------------------------------------------------ the gate
def _lg():
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    import launch_gate as LG
    return LG


@pytest.mark.parametrize("which", ["fl1", "fl2"])
def test_GATE_refuses_the_template_and_admits_the_filled_doc_on_the_placeholder_rule(tmp_path, which):
    LG = _lg()
    if which == "fl1":
        rc, tp = _run_fill(tmp_path, "--fill-fl1", "--w-map-record", _write(tmp_path / "w.json", _wmap()))
    else:
        rc, tp = _fl2(tmp_path)
    assert rc == 0
    tpl = json.loads(tp[which].read_text(encoding="utf-8"))
    filled = json.loads((tmp_path / ("r9e3_K2DC02_%s_filled.argv.json" % which)).read_text(encoding="utf-8"))
    prof = LG.PROFILES[tpl["profile"]]
    assert filled["profile"] == tpl["profile"]
    assert LG.fill_placeholder_reasons(prof, tpl["argv"]) and "FILL-PLACEHOLDER" in LG.fill_placeholder_reasons(prof, tpl["argv"])[0]
    assert LG.fill_placeholder_reasons(prof, filled["argv"]) == []
    rt, _ = LG.profile_argv_rules(prof, tpl["argv"])
    rf, _ = LG.profile_argv_rules(prof, filled["argv"])
    assert any("FILL-PLACEHOLDER" in r for r in rt) and not any("FILL-PLACEHOLDER" in r for r in rf)
    # the gate and the supervisor read ONLY the `argv` list of a doc (launch_gate.load_argv_file, sup_refcv7.sh), never its name, `placeholders` or `base_sha256`
    f = tmp_path / "launch.argv.json"
    f.write_text(json.dumps(filled), encoding="utf-8")
    assert LG.load_argv_file(str(f)) == filled["argv"]


# ------------------------------------------------------------------------------------------------ the mutation
def test_MUTATION_without_the_cross_instrument_check_the_mismatch_goes_unrefused():
    """The cross-instrument w_map check is what refuses a provider that restored the wrong controller weight (the plain smoke's 25). Skipped, the same records pass:
    the refusal tests above would go RED. Both facts are kept green here so the check is proved to be the thing doing the refusing."""
    cal, prov, wm = _cal(), _prov(in_force={"step": 60500, "w_map_hires": 25.0}), _wmap()
    with pytest.raises(SystemExit, match="W-MAP-CROSS-CHECK"):
        MK.check_fl2_records(cal, prov, wm)
    text, val, sha = MK.check_fl2_records(cal, prov, wm, _mutation_skip_wmap_check=True)          # the mutant: no refusal
    assert text == "0.2143" and sha == SHA


def test_MUTATION_each_other_refusal_is_load_bearing():
    """Same shape for the sha and the anchor refusals: the good records pass, and exactly the one corrupted field makes the refusal fire."""
    good = MK.check_fl2_records(_cal(), _prov(), _wmap())
    assert good[0] == "0.2143"
    for kind, patch in (("prov", {"ckpt_sha256": OTHER_SHA}), ("prov", {"anchor_absent": False}), ("prov", {"in_force": {"step": 1, "w_map_hires": 3.17}})):
        cal, prov = _cal(), _prov()
        prov.update(patch)
        with pytest.raises(SystemExit):
            MK.check_fl2_records(cal, prov, _wmap())
