"""R10S3 reach checker vs the config.json WRITER's layout (2026-12-20 defect: r10_reach.py read top-level config["r10_tgp"] / ["r10_hier"]; the trainer writes them nested under
config["r10_l8"], so all three R10-H driving reads were refused ZZREFUSE_lever_unreachable).  No torch, no stack needed except the source-pin tests, which skip (visibly) without R10_EXPORT.

  * the fixture is cut from the REAL R10-H config.json (not an invented layout);
  * the source pins read the trainer + eval loader and require the writer line, and require r10_reach.py to read the same key names."""
import json
import os
import re

import pytest

import r10_reach as RR

HERE = os.path.dirname(os.path.abspath(__file__))
FIX = os.path.join(HERE, "fixtures", "r10s3h_real_config_cut.json")
EXP = os.environ.get("R10_EXPORT") or os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
TRAINER = os.path.join(EXP, "stack", "scripts", "refc_v3_train.py")
LOADER = os.path.join(EXP, "stack", "tanitad", "eval", "refcv7_loader.py")
needs_trainer = pytest.mark.skipif(not os.path.isfile(TRAINER), reason="stack/scripts/refc_v3_train.py not found (R10_EXPORT)")
needs_loader = pytest.mark.skipif(not os.path.isfile(LOADER), reason="stack/tanitad/eval/refcv7_loader.py not found (R10_EXPORT)")


def _cfg():
    with open(FIX, encoding="utf-8") as f:
        return json.load(f)


def _by(cs):
    return {c["name"]: c for c in cs}


def _s3(arm, cfg):
    # a bare object() as the model: only the config-reading checks are asserted; the build checks are red by construction and are not looked at here
    return _by(RR.check_s3(arm, object(), cfg))


def test_real_config_cut_has_the_writers_shape():
    c = _cfg()
    assert set(c["r10_l8"]) >= {"tgp", "hier", "str"} and "r10_tgp" not in c and "r10_hier" not in c
    assert c["r10_l8"]["tgp"]["built"] is True and c["r10_l8"]["tgp"]["n_params_head"] == 599428 and c["r10_l8"]["tgp"]["n_params_mod"] == 21504 and c["r10_l8"]["tgp"]["t_g"] == 4.0


def test_config_checks_pass_on_the_real_r10h_config():
    b = _s3("h", _cfg())
    for k in ("config_declares", "feed_declared", "uplink_declared"):
        assert b[k]["ok"] is True, b[k]
    assert "absent" not in b["config_declares"]["detail"]
    assert "'live'" in b["feed_declared"]["detail"]       # the real hier stamp's feed is read, not None


def test_feed_declared_reads_the_real_hier_stamp():
    c = _cfg()
    c["r10_l8"]["hier"]["feed"] = "const"                  # argv still says live: the stamp must be consulted
    assert _s3("h", c)["feed_declared"]["ok"] is False


def test_config_declares_goes_red_on_each_stamp_defect_and_on_the_old_layout():
    c = _cfg()
    c["r10_l8"]["tgp"]["built"] = False
    assert _s3("h", c)["config_declares"]["ok"] is False
    c = _cfg()
    c["r10_l8"]["tgp"]["n_params_head"] = 0
    assert _s3("h", c)["config_declares"]["ok"] is False
    c = _cfg()
    flat = {"r10_tgp": c["r10_l8"]["tgp"], "r10_hier": c["r10_l8"]["hier"], "argv": c["argv"]}      # the invented layout: not the writer's, must NOT be accepted
    assert _s3("h", flat)["config_declares"]["ok"] is False
    assert _s3("h", {"argv": c["argv"]})["config_declares"]["ok"] is False


def test_reach_reads_exactly_the_nested_keys():
    src = open(os.path.join(HERE, "..", "code", "r10_reach.py"), encoding="utf-8").read()
    assert re.search(r'CFG_L8_KEY\s*=\s*"r10_l8"', src)
    assert re.search(r'_l8_stamp\(cfg_json,\s*"tgp"\)', src) and re.search(r'_l8_stamp\(cfg_json,\s*"hier"\)', src)
    assert not re.search(r'\(cfg_json or \{\}\)\.get\("r10_(tgp|hier|str)"\)', src)          # no top-level read survives


@needs_trainer
def test_trainer_writes_r10_l8_with_tgp_hier_str():
    src = open(TRAINER, encoding="utf-8").read()
    assert re.search(r'"r10_l8":\s*\{\s*"tgp":\s*_r10tgp\.stamp\(model, args\),\s*"hier":\s*_r10hier\.stamp\(model, args\),\s*"str":\s*_r10str\.stamp\(model, args\)', src), \
        "refc_v3_train.py no longer writes config['r10_l8'] = {tgp, hier, str}: r10_reach.py CFG_L8_KEY / _l8_stamp must follow"
    assert not re.search(r'"r10_(tgp|hier|str)":\s*_r10', src)                                       # and no top-level stamp writer exists


@needs_loader
def test_eval_loader_writes_the_same_layout():
    src = open(LOADER, encoding="utf-8").read()
    assert re.search(r'rec\["r10_l8"\]\s*=\s*\{"tgp":\s*tr\._r10tgp\.stamp\(model, args\),\s*"hier":\s*tr\._r10hier\.stamp\(model, args\),\s*"str":\s*tr\._r10str\.stamp\(model, args\)\}', src)
