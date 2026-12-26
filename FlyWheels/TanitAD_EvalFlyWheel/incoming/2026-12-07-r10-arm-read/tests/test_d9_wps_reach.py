"""MM ruling D9: code/r10_reach.py CHECKS["r10wps"] (check_wps). R10-WPS's heads are TRAINING ONLY (refcv10_wps.py:14-15), so the checks are the built-model ones; each has a RED arm.
Uses the REAL refcv10_wps.attach / stamp of the export (byte-identical to launch commit 36e701ca) on a stand-in decoder with real-shaped samplers."""
import os
import sys

import pytest

import r10_reach as RR

torch = pytest.importorskip("torch")
nn = torch.nn
EXP = os.environ.get("R10_EXPORT", "")
needs_stack = pytest.mark.skipif(not (EXP and os.path.isfile(os.path.join(EXP, "stack", "tanitad", "refs", "refcv10_wps.py"))), reason="export stack not found (R10_EXPORT)")
D = 12


def _wps():
    p = os.path.join(EXP, "stack")
    if p not in sys.path:
        sys.path.insert(0, p)
    from tanitad.refs import refcv10_wps
    return refcv10_wps


class _Cfg:
    def __init__(self, n):
        self.n_points, self.d_model = n, D


class _Sampler(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.cfg = _Cfg(n)
        self.p = nn.Linear(D, D)


class _Layer(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.bev_wp = _Sampler(n)


class _Dec(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(n) for _ in range(2)])


class _Core(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.decoder = _Dec(n)


class _Model(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.core = _Core(n)
        self._perception = nn.Module()
        self._perception.lin = nn.Linear(D, D)


class _Args:
    def __init__(self, on):
        self.r10_wps, self.w_r10_wps, self.seed = on, 1.0, 0
        self.r10_wps_labels, self.r10_wps_labels_md5 = "labels.zip", "0" * 32


def _built(on=True):
    w = _wps()
    m = _Model(w.N_SLOTS)
    cfg = w.attach(m, _Args(on))
    m.eval()
    return m, ({"r10_wps": w.stamp(m, _Args(on))} if cfg.enabled else {}), w


def _sampler_src():
    return open(os.path.join(EXP, "stack", "tanitad", "models", "refc_bev_coupling.py"), encoding="utf-8").read()


TREE = None


def _checks(m, cfg, tree=None, **kw):
    kw.setdefault("sampler_src", _sampler_src())
    kw.setdefault("tanitad_file", os.path.join(EXP, "stack", "tanitad", "__init__.py"))
    return RR.evaluate("r10wps", m, cfg, tree or EXP, **kw)


def _by(cs):
    return {c["name"]: c["ok"] for c in cs}


BATT = "/home/nvidia/r8ns/code/batt_r10_r10wps_36e701cab852"


def _remap(src="recorded override", flags=("--agent-join", "--join3d"), ovf=f"{BATT}/refcv8_eval_remap_devbox.json"):
    return {"remapped": {f: {"thor": "t", "local": "l", "source": src} for f in flags}, "overrides_file": ovf}


def test_wps_has_a_check_registered_and_r10bev_still_refuses():
    assert RR.CHECKS["r10wps"] is RR.check_wps
    cs = RR.evaluate("r10bev", object(), {}, "x")
    assert RR.verdict_of(cs) == "FAIL" and cs[0]["name"] == "no_lever_check_defined"


@needs_stack
def test_wps_GREEN_every_check_passes_on_the_built_model():
    m, cfg, _ = _built()
    cs = _checks(m, cfg)
    assert RR.verdict_of(cs) == "PASS", cs
    assert set(_by(cs)) == {"tree_is_arm_tree", "config_declares", "heads_built", "eval_mode", "tap_gated_on_training"}
    cs = _checks(m, cfg, argv_remap=_remap(), battery_code=BATT)
    assert RR.verdict_of(cs) == "PASS" and _by(cs)["eval_override_used"], cs


@needs_stack
def test_RED_wps_without_the_declaration_or_the_heads():
    m, cfg, _ = _built(False)                        # lever OFF: no heads built, no config.json[r10_wps]
    b = _by(_checks(m, cfg))
    assert not b["config_declares"] and not b["heads_built"] and b["eval_mode"]
    m, cfg, _ = _built()
    assert not _by(_checks(m, {}))["config_declares"]                                    # heads built but the config does not declare them
    assert not _by(_checks(m, {"r10_wps": dict(cfg["r10_wps"], built=False)}))["config_declares"]
    assert not _by(_checks(m, {"r10_wps": {k: v for k, v in cfg["r10_wps"].items() if k != "n_params"}}))["config_declares"]


@needs_stack
def test_RED_wps_heads_must_match_the_configs_counts_and_the_state_dict():
    m, cfg, _ = _built()
    assert _by(_checks(m, cfg))["heads_built"]
    assert not _by(_checks(m, {"r10_wps": dict(cfg["r10_wps"], n_params=cfg["r10_wps"]["n_params"] + 1)}))["heads_built"]
    assert not _by(_checks(m, {"r10_wps": dict(cfg["r10_wps"], n_heads=cfg["r10_wps"]["n_heads"] + 1)}))["heads_built"]
    del m._perception.r10_wps[1]                                                       # a build with one head fewer than the run declared
    assert not _by(_checks(m, cfg))["heads_built"]
    delattr(m._perception, "r10_wps")                                                  # a build with no heads at all
    assert not _by(_checks(m, cfg))["heads_built"]


@needs_stack
def test_RED_wps_training_mode_tree_and_tap_gate_each_turn_exactly_their_check_red():
    m, cfg, _ = _built()
    m.train()
    b = _by(_checks(m, cfg))
    assert not b["eval_mode"] and all(v for k, v in b.items() if k != "eval_mode")
    m.eval()
    b = _by(_checks(m, cfg, tree="C:/some/other/tree"))
    assert not b["tree_is_arm_tree"] and all(v for k, v in b.items() if k != "tree_is_arm_tree")
    src = _sampler_src()
    mut = src.replace("self._wps_tap is not None and self.training", "self._wps_tap is not None")        # a sampler that taps in eval too
    assert mut != src
    b = _by(_checks(m, cfg, sampler_src=mut))
    assert not b["tap_gated_on_training"] and all(v for k, v in b.items() if k != "tap_gated_on_training")
    assert not _by(_checks(m, cfg, sampler_src=""))["tap_gated_on_training"]


@needs_stack
def test_RED_wps_wrong_eval_override_fails():
    m, cfg, _ = _built()
    for bad in (_remap(src="kit default"), _remap(flags=("--agent-join",)), _remap(ovf="/home/nvidia/r8ns/code/batt/refcv8_eval_remap_devbox.json"), None):
        cs = _checks(m, cfg, argv_remap=bad, battery_code=BATT)
        assert RR.verdict_of(cs) == "FAIL" and not _by(cs)["eval_override_used"], bad


@needs_stack
def test_wps_default_sampler_source_comes_from_the_models_own_sampler_module(monkeypatch):
    """With no injected source, check_wps reads the module of the BUILT model's sampler class (`_wps_sampler_src`)."""
    m, cfg, _ = _built()
    kw = dict(tanitad_file=os.path.join(EXP, "stack", "tanitad", "__init__.py"))
    import tanitad.models.refc_bev_coupling  # noqa: F401  (the launch-commit sampler module; _built() put the export stack on sys.path)
    monkeypatch.setattr(_Sampler, "__module__", "tanitad.models.refc_bev_coupling")
    assert _by(RR.check_wps(m, cfg, EXP, **kw))["tap_gated_on_training"]              # GREEN: the real sampler module carries the training gate
    monkeypatch.setattr(_Sampler, "__module__", "json")
    assert not _by(RR.check_wps(m, cfg, EXP, **kw))["tap_gated_on_training"]          # RED: a sampler module without the gate
    for ly in m.core.decoder.layers:
        ly.bev_wp = None
    b = _by(RR.check_wps(m, cfg, EXP, **kw))
    assert b["sampler_source"] is False and b["tap_gated_on_training"] is False          # RED: no sampler on the model -> the source cannot be read, and the check says so
