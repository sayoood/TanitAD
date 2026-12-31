"""R10-RL: the in-run probe's pinned bridge argv ``stack/scripts/probe_bridge.json`` (D-R10RL-THORWIRE-1, MM 2026-12-16).

The sidecar is what the base dump, the row-9 knots, KT-RL and every in-run probe hand ``r10rl_probe.py`` as its bridge argv.  It was
missing from the tree (the kit's fill refuses a probe-code dir without it), so the pilot could not start.  These tests pin:
  * it reads through ``r10rl_inrun_probe.read_sidecar`` and every flag in it is a real ``r10rl_probe.py`` flag;
  * it carries none of the FIXED flags (``build_cmd`` appends them last) and none of the LABEL flags (those come from the trainer argv);
  * it names the full A1 inputs file, the v2ep bank, the SPLIT bridge config, R8_LEGAL, cuda and a go file;
  * the checker goes RED on a deliberately broken sidecar (a fixed flag, a label flag, the stage-0 20,000-token inputs, an unsplit config).
"""
from __future__ import annotations

import json
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

FIXED = ("--ckpt", "--out", "--tokens-file", "--mode", "--chains", "--full-fan", "--parity-n")
LABEL = ("--label-backend", "--label-workers", "--label-timeout", "--label-python", "--pdm-code-dir", "--metric-cache")
REQUIRED = ("--bridge-code", "--config", "--inputs", "--bank1", "--bank1-kind", "--v2ep-manifest", "--v2ep-rigs", "--logs-root", "--road-plane",
            "--arm", "--device", "--go-file")


def probe_flags() -> set:
    with open(os.path.join(SCRIPTS, "r10rl_probe.py"), encoding="utf-8") as f:
        src = f.read()
    return set(re.findall(r'add_argument\("(--[a-z0-9-]+)"', src))


def val(argv, flag):
    v = None
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            v = argv[i + 1]
    return v


def problems(argv: list) -> list:
    out = []
    known = probe_flags()
    flags = [a for a in argv if a.startswith("--")]
    out += [f"unknown flag {f}" for f in flags if f not in known]
    out += [f"fixed flag {f} in the sidecar" for f in flags if f in FIXED]
    out += [f"label flag {f} in the sidecar" for f in flags if f in LABEL]
    out += [f"missing {f}" for f in REQUIRED if f not in flags]
    out += [f"{f} named twice" for f in set(flags) if flags.count(f) > 1]
    if not str(val(argv, "--inputs") or "").endswith("a1_inputs.json.gz"):
        out.append("--inputs is not the FULL A1 inputs file (the stage-0 pool file misses the probe and most row-9 tokens)")
    if val(argv, "--bank1-kind") != "v2ep":
        out.append("--bank1-kind is not v2ep")
    if "split" not in os.path.basename(str(val(argv, "--config") or "")):
        out.append("--config is not the SPLIT bridge config (the trainer's EMA checkpoint is split)")
    if val(argv, "--arm") != "R8_LEGAL":
        out.append("--arm is not R8_LEGAL")
    if val(argv, "--device") != "cuda":
        out.append("--device is not cuda")
    if any(not str(v).startswith("/home/nvidia/") for f, v in zip(argv, argv[1:]) if f in REQUIRED and f not in ("--bank1-kind", "--arm", "--device")):
        out.append("a path is not a Thor path")
    return out


def test_sidecar_reads_through_the_probe_reader():
    import r10rl_inrun_probe as IP
    side = IP.read_sidecar(SCRIPTS)
    assert isinstance(side["argv"], list) and side["argv"]
    assert len(side["sha256"]) == 64


def test_sidecar_is_clean():
    import r10rl_inrun_probe as IP
    assert problems(IP.read_sidecar(SCRIPTS)["argv"]) == []


def test_fixed_flags_still_win():
    import r10rl_inrun_probe as IP
    argv = IP.read_sidecar(SCRIPTS)["argv"]
    cmd = IP.build_cmd("python", SCRIPTS, ["--label-backend", "pdm"], argv, "/ck.pt", "/out", "/tok.json")
    assert cmd[-9:] == ["--ckpt", "/ck.pt", "--out", "/out", "--tokens-file", "/tok.json", "--mode", "sample", "--chains", "off", "--full-fan"][-9:]
    assert val(cmd, "--ckpt") == "/ck.pt" and val(cmd, "--mode") == "sample" and val(cmd, "--chains") == "off"


def test_fill_accepts_stack_scripts_as_the_probe_code_dir():
    for need in ("r10rl_probe.py", "probe_bridge.json"):
        assert os.path.isfile(os.path.join(SCRIPTS, need))


@pytest.mark.parametrize("mutation", ["fixed", "label", "stage0_inputs", "unsplit_config", "unknown"])
def test_checker_goes_red_on_a_broken_sidecar(mutation):
    with open(os.path.join(SCRIPTS, "probe_bridge.json"), encoding="utf-8") as f:
        argv = list(json.load(f)["argv"])
    if mutation == "fixed":
        argv += ["--ckpt", "/home/nvidia/x.pt"]
    elif mutation == "label":
        argv += ["--metric-cache", "/home/nvidia/mc"]
    elif mutation == "stage0_inputs":
        argv[argv.index("--inputs") + 1] = "/home/nvidia/r8ns/nt/r10rl_in/pool/pool_inputs_20000.json.gz"
    elif mutation == "unsplit_config":
        argv[argv.index("--config") + 1] = "/home/nvidia/r8ns/ckpt/config.json"
    elif mutation == "unknown":
        argv += ["--no-such-flag", "1"]
    assert problems(argv), mutation
