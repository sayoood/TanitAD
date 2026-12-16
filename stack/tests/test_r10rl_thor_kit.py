"""R10-RL B5, the Thor kit (stack/scripts/r10rl_{prelaunch.sh,fill,ktrl,zero_smoke}.py; runbook in FlyWheels/.../2026-12-13-r10rl-design/thor_kit/): the fill tool, the KT-RL comparison, the zero-lr smoke's literal derivation and the prelaunch dry run.  RUN AS A WHOLE FILE.

CPU only (the tiny refcv8-type rig, synthetic files, synthetic histories / checkpoints).  Nothing here touches Thor.

* fill      : 20 markers pinned; pre / smoke / final stages; hashes COMPUTED; refusals (missing, empty, unknown marker, marker off its flag, wrong row-9 file, FAIL / zero K12 record, differing
              existing output, still-open pins); the smoke argv changes only the markers + --lr / --steps / --out;
* KT-RL     : deviation / comparison logic, token selection, the tiny-rig dry run (PASS, all three arms RED), a 1e-7 deviation in the bridge path turns it FAIL;
* smoke     : K1 / K2 derivation by the LITERALS rule, rounding up, the floor, the refusal classes, `check` on a synthetic checkpoint, the pilot argv refused, constants pinned to the module;
* prelaunch : `--dry-run all` prints the steps in order, takes no lock; a live stage refuses without a go file; the gate refuses without its own go file; the .sh is LF;
* MUTATIONS (a COPY of a module's source with one statement changed, loaded in-process; the same check must go RED, the control GREEN): the computed hash replaced, the K2 floor removed, the
  bit-identity bar loosened.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

STACK = Path(__file__).resolve().parents[1]
KIT = STACK / "scripts"          # MM 2026-12-16: the kit ships in the launch tree (the design folder is not in it)
GIT_ARGV = STACK / "ops" / "runs.d" / "nt-r10rl-s0.argv.json"
for _p in (str(STACK), str(STACK / "scripts"), str(STACK / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load(name, src_text=None):
    path = KIT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"kit_{name}_{abs(hash(src_text)) if src_text else 'orig'}", path)
    mod = importlib.util.module_from_spec(spec)
    if src_text is None:
        spec.loader.exec_module(mod)
    else:
        exec(compile(src_text, str(path), "exec"), mod.__dict__)
    return mod


def mutant(name, old, new):
    src = (KIT / f"{name}.py").read_text(encoding="utf-8")
    assert src.count(old) == 1, (name, old, src.count(old))
    return _load(name, src.replace(old, new))


FILL = _load("r10rl_fill")
KTRL = _load("r10rl_ktrl")
SMK = _load("r10rl_zero_smoke")


# ----------------------------------------------------------------------------------------------------------------------- synthetic world for the fill tool
def sha(b: bytes, algo="sha256") -> str:
    return hashlib.new(algo, b).hexdigest()


class World:
    """A synthetic Thor: every input file / dir, and a COPY of the git argv whose row-9 literal is the synthetic row-9 file's sha256 (the real list cannot be forged)."""

    def __init__(self, tmp: Path):
        self.t = tmp
        self.files = {}
        for n, body in (("r10_rl_init", b"init-weights"), ("r10_rl_pool", b'{"tokens": []}'), ("r10_rl_hold", b"logA\nlogB\n"), ("r10_rl_human", b"human"), ("r10_rl_row9", b"row9 list"),
                        ("r10_rl_row9_knots", b"knots"), ("r10_rl_probe_tokens", b"probe tokens"), ("r10_rl_probe_base", b"base dump")):
            p = tmp / f"{n}.bin"
            p.write_bytes(body)
            self.files[n] = str(p).replace("\\", "/")
        pc = tmp / "probe_code"
        pc.mkdir()
        (pc / "r10rl_probe.py").write_text("# probe\n")
        (pc / "probe_bridge.json").write_text('{"argv": []}')
        for n in ("metric_cache", "pdm_code"):
            (tmp / n).mkdir()
        self.files["r10_rl_probe_code"] = str(pc).replace("\\", "/")
        self.files["r10_metric_cache"] = str(tmp / "metric_cache").replace("\\", "/")
        self.files["r10_pdm_code_dir"] = str(tmp / "pdm_code").replace("\\", "/")
        doc = json.loads(GIT_ARGV.read_text(encoding="utf-8"))
        self.row9_sha = sha(b"row9 list")
        old = doc["argv"][doc["argv"].index("--r10-rl-row9-sha256") + 1]
        doc["argv"][doc["argv"].index("--r10-rl-row9-sha256") + 1] = self.row9_sha
        for e in doc["edits"]:
            if e.get("flag") == "--r10-rl-row9-sha256":
                e["now"] = [self.row9_sha]
        assert old != self.row9_sha
        self.doc = doc
        self.git = tmp / "git.argv.json"
        self.git.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")

    def inputs(self, drop=()):
        return {k: v for k, v in self.files.items() if k not in drop}


@pytest.fixture()
def world(tmp_path):
    return World(tmp_path)


def run_fill(w, stage, inputs=None, **kw):
    return FILL.fill(copy.deepcopy(w.doc), stage, w.inputs() if inputs is None else inputs, kw.get("k12"), kw.get("smoke_out"))


K12_OK = {"halt_k1": "12.5", "halt_k2": "0.06", "sha256": "0" * 64}


def refused(fn, *a, **k):
    with pytest.raises(SystemExit) as e:
        fn(*a, **k)
    assert e.value.code == 3
    return e.value


# ----------------------------------------------------------------------------------------------------------------------- 1. the fill tool
def test_the_20_markers_are_exactly_the_argvs():
    argv = json.loads(GIT_ARGV.read_text(encoding="utf-8"))["argv"]
    found = {m.group(1) for t in argv for m in [re.match(r"^@@FILL:([A-Za-z0-9_]+)@@$", t)] if m}
    assert found == set(FILL.MARKER_FLAG) and len(found) == 20
    for n, flag in FILL.MARKER_FLAG.items():
        assert argv[argv.index(f"@@FILL:{n}@@") - 1] == flag


def test_pre_stage_verifies_hashes_and_leaves_exactly_the_open_markers(world):
    new, rec = run_fill(world, "pre", world.inputs(drop=("r10_rl_probe_base",)))
    assert new is None
    assert rec["open"] == ["halt_k1", "halt_k2", "r10_rl_probe_base", "r10_rl_probe_base_hash"]
    assert rec["inputs"]["r10_rl_init"]["algo"] == "md5" and rec["inputs"]["r10_rl_init"]["hash"] == sha(b"init-weights", "md5")
    assert rec["inputs"]["r10_rl_pool"]["hash"] == sha(b'{"tokens": []}')
    assert rec["inputs"]["r10_rl_probe_code"]["kind"] == "dir"


def test_smoke_stage_fills_everything_and_changes_nothing_else(world):
    out_dir = "/home/nvidia/smoke/nt-r10rl-s0"
    new, rec = run_fill(world, "smoke", smoke_out=out_dir)
    a0, a1 = world.doc["argv"], new["argv"]
    assert not any("@@FILL" in t for t in a1) and len(a0) == len(a1)
    diff = {a0[i]: a1[i] for i in range(len(a0)) if a0[i] != a1[i]}
    assert a1[a1.index("--lr") + 1] == "0.0" and a1[a1.index("--steps") + 1] == "40" and a1[a1.index("--out") + 1] == out_dir
    assert a1[a1.index("--halt-k1") + 1] == FILL.SMOKE_DISARM == a1[a1.index("--halt-k2") + 1]
    assert a1[a1.index("--r10-rl-init-md5") + 1] == sha(b"init-weights", "md5")
    assert a1[a1.index("--r10-rl-pool-sha256") + 1] == sha(b'{"tokens": []}')
    assert a1[a1.index("--r10-rl-row9-sha256") + 1] == world.row9_sha                  # untouched literal
    assert a1[a1.index("--r10-rl-probe-base-sha256") + 1] == sha(b"base dump")
    changed_flags = {a0[i - 1] for i in range(len(a0)) if a0[i] != a1[i]}
    assert {"--lr", "--steps", "--out"} <= changed_flags
    assert all(a0[i].startswith("@@FILL") or a0[i - 1] in ("--lr", "--steps", "--out") for i in range(len(a0)) if a0[i] != a1[i]), diff
    assert not [t for e in new["edits"] for t in e.get("now", []) if "@@FILL" in t]
    assert rec["filled_argv_sha256"] == FILL.argv_sha(a1)


def test_final_stage_takes_the_halt_literals_from_the_k12_record_only(world):
    new, rec = run_fill(world, "final", k12=K12_OK)
    a = new["argv"]
    assert a[a.index("--halt-k1") + 1] == "12.5" and a[a.index("--halt-k2") + 1] == "0.06"
    assert a[a.index("--lr") + 1] == "5e-5" and a[a.index("--steps") + 1] == "1422"                  # the pilot's literals survive
    refused(run_fill, world, "final")                                                              # no K12 record
    refused(run_fill, world, "smoke")                                                              # no --smoke-out


@pytest.mark.parametrize("what", ["missing", "empty", "relative", "dir_as_file", "file_as_dir", "no_probe_script", "wrong_row9"])
def test_the_fill_refuses_a_bad_input(world, what, tmp_path):
    inp = world.inputs()
    if what == "missing":
        inp["r10_rl_pool"] = str(tmp_path / "nope").replace("\\", "/")
    elif what == "empty":
        Path(inp["r10_rl_hold"]).write_bytes(b"")
    elif what == "relative":
        inp["r10_rl_hold"] = "hold.txt"
    elif what == "dir_as_file":
        inp["r10_rl_human"] = inp["r10_metric_cache"]
    elif what == "file_as_dir":
        inp["r10_metric_cache"] = inp["r10_rl_human"]
    elif what == "no_probe_script":
        (Path(inp["r10_rl_probe_code"]) / "r10rl_probe.py").unlink()
    elif what == "wrong_row9":
        Path(inp["r10_rl_row9"]).write_bytes(b"another list")
    refused(run_fill, world, "smoke", inp, smoke_out="/x/y")


def test_an_unnamed_input_leaves_a_marker_open_and_is_refused(world):
    refused(run_fill, world, "smoke", world.inputs(drop=("r10_rl_human",)), smoke_out="/x/y")
    refused(run_fill, world, "pre", world.inputs(drop=("r10_rl_human", "r10_rl_probe_base")))


def test_an_unknown_or_misplaced_marker_is_refused(world):
    d = copy.deepcopy(world.doc)
    d["argv"] += ["--extra", "@@FILL:brand_new@@"]
    refused(FILL.fill, d, "smoke", world.inputs(), None, "/x/y")
    d = copy.deepcopy(world.doc)
    i = d["argv"].index("@@FILL:r10_rl_pool@@")
    d["argv"][i - 1] = "--r10-rl-hold"                                                              # the marker no longer follows its own flag
    refused(FILL.fill, d, "smoke", world.inputs(), None, "/x/y")
    d = copy.deepcopy(world.doc)
    d["argv"] = [t for t in d["argv"] if t not in ("--r10-rl", "--r10-rl-split")]
    refused(FILL.fill, d, "smoke", world.inputs(), None, "/x/y")


def test_k12_record_rules(tmp_path):
    def rec(**kw):
        d = {"schema": FILL.K12_SCHEMA, "status": "OK", "halt_k1_literal": "12.5", "halt_k2_literal": "0.06"}
        d.update(kw)
        p = tmp_path / f"k12_{len(list(tmp_path.iterdir()))}.json"
        p.write_text(json.dumps(d))
        return str(p)
    assert FILL.read_k12(rec())["halt_k1"] == "12.5"
    for bad in (dict(status="FAIL", why="zero"), dict(halt_k1_literal="0.0"), dict(halt_k2_literal="nan"), dict(halt_k1_literal="-3.0"), dict(halt_k1_literal="12.50"),
                dict(halt_k1_literal=None), dict(schema="other")):
        refused(FILL.read_k12, rec(**bad))


def test_a_bound_file_is_never_rewritten(world, tmp_path):
    out, recp = tmp_path / "o.json", tmp_path / "r.json"
    args = ["--stage", "smoke", "--git-argv", str(world.git), "--record", str(recp), "--out", str(out), "--smoke-out", "/x/y"]
    for k, v in world.inputs().items():
        args += ["--input", f"{k}={v}"]
    assert FILL.main(args) == 0
    b0 = out.read_bytes()
    assert FILL.main(args) == 0 and out.read_bytes() == b0                                         # the same fill again is accepted, byte for byte
    Path(world.files["r10_rl_pool"]).write_bytes(b"changed pool")
    refused(FILL.main, args)                                                                       # a changed input must not silently rewrite a bound file


LG_TEXT = """_R10RL_HALT: tuple = ({h})              # R10RL-K12
_R10RL_KTRL_SHA256: str | None = {k}          # R10RL-KTRL
"""


def test_final_pins_must_equal_the_records(tmp_path):
    ktrl = tmp_path / "ktrl.json"
    ktrl.write_text(json.dumps({"schema": "r10rl-ktrl/1", "verdict": "PASS"}))
    ks = FILL.file_hash(str(ktrl), "sha256")
    lg = tmp_path / "lg.py"

    def put(h, k):
        lg.write_text(LG_TEXT.format(h=h, k=k), encoding="utf-8")
    put("None, None", "None")
    refused(FILL.check_pins, str(lg), K12_OK, str(ktrl))                                           # K12 open
    put("'12.5', '0.06'", "None")
    refused(FILL.check_pins, str(lg), K12_OK, str(ktrl))                                           # KTRL open
    put("'12.5', '0.07'", repr(ks))
    refused(FILL.check_pins, str(lg), K12_OK, str(ktrl))                                           # K12 differs
    put("12.5, 0.06", repr("a" * 64))
    refused(FILL.check_pins, str(lg), K12_OK, str(ktrl))                                           # KTRL differs
    put("12.5, 0.06", repr(ks))
    assert FILL.check_pins(str(lg), K12_OK, str(ktrl))["ktrl_sha256"] == ks                        # floats and strings both read as text
    ktrl.write_text(json.dumps({"schema": "r10rl-ktrl/1", "verdict": "FAIL"}))
    put("12.5, 0.06", repr(FILL.file_hash(str(ktrl), "sha256")))
    refused(FILL.check_pins, str(lg), K12_OK, str(ktrl))                                           # a FAIL record never closes the pin


def test_the_shipped_gate_still_has_the_pins_open():
    """The kit must refuse today: launch_gate's pins are open (the Master Mind writes them after the smoke and KT-RL)."""
    refused(FILL.check_pins, str(STACK / "scripts" / "launch_gate.py"), K12_OK, str(STACK / "ops" / "runs.d" / "nt-r10rl-s0.argv.json"))


# ----------------------------------------------------------------------------------------------------------------------- 2. KT-RL
def test_dev_semantics():
    import numpy as np
    a = np.array([1.0, np.nan, 3.0], np.float32)
    assert KTRL.dev(a, a.copy()) == 0.0
    assert KTRL.dev(a, np.array([1.0, np.nan, 3.0 + 1e-6], np.float32)) > 0.0
    assert KTRL.dev(a, a[:2]) == float("inf")
    assert KTRL.dev(np.array([1, 2]), np.array([1, 3])) == 1.0
    assert KTRL.dev(5, 5) == 0.0 and KTRL.dev(5, 6) == float("inf")
    assert KTRL.compare({"a": a}, {"b": a})["a"] == float("inf")


def test_select_tokens_is_a_pure_function_of_the_pool():
    pool = [f"t{i:04d}" for i in range(500)]
    a = KTRL.select_tokens(pool)
    assert a == KTRL.select_tokens(list(reversed(pool))) and len(a) == 64 == len(set(a)) and a == sorted(a)
    want = sorted(sorted(pool, key=lambda t: hashlib.sha256(t.encode()).hexdigest())[:64])
    assert a == want
    with pytest.raises(SystemExit):
        KTRL.select_tokens(pool[:10])


def test_judge_pair_flags_any_deviation_and_pick():
    import numpy as np
    r = {"in::nav_cmd": np.array(1), "bank": np.zeros((3, 2), np.float32), "pick": 2}
    assert KTRL.judge_pair([r], [copy.deepcopy(r)])["exact"]
    r2 = copy.deepcopy(r)
    r2["bank"][0, 0] = 1e-7
    j = KTRL.judge_pair([r], [r2])
    assert not j["exact"] and j["bad_keys"] == ["bank"]
    r3 = copy.deepcopy(r)
    r3["in::nav_cmd"] = np.array(2)
    assert KTRL.judge_pair([r], [r3], only_inputs=True)["bad_keys"] == ["in::nav_cmd"]
    assert KTRL.judge_pair([r], [r2], only_inputs=True)["exact"]                                  # outputs are not inputs


@pytest.fixture(scope="module")
def tiny():
    return KTRL.tiny_world()


def run_world(w, bridge=None):
    return KTRL.run_all(w["model"], w["fwd"], w["make_batch"], bridge or w["bridge"], w["tokens"], w["capture"], seed_of=w["seed_of"], n_required=w["n"], big_batch=w["n"], arm_n=w["n"])


def test_ktrl_on_the_tiny_rig_passes_and_all_three_arms_go_red(tiny):
    rec = run_world(tiny)
    assert rec["verdict"] == "PASS", json.dumps(rec["main"], default=str)[:600]
    assert rec["main"]["b1"]["exact"] and rec["batch16"]["inputs"]["exact"] and rec["batch16"]["outputs_recorded"]["barred"] is False
    assert rec["arms_red"] == {"no_legal": True, "train_mode": True, "nav_swap": True}
    assert "in::nav_cmd" in rec["arms"]["nav_swap"]["b1"]["bad_keys"]                          # the nav arm is caught on the INPUT it changed
    assert "in::frames" in rec["main"]["b1"]["max_dev"] and "bank" in rec["main"]["b1"]["max_dev"]
    assert rec["arms"]["train_mode"]["raised"] and rec["arms"]["no_legal"]["provenance"]["legal_stamp"] is False
    assert tiny["model"]._r8_legal_row is True and not tiny["model"].training                    # every arm restored the model


def test_ktrl_wrong_n_is_a_fail(tiny):
    rec = KTRL.run_all(tiny["model"], tiny["fwd"], tiny["make_batch"], tiny["bridge"], tiny["tokens"], tiny["capture"], seed_of=tiny["seed_of"], n_required=64, big_batch=tiny["n"], arm_n=2)
    assert rec["verdict"] == "FAIL" and rec["problems"]


class Perturbed:
    """A bridge whose fan is off by 1e-7 in one coordinate: bit-identity must catch what a loose tolerance would let through."""

    def __init__(self, inner):
        self.inner, self.model = inner, inner.model

    def forward(self, tok):
        out, rec = self.inner.forward(tok)
        rec.bank = rec.bank.clone()
        rec.bank.view(-1)[0] += 1e-7
        return out, rec


def test_ktrl_a_1e7_deviation_in_the_bridge_path_is_a_fail(tiny):
    rec = run_world(tiny, Perturbed(tiny["bridge"]))
    assert rec["verdict"] == "FAIL" and rec["main"]["b1"]["bad_keys"] == ["bank"]


def test_ktrl_record_is_deterministic_and_never_rewritten(tiny, tmp_path):
    a, b = run_world(tiny), run_world(tiny)
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
    out = tmp_path / "v.json"
    s1 = KTRL.write_record(a, str(out))
    assert KTRL.write_record(b, str(out)) == s1
    a2 = copy.deepcopy(a)
    a2["verdict"] = "FAIL"
    with pytest.raises(SystemExit):
        KTRL.write_record(a2, str(out))


# ----------------------------------------------------------------------------------------------------------------------- 3. the zero-lr smoke
def hist(n=40, gn=1.0, k2=0.0, pd=0.0):
    h = [{"grad_norm": gn + 0.01 * i, "x0_out_of_box_frac_final_a_lon": k2, "param_delta_norm": pd} for i in range(n)]
    return h


def test_the_literals_follow_the_literals_rule():
    r = SMK.derive(hist(gn=1.0, k2=0.0))
    assert r["status"] == "OK"
    gmax = 1.0 + 0.01 * 39
    assert float(r["halt_k1_literal"]) >= 3 * gmax and float(r["halt_k1_literal"]) < 3 * gmax * (1 + 1e-8)
    assert r["halt_k2_literal"] == "0.02"                                                        # 3 x 0 would switch K2 off: the floor
    h = hist(k2=0.05)
    assert float(SMK.derive(h)["halt_k2_literal"]) == pytest.approx(0.15, rel=1e-8) and float(SMK.derive(h)["halt_k2_literal"]) >= 0.15
    h = hist(k2=0.001)
    assert SMK.derive(h)["halt_k2_literal"] == "0.02"                                            # 3 x 0.001 is below the floor
    for lit in (r["halt_k1_literal"], r["halt_k2_literal"]):
        assert str(float(lit)) == lit                                                            # the argv text round-trips: the gate compares text


@pytest.mark.parametrize("why", ["n39", "n41", "zero_grad", "nan_grad", "moved", "k2_nan", "k2_neg", "missing_key"])
def test_the_smoke_refuses_a_bad_history(why):
    h = hist()
    if why == "n39":
        h = h[:39]
    elif why == "n41":
        h = hist(41)
    elif why == "zero_grad":
        h[7]["grad_norm"] = 0.0
    elif why == "nan_grad":
        h[7]["grad_norm"] = float("nan")
    elif why == "moved":
        h[39]["param_delta_norm"] = 1e-12
    elif why == "k2_nan":
        h[3]["x0_out_of_box_frac_final_a_lon"] = float("nan")
    elif why == "k2_neg":
        h[3]["x0_out_of_box_frac_final_a_lon"] = -0.1
    elif why == "missing_key":
        del h[0]["grad_norm"]
    r = SMK.derive(h)
    assert r["status"] == "FAIL" and r["why"] and "halt_k1_literal" not in r


def test_round_up_never_rounds_down():
    for x in (0.1 * 3, 12.3456789012345, 1e-7 * 3, 1234.5678901234, 3.0):
        lit = SMK.round_up_literal(x)
        assert float(lit) >= x and float(lit) <= x * (1 + 2e-8) and str(float(lit)) == lit


def test_constants_are_pinned_to_the_trainer_and_the_fill_tool():
    from tanitad.rl import ddv2_refcv10 as V
    assert SMK.K2_FLOOR == V.K2_FLOOR and SMK.FACTOR == V.K3_FACTOR == 3.0 and SMK.N_UPDATES == V.K3_ARM_UPDATE == 40
    assert SMK.SMOKE_DISARM == FILL.SMOKE_DISARM and FILL.SMOKE_UPDATES == str(SMK.N_UPDATES) and FILL.SMOKE_LR == "0.0"
    assert SMK.K12_SCHEMA if hasattr(SMK, "K12_SCHEMA") else SMK.SCHEMA == FILL.K12_SCHEMA


def _ckpt(tmp, *, moved=False, halt=None, update=40, gn=1.0, drop_init_overlap=False):
    import torch
    g = torch.Generator().manual_seed(0)
    init = {"model": {"gen.a": torch.randn(4, generator=g), "gen.b": torch.randn(2, 3, generator=g)}}
    model = {k: v.clone() for k, v in init["model"].items()}
    model["rank.a"] = torch.zeros(4)
    if moved:
        model["gen.a"][0] += 1e-6
    st = {"model": model, "update": update, "history": hist(gn=gn)}
    d = Path(tmp)
    d.mkdir(parents=True, exist_ok=True)
    torch.save(st, d / "ckpt.pt")
    torch.save(init, d / "init.pt")
    if halt:
        (d / "HALT.json").write_text(json.dumps(halt))
    return str(d), str(d / "init.pt")


def test_check_ok_with_the_expected_k3_unarmed_halt(tmp_path):
    run, init = _ckpt(tmp_path / "ok", halt={"halted": True, "rule": "K3-UNARMED", "update": 40, "also": []})
    r = SMK.check(run, init)
    assert r["status"] == "OK" and r["gen_identity"]["exact"] and r["gen_identity"]["n_compared"] == 2 and r["halt_file"]["rules"] == ["K3-UNARMED"]
    run, init = _ckpt(tmp_path / "none")
    assert SMK.check(run, init)["status"] == "OK"


@pytest.mark.parametrize("case", ["moved", "k1_halt", "late_halt", "wrong_update", "no_ckpt"])
def test_check_fails_closed(tmp_path, case):
    kw = {"moved": dict(moved=True), "k1_halt": dict(halt={"rule": "K1", "update": 40, "also": []}), "late_halt": dict(halt={"rule": "K3-UNARMED", "update": 39, "also": []}),
          "wrong_update": dict(update=39), "no_ckpt": {}}[case]
    run, init = _ckpt(tmp_path / case, **kw)
    if case == "no_ckpt":
        (Path(run) / "ckpt.pt").unlink()
    r = SMK.check(run, init)
    assert r["status"] == "FAIL" and "halt_k1_literal" not in r


def test_the_pilot_argv_is_refused_by_the_smoke(world):
    smoke, _ = run_fill(world, "smoke", smoke_out="/x/y")
    assert SMK.smoke_argv_problems(smoke["argv"]) == []
    pilot, _ = run_fill(world, "final", k12=K12_OK)
    probs = SMK.smoke_argv_problems(pilot["argv"])
    assert any("--lr" in p for p in probs) and any("--steps" in p for p in probs) and any("--halt-k1" in p for p in probs)
    assert SMK.smoke_argv_problems(world.doc["argv"])                                            # markers left


def test_smoke_to_fill_pipeline_ends_in_the_argv(world, tmp_path):
    rec = SMK.derive(hist(gn=2.0, k2=0.0))
    p = tmp_path / "k12.json"
    p.write_text(json.dumps(rec, sort_keys=True))
    k = FILL.read_k12(str(p))
    new, _ = run_fill(world, "final", k12=k)
    a = new["argv"]
    assert a[a.index("--halt-k1") + 1] == rec["halt_k1_literal"] and a[a.index("--halt-k2") + 1] == rec["halt_k2_literal"] == "0.02"


# ----------------------------------------------------------------------------------------------------------------------- 4. the prelaunch
def _bash():
    for p in ("C:/Program Files/Git/bin/bash.exe", "C:/Program Files/Git/usr/bin/bash.exe"):
        if Path(p).is_file():
            return p
    return shutil.which("bash") if sys.platform != "win32" else None


def sh(*args, env_extra=None):
    b = _bash()
    if b is None:
        pytest.skip("no Git bash on this host")
    import os
    env = dict(os.environ)
    env.update(env_extra or {})
    return subprocess.run([b, str(KIT / "r10rl_prelaunch.sh"), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=env)


COMMIT = "a" * 40


def test_the_script_is_lf_and_the_python_files_have_no_cr():
    for n in ("r10rl_prelaunch.sh", "r10rl_fill.py", "r10rl_ktrl.py", "r10rl_zero_smoke.py", "r10rl_row9_knots.py"):
        assert b"\r" not in (KIT / n).read_bytes(), n


def test_dry_run_prints_the_steps_in_the_pi_order_and_takes_no_lock():
    r = sh("--dry-run", "all", "--code", "/c/code", "--commit", COMMIT, "--work", "/tmp/w", "--config", "/c/cfg.json", env_extra={"R10RL_IN_INIT": "/c/init.pt", "R10RL_IN_POOL": "/c/pool.json",
                                                                                                                             "R10RL_IN_PROBE_CODE": "/c/pc", "R10RL_IN_PROBE_TOKENS": "/c/pt.json"})
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    order = [out.index(x) for x in ("r10rl_fill.py --stage pre", "r10rl_inrun_probe.py base-dump", "r10rl_row9_knots.py run", "r10rl_fill.py --stage smoke", "r10rl_ktrl.py select", "r10rl_ktrl.py run",
                                    "r10rl_zero_smoke.py run")]
    assert order == sorted(order), out
    assert "--row9-list" in out and "--out-knots" in out and "row9/row9_knots.json" in out                      # the knots stage reads the list and writes the file the later fills take
    assert out.count("r10_rl_row9_knots=") == 1 and out.index("r10_rl_row9_knots=") > out.index("r10rl_row9_knots.py run")      # fillsmoke takes the PRODUCED file, after its stage
    assert "flock" not in out and "waiting for the Thor GPU lock" not in out and "ZZR10RLPRELAUNCH-all-DONEZZ" in out
    assert "launch_gate.py run" not in out and "sup_refcv7" not in out                         # the gate is its own stage, the fire is not in the kit


def test_dry_run_row9knots_alone_and_the_final_fill_takes_the_produced_knots():
    r = sh("--dry-run", "row9knots", "--code", "/c/code", "--commit", COMMIT, "--work", "/tmp/w", "--config", "/c/cfg.json", env_extra={"R10RL_IN_INIT": "/c/init.pt", "R10RL_IN_ROW9": "/c/row9.json",
                                                                                                                                  "R10RL_IN_PROBE_CODE": "/c/pc"})
    assert r.returncode == 0 and "r10rl_row9_knots.py run" in r.stdout and "--row9-list /c/row9.json" in r.stdout and f"--commit {COMMIT}" in r.stdout, r.stdout
    assert "--label-backend pdm" in r.stdout and "ZZR10RLPRELAUNCH-row9knots-DONEZZ" in r.stdout and "flock" not in r.stdout
    r = sh("--dry-run", "fillfinal", "--code", "/c/code", "--commit", COMMIT, "--work", "/tmp/w")
    assert r.returncode == 0 and "r10_rl_row9_knots=/tmp/w/row9/row9_knots.json" in r.stdout


def test_pre_stage_leaves_the_row9_knots_open_and_the_other_stages_need_them(world):
    new, rec = run_fill(world, "pre", world.inputs(drop=("r10_rl_probe_base", "r10_rl_row9_knots")))
    assert new is None and rec["open"] == ["halt_k1", "halt_k2", "r10_rl_probe_base", "r10_rl_probe_base_hash", "r10_rl_row9_knots", "r10_rl_row9_knots_hash"]
    refused(run_fill, world, "smoke", world.inputs(drop=("r10_rl_row9_knots",)), smoke_out="/x/y")                   # the argv to run needs the knots
    refused(run_fill, world, "final", world.inputs(drop=("r10_rl_row9_knots",)), k12=K12_OK)


def test_dry_run_gate_and_fillfinal_print_their_commands():
    r = sh("--dry-run", "gate", "--code", "/c/code", "--commit", COMMIT, "--work", "/tmp/w")
    assert r.returncode == 0 and "--profile r10rl" in r.stdout and "launch_gate.py run" in r.stdout and "sup_refcv7" not in r.stdout and "nohup" not in r.stdout
    r = sh("--dry-run", "fillfinal", "--code", "/c/code", "--commit", COMMIT, "--work", "/tmp/w")
    assert r.returncode == 0 and "--stage final" in r.stdout and "--launch-gate" in r.stdout and "--k12-record" in r.stdout


def test_a_live_stage_refuses_without_a_go_file_and_the_gate_without_its_own(tmp_path):
    for stage in ("fill", "basedump", "row9knots", "ktrl", "smoke", "fillfinal"):
        r = sh(stage, "--code", str(tmp_path).replace("\\", "/"), "--commit", COMMIT, "--work", str(tmp_path / "w").replace("\\", "/"))
        assert r.returncode == 10 and "REFUSED: no --go-file" in r.stdout, (stage, r.stdout)
        assert not (tmp_path / "w").exists()
    go = tmp_path / "go.txt"
    go.write_text("go\n")
    r = sh("gate", "--code", str(tmp_path).replace("\\", "/"), "--commit", COMMIT, "--work", str(tmp_path / "w").replace("\\", "/"), "--go-file", str(go).replace("\\", "/"))
    assert r.returncode == 10 and "--gate-go-file" in r.stdout
    r = sh("fill", "--code", "/c/code", "--commit", "xyz")
    assert r.returncode == 10 and "40 lowercase hex" in r.stdout
    r = sh("bogus", "--code", "/c/code", "--commit", COMMIT)
    assert r.returncode == 2


# ----------------------------------------------------------------------------------------------------------------------- 5. MUTATIONS
def test_mutation_the_hash_is_computed_not_assumed(world):
    """The fill's recorded hash must be the file's own.  Control GREEN; a copy that reverses the digest goes RED."""
    def check(mod):
        try:
            _n, rec = mod.fill(copy.deepcopy(world.doc), "pre", world.inputs(drop=("r10_rl_probe_base",)), None, None)
        except SystemExit:                                                                        # the mutant's wrong row-9 hash is refused: also RED for this check
            return False
        return rec["inputs"]["r10_rl_pool"]["hash"] == sha(b'{"tokens": []}')
    assert check(FILL) is True
    bad = mutant("r10rl_fill", '"hash": file_hash(path, algo)', '"hash": file_hash(path, algo)[::-1]')
    assert check(bad) is False


def test_mutation_the_k2_floor_keeps_k2_from_switching_off():
    assert SMK.derive(hist(k2=0.0))["halt_k2_literal"] == "0.02"
    bad = mutant("r10rl_zero_smoke", "= round_up_literal(max(FACTOR * kmax, K2_FLOOR))", "= round_up_literal(FACTOR * kmax)")
    with pytest.raises(AssertionError):                                                           # the derivation's own self-check (literal >= the rule) fires; the check above can no longer pass
        bad.derive(hist(k2=0.0))
    assert FILL.literal_k12("0.02") == "0.02"
    with pytest.raises(SystemExit):
        FILL.literal_k12("0.0")                                                                   # and a literal at 0 is refused downstream in any case


def test_mutation_bit_identity_cannot_be_loosened(tiny):
    """A 1e-7 fan deviation is a FAIL; a copy whose `exact` flag accepts deviations below 1.0 passes it (RED for this check)."""
    assert run_world(tiny, Perturbed(tiny["bridge"]))["verdict"] == "FAIL"
    bad = mutant("r10rl_ktrl", 'exact": all(v == 0.0 for v in mx.values())', 'exact": all(v < 1.0 for v in mx.values())')
    rec = bad.run_all(tiny["model"], tiny["fwd"], tiny["make_batch"], Perturbed(tiny["bridge"]), tiny["tokens"], tiny["capture"], seed_of=tiny["seed_of"], n_required=tiny["n"],
                      big_batch=tiny["n"], arm_n=tiny["n"])
    assert rec["verdict"] == "PASS"                                                               # the loosened bar lets the deviation through: the real check above is what catches it


def test_mutation_the_pin_check_cannot_be_skipped(tmp_path):
    """A KT-RL pin that is not the record's sha256 is refused; a copy with that comparison removed accepts it (RED for this check)."""
    ktrl = tmp_path / "k.json"
    ktrl.write_text(json.dumps({"schema": "r10rl-ktrl/1", "verdict": "PASS"}))
    lg = tmp_path / "lg.py"
    lg.write_text(LG_TEXT.format(h="12.5, 0.06", k=repr("a" * 64)))
    refused(FILL.check_pins, str(lg), K12_OK, str(ktrl))
    bad = mutant("r10rl_fill", "if str(pin).lower() != got:", "if False:")
    assert bad.check_pins(str(lg), K12_OK, str(ktrl))["ktrl_sha256"] != "a" * 64                  # it returned: the defect the real check refuses


def test_final_stage_through_the_cli_binds_only_against_closed_pins(world, tmp_path):
    k12 = tmp_path / "k12.json"
    k12.write_text(json.dumps(SMK.derive(hist(gn=2.0)), sort_keys=True))
    ktrl = tmp_path / "ktrl.json"
    ktrl.write_text(json.dumps({"schema": "r10rl-ktrl/1", "verdict": "PASS"}))
    ks = FILL.file_hash(str(ktrl), "sha256")
    lit = FILL.read_k12(str(k12))
    lg = tmp_path / "lg.py"
    base = ["--stage", "final", "--git-argv", str(world.git), "--k12-record", str(k12), "--ktrl-record", str(ktrl), "--launch-gate", str(lg)]
    for k, v in world.inputs().items():
        base += ["--input", f"{k}={v}"]
    lg.write_text(LG_TEXT.format(h="None, None", k="None"))
    refused(FILL.main, base + ["--record", str(tmp_path / "r0.json"), "--out", str(tmp_path / "o0.json")])
    assert not (tmp_path / "o0.json").exists() and not (tmp_path / "r0.json").exists()
    lg.write_text(LG_TEXT.format(h=f"{lit['halt_k1']}, {lit['halt_k2']}", k=repr(ks)))
    assert FILL.main(base + ["--record", str(tmp_path / "r1.json"), "--out", str(tmp_path / "o1.json")]) == 0
    a = json.loads((tmp_path / "o1.json").read_text())["argv"]
    assert a[a.index("--halt-k1") + 1] == lit["halt_k1"] and not any("@@FILL" in t for t in a)
    assert json.loads((tmp_path / "r1.json").read_text())["pins"]["ktrl_sha256"] == ks
