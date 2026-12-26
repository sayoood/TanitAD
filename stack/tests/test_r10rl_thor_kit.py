"""R10-RL B5, the Thor kit (stack/scripts/r10rl_{prelaunch.sh,fill,ktrl,zero_smoke}.py; runbook in FlyWheels/.../2026-12-13-r10rl-design/thor_kit/): the fill tool, the KT-RL comparison, the zero-lr smoke's literal derivation and the prelaunch dry run.  RUN AS A WHOLE FILE.

CPU only (the tiny refcv8-type rig, synthetic files, synthetic histories / checkpoints).  Nothing here touches Thor.

* fill      : 20 markers pinned; pre / smoke / final stages; hashes COMPUTED; refusals (missing, empty, unknown marker, marker off its flag, wrong row-9 file, FAIL / zero K12 record, differing
              existing output, still-open pins); the smoke argv changes only the markers + --lr / --steps / --out;
* KT-RL     : deviation / comparison logic, token selection, the tiny-rig dry run (PASS, all three arms RED), a 1e-7 deviation in the bridge path turns it FAIL;
* smoke     : K1 / K2 derivation by the LITERALS rule, rounding up, the floor, the refusal classes, `check` on a synthetic checkpoint, the pilot argv refused, constants pinned to the module;
* prelaunch : `--dry-run all` prints the steps in order, takes no lock; a live stage refuses without a go file; the gate refuses without its own go file; the .sh is LF;
              the gate passes the NT eval remap, and a live gate refuses a missing remap and an --import-evidence dir without G-*.json (MM 2026-12-18);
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


BANKED_KIT = STACK.parent / "FlyWheels" / "TanitAD_EvalFlyWheel" / "incoming" / "2026-12-13-r10rl-design" / "results" / "kit_a5da9bdec533"


def _as_committed(src: Path, tmp_path: Path) -> Path:
    """The records are committed with LF (Thor's bytes). A Windows checkout with core.autocrlf=true writes them with CRLF, which changes the sha256
    the pin is about; undo exactly that conversion and nothing else."""
    b = src.read_bytes()
    if b"\r\n" not in b:
        return src
    out = tmp_path / src.name
    out.write_bytes(b.replace(b"\r\n", b"\n"))
    return out


def test_the_shipped_gate_pins_equal_the_banked_records(tmp_path):
    """R10RL-K12 / R10RL-KTRL closed 2026-12-16 from the kit run on the landed commit a5da9bde (Thor): the shipped gate's pins must equal the BANKED
    smoke and KT-RL records, read exactly as the kit's fillfinal reads them (`read_k12`, `check_pins`). A pin edited by hand, or a record changed after
    banking, fails here before it can fail on Thor."""
    k12p, ktrlp = BANKED_KIT / "k12_record.json", BANKED_KIT / "ktrl_record.json"
    if not (k12p.is_file() and ktrlp.is_file()):
        pytest.skip("the banked kit records are not in this tree (a stack-only export)")
    k12p, ktrlp = _as_committed(k12p, tmp_path), _as_committed(ktrlp, tmp_path)
    k12 = FILL.read_k12(str(k12p))
    assert (k12["halt_k1"], k12["halt_k2"]) == ("89.2037373", "0.436523438")
    got = FILL.check_pins(str(STACK / "scripts" / "launch_gate.py"), k12, str(ktrlp))
    assert got == {"halt_pin": ["89.2037373", "0.436523438"], "ktrl_sha256": "379d4d291a2f47787d7c0f58d3a2fc16e64bc9223b8a59292a6f158d56d7c24a"}
    refused(FILL.check_pins, str(STACK / "scripts" / "launch_gate.py"), K12_OK, str(ktrlp))       # control: other smoke literals are refused
    assert LG_PROFILE_OPEN() == set()                                                              # every R10-RL launch pin is closed


def LG_PROFILE_OPEN():
    import launch_gate as LG
    return {i["id"] for i in LG.PROFILES["r10rl"]["open_items"]}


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


def test_digest_reads_exactly_as_dev_reads_arrays():
    """D-R10RL-KTRL-DVB-1 (Thor OOM at 97 GB): large arrays are kept as digests; the comparison's meaning must not change."""
    import numpy as np
    a = np.array([[1.0, np.nan, -0.0], [4.0, 5.0, 6.0]], np.float32)
    D = KTRL.Digest
    assert KTRL.dev(D(a), D(a.copy())) == 0.0 == KTRL.dev(a, a.copy())                             # equal
    assert KTRL.dev(D(a), D(a.astype(np.float64))) == 0.0 == KTRL.dev(a, a.astype(np.float64))     # same values, other dtype
    z = a.copy()
    z[0, 2] = 0.0
    assert KTRL.dev(D(a), D(z)) == 0.0 == KTRL.dev(a, z)                                            # -0.0 == 0.0
    off = a.copy()
    off[1, 0] += 1e-6
    assert KTRL.dev(D(a), D(off)) == float("inf") and KTRL.dev(a, off) > 0.0                        # a deviation stays a deviation
    assert KTRL.dev(D(a), D(a[:1])) == float("inf")                                                 # shape
    assert KTRL.dev(D(a), a.copy()) == 0.0 and KTRL.dev(a.copy(), D(off)) == float("inf")           # one side digested


def test_slice_digests_only_above_the_threshold(monkeypatch):
    import numpy as np
    x = np.zeros((2, 8), np.float32)
    assert isinstance(KTRL._slice(x, 0, 2), np.ndarray)
    monkeypatch.setattr(KTRL, "BIG_BYTES", 0)
    assert isinstance(KTRL._slice(x, 0, 2), KTRL.Digest)


@pytest.fixture(scope="module")
def tiny():
    return KTRL.tiny_world()


def test_ktrl_a_loss_returning_trainer_forward_is_refused_and_make_forward_is_the_fix(tiny):
    """D-R10RL-KTRL-DVB-1 (MEASURED on Thor 2026-12-16): the seam passed the trainer's loss call (`compute_losses_v3`) as the forward, so the records compared a loss
    dict with a plan and EVERY output key read inf.  Such a forward is now refused by name, and the RL loop's own wrapper (`make_forward`) gives the model output."""
    from tanitad.refs import refcv10_rl_data as RLD

    def loss_call(model, batch):                                                                   # like compute_losses_v3: runs the model, returns LOSSES
        out = tiny["fwd"](model, batch)
        return {"loss": out["traj"].float().sum() * 0.0, "traj": out["traj"].float().mean()}

    def go(fwd):
        return KTRL.run_all(tiny["model"], fwd, tiny["make_batch"], tiny["bridge"], tiny["tokens"], tiny["capture"], seed_of=tiny["seed_of"], n_required=tiny["n"],
                            big_batch=tiny["n"], arm_n=tiny["n"])
    bad = go(loss_call)
    assert bad["verdict"] == "FAIL" and "not the model's own output" in str(bad["main"]["raised"])
    good = go(RLD.make_forward(loss_call))
    assert good["verdict"] == "PASS", json.dumps(good["main"], default=str)[:600]
    assert good["arms_red"] == {"no_legal": True, "train_mode": True, "nav_swap": True}
    assert tiny["model"]._r8_legal_row is True and not tiny["model"].training


class EgoShifted:
    """A bridge whose ego window (handed over by `core.set_ego_window`, NOT a forward argument) is off by 1e-3 m in x."""

    def __init__(self, inner):
        self.inner, self.model = inner, inner.model

    def forward(self, tok):
        core = self.model.core
        orig = core.set_ego_window

        def shifted(poses, n_past, actions=None):
            p = poses.clone()
            p[..., 0] += 1e-3                                   # x only: the speed column must still end at v0 (the model's own guard)
            return orig(p, n_past, actions)
        core.set_ego_window = shifted
        try:
            return self.inner.forward(tok)
        finally:
            del core.set_ego_window


def test_ktrl_records_the_ego_window_and_names_it_when_it_differs(tiny):
    """D-R10RL-KTRL-DVB-1 (Thor): every forward argument read exact while anchor_traj differed by metres -- the ego window is an input the forward
    tap never saw.  It is recorded, reads exact on the unchanged rig, and a 1e-3 m shift on the bridge side is a FAIL that names it."""
    ok = run_world(tiny)
    assert ok["verdict"] == "PASS" and ok["main"]["b1"]["max_dev"].get("in::ego_window") == 0.0 and "in::ego_n_past" in ok["main"]["b1"]["max_dev"]
    bad = run_world(tiny, EgoShifted(tiny["bridge"]))
    assert bad["verdict"] == "FAIL" and "in::ego_window" in bad["main"]["b1"]["bad_keys"]
    assert "set_ego_window" not in tiny["model"].core.__dict__


class Reseeded:
    """A bridge whose scene seed is off by one: every model input equal, only the sampler's start noise differs."""

    def __init__(self, inner):
        self.inner, self.model = inner, inner.model

    def forward(self, tok):
        import torch
        orig = torch.manual_seed
        torch.manual_seed = lambda s: orig(int(s) + 1)
        try:
            return self.inner.forward(tok)
        finally:
            torch.manual_seed = orig


def test_ktrl_internal_diagnostics_localise_a_noise_difference_and_stay_out_of_the_verdict(tiny):
    """D-R10RL-KTRL-DVB-1: the sampler's own inputs are recorded as `smp::*` DIAGNOSTICS -- exact on the unchanged rig, never in `bad_keys`; a reseeded
    bridge FAILs on its outputs while every model input stays exact, and the diagnostics name the start noise."""
    ok = run_world(tiny)
    internal = ok["main"]["b1"]["internal_max_dev"]
    assert ok["verdict"] == "PASS" and {"smp::kv", "smp::cond", "smp::eps", "smp::x0_n"} <= set(internal) and all(v == 0.0 for v in internal.values())
    assert not any(k.startswith("smp::") for k in ok["main"]["b1"]["max_dev"])
    bad = run_world(tiny, Reseeded(tiny["bridge"]))
    b1 = bad["main"]["b1"]
    assert bad["verdict"] == "FAIL" and not [k for k in b1["bad_keys"] if k.startswith("in::")]
    assert "smp::eps" in b1["internal_n_tokens_off"] and "smp::kv" not in b1["internal_n_tokens_off"]


def test_ktrl_tiny_rig_with_every_tensor_digested_keeps_its_verdicts(tiny, monkeypatch):
    monkeypatch.setattr(KTRL, "BIG_BYTES", 0)                                                       # every array becomes a digest
    rec = run_world(tiny)
    assert rec["verdict"] == "PASS", json.dumps(rec["main"], default=str)[:600]
    assert rec["arms_red"] == {"no_legal": True, "train_mode": True, "nav_swap": True}
    assert "in::nav_cmd" in rec["arms"]["nav_swap"]["b1"]["bad_keys"]
    assert run_world(tiny, Perturbed(tiny["bridge"]))["verdict"] == "FAIL"                         # a 1e-7 fan deviation still fails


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


def test_gate_evidence_flags_reach_the_gate_command():
    """MM 2026-12-16: profile r10rl requires G-SUITE (--suite-verdict), G-SUITE-PINNED (--import-evidence) and the PI's cost decision
    (--pi-cost-approval); the kit passes each through to `launch_gate.py run` when named, and names none of them when not (control)."""
    extra = ("--suite-verdict", "/v/verdict.json", "--pi-cost-approval", "/n/pi.json", "--import-evidence", "/d/evidence")
    r = sh("--dry-run", "gate", "--code", "/c/code", "--commit", COMMIT, "--work", "/tmp/w", *extra)
    line = [ln for ln in r.stdout.splitlines() if "launch_gate.py run" in ln]
    assert r.returncode == 0 and len(line) == 1, r.stdout
    for flag, val in zip(extra[::2], extra[1::2]):
        assert f"{flag} {val}" in line[0], flag
    r = sh("--dry-run", "gate", "--code", "/c/code", "--commit", COMMIT, "--work", "/tmp/w")
    line = [ln for ln in r.stdout.splitlines() if "launch_gate.py run" in ln]
    assert r.returncode == 0 and len(line) == 1 and not any(f in line[0] for f in extra[::2]), r.stdout


def test_the_gate_passes_the_nt_eval_remap():
    """MM 2026-12-18: gate #1 on d3e50e9a FAILED G-EVAL because st_gate never passed --eval-remap-overrides (every other NT kit does). The remap is the
    shipped tree's own file, named on the one launch_gate line; a fill or fillfinal command never carries it (control)."""
    r = sh("--dry-run", "gate", "--code", "/c/code", "--commit", COMMIT, "--work", "/tmp/w")
    line = [ln for ln in r.stdout.splitlines() if "launch_gate.py run" in ln]
    assert r.returncode == 0 and len(line) == 1, r.stdout
    assert "--eval-remap-overrides /c/code/stack/ops/refcv8nt_eval_remap_thor.json" in line[0], line[0]
    r = sh("--dry-run", "fillfinal", "--code", "/c/code", "--commit", COMMIT, "--work", "/tmp/w")
    assert r.returncode == 0 and "--eval-remap-overrides" not in r.stdout, r.stdout


def test_the_live_gate_refuses_a_missing_remap_and_an_evidence_parent_dir(tmp_path):
    """MM 2026-12-18: the gate globs G-*.json directly in each --import-evidence dir, so naming the PARENT of evidence/ read INCOMPLETE on d3e50e9a.
    A live gate refuses that dir and a missing remap BEFORE the GPU lock; the evidence/ dir itself passes both checks and the gate then stops at the
    missing final argv (control: the refusal is the check, not the setup)."""
    if _bash() is None:
        pytest.skip("no Git bash on this host")
    p = lambda x: str(x).replace("\\", "/")
    code = tmp_path / "code"
    (code / "stack" / "ops").mkdir(parents=True)
    dev = tmp_path / "dev"
    (dev / "evidence").mkdir(parents=True)
    (dev / "evidence" / "G-SUITE-PINNED.json").write_text("{}\n")
    go = tmp_path / "go.txt"
    go.write_text("go\n")
    base = ("gate", "--code", p(code), "--commit", COMMIT, "--work", p(tmp_path / "w"), "--go-file", p(go), "--gate-go-file", p(go))
    r = sh(*base, "--import-evidence", p(dev / "evidence"))
    assert r.returncode == 10 and "the NT eval remap" in r.stdout and "waiting for the Thor GPU lock" not in r.stdout, r.stdout      # no remap file in the tree
    (code / "stack" / "ops" / "refcv8nt_eval_remap_thor.json").write_text('{"--join3d": "/x"}\n')
    r = sh(*base, "--import-evidence", p(dev))
    assert r.returncode == 10 and "holds no G-*.json" in r.stdout and "evidence/ dir itself" in r.stdout, r.stdout                      # the parent dir
    assert "waiting for the Thor GPU lock" not in r.stdout and not (tmp_path / "w" / "gate").exists()
    r = sh(*base, "--import-evidence", p(dev / "evidence"))
    assert r.returncode == 10 and "run fillfinal first" in r.stdout and "holds no G-*.json" not in r.stdout, r.stdout                 # control: the evidence/ dir passes
    r = sh(*base)
    assert r.returncode == 10 and "run fillfinal first" in r.stdout, r.stdout                                                         # control: no import dir, no check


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
    bad = mutant("r10rl_ktrl", 'exact": all(mx[k] == 0.0 for k in pub)', 'exact": all(mx[k] < 1.0 for k in pub)')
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


# ----------------------------------------------------------------------------------------------------------------------- seal D3: the fills record counts the lists
def _counted_world(tmp_path, pool_n=5, hold_n=3, row9_n=2):
    """a World whose pool / hold / row-9 files are real-format lists (the row-9 literal in the copy of the git argv is their sha256)."""
    w = World(tmp_path)
    Path(w.files["r10_rl_pool"]).write_text(json.dumps({"tokens": [f"t{i}" for i in range(pool_n)]}), encoding="utf-8")
    Path(w.files["r10_rl_hold"]).write_text("".join(f"log{i}\n" for i in range(hold_n)) + "\n", encoding="utf-8")
    Path(w.files["r10_rl_row9"]).write_text(json.dumps([f"t{i}" for i in range(row9_n)]), encoding="utf-8")
    sha9 = FILL.file_hash(w.files["r10_rl_row9"], "sha256")
    for e in w.doc["edits"]:
        if e.get("flag") == "--r10-rl-row9-sha256":
            e["now"] = [sha9]
    w.doc["argv"][w.doc["argv"].index("--r10-rl-row9-sha256") + 1] = sha9
    w.git.write_text(json.dumps(w.doc, indent=1) + "\n", encoding="utf-8")
    return w


def test_D3_pre_counts_the_pool_hold_and_row9_lists_into_the_fills_record(tmp_path):
    w = _counted_world(tmp_path)
    new, rec = run_fill(w, "pre", w.inputs(drop=("r10_rl_probe_base", "r10_rl_row9_knots")))
    assert new is None and rec["counts"] == {"pool": 5, "hold": 3, "row9": 2} and rec["expected"] == {}
    (tmp_path / "x").mkdir()
    w0 = World(tmp_path / "x")
    bare = FILL.fill(copy.deepcopy(w0.doc), "pre", w0.inputs(drop=("r10_rl_probe_base", "r10_rl_row9_knots")), None, None)[1]
    assert bare["counts"]["row9"] is None and bare["counts"]["hold"] == 2          # an uncountable file is recorded as UNKNOWN (None), never as 0, and is not a refusal without an expectation


def test_D3_expected_counts_match_or_refuse_and_no_default_is_invented(tmp_path):
    w = _counted_world(tmp_path)
    inp = w.inputs(drop=("r10_rl_probe_base", "r10_rl_row9_knots"))
    _n, rec = FILL.fill(copy.deepcopy(w.doc), "pre", inp, None, None, {"pool": 5, "hold": 3, "row9": 2})
    assert rec["expected"] == {"hold": 3, "pool": 5, "row9": 2}
    for key, bad in (("pool", 6), ("hold", 2), ("row9", 410)):                     # DELIBERATE REGRESSION: each wrong number is a refusal NAMING the list
        e = refused(FILL.fill, copy.deepcopy(w.doc), "pre", inp, None, None, {key: bad})
        assert e.code == 3
    assert FILL.fill(copy.deepcopy(w.doc), "pre", inp, None, None, None)[1]["expected"] == {}      # no expectation given = none checked (no number is baked into the tool)
    src = (KIT / "r10rl_fill.py").read_text(encoding="utf-8")
    assert not re.search(r"\b(91042|91,042|410|3968|2089)\b", src.split("def main")[0].split("COUNTED")[0] + src.split("def main")[1].split("a = ap.parse_args")[0]), "a count literal crept into the tool"


def test_D3_an_expectation_on_an_uncountable_or_absent_input_refuses_and_belongs_to_pre_only(tmp_path):
    w = World(tmp_path)                                                              # synthetic row-9 file is not JSON
    inp = w.inputs(drop=("r10_rl_probe_base", "r10_rl_row9_knots"))
    refused(FILL.fill, copy.deepcopy(w.doc), "pre", inp, None, None, {"row9": 410})
    refused(FILL.fill, copy.deepcopy(w.doc), "pre", {k: v for k, v in inp.items() if k != "r10_rl_hold"}, None, None, {"hold": 2})
    refused(FILL.fill, copy.deepcopy(w.doc), "smoke", w.inputs(), None, "/x/y", {"hold": 2})
    refused(FILL.fill, copy.deepcopy(w.doc), "pre", inp, None, None, {"nonsense": 1})


def test_D3_the_cli_flags_reach_the_check(tmp_path):
    w = _counted_world(tmp_path)
    base = ["--stage", "pre", "--git-argv", str(w.git)]
    for k, v in w.inputs(drop=("r10_rl_probe_base", "r10_rl_row9_knots")).items():
        base += ["--input", f"{k}={v}"]
    refused(FILL.main, base + ["--record", str(tmp_path / "bad.json"), "--expect-hold", "99"])
    assert not (tmp_path / "bad.json").exists()
    assert FILL.main(base + ["--record", str(tmp_path / "ok.json"), "--expect-pool", "5", "--expect-hold", "3", "--expect-row9", "2"]) == 0
    r = json.loads((tmp_path / "ok.json").read_text(encoding="utf-8"))
    assert r["counts"] == {"pool": 5, "hold": 3, "row9": 2} and r["expected"] == {"hold": 3, "pool": 5, "row9": 2}


# ----------------------------------------------------------------------------------------------------------------------- seal D7: the stage-2 read kit
S2 = KIT / "r10rl_stage2.sh"
FRAME = _load("r10rl_famext_frame")
S2_ENV = {"R10RL_IN_INIT": "/c/init.pt", "R10RL_IN_PROBE_CODE": "/c/pc", "R10RL_IN_METRIC_CACHE": "/c/mc", "R10RL_IN_PDM_CODE_DIR": "/c/pdm",
          "R10RL_S2_SAMPLE_TOKENS": "/c/sample.json", "R10RL_S2_HOLD_TOKENS": "/c/hold.json",
          "R10RL_S2_SAMPLE_INPUTS": "/c/sinp.json.gz", "R10RL_S2_SAMPLE_BANK": "/c/sbank", "R10RL_S2_SAMPLE_LOGS": "/c/slogs",
          "R10RL_S2_SAMPLE_METRIC_CACHE": "/c/smc"}
S2_BASE = ["--code", "/c/code", "--commit", COMMIT, "--work", "/tmp/w2", "--config", "/c/cfg.json", "--run-dir", "/c/run", "--rl-ckpt", "/c/run/ckpt_ema_1422.pt"]


def sh2(*args, env_extra=None):
    b = _bash()
    if b is None:
        pytest.skip("no Git bash on this host")
    import os
    env = dict(os.environ)
    env.update(env_extra or {})
    return subprocess.run([b, str(S2), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=env)


def test_stage2_files_are_lf():
    for p in (S2, KIT / "r10rl_famext_frame.py"):
        assert b"\r" not in p.read_bytes(), p.name


def test_stage2_dry_run_prints_eight_dumps_then_the_frame_check_then_the_read_and_takes_no_lock():
    r = sh2("--dry-run", "all", *S2_BASE, "--frame-n", "32", "--tol-m", "0.5", env_extra=S2_ENV)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert out.count("r10rl_probe.py") == 8 and out.count("--full-fan --family-inputs") == 8
    for s in ("sample", "hold"):
        for a in ("base", "rl"):
            for sd in (0, 1):
                assert f"dumps/{s}_{a}_s{sd}" in out
    assert out.count("--arm R8_LEGAL ") == 4 and out.count("--arm R8_LEGAL_s1 ") == 4          # the two inference seeds
    assert out.count("--ckpt /c/init.pt") == 4 and out.count("--ckpt /c/run/ckpt_ema_1422.pt") == 4         # A1X-C base and the RL final EMA
    assert out.count("--config /c/cfg.json") == 4 and out.count("--config <the --config of probe_bridge.json>") == 4      # MM 2026-12-21: not the run's config.json
    order = [out.index(x) for x in ("r10rl_probe.py", "r10rl_famext_frame.py check", "r10rl_read.py")]
    assert order == sorted(order)
    assert "--halt /c/run/halt_status.json" in out and "--dose /c/run/DOSE.json" in out and "--taniteval-dir /c/code/taniteval" in out
    assert "--mode sample --chains off" in out and "flock" not in out and "ZZR10RLSTAGE2-all-DONEZZ" in out
    assert "--n 32 --tol-m 0.5" in out and "--out /tmp/w2/stage2/read.json" in out


def test_stage2_sample_set_reads_its_own_scenes_and_cache_and_the_hold_set_keeps_the_pools():
    """MM 2026-12-21: the first live run REFUSED with "2089 of 2089 asked tokens are not in --inputs": both sets got the pool's bridge argv and cache."""
    r = sh2("--dry-run", "all", *S2_BASE, "--frame-n", "32", "--tol-m", "0.5", env_extra=S2_ENV)
    assert r.returncode == 0, r.stdout + r.stderr
    dumps = [ln for ln in r.stdout.splitlines() if "r10rl_probe.py" in ln]
    assert len(dumps) == 8
    for ln in dumps:
        if "/dumps/sample_" in ln:
            assert "--metric-cache /c/smc " in ln and "--inputs /c/sinp.json.gz --bank1 /c/sbank --bank1-kind navtest --logs-root /c/slogs" in ln, ln
            assert "--tokens-file /c/sample.json" in ln
        else:
            assert "/dumps/hold_" in ln and "--metric-cache /c/mc " in ln and "/c/sinp" not in ln and "--tokens-file /c/hold.json" in ln, ln
    frame = [ln for ln in r.stdout.splitlines() if "r10rl_famext_frame.py check" in ln]
    assert len(frame) == 1 and "--metric-cache /c/smc " in frame[0] and "dumps/sample_base_s0" in frame[0]
    assert "--logs-root /c/slogs " in frame[0], frame[0]                     # MM 2026-12-21: the v1.1 cache has no human trajectory; the sample's NAVSIM logs do
    src = S2.read_text(encoding="utf-8")
    assert "--inputs|--bank1|--bank1-kind|--v2ep-manifest|--v2ep-rigs|--logs-root|--metric-cache) i=$((i + 2))" in src      # the scene source is REPLACED, not duplicated
    assert 'need_file "${R10RL_S2_SAMPLE_INPUTS:-}"' in src and "R10RL_S2_SAMPLE_BANK R10RL_S2_SAMPLE_LOGS R10RL_S2_SAMPLE_METRIC_CACHE" in src


def test_stage2_rl_arm_defaults_to_the_probe_bridge_config_and_rl_config_overrides():
    """MM 2026-12-21: the RL arm on <run-dir>/config.json REFUSED at load (the trainer's agent-join files are not the kit's)."""
    src = S2.read_text(encoding="utf-8")
    assert 'RLCFG="$RUNDIR/config.json"' not in src
    assert 'print(a[a.index("--config")+1])\' "$PCODE/probe_bridge.json"' in src
    r = sh2("--dry-run", "dumps", *S2_BASE, "--rl-config", "/c/split.json", env_extra=S2_ENV)
    assert r.returncode == 0, r.stdout + r.stderr
    rl = [ln for ln in r.stdout.splitlines() if "r10rl_probe.py" in ln and "_rl_s" in ln]
    assert len(rl) == 4 and all("--config /c/split.json " in ln for ln in rl)
    base = [ln for ln in r.stdout.splitlines() if "r10rl_probe.py" in ln and "_base_s" in ln]
    assert len(base) == 4 and all("--config /c/cfg.json " in ln for ln in base)


def test_stage2_refuses_without_its_inputs_and_never_invents_the_frame_numbers():
    r = sh2("--dry-run", "frame", *S2_BASE, env_extra=S2_ENV)
    assert r.returncode == 10 and "--frame-n N and --tol-m X are required" in r.stdout
    r = sh2("--dry-run", "dumps", "--code", "/c/code", "--commit", COMMIT, env_extra=S2_ENV)
    assert r.returncode == 10 and "--run-dir" in r.stdout
    r = sh2("--dry-run", "dumps", *S2_BASE[:-2], env_extra=S2_ENV)                       # no --rl-ckpt: dry run prints the (empty) ckpt; the LIVE run refuses it
    r = sh2("dumps", *S2_BASE, env_extra=S2_ENV)                                          # live without a go file
    assert r.returncode == 10 and "no --go-file" in r.stdout
    r = sh2("--dry-run", "nonsense", *S2_BASE)
    assert r.returncode == 2


def test_stage2_read_stage_names_the_frame_record_and_the_no_frame_check_escape():
    r = sh2("--dry-run", "read", *S2_BASE, "--no-frame-check", env_extra=S2_ENV)
    assert r.returncode == 0 and "r10rl_read.py" in r.stdout and "r10rl_famext_frame" not in r.stdout
    src = S2.read_text(encoding="utf-8")
    assert "DK_NOT_QUOTABLE.txt" in src and 'need_file "$FREC"' in src and '= PASS ] || die' in src      # the read refuses without a PASS record


def test_stage2_flags_are_reachable_in_the_tools_it_calls():
    """a flag the kit passes that the tool does not declare is a launch that dies at argparse (the reachability class)."""
    src = S2.read_text(encoding="utf-8")
    probe = (KIT / "r10rl_probe.py").read_text(encoding="utf-8")
    read = (KIT / "r10rl_read.py").read_text(encoding="utf-8")
    frame = (KIT / "r10rl_famext_frame.py").read_text(encoding="utf-8")
    for f in ("--parity-n", "--label-backend", "--label-workers", "--label-python", "--pdm-code-dir", "--metric-cache", "--config", "--arm", "--ckpt", "--out", "--tokens-file", "--mode",
              "--chains", "--full-fan", "--family-inputs", "--go-file"):
        assert f'add_argument("{f}"' in probe, f
        assert f in src, f
    for f in ("--halt", "--dose", "--taniteval-dir", "--out"):
        assert f'add_argument("{f}"' in read, f
    for st in ("sample", "hold"):
        for arm in ("base", "rl"):
            assert f'f"--{{st}}-{{arm}}-s{{s}}"' in read.replace(" ", "") or "--{st}-{arm}-s{s}" in read
    assert 'args+=(--"$set"-"$arm"-s"$seed" "$d")' in src
    for f in ("--dump", "--metric-cache", "--n", "--tol-m", "--out", "--logs-root"):
        assert f'add_argument("{f}"' in frame, f
    from importlib import util
    assert "R8_LEGAL_s1" in src and "tok_hash(a.arm)" in probe                           # seed 1 = the arm name the probe hashes


def test_stage2_does_not_write_a_go_file_or_delete_or_fire():
    src = S2.read_text(encoding="utf-8")
    assert not re.search(r"\brm\b|\bkill\b|pkill|pgrep|launch_gate\.py run|--mint|> *\"?\$GO\b", src.replace("kills nothing", ""))


# the famext frame check: the pure part
def _gt(ego, human_global):
    return FRAME.to_ego(np.asarray(human_global, float), ego)


import numpy as np  # noqa: E402


def test_frame_check_exact_match_passes_and_a_deliberate_offset_or_yaw_error_fails():
    ego = (100.0, 50.0, 0.7)
    hg = np.stack([100.0 + np.arange(1, 9) * 3.0 * np.cos(0.7), 50.0 + np.arange(1, 9) * 3.0 * np.sin(0.7)], axis=1)
    gt = _gt(ego, hg)
    assert abs(gt[0, 1]) < 1e-9 and abs(gt[7, 0] - 24.0) < 1e-9                                   # the path is straight ahead of the ego
    good = {"a": FRAME.residuals(FRAME.to_ego(hg, ego), gt)}
    assert FRAME.judge(good, n_min=1, tol_m=0.1)["verdict"] == "PASS"
    off = {"a": FRAME.residuals(FRAME.to_ego(hg, (ego[0] + 1.4, ego[1], ego[2])), gt)}            # centre vs rear-axle style offset of 1.4 m
    assert FRAME.judge(off, n_min=1, tol_m=0.5)["verdict"] == "FAIL"
    rot = {"a": FRAME.residuals(FRAME.to_ego(hg, (ego[0], ego[1], ego[2] + 0.05)), gt)}           # a 0.05 rad yaw convention error
    assert FRAME.judge(rot, n_min=1, tol_m=0.5)["verdict"] == "FAIL"
    assert FRAME.judge(good, n_min=2, tol_m=0.5)["verdict"] == "FAIL"                              # fewer tokens than asked
    assert FRAME.judge({}, n_min=1, tol_m=0.5)["verdict"] == "FAIL"
    assert FRAME.judge({"a": np.full(8, np.nan)}, n_min=1, tol_m=0.5)["verdict"] == "FAIL"


def _dump(tmp_path, n=3):
    d = tmp_path / "dump"
    d.mkdir()
    gt = np.zeros((n, 8, 3), np.float32)
    gt[:, :, 0] = np.arange(1, 9) * 3.0
    np.savez(d / "part_base_0000.npz", token=np.array([f"t{i}" for i in range(n)]), gt_future=gt, gt_future_present=np.ones(n, bool))
    return d


def test_frame_check_cli_never_passes_on_an_unreadable_or_absent_cache(tmp_path):
    d = _dump(tmp_path)
    mc = tmp_path / "mc" / "log1" / "stype" / "t0"
    mc.mkdir(parents=True)
    (mc / "metric_cache.pkl").write_bytes(b"not a cache")
    out = tmp_path / "rec.json"
    assert FRAME.main(["check", "--dump", str(d), "--metric-cache", str(tmp_path / "mc"), "--n", "1", "--tol-m", "0.5", "--out", str(out)]) in (4,)
    assert json.loads(out.read_text(encoding="utf-8"))["verdict"] == "UNREADABLE"
    out2 = tmp_path / "rec2.json"
    assert FRAME.main(["check", "--dump", str(d), "--metric-cache", str(tmp_path / "empty"), "--n", "2", "--tol-m", "0.5", "--out", str(out2)]) == 3     # no cache at all: FAIL, never PASS
    assert json.loads(out2.read_text(encoding="utf-8"))["verdict"] == "FAIL"
    assert FRAME.main(["check", "--dump", str(d), "--metric-cache", str(tmp_path / "mc"), "--n", "1", "--tol-m", "0.5", "--out", str(out)]) == 2       # a record is never rewritten
    assert FRAME.main(["check", "--dump", str(d), "--metric-cache", "x", "--n", "0", "--tol-m", "0.5", "--out", str(tmp_path / "r3.json")]) == 2


def test_frame_check_numbers_have_no_default():
    src = (KIT / "r10rl_famext_frame.py").read_text(encoding="utf-8")
    assert '"--n", type=int, required=True' in src and '"--tol-m", type=float, required=True' in src


# the famext frame check on a NAVSIM v1.1 cache (MM 2026-12-21, first live run UNREADABLE: no human trajectory in the cache, TimePoint = {"time_us": ...})
class _Bag:
    def __init__(self, **kw):
        self._state = (None, kw)


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


T0_US = 1_000_000_000
STEP_US = 500_133                                    # the measured 2 Hz log step (0.5 s + 0.13 ms jitter)


def _fake_cache(ego, t0=T0_US, human=False, r=1.461):
    x, y, h = ego
    cen = _Bag(x=x + r * np.cos(h), y=y + r * np.sin(h), heading=h)                   # the cache stores the CENTRE; rear axle = centre - r (cos h, sin h)
    es = _Obj(_car_footprint=_Obj(_center=cen), _dynamic_car_state=_Obj(_rear_axle_to_center_dist=r), _time_point=_Bag(time_us=t0))
    return _Obj(ego_state=es, **({} if not human else {"human_trajectory": None}))


def _fake_log(token, ego, i=2, n_after=9, step_m=3.0, t0=T0_US, shift=(0.0, 0.0), drop=None):
    x, y, h = ego
    frames = []
    for j in range(i + n_after + 1):
        k = j - i
        ts = t0 + k * STEP_US + (500_000 if drop is not None and k >= drop else 0)
        frames.append({"token": token if k == 0 else f"other{j}", "timestamp": ts,
                       "ego2global_translation": np.array([x + k * step_m * np.cos(h) + shift[0], y + k * step_m * np.sin(h) + shift[1], 600.0])})
    return frames


def test_frame_time_us_reads_the_v11_timepoint_and_the_old_spelling():
    assert FRAME._time_us(_Bag(time_us=5)) == 5 and FRAME._time_us(_Bag(_time_us=7)) == 7
    with pytest.raises(AttributeError):
        FRAME._time_us(_Bag(other=1))
    with pytest.raises(FRAME.FrameUnreadable, match="--logs-root"):
        FRAME.human_global_poses(_fake_cache((0.0, 0.0, 0.0), human=True))     # a v1.1 cache: no human trajectory -> UNREADABLE with the remedy, never PASS


def test_frame_log_source_exact_match_and_deliberate_regressions():
    ego = (664000.0, 3997000.0, 1.59)
    gt = np.stack([np.arange(1, 9) * 3.0, np.zeros(8)], axis=1)                     # straight ahead, 3 m per 0.5 s, ego rear-axle frame
    hg, xy0, late = FRAME.human_global_poses_from_log(_fake_log("tA", ego), "tA", T0_US)
    assert np.allclose(xy0, ego[:2]) and np.max(FRAME.residuals(FRAME.to_ego(hg, ego), gt)) < 1e-6 and late < 0.01      # 8 x 0.13 ms jitter
    hg, _, _ = FRAME.human_global_poses_from_log(_fake_log("tA", ego, shift=(1.461 * np.cos(1.59), 1.461 * np.sin(1.59))), "tA", T0_US)
    assert np.max(FRAME.residuals(FRAME.to_ego(hg, ego), gt)) > 1.4                 # centre logged as rear axle: a 1.46 m residual, the check FAILs at 0.10
    hg, _, late = FRAME.human_global_poses_from_log(_fake_log("tA", ego, drop=4), "tA", T0_US)      # a missing frame: compared BY INDEX (NAVSIM's cut), the gap reported
    assert np.max(FRAME.residuals(FRAME.to_ego(hg, ego), gt)) < 1e-6 and 0.49 < late < 0.51
    for kw, why in (({"n_after": 5}, "frames after the token"), ({"t0": T0_US + 20_000}, "timestamp")):
        with pytest.raises(FRAME.FrameUnreadable, match=why):
            FRAME.human_global_poses_from_log(_fake_log("tA", ego, **kw), "tA", T0_US)
    with pytest.raises(FRAME.FrameUnreadable, match="1 times|0 times"):
        FRAME.human_global_poses_from_log(_fake_log("tB", ego), "tA", T0_US)


def test_frame_check_with_logs_root_passes_on_a_match_and_fails_on_a_rear_axle_mixup(tmp_path, monkeypatch):
    import pickle
    ego = (664000.0, 3997000.0, 0.4)
    n = 3
    toks = [f"t{i}" for i in range(n)]
    d = tmp_path / "dump"
    d.mkdir()
    gt = np.zeros((n, 8, 3), np.float32)
    gt[:, :, 0] = np.arange(1, 9) * 3.0
    np.savez(d / "part_base_0000.npz", token=np.array(toks), log_name=np.array(["log1"] * n), gt_future=gt, gt_future_present=np.ones(n, bool))
    for name, shift in (("good", (0.0, 0.0)), ("bad", (1.461 * np.cos(0.4), 1.461 * np.sin(0.4)))):
        logs = tmp_path / f"logs_{name}"
        logs.mkdir()
        frames = []
        for t in toks:                                                         # three scenes of one log, each with its own 9 future frames
            frames += _fake_log(t, ego, i=0, shift=shift)
        for j, fr in enumerate(frames):
            if not str(fr["token"]).startswith("t"):
                fr["token"] = f"other{name}{j}"
        (logs / "log1.pkl").write_bytes(pickle.dumps(frames))
        monkeypatch.setattr(FRAME, "find_cache", lambda root, tok: f"{root}/log1/stype/{tok}/metric_cache.pkl")
        monkeypatch.setattr(FRAME, "load_cache", lambda p: _fake_cache(ego))
        out = tmp_path / f"rec_{name}.json"
        rc = FRAME.main(["check", "--dump", str(d), "--metric-cache", str(tmp_path / "mc"), "--logs-root", str(logs), "--n", "3", "--tol-m", "0.10", "--out", str(out)])
        rec = json.loads(out.read_text(encoding="utf-8"))
        if name == "good":
            assert rc == 0 and rec["verdict"] == "PASS" and rec["n"] == 3 and "NAVSIM log" in rec["source"] and rec["t0_offset_m"]["max"] < 1e-6, rec
            assert rec["log_time_gaps"]["n_tokens"] == 0, rec
        else:
            assert rc == 3 and rec["verdict"] == "FAIL" and rec["max_residual_m"] > 1.4, rec
    rc = FRAME.main(["check", "--dump", str(d), "--metric-cache", str(tmp_path / "mc"), "--n", "3", "--tol-m", "0.10", "--out", str(tmp_path / "rec_nologs.json")])
    assert rc == 4 and "--logs-root" in json.loads((tmp_path / "rec_nologs.json").read_text(encoding="utf-8"))["why"]   # no logs: UNREADABLE with the remedy
