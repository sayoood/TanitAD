"""test_r9e3_inputs.py -- ``stack/ops/r9e3_read/r9e3_inputs.py`` against the SEALED judge ``r9_e3_verdict.py`` on a SYNTHETIC output tree.  CPU only, no model, no GPU.
No HOLD number of any refcv9 arm is read: every value is invented (the fixtures are the judge test's own).  The judge is imported and used; it is never changed.

(1) a complete synthetic read dir -> INPUTS.json -> the judge's own input validation passes AND the judge returns PASS (rc 0);
(2) DELIBERATE-REGRESSION arms: a DEV-stamped file, an unstamped file, a wrong-seed file, one file in both seed slots, a wrong tier -> REFUSED (rc 2, no INPUTS.json);
(3) refusals of the writer itself: a missing file, an empty file, a run that is not done / not at 73,280, an open K-BASE (unless allowed), a bar-moving extra key never emitted.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))
import test_r9_e3_verdict as T  # noqa: E402  (the judge's own fixtures)

MOD = TESTS.parent / "ops" / "r9e3_read" / "r9e3_inputs.py"
_spec = importlib.util.spec_from_file_location("r9e3_inputs", MOD)
I = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(I)
V = T.V


def lay_out(rd: Path, D=None) -> Path:
    """Write the roll's output layout from the judge-test fixtures; -> the run summary path."""
    D = D or T.good()
    (rd / "s6c").mkdir(parents=True, exist_ok=True)
    for k, f in I.PERC_FILES.items():
        (rd / f).write_text(json.dumps(D["perc"][k]), encoding="utf-8")
    (rd / "kbase.json").write_text(json.dumps(D["kbase"]), encoding="utf-8")
    for s in I.SEEDS:
        for k, f in I.SEED_FILES.items():
            (rd / f.format(s=s)).write_text(json.dumps(D[s][k]), encoding="utf-8")
    summ = rd / "summary.json"
    summ.write_text(json.dumps({"done": True, "final_step": 73280, "arm": "r9e3_K2DC02"}), encoding="utf-8")
    return summ


def inputs_cli(rd: Path, summ: Path, extra=()):
    out = rd / "INPUTS.json"
    rc = I.main(["--rd", str(rd), "--run-summary", str(summ), "--out", str(out), *extra])
    return rc, out


def test_complete_tree_makes_inputs_the_judge_passes(tmp_path):
    summ = lay_out(tmp_path)
    rc, out = inputs_cli(tmp_path, summ)
    assert rc == 0 and out.is_file() and Path(str(out) + ".provenance.json").is_file()
    inputs = json.loads(out.read_text(encoding="utf-8"))
    assert set(inputs) == V.INPUT_KEYS and set(inputs["perception"]) == V.PERC_KEYS and all(set(inputs["seeds"][s]) == V.SEED_KEYS for s in ("0", "1"))
    assert inputs["scored_ema_step"] == 73280
    V.load_all(inputs)                                                                   # the judge's own validation
    jrc = V.main(["--inputs", str(out), "--out-dir", str(tmp_path / "verdict")])
    v = json.loads((tmp_path / "verdict" / "E3_VERDICT.json").read_text(encoding="utf-8"))
    assert jrc == 0 and v["verdict"] == "PASS" and v["k_base"] == "TRUE"
    prov = json.loads(Path(str(out) + ".provenance.json").read_text(encoding="utf-8"))
    assert len(prov["sha256"]) == 1 + 3 + 2 * 7 and prov["run_summary"]["final_step"] == 73280


# --------------------------------------------------------------------------------------------------- (2) deliberate regressions: the judge's stamp rules, through the writer
def _mutate(rd: Path, rel: str, fn):
    p = rd / rel
    d = json.loads(p.read_text(encoding="utf-8"))
    fn(d)
    p.write_text(json.dumps(d), encoding="utf-8")


@pytest.mark.parametrize("rel,fn,why", [
    ("EVAL_R9.json", lambda d: d.__setitem__("split", "dev"), "DEV perception"),
    ("EVAL_R8.json", lambda d: d.__setitem__("split", "dev"), "DEV reference perception"),
    ("MAP_PAIRED.json", lambda d: d.__setitem__("split", "dev"), "DEV map_paired"),
    ("s6c/S6C_R9_s0.json", lambda d: d["HOLD"].__setitem__("subset", "dev"), "DEV S6c"),
    ("compliance_s1.json", lambda d: d.__setitem__("split", "dev"), "DEV compliance"),
    ("families_s0.json", lambda d: d.__setitem__("split", "dev"), "DEV families"),
    ("w12_s1.json", lambda d: d.__setitem__("split", "dev"), "DEV w12"),
    ("camblind_s0.json", lambda d: d.__setitem__("split", "dev"), "DEV camblind"),
    ("egofloor_s1.json", lambda d: d.__setitem__("split", "dev"), "DEV egofloor"),
    ("distkeep_s0.json", lambda d: d.__setitem__("split", "dev"), "DEV distkeep"),
    ("EVAL_R9.json", lambda d: (d.pop("split"), d.pop("HOLD", None)), "unstamped split"),
    ("families_s0.json", lambda d: d.pop("tier"), "no tier"),
    ("families_s1.json", lambda d: d.__setitem__("tier", "T0 (label level)"), "wrong tier for a planner bar"),
    ("EVAL_R9.json", lambda d: d.__setitem__("tier", "T1 self-action"), "wrong tier for a perception bar"),
    ("w12_s0.json", lambda d: d.__setitem__("infer_seed", 1), "seed 1 file in the seed 0 slot"),
    ("compliance_s0.json", lambda d: d.pop("infer_seed"), "no infer_seed"),
])
def test_dev_unstamped_or_misstamped_file_is_refused(tmp_path, rel, fn, why):
    summ = lay_out(tmp_path)
    _mutate(tmp_path, rel, fn)
    rc, out = inputs_cli(tmp_path, summ)
    assert rc == 2 and not out.exists(), why


def test_one_file_in_both_seed_slots_is_refused(tmp_path):
    summ = lay_out(tmp_path)
    for f in ("camblind_s{s}.json",):
        (tmp_path / f.format(s=1)).write_bytes((tmp_path / f.format(s=0)).read_bytes())
    _mutate(tmp_path, "camblind_s1.json", lambda d: d.__setitem__("infer_seed", 1))          # stamped right, but a different file: allowed ...
    rc, _ = inputs_cli(tmp_path, summ)
    assert rc == 0
    (tmp_path / "camblind_s1.json").write_bytes((tmp_path / "camblind_s0.json").read_bytes())  # ... identical bytes (and so the wrong seed stamp): refused
    rc, out = inputs_cli(tmp_path, summ)
    assert rc == 2 and not out.exists()


# --------------------------------------------------------------------------------------------------- (3) the writer's own refusals
@pytest.mark.parametrize("rel", ["kbase.json", "EVAL_R9.json", "EVAL_R8.json", "MAP_PAIRED.json", "s6c/S6C_R9_s1.json", "compliance_s0.json", "families_s1.json", "distkeep_s0.json",
                                 "w12_s0.json", "camblind_s1.json", "egofloor_s0.json"])
def test_missing_or_empty_file_is_refused(tmp_path, rel):
    summ = lay_out(tmp_path)
    (tmp_path / rel).unlink()
    rc, out = inputs_cli(tmp_path, summ)
    assert rc == 2 and not out.exists()
    (tmp_path / rel).write_text("", encoding="utf-8")
    rc, out = inputs_cli(tmp_path, summ)
    assert rc == 2 and not out.exists()


@pytest.mark.parametrize("summary", [{"done": False, "final_step": 73280}, {"done": True, "final_step": 36000}, {"final_step": 73280}, {"done": "true", "final_step": 73280}])
def test_run_not_done_at_73280_is_refused(tmp_path, summary):
    summ = lay_out(tmp_path)
    summ.write_text(json.dumps(summary), encoding="utf-8")
    rc, out = inputs_cli(tmp_path, summ)
    assert rc == 2 and not out.exists()


def test_open_kbase_refused_unless_allowed_and_then_judge_reads_incomplete(tmp_path):
    D = T.good()
    D["kbase"] = {"sha256_match": True, "forward_refit_reproduces": None}
    summ = lay_out(tmp_path, D)
    rc, out = inputs_cli(tmp_path, summ)
    assert rc == 2 and not out.exists()
    rc, out = inputs_cli(tmp_path, summ, ["--allow-open-kbase"])
    assert rc == 0
    jrc = V.main(["--inputs", str(out), "--out-dir", str(tmp_path / "v")])
    v = json.loads((tmp_path / "v" / "E3_VERDICT.json").read_text(encoding="utf-8"))
    assert jrc == 1 and v["verdict"] == "INCOMPLETE" and v["k_base"] == "OPEN"


def test_kbase_without_the_two_keys_is_refused(tmp_path):
    summ = lay_out(tmp_path)
    (tmp_path / "kbase.json").write_text(json.dumps({"sha256_match": True}), encoding="utf-8")
    rc, _ = inputs_cli(tmp_path, summ)
    assert rc == 2
    (tmp_path / "kbase.json").write_text(json.dumps({"sha256_match": "yes", "forward_refit_reproduces": True}), encoding="utf-8")
    rc, _ = inputs_cli(tmp_path, summ)
    assert rc == 2


def test_false_kbase_is_written_and_the_judge_voids(tmp_path):
    D = T.good()
    D["kbase"] = {"sha256_match": True, "forward_refit_reproduces": False}
    summ = lay_out(tmp_path, D)
    rc, out = inputs_cli(tmp_path, summ)
    assert rc == 0
    jrc = V.main(["--inputs", str(out), "--out-dir", str(tmp_path / "v")])
    assert jrc == 1 and json.loads((tmp_path / "v" / "E3_VERDICT.json").read_text(encoding="utf-8"))["verdict"] == "VOID"


def test_inputs_carry_no_bar_key_and_the_judge_refuses_one(tmp_path):
    summ = lay_out(tmp_path)
    rc, out = inputs_cli(tmp_path, summ)
    inputs = json.loads(out.read_text(encoding="utf-8"))
    assert not ({"bars", "thresholds"} & set(inputs))
    inputs["bars"] = {"MAP-1": 0.2}
    out.write_text(json.dumps(inputs), encoding="utf-8")
    assert V.main(["--inputs", str(out), "--out-dir", str(tmp_path / "v2")]) == 2


def test_writer_has_no_other_output_than_inputs_and_provenance(tmp_path):
    summ = lay_out(tmp_path)
    before = {p.name for p in tmp_path.iterdir()}
    rc, out = inputs_cli(tmp_path, summ)
    after = {p.name for p in tmp_path.iterdir()}
    assert rc == 0 and after - before == {"INPUTS.json", "INPUTS.json.provenance.json"}
