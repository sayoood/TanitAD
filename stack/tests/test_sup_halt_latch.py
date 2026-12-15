"""The refcv7 supervisor honours the trainer's HALT latch (R10-RL WP-B), CPU only.

The refcv7 trainer latches a tripped kill-switch as ``<out>/HALT.json`` (``scripts/ddv2_rl_refcv7.py:776-780``).  The supervisor
(REAL ``stack/ops/sup_refcv7.sh`` under bash, fake launch gate / trainer / zero-gradient gate from ``test_sup_stop_at_step``):

* the trainer halts inside a launch -> NO relaunch, ``HALTED.json`` names the rule and value, exit 8, no done-marker, no zerograd gate;
* a latch present at startup -> exit 8 at once, zero launches;
* a latch that carries ``rule``/``value`` keys (the refcv10 trainer's form) is read as given;
* controls: no latch -> the run finishes (exit 0, no HALTED.json); a crash without a latch is still relaunched; refusal exit 5 and
  zerograd exit 6 are unchanged and win/lose exactly as before;
* MUTATIONS: the latch check deleted from a copy of the supervisor (after-launch, then at-startup) -> those tests go RED.
Skipped, not failed, when bash is unusable.
"""
from __future__ import annotations

import json

import pytest

import test_sup_stop_at_step as S
from test_sup_stop_at_step import ARM, STEPS, Rig, _lf, _src

pytestmark = pytest.mark.skipif(S.BASH is None, reason="no usable bash on this box")

# A trainer that, with FAKE_HALT=1, writes 4 steps, latches HALT.json (+ STOP, as the real one does) and exits 1; otherwise the stock fake.
HALTING_TRAINER = S.FAKE_TRAINER.replace(
    "if os.environ.get(\"FAKE_SHORT_FIRST\") == \"1\" and start == 0:\n    end = 4\n",
    "if os.environ.get(\"FAKE_SHORT_FIRST\") == \"1\" and start == 0:\n    end = 4\n"
    "if os.environ.get(\"FAKE_HALT\") == \"1\":\n"
    "    end = 4\n"
    "    with open(os.path.join(out, \"metrics.jsonl\"), \"a\") as f:\n"
    "        for s in range(start + 1, end + 1):\n"
    "            f.write(json.dumps({\"step\": s}) + \"\\\\n\")\n"
    "    open(ck, \"w\").write(str(end))\n"
    "    body = json.loads(os.environ.get(\"FAKE_HALT_BODY\", '{\"reason\": \"K1 median20 grad_norm 6.0000 > 5\", \"step\": 4}'))\n"
    "    json.dump(body, open(os.path.join(out, \"HALT.json\"), \"w\"))\n"
    "    open(os.path.join(out, \"STOP\"), \"w\").write(\"halt\\\\n\")\n"
    "    sys.exit(1)\n")
assert HALTING_TRAINER != S.FAKE_TRAINER


def _rig(tmp_path):
    r = Rig(tmp_path, stop=None)
    r.trainer.write_text(HALTING_TRAINER)
    return r


def _halted_ok(r, rc, rule="K1", value=6.0):
    m = r.marker("HALTED.json")
    return (rc == 8 and m is not None and m["halted"] is True and m["rule"] == rule and m["value"] == value
            and r.marker("summary.json") is None and r.marker("zerograd_summary.json") is None and r.marker("ZEROGRAD_FAIL.json") is None)


def test_a_halt_inside_a_launch_is_final_no_relaunch_and_the_marker_names_rule_and_value(tmp_path):
    r = _rig(tmp_path)
    rc = r.run(FAKE_HALT=1)
    assert _halted_ok(r, rc), (rc, r.launches, r.marker("HALTED.json"), r.suplog)
    assert r.launches == 1 and "relaunching into the SAME out dir" not in r.suplog and "ZZHALTED-%sZZ" % ARM in r.suplog
    m = r.marker("HALTED.json")
    assert m["reason"] == "K1 median20 grad_norm 6.0000 > 5" and m["step"] == 4 and m["arm"] == ARM
    assert r.marker("HALT.json")["step"] == 4                                    # the trainer's own latch is left untouched


def test_a_latch_at_startup_exits_8_at_once_without_a_launch(tmp_path):
    r = _rig(tmp_path)
    r.out.mkdir(parents=True)
    (r.out / "HALT.json").write_text(json.dumps({"reason": "K2 median20 x0_out_of_box_frac_final_a_lon 0.0500 > 0.02", "step": 77}))
    rc = r.run()
    assert _halted_ok(r, rc, rule="K2", value=0.05) and r.launches == 0, (rc, r.launches, r.suplog)
    assert "at startup" in r.suplog
    assert r.run() == 8 and r.launches == 0                                      # and again: the latch never clears itself


def test_a_latch_that_carries_rule_and_value_keys_is_read_as_given(tmp_path):
    r = _rig(tmp_path)
    body = {"rule": "PACE", "value": 9.25, "reason": "PACE median s/micro-step over 200..1200 9.250 > 8.5", "step": 300}
    rc = r.run(FAKE_HALT=1, FAKE_HALT_BODY=json.dumps(body))
    assert _halted_ok(r, rc, rule="PACE", value=9.25) and r.launches == 1


def test_an_unreadable_latch_still_halts_with_an_unknown_rule(tmp_path):
    r = _rig(tmp_path)
    r.out.mkdir(parents=True)
    (r.out / "HALT.json").write_text("{not json")
    rc = r.run()
    m = r.marker("HALTED.json")
    assert rc == 8 and r.launches == 0 and m["rule"] == "UNKNOWN" and m["value"] is None


# ------------------------------------------------------------------ controls: existing behaviour unchanged
def test_control_without_a_latch_the_run_finishes_and_no_halted_marker(tmp_path):
    r = _rig(tmp_path)
    assert r.run() == 0 and r.launches == 1 and r.marker("HALTED.json") is None and r.marker("summary.json")["done"] is True


def test_control_a_crash_without_a_latch_is_still_relaunched(tmp_path):
    r = _rig(tmp_path)
    assert r.run(FAKE_SHORT_FIRST=1) == 0 and r.launches == 2 and r.marker("HALTED.json") is None


def test_control_zerograd_fail_is_still_exit_6_and_a_refusal_is_still_exit_5(tmp_path):
    r = _rig(tmp_path / "zg")
    (tmp_path / "zg").mkdir(exist_ok=True)
    assert r.run(FAKE_ZG="FAIL") == 6 and r.marker("HALTED.json") is None
    r2 = Rig(tmp_path / "ref", stop="abc")
    assert r2.run() == 5 and r2.launches == 0 and r2.marker("HALTED.json") is None


# ------------------------------------------------------------------ mutations
def test_RED_without_the_after_launch_check_the_halted_run_is_relaunched(tmp_path):
    m = S._mutant(tmp_path, '    halted_exit "after launch #${launch}"', "    true")
    r = _rig(tmp_path / "w")
    (tmp_path / "w").mkdir(exist_ok=True)
    rc = r.run(script=m, FAKE_HALT=1)
    assert rc != 8 and r.launches > 1 and r.marker("HALTED.json") is None        # the defect: a latched run is resurrected


def test_RED_without_the_startup_check_a_latched_out_dir_is_launched(tmp_path):
    m = S._mutant(tmp_path, '  halted_exit "at startup"', "  true")
    r = _rig(tmp_path / "w")
    (tmp_path / "w").mkdir(exist_ok=True)
    r.out.mkdir(parents=True)
    (r.out / "HALT.json").write_text(json.dumps({"reason": "K1 median20 grad_norm 6.0000 > 5", "step": 4}))
    r.run(script=m)
    assert r.launches >= 1                     # the trainer was LAUNCHED into a latched out-dir (the post-launch check then catches it)
