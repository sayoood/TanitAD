"""The R10 calibration tools must accept a correct provider when run the way the runbook and the Thor waiter run them: AS A SCRIPT.

MEASURED 2026-12-06 16:05Z on Thor: `python stack/scripts/r10bev_calibrate.py --provider r10bev_provider:provide ...` exited 1 with
"r10bev_provider:provide did not return a r10bev_calibrate.Provider (got Provider)". Run as a script the tool is `__main__`; the provider's
`from r10bev_calibrate import Provider` imported a second copy, so the isinstance check compared two different classes. The unit tests
import the module and call main(), where there is only one copy, so they could not see it. These tests use the script entry with a stub
provider that returns `r10bev_calibrate.Provider` with empty fields: the run must get PAST the provider check (and then fail on the
stub's empty fields, which is expected and asserted, so the test cannot pass by the tool never running).
RED arm: with the `sys.modules` alias removed from r10bev_calibrate.py's `__main__` block, test_bev_script_entry_accepts_the_provider fails.
"""
import os
import subprocess
import sys
from pathlib import Path

STACK = Path(__file__).resolve().parents[1]
REFUSAL = "did not return a r10bev_calibrate.Provider"


def _run(tool: str, tmp_path: Path) -> str:
    fk = tmp_path / "fk"
    fk.mkdir()
    (fk / "stub_r10_prov.py").write_text(
        "from r10bev_calibrate import Provider\n\n\ndef provide(args):\n    return Provider(**{f: None for f in Provider._fields})\n",
        encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(STACK), str(STACK / "scripts"), str(fk)])
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([sys.executable, str(STACK / "scripts" / tool), "--provider", "stub_r10_prov:provide", "--ckpt", "x",
                        "--argv-json", "y", "--out", str(tmp_path / "rec.json")],
                       cwd=str(tmp_path), env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=600)
    assert r.returncode != 0, "the stub provider has empty fields; the tool must not succeed on it"
    return r.stdout + r.stderr


def test_bev_script_entry_accepts_the_provider(tmp_path):
    out = _run("r10bev_calibrate.py", tmp_path)
    assert REFUSAL not in out, out[-600:]
    assert "Traceback" in out, out[-600:]          # it got past the check and failed on the stub's None fields


def test_wps_script_entry_accepts_the_provider(tmp_path):
    out = _run("r10wps_calibrate.py", tmp_path)
    assert REFUSAL not in out, out[-600:]
    assert "Traceback" in out, out[-600:]
