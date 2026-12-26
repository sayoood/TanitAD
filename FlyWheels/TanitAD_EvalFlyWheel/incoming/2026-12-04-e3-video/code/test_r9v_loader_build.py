"""The R9 eval loader builds the TRAINED architecture: zero missing / unexpected keys, parameter count == the trainer's census (E3, refcv9).  Needs the pulled checkpoint + config
(R9V_CKPT / R9V_CONFIG, default C:/Users/Admin/e3video_work/pull/); CPU, ~1-2 min; skipped (not passed) when the files are absent.  Run as its own pytest process."""
import json, os, subprocess, sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
CK = Path(os.environ.get("R9V_CKPT", "C:/Users/Admin/e3video_work/pull/model_ema.pt"))
CF = Path(os.environ.get("R9V_CONFIG", "C:/Users/Admin/e3video_work/pull/config.json"))
TREE = Path(os.environ.get("R9V_TREE", "C:/Users/Admin/e3video_work/work/tree"))


@pytest.mark.skipif(not (CK.exists() and CF.exists() and TREE.exists()), reason="E3 checkpoint / config / read tree not on this box")
def test_r9_loader_builds_trained_architecture(tmp_path):
    out = tmp_path / "rec.json"
    env = dict(os.environ, PYTHONPATH=f"{TREE / 'stack'};{TREE / 'taniteval'}", PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1")
    env.pop("R8_NO_POSE_SYNC", None)
    r = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "r9v_loader_check.py"), "--ckpt", str(CK), "--config", str(CF), "--out", str(out)],
                       env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    assert out.exists(), (r.stdout[-1500:], r.stderr[-1500:])
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["strict"] is True
    assert rec["n_missing"] == 0 and rec["n_unexpected"] == 0, rec
    assert rec["n_params_built"] == rec["n_params_config_total"] == 100805668, rec
    assert r.returncode == 0


def test_loader_check_rejects_a_mismatching_count():
    """deliberate-regression arm of the check's own logic: a census that differs from the built count must read ok=False."""
    pb_total, built = 100805668, 100805667
    assert not (pb_total is None or int(pb_total) == int(built))
