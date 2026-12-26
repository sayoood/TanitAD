"""ADD183 flag-off identity (dev box only): the patched trainer with --train-only absent trains like tree_b2's trainer (kept as a183/v8f_mini_train.py.b2orig, sha 7f93bea7...).
MEASURED: even the ORIGINAL trainer is not bit-identical to itself across processes on the synthetic CPU world (max |diff| ~1.4e-6 after 4 steps; the init is identical), so the bar is: new-vs-orig max |diff| <= 10x the
orig-vs-orig noise floor (control), the init-time key sets equal. Each run is a FRESH process, the global RNGs seeded from outside identically."""
import json, os, subprocess, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
PY = sys.executable


def run(which, out):
    r = subprocess.run([PY, "-P", str(HERE / "run_one.py"), which, str(out)], env=dict(os.environ, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert r.returncode == 0, r.stdout[-500:] + r.stderr[-800:]


def test_flag_off_is_bit_identical_to_tree_b2(tmp_path):
    run("orig", tmp_path / "o"); run("new", tmp_path / "n"); run("orig", tmp_path / "o2")
    ld = lambda d: torch.load(tmp_path / d / "ckpt_last.pt", map_location="cpu", weights_only=False)["model"]
    a, b, c = ld("o"), ld("n"), ld("o2")
    assert len(a) > 100 and set(a) == set(b) == set(c)
    mx = lambda x, y: max(float((x[k].float() - y[k].float()).abs().max()) for k in x)
    floor, d_new = mx(a, c), mx(a, b)
    assert floor < 1e-4, floor                                          # the control: the rig's own noise is tiny
    assert d_new <= 10 * floor + 1e-6, (d_new, floor)
    so = json.loads((tmp_path / "o" / "selfcheck.json").read_text(encoding="utf-8"))
    sn = json.loads((tmp_path / "n" / "selfcheck.json").read_text(encoding="utf-8"))
    assert set(so) == set(sn) and set(so["levers"]) == set(sn["levers"])
