"""MM 2026-12-02 ~22:05Z. Pins the CTRL-CTX device fix in vagt_dump._cmd_ctrlctx (real branch).

The real CTRL-CTX run (F:/vagt_run/logs/ctrlctx.log, 21:57:02Z) failed with "mat1 and mat2 must have the same dtype, but got BFloat16 and Float":
_load_heads() loads the heads on cpu, the dump path moves them to the device inside the GPU lock (vagt_dump.py `for h in heads.values(): h.to(device)`),
but _cmd_ctrlctx never did, so the cuda-autocast ctx met cpu fp32 weights, where autocast("cuda") does not apply.
A CPU test cannot reproduce the cuda dtype error, so this pins the ORDER in the source: in the real branch, the heads are moved to a.device before
ctrl_ctx() runs. A deliberate-regression arm applies the same check to the source with the move deleted and requires it to FAIL.
The functional evidence is the real cuda run itself (the unfixed code is the observed failing arm).
"""
import inspect
import re
import sys
from pathlib import Path

DUMP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DUMP))
import vagt_dump as D  # noqa: E402

MOVE = re.compile(r"for h in heads\.values\(\):[^\n]*\n\s*h\.to\(a\.device\)")


def heads_moved_before_ctrl_ctx(src: str) -> bool:
    real = src.split("else:", 1)[1] if "else:" in src else ""
    real = real.split("return _write_ctrlctx", 1)[0]
    m = MOVE.search(real)
    c = real.find("rep = ctrl_ctx(")
    return bool(m) and c > 0 and m.start() < c


def test_real_ctrlctx_moves_heads_to_the_device_before_ctrl_ctx():
    assert heads_moved_before_ctrl_ctx(inspect.getsource(D._cmd_ctrlctx))


def test_regression_without_the_move_fails():
    src = inspect.getsource(D._cmd_ctrlctx)
    broken = MOVE.sub("pass", src)
    assert broken != src, "the move line was not found, so the mutation did nothing"
    assert not heads_moved_before_ctrl_ctx(broken)


def test_dump_path_still_moves_heads():
    assert re.search(r"for h in heads\.values\(\):\s*\n\s*h\.to\(device\)", inspect.getsource(D))
