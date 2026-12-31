"""R-A1-MD5-1 (MM 2026-12-03): the runner's checkpoint md5 constant is pinned to the RECORD that produced the file -- the X2 roll's own seam
manifest (`ckpt_md5`) -- never to a sibling constant.  The sealed prereg body carried the RAW ckpt_12478.pt md5 (the adjacent line of the
pod's md5 list); AMENDMENT-1 corrects it.  Outside the repo tree (the dev-box build folder) the record is absent and the in-repo half skips."""
import json
import os
import re

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
FH = os.path.dirname(HERE)
EMA_MD5 = "0dcb5056cde01233cb43185d52cb0118"        # ckpt_ema_12478.pt: X2 seam manifests + pod md5sum + sel_chain.log line 9
RAW_MD5 = "e3190a46b908fcbbf296f1918240f5d6"        # ckpt_12478.pt (RAW): must never be the runner's constant


def _runner_md5() -> str:
    txt = open(os.path.join(FH, "pod", "pod_fanhead.sh"), encoding="utf-8").read()
    m = re.search(r"^A1_MD5_PREREG=([0-9a-f]{32})", txt, re.M)
    assert m, "pod_fanhead.sh carries no A1_MD5_PREREG constant"
    return m.group(1)


def test_runner_md5_is_the_ema_checkpoint():
    got = _runner_md5()
    assert got != RAW_MD5, "the runner pins the RAW ckpt_12478.pt md5 (R-A1-MD5-1)"
    assert got == EMA_MD5


@pytest.mark.parametrize("seed", ["R8_LEGAL", "R8_LEGAL_s1"])
def test_runner_md5_equals_the_x2_seam_record(seed):
    rec = os.path.join(os.path.dirname(FH), "results", "x2_pod", "seams", f"a1_seam_{seed}.manifest.json")
    if not os.path.exists(rec):
        pytest.skip("not inside the repo kit: the banked X2 seam manifest is absent")
    m = json.load(open(rec, encoding="utf-8"))
    assert m["ckpt"].endswith("/ckpt_ema_12478.pt")
    assert m["ckpt_md5"] == _runner_md5()
