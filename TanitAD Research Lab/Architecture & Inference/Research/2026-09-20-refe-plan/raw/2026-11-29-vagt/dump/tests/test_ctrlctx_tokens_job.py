"""CPU tests of the CTRL-CTX hc40 token rule and the job filter (2026-11-30).
Run: CUDA_VISIBLE_DEVICES=-1 VAGT_DUMP_FIXTURE=1 python -m pytest vagt/dump/tests -q   (whole directory)"""
import copy
import hashlib
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["VAGT_DUMP_FIXTURE"] = "1"
DUMP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DUMP))
import pytest  # noqa: E402

import ctrlctx_job as J  # noqa: E402
import vagt_dump as D  # noqa: E402

KEYS = [(f"log{i % 4}", f"{i:016x}") for i in range(40)]


def write_list(p, keys):
    p.write_bytes(("\n".join(f"{a} {b}" for a, b in keys) + "\n").encode())
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rank(k):
    return hashlib.sha256(f"{k[0]}/{k[1]}".encode()).hexdigest()


def test_hc40_rule_is_the_8_smallest_sha_and_deterministic(tmp_path):
    p = tmp_path / "l.txt"
    sh = write_list(p, KEYS)
    a = D.ctrlctx_tokens_hc40(str(p), sh)
    assert len(a) == 8 and len(set(a)) == 8 and a == D.ctrlctx_tokens_hc40(str(p), sh)
    assert a == sorted(KEYS, key=rank)[:8]
    assert a == D.ctrlctx_tokens_hc40(str(p), sh) and max(map(rank, a)) < min(rank(k) for k in KEYS if k not in a)


def test_hc40_rule_refuses_a_tampered_list(tmp_path):
    p = tmp_path / "l.txt"
    sh = write_list(p, KEYS)
    p.write_bytes(p.read_bytes().replace(b"log1", b"log9", 1))
    with pytest.raises(D.Refused):
        D.ctrlctx_tokens_hc40(str(p), sh)


def test_hc40_rule_on_the_real_card_list_matches_expected_file_and_regression_arm_fails():
    exp = Path("F:/vagt_run/inputs/CTRLCTX_TOKENS_EXPECTED.txt")
    if not exp.is_file():
        pytest.skip("expected file not built")
    want = [tuple(ln.split()) for ln in exp.read_text().splitlines() if ln.strip()]
    got = D.ctrlctx_tokens_hc40()
    assert got == want and len(got) == 8
    full = [tuple(ln.split()) for ln in open(D.HC40_LIST, encoding="utf-8") if ln.strip()]
    largest = sorted(full, key=rank)[-8:]                          # deliberate regression: the 8 LARGEST must NOT equal the expected set
    assert set(largest) != set(want)


def _fixture(tmp_path, root="/fr"):
    keys, logs, cmds, paths, fidx = KEYS[:12], {}, {}, {}, {}
    for lg, t in keys:
        logs.setdefault(lg, []).append(t)
        rel = [f"{lg}/{t}/c{j}.jpg" for j in range(4)]
        fidx.setdefault(lg, {})[t] = rel
        paths[f"{lg}/{t}"] = [f"{root}/{r}" for r in rel]
        cmds[f"{lg}/{t}"] = [0.0, 1.0, 0.0, 0.0]
    job = {"frames": root, "route": "metadata", "logs": [{"log": lg, "db": "x.pkl", "split": "hc40", "tokens": sorted(tk)} for lg, tk in logs.items()]}
    return job, cmds, paths, fidx, keys


def test_filter_job_keeps_exactly_the_8(tmp_path):
    job, cmds, paths, fidx, keys = _fixture(tmp_path)
    j8, c8, p8 = J.filter_job(job, cmds, paths, keys[:8], fidx, "/fr", check_exist=False)
    assert sum(len(e["tokens"]) for e in j8["logs"]) == 8 and len(c8) == 8 == len(p8)
    assert all(c8[k] == cmds[k] and p8[k] == paths[k] for k in c8)


def test_filter_job_refuses_9_tokens_missing_token_bad_path_and_missing_file(tmp_path):
    job, cmds, paths, fidx, keys = _fixture(tmp_path)
    with pytest.raises(J.JobRefused):
        J.filter_job(job, cmds, paths, keys[:9], fidx, "/fr", check_exist=False)
    with pytest.raises(J.JobRefused):
        J.filter_job(job, cmds, paths, keys[:7] + [("nolog", "0" * 16)], fidx, "/fr", check_exist=False)
    p2 = copy.deepcopy(paths)
    p2[f"{keys[0][0]}/{keys[0][1]}"][2] = "/fr/other.jpg"
    with pytest.raises(J.JobRefused):
        J.filter_job(job, cmds, p2, keys[:8], fidx, "/fr", check_exist=False)
    p3 = copy.deepcopy(paths)
    p3[f"{keys[0][0]}/{keys[0][1]}"].pop()
    with pytest.raises(J.JobRefused):
        J.filter_job(job, cmds, p3, keys[:8], fidx, "/fr", check_exist=False)
    with pytest.raises(J.JobRefused):                              # frames that do not exist on disk
        J.filter_job(job, cmds, paths, keys[:8], fidx, "/fr", check_exist=True)
