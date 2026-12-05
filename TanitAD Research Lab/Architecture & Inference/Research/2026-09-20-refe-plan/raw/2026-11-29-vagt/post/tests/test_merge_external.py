import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import merge_external as M  # noqa: E402


def _w(p, d):
    p.write_text(json.dumps(d))
    return p


def test_merge_ok_and_provenance(tmp_path):
    a = _w(tmp_path / "a.json", {"CTRL-ID": "PASS", "C-SHUF": "PASS"})
    b = _w(tmp_path / "b.json", {"CTRL-T": "PASS"})
    m, prov = M.merge(a, b, tmp_path / "o" / "m.json")
    assert m == {"CTRL-ID": "PASS", "C-SHUF": "PASS", "CTRL-T": "PASS"}
    assert json.loads((tmp_path / "o" / "m.json").read_text()) == m      # flat: no provenance key inside
    assert prov["a_sha256"] == hashlib.sha256(a.read_bytes()).hexdigest() and prov["b_sha256"] == hashlib.sha256(b.read_bytes()).hexdigest()
    assert (tmp_path / "o" / "m.json.provenance.json").exists()


def test_empty_b_is_ok(tmp_path):      # CTRL-T PARTIAL/PENDING is omitted by confirm -> {}
    m, _ = M.merge(_w(tmp_path / "a.json", {"CTRL-ID": "PASS"}), _w(tmp_path / "b.json", {}), tmp_path / "m.json")
    assert m == {"CTRL-ID": "PASS"}


def test_equal_collision_accepted(tmp_path):
    m, prov = M.merge(_w(tmp_path / "a.json", {"CTRL-T": "PASS"}), _w(tmp_path / "b.json", {"CTRL-T": "PASS"}), tmp_path / "m.json")
    assert prov["shared_equal_keys"] == ["CTRL-T"]


def test_collision_with_different_value_fails(tmp_path):
    a = _w(tmp_path / "a.json", {"CTRL-T": "PASS"})
    b = _w(tmp_path / "b.json", {"CTRL-T": "FAIL"})
    with pytest.raises(SystemExit, match="REFUSED key collision"):
        M.merge(a, b, tmp_path / "m.json")
    assert not (tmp_path / "m.json").exists()
    assert M.main(["--a", str(a), "--b", str(_w(tmp_path / "c.json", {"CTRL-T": "PASS"})), "--out", str(tmp_path / "ok.json")]) == 0


def test_non_flat_refused(tmp_path):
    with pytest.raises(SystemExit):
        M.merge(_w(tmp_path / "a.json", {"x": {"y": 1}}), _w(tmp_path / "b.json", {}), tmp_path / "m.json")
