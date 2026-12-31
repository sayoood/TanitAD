"""Tests for dev/ship_wp10.sh on a tiny throw-away git repo (Git bash). Whole file, one process:
C:/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=C:/Users/Admin/wp10prep/bt_<n> <this file>"""
import hashlib
import subprocess
import tarfile
from pathlib import Path

import pytest

BASH = r"C:\Program Files\Git\bin\bash.exe"
SHIP = Path(__file__).resolve().parents[1] / "dev" / "ship_wp10.sh"


def git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=false", "-c", "user.name=t", "-c", "user.email=t@t", *a], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"; r.mkdir(); git(r, "init", "-q")
    for rel, data in {"stack/scripts/a.py": b"print(1)\r\nx\r\n", "stack/tanitad/b.py": b"b\n", "stack/experiments/big.bin": b"\0" * 50, "other/c.txt": b"c"}.items():
        p = r / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(data)
    git(r, "add", "-A"); git(r, "commit", "-q", "-m", "x")
    return r


def ship(repo, commit, out):
    return subprocess.run([BASH, str(SHIP), commit, str(out)], env={**__import__("os").environ, "REPO": str(repo)}, capture_output=True, text=True, encoding="utf-8", timeout=120)


def test_ship_builds_tar_and_blob_list_excluding_experiments(repo, tmp_path):
    c = git(repo, "rev-parse", "HEAD")
    p = ship(repo, c, tmp_path / "o")
    assert p.returncode == 0 and f"ZZSHIP_OK {c[:12]} files=2" in p.stdout, p.stdout
    tsv = (tmp_path / "o" / f"wp10_tools_blobs_{c[:12]}.tsv").read_text().splitlines()
    assert [l.split(" ", 1)[1] for l in tsv] == ["stack/scripts/a.py", "stack/tanitad/b.py"]
    with tarfile.open(tmp_path / "o" / f"wp10_tools_{c[:12]}.tar") as t:
        names = sorted(m.name for m in t.getmembers() if m.isfile())
        assert names == ["TREE_COMMIT.txt", "stack/scripts/a.py", "stack/tanitad/b.py"]
        data = t.extractfile("stack/scripts/a.py").read()
    assert data == b"print(1)\r\nx\r\n"                                   # CRLF bytes untouched (autocrlf off)
    assert tsv[0].split(" ")[0] == hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    assert t.name and not list((tmp_path / "o").glob(".wp10_ship_scratch*"))   # its own scratch is gone


def test_ship_refusals(repo, tmp_path):
    c = git(repo, "rev-parse", "HEAD")
    assert "ZZSHIP_REFUSE_commit_not_40" in ship(repo, c[:12], tmp_path / "o").stdout
    assert "ZZSHIP_REFUSE_no_such_commit" in ship(repo, "0" * 40, tmp_path / "o").stdout
    assert ship(repo, c, tmp_path / "o").returncode == 0
    assert "ZZSHIP_REFUSE_target_exists" in ship(repo, c, tmp_path / "o").stdout     # never overwrites
