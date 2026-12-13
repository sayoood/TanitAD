"""Tests of close_s3_pins.py on a MINI tree (launch_gate.py, build_r10s3_argv.py, s3_premises.py, runs.d copied from the real repo) -- never the repo itself.

Every refusal test asserts the tree is byte-identical afterwards (nothing is written unless every check passes); the happy paths assert the pins, CRLF preservation, both
manifests, idempotence, and that the argv builder's --check is silent.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
REPO = Path(os.environ.get("S3_REPO_TREE") or HERE.parents[5])   # S3_REPO_TREE: run the test from outside the repo (the MM runs it in the repo, where parents[5] is the root)
TOOL = HERE.parents[1] / "close_s3_pins.py"
GATE = "stack/scripts/launch_gate.py"
BUILDER = "stack/scripts/build_r10s3_argv.py"
PREM = "FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-s3fam/code/s3_premises.py"
MD5_S, MD5_H = "a" * 32, "b" * 32
TRACKED = (GATE, BUILDER, PREM)


def _reopen(t: Path) -> None:
    """The mini tree starts in the OPEN state whatever state the repo is in (after the MM closed the pins the repo copy is filled): every pin back to None, the generated manifests removed."""
    import re
    for rel, pats in ((GATE, [(rb"^(R10S3_ADMITTED_S2(?:: [^=\r\n]+?)? = )(\([^)\r\n]*\)|None)", rb"\1None"),
                              (rb"^(_R10S3_(?:PREREG_BLOB|COST_CAP|STR_LABELS_MD5|HIER_CONST_MD5)(?:: [^=\r\n]+?)? = )(\"[^\"\r\n]*\"|None)", rb"\1None"),
                              (rb"^(_R10S3_FIXED_DOSE(?:: [^=\r\n]+?)? = )\{[^}\r\n]*\}", rb'\1{"r10wps": None, "r10bev": None}')]),
                      (PREM, [(rb"^(CONST_TABLE_MD5(?:: [^=\r\n]+?)? = )(\"[^\"\r\n]*\"|None)", rb"\1None")])):
        b = (t / rel).read_bytes()
        for pat, rep in pats:
            b = re.sub(pat, rep, b, flags=re.M)
        (t / rel).write_bytes(b)
    for p in (t / "stack/ops/runs.d").glob("nt-r10s3*-s*.argv.json"):
        p.unlink()


def _mini(tmp: Path) -> Path:
    t = tmp / "tree"
    for rel in TRACKED:
        (t / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / rel, t / rel)
    shutil.copytree(REPO / "stack/ops/runs.d", t / "stack/ops/runs.d")
    _reopen(t)
    return t


def _snap(t: Path) -> dict:
    return {p.relative_to(t).as_posix(): p.read_bytes() for p in sorted(t.rglob("*")) if p.is_file()}


def _card(tmp: Path, sealed: bool = True, tamper: bool = False) -> Path:
    d = tmp / "card"
    d.mkdir(exist_ok=True)
    c = d / "PREREG_R10S3.md"
    c.write_bytes(b"# PREREG R10-S3 - rehearsal copy  **SEALED 2026-12-14 by the MM**\nbody\n" if sealed else b"# PREREG R10-S3 **DRAFT for the MM to seal. NOT SEALED.**\nbody\n")
    (d / "PREREG_R10S3.sha256").write_text(f"{hashlib.sha256(c.read_bytes()).hexdigest()}  PREREG_R10S3.md\n", encoding="utf-8")
    if tamper:
        c.write_bytes(c.read_bytes() + b"x\n")
    return c


def _run(t: Path, card: Path, *extra: str, adm: str = "none", s: str = MD5_S, h: str = MD5_H) -> subprocess.CompletedProcess:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, str(TOOL), "--tree", str(t), "--admitted", adm, "--prereg", str(card), "--str-labels-md5", s, "--hier-const-md5", h, *extra],
                          capture_output=True, text=True, encoding="utf-8", env=env)


def _eols(b: bytes) -> tuple[int, int]:
    return b.count(b"\r\n"), b.count(b"\n") - b.count(b"\r\n")


def _tail(p: subprocess.CompletedProcess) -> str:
    return (p.stdout + p.stderr)[-1500:]


@pytest.fixture(scope="module")
def minitree(tmp_path_factory):
    return tmp_path_factory.mktemp("mini")


def _fresh(tmp_path) -> Path:
    return _mini(tmp_path)


def test_outcome_none_closes_pins_keeps_eols_writes_manifests(tmp_path):
    t = _fresh(tmp_path)
    before = _snap(t)
    card = _card(tmp_path)
    r = _run(t, card, "--cost-cap", "11.5")
    assert r.returncode == 0, _tail(r)
    after = _snap(t)
    for rel in (GATE, PREM):
        assert after[rel] != before[rel]
        crlf0, lf0 = _eols(before[rel])
        assert _eols(after[rel]) == (crlf0, lf0), f"{rel}: line endings changed"
        assert len(after[rel].split(b"\n")) == len(before[rel].split(b"\n"))
    g = after[GATE].decode()
    assert "R10S3_ADMITTED_S2: tuple | None = ()" in g
    assert f'_R10S3_STR_LABELS_MD5: str | None = "{MD5_S}"' in g and f'_R10S3_HIER_CONST_MD5: str | None = "{MD5_H}"' in g
    assert '_R10S3_COST_CAP: str | None = "11.5"' in g
    blob = hashlib.sha1(b"blob %d\0" % card.stat().st_size + card.read_bytes()).hexdigest()
    assert f'_R10S3_PREREG_BLOB: str | None = "{blob}"' in g
    assert '{"r10wps": None, "r10bev": None}' in g                              # a none outcome leaves the dose pins alone
    assert f'CONST_TABLE_MD5: str | None = "{MD5_H}"' in after[PREM].decode()
    new = sorted(set(after) - set(before))
    assert new == ["stack/ops/runs.d/nt-r10s3f-s0.argv.json", "stack/ops/runs.d/nt-r10s3h-s0.argv.json"]
    assert "STILL-OPEN" in r.stdout and "R10S3-COSTCAP" not in r.stdout.split("STILL-OPEN")[1]


def test_outcome_r10bev_pins_dose_and_manifests_carry_it(tmp_path):
    t = _fresh(tmp_path)
    card = _card(tmp_path)
    r = _run(t, card, "--dose", "r10bev=18.0", adm="r10bev")
    assert r.returncode == 0, _tail(r)
    g = (t / GATE).read_bytes().decode()
    assert 'R10S3_ADMITTED_S2: tuple | None = ("r10bev",)' in g
    assert '"r10bev": "18.0"' in g
    h = (t / "stack/ops/runs.d/nt-r10s3h-s0.argv.json").read_text(encoding="utf-8")
    assert '"--w-r10-bev-sem"' in h and '"18.0"' in h and "--r10-bev-share-target" not in h
    assert "R10S3-COSTCAP" in r.stdout.split("STILL-OPEN")[1]                   # no --cost-cap given: the PI's item stays open, by design


@pytest.mark.parametrize("adm,extra", [("none", ()), ("r10bev", ("--dose", "r10bev=18.0"))])
def test_idempotent_second_call_changes_nothing(tmp_path, adm, extra):
    t = _fresh(tmp_path)
    card = _card(tmp_path)
    assert _run(t, card, *extra, adm=adm).returncode == 0
    snap = _snap(t)
    r = _run(t, card, *extra, adm=adm)
    assert r.returncode == 0, _tail(r)
    assert _snap(t) == snap
    assert "OPEN->" not in r.stdout and r.stdout.count(" SAME ") >= 5


@pytest.mark.parametrize("w,ok", [("16.5", True), ("23.1", True), ("16.4", False), ("23.2", False), ("0", False), ("1.0", False), ("93.4", False)])
def test_dose_bounds_are_the_sealed_clamp(tmp_path, w, ok):
    t = _fresh(tmp_path)
    r = _run(t, _card(tmp_path), "--dose", f"r10bev={w}", "--dry-run", adm="r10bev")
    assert (r.returncode == 0) == ok, _tail(r)
    if not ok:
        assert ("REFUSED[DOSE-BOUNDS]" in r.stdout) or ("REFUSED[DOSE-SUPERFLUOUS]" in r.stdout), _tail(r)


def _refused(tmp_path, code, *extra, adm="none", card=None, s=MD5_S, h=MD5_H, tree=None):
    t = tree or _fresh(tmp_path)
    before = _snap(t)
    r = _run(t, card or _card(tmp_path), *extra, adm=adm, s=s, h=h)
    assert r.returncode == 2 and f"REFUSED[{code}]" in r.stdout, _tail(r)
    assert _snap(t) == before, "a refusal must write nothing"


def test_refusals(tmp_path):
    (tmp_path / "a").mkdir()
    _refused(tmp_path / "a", "BAD-MD5", s="xyz")
    (tmp_path / "b").mkdir()
    _refused(tmp_path / "b", "BAD-MD5", h="A" * 32)                              # uppercase is not the gate's form
    (tmp_path / "c").mkdir()
    _refused(tmp_path / "c", "DOSE-MISSING", adm="r10bev")
    (tmp_path / "d").mkdir()
    _refused(tmp_path / "d", "DOSE-SUPERFLUOUS", "--dose", "r10bev=18.0", adm="none")
    (tmp_path / "e").mkdir()
    _refused(tmp_path / "e", "DOSE-BOUNDS", "--dose", "r10bev=24.0", adm="r10bev")
    (tmp_path / "f").mkdir()
    _refused(tmp_path / "f", "BAD-ADMITTED", adm="r10bev,nonsense")
    (tmp_path / "g").mkdir()
    _refused(tmp_path / "g", "BAD-COST-CAP", "--cost-cap", "ten")
    (tmp_path / "h").mkdir()
    _refused(tmp_path / "h", "UNSEALED", card=_card(tmp_path / "h", sealed=False))
    (tmp_path / "i").mkdir()
    _refused(tmp_path / "i", "UNSEALED", card=_card(tmp_path / "i", tamper=True))
    (tmp_path / "j").mkdir()
    c = _card(tmp_path / "j")
    (c.parent / "PREREG_R10S3.sha256").unlink()
    _refused(tmp_path / "j", "UNSEALED", card=c)


def test_refuses_a_pin_filled_with_another_value_and_writes_nothing(tmp_path):
    t = _fresh(tmp_path)
    card = _card(tmp_path)
    assert _run(t, card).returncode == 0
    snap = _snap(t)
    r = _run(t, card, h="c" * 32)
    assert r.returncode == 2 and "REFUSED[PIN-CONFLICT]" in r.stdout and "_R10S3_HIER_CONST_MD5" in r.stdout, _tail(r)
    assert _snap(t) == snap
    r = _run(t, card, adm="r10bev", *("--dose", "r10bev=18.0"))                  # admitted () is filled: a different outcome is a conflict, not an overwrite
    assert r.returncode == 2 and "REFUSED[PIN-CONFLICT]" in r.stdout and "R10S3_ADMITTED_S2" in r.stdout, _tail(r)
    assert _snap(t) == snap


def test_refuses_a_dose_that_differs_from_the_filled_dose_pin(tmp_path):
    t = _fresh(tmp_path)
    card = _card(tmp_path)
    assert _run(t, card, "--dose", "r10bev=18.0", adm="r10bev").returncode == 0
    snap = _snap(t)
    r = _run(t, card, "--dose", "r10bev=19.0", adm="r10bev")
    assert r.returncode == 2 and ("REFUSED[BUILDER]" in r.stdout or "REFUSED[PIN-CONFLICT]" in r.stdout), _tail(r)
    assert _snap(t) == snap


def test_exactly_once_match_refuses_a_duplicated_pin_line(tmp_path):
    t = _fresh(tmp_path)
    p = t / GATE
    b = p.read_bytes()
    line = [ln for ln in b.split(b"\n") if ln.startswith(b"_R10S3_STR_LABELS_MD5")][0]
    p.write_bytes(b.replace(line + b"\n", line + b"\n" + line + b"\n", 1))
    _refused(tmp_path, "MULTI-MATCH", tree=t)


def test_exactly_once_match_refuses_a_missing_pin_line(tmp_path):
    t = _fresh(tmp_path)
    p = t / PREM
    p.write_bytes(p.read_bytes().replace(b"CONST_TABLE_MD5: str | None = None", b"CONST_TABLE_MD5_X: str | None = None", 1))
    _refused(tmp_path, "NO-MATCH", tree=t)


def test_dry_run_writes_nothing(tmp_path):
    t = _fresh(tmp_path)
    before = _snap(t)
    r = _run(t, _card(tmp_path), "--dry-run")
    assert r.returncode == 0 and "DRY-RUN" in r.stdout and "OPEN->" in r.stdout, _tail(r)
    assert _snap(t) == before


# ---- MM 2026-12-13 ------------------------------------------------------------------------------------------------------------
def _titled(tmp: Path, title: str) -> Path:
    d = tmp / "card2"
    d.mkdir(exist_ok=True)
    c = d / "PREREG_R10S3.md"
    c.write_bytes((title + "\nbody\n").encode("utf-8"))
    (d / "PREREG_R10S3.sha256").write_text(f"{hashlib.sha256(c.read_bytes()).hexdigest()}  PREREG_R10S3.md\n", encoding="utf-8")
    return c


@pytest.mark.parametrize("title", ["# PREREG R10-S3 \u2014 DRAFT \u2192 to be SEALED by the MM \u2b50", "# PREREG R10-S3 \u2014 NOT SEALED \u2192 \u2b50", "# PREREG R10-S3 \u2014 \u2b50"])
def test_a_card_that_is_not_sealed_is_refused_by_name_whatever_characters_its_title_holds(tmp_path, title):
    """The real card's title holds characters a Windows console cannot print: the refusal must still be printed (UTF-8) and nothing written."""
    _refused(tmp_path, "UNSEALED", card=_titled(tmp_path, title))


def test_a_sealed_card_with_such_a_title_closes_the_pins(tmp_path):
    t = _fresh(tmp_path)
    r = _run(t, _titled(tmp_path, "# PREREG R10-S3 \u2014 R10-H \u2192 R10-F \u2b50 SEALED 2026-12-14"))
    assert r.returncode == 0 and "CHECK silent" in r.stdout, _tail(r)
