"""Every checkpoint write in refc_v3_train.py goes through ``atomic_torch_save`` (PI go 2026-12-01).

A bare ``torch.save(<ckpt>, path)`` writes in place, so a SIGKILL mid-write leaves a truncated ``ckpt.pt`` that
the supervisor's relaunch cannot resume from (the host OOM killer killed E3 twice). The pin is an AST walk
(no grep), with a mutation arm: restoring ONE bare site in a copy of the source must turn it RED.
"""
from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "scripts" / "refc_v3_train.py"
MIN_SITES = 9      # bn_recalib x2, EMA model-only, resume B1 re-save, ckpt_0, ckpt.pt, full-state, milestone, B1 re-save


def _scan(source: str):
    tree = ast.parse(source)
    bare, atomic, imported = [], [], False
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute) and f.attr == "save" and isinstance(f.value, ast.Name) and f.value.id == "torch":
                bare.append(n.lineno)
            if isinstance(f, ast.Name) and f.id == "_atomic_save":
                atomic.append(n.lineno)
        if isinstance(n, ast.ImportFrom) and n.module == "tanitad.train.ckpt_io":
            imported = imported or any(a.name == "atomic_torch_save" and a.asname == "_atomic_save" for a in n.names)
    return bare, atomic, imported


def test_no_bare_torch_save_remains():
    bare, atomic, imported = _scan(SRC.read_text(encoding="utf-8"))
    assert bare == [], "bare torch.save( at lines %s: route through _atomic_save" % bare
    assert imported, "_atomic_save is not imported from tanitad.train.ckpt_io"
    assert len(atomic) >= MIN_SITES, "only %d atomic sites (expected >= %d)" % (len(atomic), MIN_SITES)


def test_ckpt_pt_main_save_is_atomic():
    """The three writers of ``ck`` (the resumable ckpt.pt) specifically."""
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    hits = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
            and n.func.id == "_atomic_save" and len(n.args) == 2
            and isinstance(n.args[1], ast.Name) and n.args[1].id == "ck"]
    assert len(hits) == 3, hits


def test_mutation_restoring_one_bare_site_goes_red():
    src = SRC.read_text(encoding="utf-8")
    needle = '_atomic_save({"model": model.state_dict(), "step": 0}'
    assert src.count(needle) == 1
    mutant = src.replace(needle, 'torch.save({"model": model.state_dict(), "step": 0}')
    bare, _, _ = _scan(mutant)
    assert len(bare) == 1, "the pin cannot see a restored bare site"
    clean_bare, _, _ = _scan(src)
    assert clean_bare == []
