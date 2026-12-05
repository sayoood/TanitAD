"""test_r9e3_fresh_ids.py -- ``stack/ops/r9e3_read/r9e3_fresh_ids.py``: sha12 -> raw clip id against the programme's corpus index; refuses on any miss / collision / mismatch.  CPU, no download.
hold_r9_h2cn9_gather, 2026-11-30.  The last test reads the REAL banked lists and the real local index (SMOKE; skips where absent) and is labelled so."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "ops" / "r9e3_read"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

import r9e3_fresh_ids as FI  # noqa: E402


def _case(n=8):
    ids = [f"clip-{i:04d}-aaaa" for i in range(40)]
    index = pd.DataFrame({"clip_is_valid": [True] * 40, "chunk": [i // 4 for i in range(40)], "split": ["train"] * 40}, index=pd.Index(ids, name="clip_id"))
    pick = ids[3:3 + n]
    final = {"n": n, "sha12": sorted(FI.sha12_of(c) for c in pick)}
    by = {FI.sha12_of(c): c for c in pick}
    cand = {"candidates_sha12": [{"sha12": d, "chunk": int(index.loc[by[d], "chunk"]), "rank": i, "rig": "B"} for i, d in enumerate(final["sha12"])] + [{"sha12": "f" * 12, "chunk": 0, "rank": 99}]}
    man = {"rows": [{"sha12": d, "chunk": int(index.loc[by[d], "chunk"]), "mp4_bytes": 1000 + i, "ego_bytes": 10 * (i + 1)} for i, d in enumerate(final["sha12"])]}
    return index, final, cand, man, by


def test_resolves_with_a_known_answer_and_size_estimate():
    index, final, cand, man, by = _case()
    r = FI.resolve(index, final, cand, man)
    assert r["n_resolved"] == 8 and r["n_listed"] == 8 and [x["clip_id"] for x in r["rows"]] == [by[d] for d in final["sha12"]]
    assert r["payload_bytes"] == sum(1000 + i + 10 * (i + 1) for i in range(8))                       # sum(mp4 + ego), by hand
    assert r["n_chunks"] == len({x["chunk"] for x in r["rows"]}) and r["estimated_download_bytes"] == r["payload_bytes"] + r["n_chunks"] * FI.INTRINSICS_BYTES_PER_CHUNK


def test_refusals():
    index, final, cand, man, by = _case()
    with pytest.raises(SystemExit):                                              # MISS: a digest no index clip hashes to
        FI.resolve(index, {**final, "sha12": final["sha12"][:-1] + ["0" * 12]}, cand, man)
    with pytest.raises(SystemExit):                                              # COLLISION: two index clips share the digest (forced through the digest function)
        FI.resolve(index, final, cand, man, digest=lambda c: FI.sha12_of(c) if c != "clip-0010-aaaa" else FI.sha12_of("clip-0003-aaaa"))
    with pytest.raises(SystemExit):                                              # duplicate in the list
        FI.resolve(index, {**final, "sha12": final["sha12"] + final["sha12"][:1], "n": 9}, cand, man)
    with pytest.raises(SystemExit):                                              # count != the list's own n
        FI.resolve(index, {**final, "n": 9}, cand, man)
    bad_chunk = {"candidates_sha12": [{**r, "chunk": r["chunk"] + 1} if i == 0 else r for i, r in enumerate(cand["candidates_sha12"])]}
    with pytest.raises(SystemExit):                                              # the index chunk disagrees with the banked candidate's
        FI.resolve(index, final, bad_chunk, man)
    inv = index.copy()
    inv.loc[by[final["sha12"][0]], "clip_is_valid"] = False
    with pytest.raises(SystemExit):
        FI.resolve(inv, final, cand, man)
    with pytest.raises(SystemExit):                                              # not a candidate / no size row
        FI.resolve(index, final, {"candidates_sha12": cand["candidates_sha12"][1:]}, man)
    with pytest.raises(SystemExit):
        FI.resolve(index, final, cand, {"rows": man["rows"][1:]})
    assert FI.resolve(index, final, cand, man)["n_resolved"] == 8                # the control: the untouched inputs pass


def test_cli_writes_raw_ids_only_to_out_and_prints_counts(tmp_path, capsys):
    index, final, cand, man, by = _case()
    sd = tmp_path / "select"
    sd.mkdir()
    (sd / "final_ids_fresh_sha12.json").write_text(json.dumps(final))
    (sd / "candidates_sha12.json").write_text(json.dumps(cand))
    (sd / "fetch_manifest_sha12.json").write_text(json.dumps(man))
    index.to_parquet(tmp_path / "ci.parquet")
    out = tmp_path / "o" / "ids.json"
    assert FI.main(["--clip-index", str(tmp_path / "ci.parquet"), "--select-dir", str(sd), "--out", str(out)]) == 0
    got = json.loads(out.read_text())
    assert [g["clip_id"] for g in got] == [by[d] for d in final["sha12"]] and all(set(g) == {"clip_id", "sha12", "chunk", "rank"} for g in got)
    printed = capsys.readouterr().out
    assert "resolved 8/8" in printed and not any(c in printed for c in by.values())           # counts only: no raw id on stdout
    (sd / "final_ids_fresh_sha12.json").write_text(json.dumps({**final, "sha12": final["sha12"][:-1] + ["0" * 12]}))
    with pytest.raises(SystemExit):
        FI.main(["--clip-index", str(tmp_path / "ci.parquet"), "--select-dir", str(sd), "--out", str(tmp_path / "o2" / "ids.json")])
    assert not (tmp_path / "o2").exists()                                                        # nothing written on a refusal


def test_SMOKE_real_banked_lists_resolve_300_of_300_against_the_local_corpus_index():
    idx = Path("C:/Users/Admin/tanitad-data/physicalai/clip_index.parquet")
    sd = Path("C:/Users/Admin/refcv8_pf/refcv9_l1c/select")
    if not (idx.is_file() and (sd / "final_ids_fresh_sha12.json").is_file()):
        pytest.skip("the corpus index / banked sha12 lists are not on this machine")
    ld = lambda n: json.loads((sd / n).read_text(encoding="utf-8"))          # noqa: E731
    r = FI.resolve(pd.read_parquet(idx), ld("final_ids_fresh_sha12.json"), ld("candidates_sha12.json"), ld("fetch_manifest_sha12.json"))
    assert r["n_resolved"] == 300 == r["n_listed"] and r["index_rows"] == 306152
    assert 4.0e9 < r["payload_bytes"] < 4.5e9 and r["n_chunks"] == 286
