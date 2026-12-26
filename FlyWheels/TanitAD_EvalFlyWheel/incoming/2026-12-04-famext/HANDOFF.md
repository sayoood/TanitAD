# HANDOFF famext (DISTANCE KEEPING + STRATEGIC + CAP-5 labels) -- 2026-12-04

## Done and verified (dev box, CPU)
`tests/test_famext.py` ZZFAMEXT PASS 8/8; REFe `test_strategic_family.py` ZZSTRAT PASS 9/9 (needs the whole REFe eval/ dir, e.g. `refe_navtest_seam`, `eval_checkpoint`); X2_VERDICT.json byte-identical original vs patched (with and without the famext flags), sha256 ab69a937...0395. Logs in `logs/`. Details and gaps: `README.md`.

## What the MM must land (repo paths <= 200 chars; longest is ~105)
Base `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-04-famext/`:
| from package | to |
|---|---|
| `code/famext.py`, `code/famext_read.py` | `code/` |
| `code/x2_read_famext.py` + `.diff` (a patched COPY; to apply it, land it over `.../2026-12-02-nt-a1-navtest-read/code/x2_read.py` only after you decide, the diff is 15 added lines) | `code/` |
| `tests/test_famext.py`, `tests/_ref/taniteval/**` (pinned copies of ci.py, progress.py, lead_metrics.py, adapters/navsim_ci.py from mirror tip; shas in `logs/ref_pins_sha256.txt`; `__init__.py` is a test-only stub) | `tests/` |
| `README.md`, `HANDOFF.md`, `logs/*`, `fixture_out/*.json` (the 30-token smoke read, 85 KB each) | root |
Decisions: (1) `LEAVE_ACC` 1.0 for "accelerates away" is mine, confirm; (2) whether to fix the stale "STRATEGIC UNAVAILABLE" line in `x2_read.py` `families` text (it changes the verdict JSON bytes); (3) `trajectory` vs export mismatch (README gap 1) needs a pod-side frame check before any n is quoted.
Do NOT run `pytest` in this folder from a tree where `taniteval` is already imported from elsewhere: the stub package is path-extended via TANITAD_REPO.

## Pod-side read (needs a PI go: it reads NAVSIM metric caches; no GPU)
CPU only, one process, ~0.1 s per token for the cache decode (ESTIMATED 25-30 min for 12,146 tokens x 2 seams, not measured at scale). Free commit >= 5.5 GB on the dev box. On the pod:
```
export TANITEVAL_ROOT=<repo>/taniteval   # holds taniteval/lead_metrics.py and adapters/navsim_ci.py
export REFE_EVAL_DIR=<REFe eval/>  TANITAD_REPO=<repo with stack/ and taniteval/>  CUDA_VISIBLE_DEVICES=
python code/famext_read.py read --inputs /workspace/r8ns/navtest/inputs/navtest_inputs.json.gz \
  --arm A1=/workspace/r8ns/nt/x2x3/navtest/a1/bridge_navtest/seam_R8_LEGAL.npz --base A0=/workspace/r8ns/nt/x2x3/navtest/a0/bridge_navtest/seam_R8_LEGAL.npz \
  --cache-dir /workspace/r8ns/navtest/nsexp/w3_navtest_v1/metric_cache_navtest --layout nested --out FAMEXT_s0.json   # repeat with the _s1 seams
```
or add the four `--famext-*` flags to the patched `x2_read_famext.py read` to get `X2_FAMEXT.json` beside the verdict. Status must read `OK` (full split); a failed control reads `INVALID` with no table. Pull only the JSON (~1 MB).

## Deletions (PI rule 2026-11-07; all my own, re-creatable from the pod / mirror, nothing banked-only)
Deleted by literal path under C:/Users/Admin/famext_work/: src (0.6 MB), fix (38.2 MB: pulled navtest_inputs, 4 seams, 8 score files, 30 caches; source on pod /workspace/r8ns), ref (0.1 MB), repo_export (36.9 MB, git archive of the mirror), refe_export (18.0 MB, git archive), bi (0.4 MB, byte-identity scratch), out (0.2 MB; the two fixture JSONs are kept in package/fixture_out), scratch_a..f.py. Kept: package/ only. Nothing was written to E:. Nothing deleted in the session scratchpad.
Not reproducible now without re-pulling: the byte-identity run and the fixture read (inputs sha256 in logs/fixture_input_sha256.txt).
