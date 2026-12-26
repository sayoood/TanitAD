# HANDOFF_SHARD: ENS-SCORE AMENDMENT_1 build (2026-11-29). NOT LAUNCHED; the MM reviews, lands and launches.

## What changed (all in this folder; nothing else touched)
- **`ens_shard.py` (NEW)** numpy-only. Subcommands `split`, `check`, `merge`, `assert-seam`, `ctrl-shard`.
  - Unsharded order, quoted from source: `refe_navtest_seam.py:191-195` (export order, filtered), `:196-198` (grouped by log), `:241` (`sorted(by_log.items())`), `:272-274` (rows appended); `navtrain_scenarios.py:245` (`for tok in tokens`, inside a log); the dump order is `ens_select.py:132-134`.
  - A shard is a CONTIGUOUS run of the sorted logs. Merge = concatenation in shard order, then CHECKED against the unsharded order computed from the export; a mismatch raises.
  - Merged report: sums, maxima, `rows`, `selected_index_distinct` are recomputed. The medians and `oracle_index_*` cannot be recomputed from arrays, so the top-level value is `null` and the per-shard values sit under `*_per_shard` keys. `ade_*` are the n-weighted means of the shards' values (labelled).
- **`ens_chain.sh`**
  - `seam()` takes a log tag (:72).
  - New `run_shards()`: memgate per shard, up to 3 attempts, partial dir moved aside, marker + row check on resume.
  - New CTRL-SHARD block before `run_arm`, marker `ctrlshard.DONE`.
  - `run_arm`: split, shards, aside of stale merged outputs, merge, `assert-seam` (12,146), then `seam.DONE`.
  - Before every `stage2_sft.py` attempt: `assert-seam`; failure is `chain.FAILED seam_missing_<ARM>`. ENS1r gets all of it.
  - Exit codes of the seam are logged, never trusted; rc 2/3 (refusal, sha) fail at once.
- **`test_ens_score.py`**: +5 shard tests, and the final line now ends `passed=N`.
- **`CODE.sha256`** regenerated (ens_chain.sh, test_ens_score.py, ens_shard.py, AMENDMENT_1.md, AMENDMENT_1.sha256 added). `ens_ctrl.py`, `ens_run_seam.py`, `ens_select.py`, `ens_lib.py` are byte-unchanged.

## Verified (MEASURED, this session)
- CPU tests and mutations: see the hand-back. The mocked `run_shards` run (crash rc 137, dump-without-seam rc 1, rc 0 with no seam, corrupted shard behind a valid marker, 3 bad attempts -> `FAIL shard_.. rc 10`) behaved as designed.
- REAL-DATA merge check: the banked `work/smoke/run1` was sliced into 2 shards along the real `split` manifest; `ctrl-shard` merged them bit for bit equal on all 3 files; the swapped arm was refused and detected. This proves the MERGE, not GPU determinism.
- `run1` vs `run2` of the banked smoke: every dump array except `t_ens` (wall time) and `meta` is bit-identical; the seam differs only in `arm` (name `ens_smoke_r1` vs `_r2`). CTRL-SHARD therefore runs the shards with `--name ens_smoke_r1`.
- ⚠ UNVERIFIED: that a SHARDED GPU run reproduces run1 bit for bit. That is exactly what CTRL-SHARD measures in the chain.

## Launch (the MM; the chain resumes from markers)
1. Optional but advised: `rm E:/Projects/TanitAD-artifacts/ensscore/work/markers/tests.DONE` so the chain re-runs the unit tests incl. the 5 new ones (CPU, minutes). Without it the old marker is kept.
2. PowerShell:
```
$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{CreateFlags=[uint32]0x08000200}
Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='cmd.exe /c E:\Projects\TanitAD-artifacts\ensscore\run_ens_chain.cmd'; CurrentDirectory='E:\Projects\TanitAD-artifacts\ensscore'; ProcessStartupInformation=$si}
```
The launcher runs this staged folder in place: do not move it until `chain.DONE`.

## What `work/CHAIN.log` should show, in order
1. `chain start`; no CODE failure (sha check passes); `gate`/`tests` skipped by marker (or `unit tests rc 0: ZZENS_TESTS PASS failed=0 passed=13`).
2. `CTRL-SHARD split: ZZENS_SPLIT OK n_tokens=50 n_logs=38 n_shards=2 tokens_per_shard=[25, 25]`.
3. Per smoke shard: `memgate ... open`, `RUN shard i/2 of CTRLSHARD attempt 1`, `shard i/2 of CTRLSHARD OK by artifact: ZZENS_SHARD_CHECK OK ... "asked": 25`.
4. `ZZENS_CTRL_SHARD CTRL-SHARD PASS {"seam": true, "proposals": true, "ensemble_dump": true} (rc 0)`, then `CTRL-SHARD-REGRESSION DETECTED (FAIL as required) ... (rc 0)`. Anything else stops the chain (`chain.FAILED stage=ctrl_shard`).
5. `split ENS1: ZZENS_SPLIT OK n_tokens=12146 n_logs=136 n_shards=8`, then 8 x (`RUN shard i/8 of ENS1`, `OK by artifact`). A crash shows `NOT OK by artifact` and `moved aside`, then a re-gated attempt 2.
6. `merge ENS1 rc 0: ZZENS_MERGE OK rows=12146 shards=8`, `merged seam ENS1: ZZENS_SEAM_ASSERT OK ... "seam_rows": 12146`.
7. `ctrl ENS1 rc 0: ZZENS_CTRL ... all_pass=True`, then `RUN score ENS1 attempt 1` (never without the assert line before it). Then the same for ENS1r.

## Wall time (ESTIMATED)
Per shard ~1,500 rows: C1-only seam ran 2.25 s/row (27,375 s / 12,146); the smoke ENS seam 2.8 s/row (140.6 s / 50); starved ENS 12.9 s/row (5,609 s / 434). Expect ~1.0-1.3 h per shard unstarved + ~2 min model load: **~8-10.5 h per arm** for the 8 shards. CTRL-SHARD ~6-8 min. Partial dirs left as `*.aside_<ts>` under `work/ens_*/shards/` and `work/smoke/shard/` are small; delete them by literal path after `chain.DONE`.
