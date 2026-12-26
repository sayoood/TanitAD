# HANDOFF ADD175_N2 (4 x 10 re-encode + read), written 2026-12-05 ~23:15 box-2 local time (22:15Z)
## State
* Note `PREREG_V8F_PROOF_ADD175_N2.md` (sha256 7503bca7..., unedited). Built, tested (CPU), shipped, LAUNCHED 2026-12-05T22:57:06Z (box-2 local 23:57:06). Launcher pid 27428; log `D:\tanitad\encdist\logs\n2.log`; step logs `D:\tanitad\encdist\logs\n2_<step>.log` (first: `n2_reencode4_E0.log`, was loading weights, python pid 20312). Lock `C:/Users/Admin/box2_ship/BOX2_BUSY.txt` TAKEN by "v8proof note ADD175_N2" (do not release; the coordinator does after pulling).
* Chain `n2_chain.py` (resumable, done files `D:\tanitad\encdist\done_n2\`): E0 (i1-4x10 first, stop rc 9 if it fails; then E0 4 x 10 re-encode with i0 vs the cache's pool4x10) -> E1_s0, E1_s1, E1_s2, EP_s0 re-encodes -> 5 reads (CPU) -> assemble. Realised GPU stop 1.5 h (`run/gpu_budget_n2.json`). Markers `D:\tanitad\encdist\N2_DONE.txt` / `N2_STOP.txt`. On STOP: read N2_STOP.txt + the step log, fix, delete N2_STOP.txt, relaunch `powershell -NoProfile -File D:\tanitad\launch.ps1 -Job D:\tanitad\encdist\n2.cmd -Log D:\tanitad\encdist\logs\n2.log` (finished steps are skipped).
* Outputs (box 2, `D:\tanitad\encdist\run\`): `tokens\<arm>\DEP4_MID.f16`, `DEP4_FAR.f16`, `reencode4.json`, `tokens\E0\i1_4x10.json`; `read4\<arm>\`, `preds4\`, `ref171_n2\`, `RESULT_ADD175_N2.json`. RESULT_ADD175.json (5fa617f1...9133a) and RESULT_ADD175_N1.json (3501afa0...6eff9) are only read; the assemble records their sha256 before/after and exits 9 on a difference.
## Next step (coordinator)
1. `bash F:/TanitAD-scratch/v8proof/encdist/watch_n2.sh &` (one line: EVENT N2_DONE | N2_STOP | DEAD; polls every 60 s; DEAD = 3 polls without python.exe or marker, or 30 min without ssh).
2. On N2_DONE: pull `run\RESULT_ADD175_N2.json`, `run\read4\`, `run\tokens\*\reencode4.json`, `i1_4x10.json` (md5), read `N2.reading` (N2-SURVIVES / WEAKENS / LOST / FORGETS), then own-temp cleanup on box 2 (`tokens\*\DEP4_*.f16` ~2.6 GB, `ref171_n2`) once banked, and release the lock.
## Files (sha256, first 16)
encdist_reencode4.py e41da77df0c4b7ef / n2_read.py e83b69349bc1e383 / n2_chain.py 64a2b2b08e91fb92 / n2.cmd 64d0b70145b71957 / watch_n2.sh a5707a462248dc89 / tests/test_add175_n2.py 0a8db2d66bc84ab1 / BUILD_ADD175.md (N2 section appended) 9b5c4284156002e1.
Tests (CPU): `tests/test_add175_n2.py` 10 passed; whole `tests/` dir 38 passed, 1 skipped (baseline 28 + 1 skipped, plus 10 new), 417 s.
## Deviations from the note (stated)
1. ADD171 banked no 4 x 10 arm: train173's `beside` reference files are ADD171's 8 x 20 ARM jsons copied under the 4 x 10 names (`run/ref171_n2/`); informational only.
2. r1/r2/d1/ADD173-build controls come from RESULT_ADD175.json (pool-size independent); i0/i1 are the 4 x 10 ones. E0's read check is its kX against ADD170 `POOL-MID|DEP-4x10` (the 8 x 20 seed-0 reproduction check does not apply).
3. Reading rule details the note leaves open: a seed counts when its lower bound is above 0 at BOTH read seeds; WEAKENS tested at both read seeds against RESULT_ADD175_N1.json's contrasts; f1 forgetting on any E1 seed gives "N2-FORGETS" (reported as read; no row in the note's table).
4. i1-4x10 uses the first 200 rows per bin and runs before the re-encode of E0.
## Own temp deleted (literal paths)
box 2: `D:\tanitad\encdist\tmp_ck.py` (<1 KB), `D:\tanitad\encdist\code\n2.cmd` (1 KB, duplicate); dev box scratchpad: `...\scratchpad\bt`, `...\scratchpad\bt2` (pytest basetemp), `...\scratchpad\ck.py`.
