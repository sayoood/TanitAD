# ADD193 (NIGHTOUT) handoff — box 2, launched 2026-12-15

**State.** Card `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD193.md` (sha256 adaae670, frozen 14:50Z) + note N1 (tree). Chain running detached on box 2 since about 15:04Z (second launch; the first stopped at r1 on the missing `t1_eval.py`, fixed in N1).

**Where things are.**
* Dev box kit: `C:/Users/Admin/v8proof_a186_drive/a193/` — `kit/b2_a193_chain.py` (driver), `kit/gate_token_a193.py` (ADD11 gate token with counted replacements, `mk_gate_a193.py`), `kit/read_a193.py` (reader), `kit/day/` (night-free manifest, set), `mk_day_manifest.py`, `mk_tree_list.py`, `mk_tree_tar.py`, `tree_a193.tar` (+ `.sha256list`), `te/taniteval` (export of 3e264bbf for local reads), `watch_a193.sh PATTERN [MAX_MIN]` (exit 0 match, 2 STOP, 3 DONE, 4 timeout).
* Box 2: `D:/tanitad/a193/` — `chain.log`, `STATUS.json`, `STOP.txt` / `A193_CHAIN.DONE`, `ATTEMPTS.jsonl`, `LEDGER.json`, `DELETIONS.log`, `runs/<ARM>_s<S>/`, `t1/<ARM>_s<S>/`, `bank/`, `gate/`, `state/`, `cache_day/` (junctions to cache_full), `tree/`, `ref/`.
* Locks: dev box `C:/Users/Admin/box2_ship/BOX2_BUSY.txt` (remove by literal path when the chain ends); box 2 `D:/tanitad/rhacc10k/BOX2_BUSY.txt` (the chain removes it).
* Relaunch (safe, resumable): `ssh tanitad-box2 "powershell -NoProfile -File D:\tanitad\launch.ps1 -Job D:\tanitad\a193\job_a193.cmd -Log D:\tanitad\a193\job.log"`.

**Expected times (ESTIMATED).** From-scratch arm about 2.3 h (about 10,250 steps; ADD11 box-2 M2b took 4.4 h for 19,164); fine-tune about 0.7 h; bank and dumps unmeasured. Seed about 7 to 9 h, three seeds about 24 h; card stop line 45 h.

**Next step when the chain ends (A193_CHAIN.DONE).**
1. Pull to `F:/TanitAD-scratch/v8proof/a193/pull/`: `t1/*` (dumps, ticks, json), `runs/*/{summary,argv,selfcheck}.json`, `state/`, `r1_result.json`, `r2_regression.json`, `gate/*/token.json`, logs. Checkpoints: box 2 keeps them; bank later on HF when storage allows (else record in BANK_PENDING).
2. Read: `PYTHONPATH=<a193>/te/taniteval python kit/read_a193.py <pull>/t1 <pull> E:/Projects/TanitAD-artifacts/_s2build-copy-20260919/release/selection_manifest_with_strata.json F:/TanitAD-scratch/v8proof/a192/code/clip_names.json <pull>/RESULT_A193.json F:/TanitAD-scratch/v8proof/pod/stageB F:/TanitAD-scratch/v8proof/a192/out/RESULT_A192_AM1.json` (no `-I`). Controls first.
3. Gap rows: `hierrep_gaps.py` (F:/TanitAD-scratch/v8proof/hiergap/) on the tick dumps.
4. Register row 289, hold 211, Rule Zero next step per the card's outcome table.

**Smoke (MEASURED, not a result of this card):** the reader on ADD11's all-condition dumps, seeds 0 to 2: night heading DAG − FLATDAG −1.41° [−2.44, −0.65]; controls fail there by design (no chain root), c6 windows PASS.
