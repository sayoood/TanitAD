# A1X-C fire 2 stopped by a FALSE R3 failure (2026-12-05, MM 4a3d05)

* **07:04:22Z: fire 2 OK.** R1 and the fixed R2 passed, and the supervisor started launch #1 (`sup_fire2.log`).
* **07:05:22Z, the first R3 poll (60 s after fire):** the run dir held only `ckpt.pt`. The trainer was still building its datasets (`train_fire2_killed_at_dataset_build.log` ends in the label and agent joins).
  - `a1x_r3_check.py` raised `FileNotFoundError` on `config.json` and returned rc 2.
  - The chain's R3 loop (copied verbatim into `a1x_fire_resume_bde8.sh`) stops the run on ANY rc other than 3 (WAIT). It killed the supervisor and trainer (`a1x_fire_resume_2_falsestop.out`).
* **Damage: none to state.**
  - The staged `ckpt.pt` is still A1's (md5 ab27768c…, mtime = the staging time).
  - No `summary.json`; nothing was written but logs.
  - About 1 min of GPU was lost.
* **Root cause:** the R3 tool's test helper always wrote `config.json` + `metrics.jsonl`, so "the run has not started writing yet" was never a tested state. My smoke run (on A1's own run dir) could not see it either: that dir has both files.
  - Same class as the R2 crash an hour earlier: built, tested, and never run on the state its real caller first sees.
* **Fix:** a missing `config.json` or `metrics.jsonl` is WAIT (3); a present but unreadable `config.json` stays rc 2.
  - Two new tests: a still-starting run is WAIT; the corrupt-config control stays an error.
* **Checks (MEASURED, Thor CPU):**
  - The fixed tool passes 14/14.
  - The old R3 against the new tests: exactly the "still starting" test goes RED.
  - On the REAL stopped run dir, the fixed tool says WAIT, rc 3.
