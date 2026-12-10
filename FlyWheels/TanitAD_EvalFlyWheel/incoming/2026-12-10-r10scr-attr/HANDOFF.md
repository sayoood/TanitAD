# HANDOFF: R10-SCR attribution read kit (selector vs decoder). Build agent, MM 4a3d05, 2026-12-10. Staged in the export only; nothing committed, launched, shipped, no ssh/scp.

**Built:** (1) the eval-only switch `TANITAD_R10_EVAL_RANK` in `stack/tanitad/refs/refcv10_scorer.py`; (2) `stack/tests/test_r10_scorer_eval_rank_switch.py`; (3) this kit (derived pod launchers, patched-tree installer, reach check, reader, dev pull, tests);
(4) `PREREG_R10SCR_ATTR.md` DRAFT; (5) this file. Runbook: `RUNBOOK_ATTR.md`.

## Verified (MEASURED, CPU, export of tip 67057056 plus these files)
* Switch + test: 14 new tests pass; together with `test_r10_scorer.py`, `test_refcv7_eval_loader.py`, `test_r10_dose_replay_builds_controller.py` (whole files) **55 passed**. Covers: default (env unset) == `heads`, bit-identical;
  `blended` returns the SAME `blended` object and equals A1X-C's argmax on a batch where the two keys disagree (asserted); training forward bit-identical in all three env states and equal to A1X-C's; bad values (`Heads`, `BLENDED`, empty, `0`, ...) raise
  in eval, training and with no heads; the module with the `blended` branch deleted FAILS the `blended` check (mutation); the stamp (`declared_stamp["eval_rank"]`, and `out["r10_eval_rank"]` int8 0/1 in eval only) carries the mode.
  Design choice: `eval_rank_mode()` reads the env at CALL time and validates on EVERY call (also training and A1X-C), so a typo cannot hide until the eval.
* Patched scorer is the only file that differs from the arm tree: launch commit's `refcv10_scorer.py` blob `7a257e8a` == tip's; `refc_v3.py` blob `b2faf6e3` identical at both. Patched blob `426dfd7e`, sha256 `404c3457...` (pinned in `pod/r10_env_attr.sh` and asserted by tests).
* Kit tests (`tests/`): rules (RED per clause), reach (GREEN + RED env unset / other values / eval off / wrong tree / stamp / selector without the branch / no disagreeing batch / CLI two files, arm checks run with the env removed), reader on stand-in data
  (green, decoder-dominant x2, each failed or missing control withholds the verdict, token set, step, families), scripts in a FAKE POD (derivation byte-equal to a rebuild, env, installer, nt and eq runners dry and live, every refusal by name),
  dev pull with a FAKE `pod.sh` (no ssh). MEASURED: this kit 71 passed (0 failed); the arm-read kit own tests re-run unchanged on the same export: 261 passed, 1 skipped.
* The reach check refuses with the env unset (RED test) and the pod runner turns that into `ZZREFUSE_eval_rank_not_blended`.

## NOT verified (stated plainly)
* Every pod script is only `bash -n` checked plus run in the fake pod; the first real execution is `--dry` on the pod. The new installer's 2,380-file loop was run on a 3-file fake tree only (list built from the git mirror; blob-checked against the arm kit's sha1 list).
* `r10_reach_attr.py` was never run against a real `load_refcv8` build. Its functional check uses the real loaded selector and its real caller (`<model module>._r10s`, `e9_rank`) on a SEEDED SYNTHETIC batch at fan size 52 (the model's real
  candidate count was not probed: `n_cand` falls back to 52), not a forward of the model on real frames (needs NavSim inputs + GPU). The full-model forward is the stack test on the CPU rig.
* The reader was run on stand-in data only. `dev/r10_attr_pull_read.sh` phases `diag`, `families`, `read` were not run (they need pulled pod data); `pull` ran against a fake `pod.sh`. Path layout reused from `r10_pull_read.sh`.
* The loader's stamp check (`stamp_says_blended`) assumes `load_refcv8`'s 4th return carries `r10_scorer` (the arm kit's `refcv7_loader` writes `rec["r10_scorer"]`; passed to the check only when present).
* Families for attr-vs-HEADS were not built (only attr vs A1X-C, which the card's four-family rule needs). Sub-scores and CAP slices for attr-vs-heads are in the verdict.
* The three-way identity and the heads-bank controls are new; the heads bank control needs the banked `R10_R10SCR_VERDICT.json` of the heads read (in the repo).

## MM questions (no default decided)
* **Q1 (go file).** The read is a SECOND navtest read of the same checkpoint at the same step; the arm read's ruling D2 says "no second read". I gave it its OWN go file `AMENDMENT_ACK_R10READ_R10SCR_ATTR.txt` (the MM writes it with the PI's go words) and its own prereg draft. Confirm that a second read for attribution is intended and what the go text covers.
* **Q2 (threshold).** 1.09 is half of 2.183 rounded down (1.0915); I used 1.09 as the MM wrote it. A paired R between 0 and 1.09 that is separated reads DECODER-DOMINANT by the committed text although it is partly selector; I report the recovered fraction beside. Confirm no "MIXED" row is wanted.
* **Q3 (what `attr vs A1X-C` decides).** The arm-read machinery's R10-SCR outcome row (PASS / NULL / ADVERSE / FAIL-BUILD) is computed for the attr read and reported beside; it decides nothing here. Confirm, or say it should be dropped from the verdict.
* **Q4 (reach limit).** The reach check cannot run a real forward on the pod CPU without the NavSim inputs. Accept the synthetic seeded batch (the real selector + caller) plus EQ-A1XC and the plan-length diagnostic as the evidence the key reached the roll, or ask for a post-roll check on the roll's own rows (needs a field the bridge rows do not carry today).
* **Q5 (K0 reuse).** `K0_POD.json` from A1's read is passed as in the arm read; it is not re-run for the patched tree.
* **Q6 (tree id).** The EQ record must name `<c40>_attr_426dfd7e` (arm commit plus the patch blob prefix). If the patch changes, the id, the payload and the sha list change together (`pod/r10_env_attr.sh`).

## Manifest (paths in the export; git hash-object --no-filters blob per file) is in the final report; regenerate with `git hash-object --no-filters <file>`.
Scratch of this build (own, re-creatable, deleted by literal path): pytest basetemps bt 260,425 KB, bt_s 4,245 KB, bt_k 9,842 KB, bt_old 44,498 KB and the patch-script folder work 56 KB, all under C:/Users/Admin/r10scr_attr/.
