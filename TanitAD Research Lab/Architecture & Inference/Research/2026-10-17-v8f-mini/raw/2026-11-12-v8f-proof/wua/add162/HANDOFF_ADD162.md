# HANDOFF — card ADD162 (row 239, hold 166; coordinator `local_d1b9de00-7d76-4030-8bc5-507afd36195b`), 2026-11-29 ~08:30Z

## State
* **Card:** `F:/TanitAD-scratch/v8proof/PREREG_V8F_PROOF_ADD162.md`, sha256 f532af947ddc454d, frozen before any data. Tool hashes are in `TIMES_NOTE.md`.
* **Lever 1 as allocated cannot run.** "Probe seeds s3-s5" do not exist:
  * the seed index is the stage-B model RH_s<k> (`wua_a1.py:191`, `wua_extract.py:16`);
  * only s0-s2 exist;
  * the probes are deterministic.
  * ⇒ row 237 named the seed wrongly, in two places: its limits sentence and its next-lever sentence. Row 239 must say so.
  * The card runs **arm TRAIN-B** instead: training clips 201-400 in the same order. Names `EDGE-REPLICATES` / `EDGE-CLIP-DRAW` / `EDGE-MIXED`.
* **Arm U60 (lever 2):** row 221's labels with lead_gap NaN where >= 60 m. Names `CAP-EXPLAINS` / `CAP-PARTIAL` / `CAP-NOT`.
  * kU2 PASSED: 611 frames changed, only lead_gap, 60.05 to 94.4 m (`C:/Users/Admin/wua_work/u60/labels/WUA_LABELS.npz.json`).
* **RUNNING:** `bash F:/TanitAD-scratch/v8proof/wua/add162/run_add162.sh` (background).
  * Output: `wua/add162/run_add162.out`. Markers `ZZ162-DONE` / `ZZ162-STOP <step>`.
  * Logs: `C:/Users/Admin/wua_work/add162/logs/`.
  * Every heavy step waits for >= 5.5 GiB free commit. It was PAUSED at 5.17 GiB at the start.
  * ESTIMATED once the gate opens: U60 ~1.5 h, TRAIN-B ~3 h.

## Next steps
1. **On `ZZ162-DONE`:** read `C:/Users/Admin/wua_work/add162/RESULT_ADD162.json`. Per arm: the name, the labels (row 221 / EVAL-V9 / U60; TRAIN-200 / EVAL-V9 / TRAIN-B), per-seed differences, and the controls (kU1, kU2, kU3; kB1, kT1, kT3, alignment).
   * **On `ZZ162-STOP`:** read that step's log, fix it, and rerun only that step.
2. **Copy the results** (json and logs only, never npz or npy) into `wua/add162/results/`.
3. **Write row 239** into `F:/TanitAD-scratch/v8proof/GAC_ROWS_166.md`.
   * Format: 6 fields, banned-word scan 0.
   * Content: state the row-237 seed misnaming plainly; give both arms' names and the next lever.
4. **Land hold 166 as hold 165 was:**
   * `mk_mk_list.py 166 "<files>" "wua/add162" ""`, then `mk_list166.py`;
   * `mk_hold_v8proof3.py`, then `scan_hold.py`, both run from `C:/Users/Admin/qland`;
   * `land_v8proof.sh`;
   * verify with `ls-remote`.
   * Then send the FYI to `local_7718c5d9-da1d-4e01-bfe3-fb70778185a6`, and hand back to the coordinator in <= 300 words.
5. **Keep all caches** (coordinator 08:2xZ: the delete question is with the PI; do not retry it).
   * New this card: `C:/Users/Admin/wua_work/trainb/` (ext ~1.4 GB, inputs copies 17 MB), `C:/Users/Admin/wua_work/u60/`.
* ADD160 F: copies deleted by the PI (coordinator FYI); the C: caches stay for this card.

## STATUS 2026-11-29 ~12:00Z
* First chain ZZ162-DONE 11:44Z. Results copied to `wua/add162/results/` (48 files, json and logs only).
* **TRAIN-B: `EDGE-REPLICATES`**, every control passes. Both edge cells equal TRAIN-200. 2 of 10 cells disagree with TRAIN-200: L3 lead_gap and TOK-GRID lead_gap are NOT on TRAIN-B, held back by CI lower bounds below 0.
* **U60: name withheld.** kU1 FAILED, on TOK-GRID only (randomized-PCA thread drift up to 5.6e-5 against a 1e-6 bar). All three lead_gap cells read ENCODED on that run.
* **AM1 frozen** (`PREREG` section 5, sha 687d468cb53459ec): arm U60-T2 at row 221's 2 threads into `wua_work/u60r2`.
  * RUNNING: `run_add162_am1.sh` → `wua/add162/run_add162_am1.out`, markers ZZ162A-DONE / ZZ162A-STOP.
  * Card → `C:/Users/Admin/wua_work/add162/RESULT_ADD162_AM1.json`. Copy it plus `u60r2/a1/*.json` and `logs_am1/` into `results/am1/`.
* **Next lever for row 239:** pool TRAIN-200 + TRAIN-B (400 clips, states cached, no new extraction) to read the draw-sensitive lead_gap cells with narrower intervals.
