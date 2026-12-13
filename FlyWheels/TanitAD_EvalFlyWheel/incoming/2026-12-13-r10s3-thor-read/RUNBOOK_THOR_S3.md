# RUNBOOK -- R10-S3 reads on Thor (kit3)

Kit lives at `/home/nvidia/r8ns/nt/thor_kit3/` (a NEW directory; the two armed kits `r10read_kit`, `thor_kit2` are never written). Built by named, counted edits from the landed kit1 and kit2 (`code/build_thor_s3_scripts.py`, N1-N7, P1-P3, L1-L3, M1-M20, Q1, R1-R2, C1; abort on any count mismatch) plus hand-written files (`thor_env.sh`, `thor_s3_lib.sh`, `thor_s3_sample.sh`, `thor_s3_d1.sh`, `thor_s3_eqhf.sh`, `thor_run_queue3.sh`, `thor_paths_check3.sh`).

## What the MM places before arming (the kit never ships these)
* `s3/PREREG_R10S3.md` + `s3/PREREG_R10S3.sha256.txt` (the SEALED card); else every runner prints `ZZREFUSE_card_not_sealed`.
* `xtac/PREREG_XTAC_AMENDMENT4.md` + `.sha256.txt` (Thor text of Amendment 4), `xtac/PREREG_XTAC.sha256.txt`; else `ZZREFUSE_amendment4_not_sealed` / `prereg_not_sealed`.
* `s3_pins.env`: `S3_COMMIT_H0/F0/H1/F1` (launch commits); empty = `ZZREFUSE_no_arm_tree_commit`. Per commit the tree tar + blob list (`dev/thor_tree_pack.sh` of kit1), else `ZZREFUSE_no_tree_tar`.
* Go files (never written by a script): `AMENDMENT_ACK_THOR_R10S3{H,F}_S{0,1}.txt` (one per navtest read), `AMENDMENT_ACK_THOR_R10S3MECH.txt`, `AMENDMENT_ACK_THOR_R10S3SAMPLE.txt` (sample reads and C-D1), all in `/home/nvidia/r8ns/nt/`.

## Runners (each: `--dry` prints `DRY_WOULD_REFUSE ...` and ends `ZZDRY_END would_refuse=<n>`; nothing is launched)
| runner | job | markers |
|---|---|---|
| `thor_s3_nt.sh <h\|f> <0\|1>` | navtest read at EMA 21,837, both inference seeds, tgp_xy export | `ZZR10NT_ALL_DONE_R10S3<H\|F>_S<n>` |
| `thor_s3_sample.sh <h\|f> <0\|1> <18717\|21837>` | arm's read on the 2,089-token sample | `ZZS3SAMPLE_DONE_...` |
| `thor_s3_mech.sh` | X-TAC S3 mode on R10-H s0 (OWN, OWNREP, SELF, K-SHUF, O-TGP4; K-CUT refused) | per kit2 |
| `thor_s3_d1.sh`, `thor_s3_eq.sh`, `thor_s3_eqhf.sh` | C-D1, C-EQ (EQ-A1XC), C-EQHF | `ZZS3D1_*`, `EQ_A1XC.json`, `ZZR10EQHF_SAME_TREE` |
| `thor_run_queue3.sh [--dry] <items>` | queue; items `mech`, `arm:<h\|f><0\|1>` (= d1, eq, nt, sample 18717, sample 21837), `nt:`, `sample:`, `eq:`, `d1:`, `eqhf:<0\|1>`; `THOR_Q3_WAIT=1` waits for everything ahead | `ZZTHORQ3_DRY_END would_refuse_total=<n>` |

Run-finished check (`s3_run_finished`): accepts exactly the run as `sup_refcv7.sh` records a `--stop-at-step K` run (summary.json `done`, `final_step==K`, `stop_at_step==K`, `r10_stop.stopped_at_step==K`, `r10_stop.steps==--steps`, zerograd PASS, K==read step) and refuses every other unfinished run by name.

Every refusal is pinned by a test that goes RED when the refusal is deleted (`code/mutate_refusals.py`; `results/refusal_mutation_2026-12-13.json`). Tests: `python -I -m pytest -p no:cacheprovider --basetemp=<one dir>` from the kit folder in the repo-shaped export; fake Thor root, no Python/GPU needed on Thor.

## Arming (MM)
`THOR_Q3_WAIT=1 bash thor_run_queue3.sh mech arm:h0 arm:f0 ...` after the go files exist; the arm list is the argument. Order is Option A (MM ruling 2026-12-13): `mech` first in the queue argument, then `arm:h0`, then (after R10-F s0 trains) `arm:f0` ...; see `PROPOSED_CARD_EDITS.md` D.


## What the MM fills in, and when (named refusals until then)
| item | when | refusal while open |
|---|---|---|
| S3 launch commit per arm/seed -> `thor/s3_pins.env` `S3_COMMIT_{H0,F0,H1,F1}` | when the arm's gate PASS token exists (commit fixed) | `ZZREFUSE_no_arm_tree_commit` |
| read tree tar + sha256 + blob list per commit (`dev/thor_tree_pack.sh` of kit1) -> `trees/`, `blobs/` | after the commit | `ZZREFUSE_no_tree_tar` |
| the arm's run exists; its manifest `runs.d/nt-r10s3<l>-s<N>.env` carries `export COMMIT=` equal to the pin | at launch (written by `r10s3_prelaunch.sh:278-299`, not by this kit) | `ZZREFUSE_arm_tree_pin` |
| sealed card + sha -> `s3/PREREG_R10S3.md`, `.sha256.txt` | when the MM seals the card (after the R10-BEV read decides ADMITTED) | `ZZREFUSE_card_not_sealed` |
| sealed Amendment 4 Thor text + sha -> `xtac/PREREG_XTAC_AMENDMENT4.md`, `.sha256.txt` (SEALED 2026-12-13: `../2026-12-11-xtac/PREREG_XTAC_AMENDMENT4.md`, sha256 b4092919...) | before the mechanism check | `ZZREFUSE_amendment4_not_sealed` |
| go files (see above) | per read | `ZZREFUSE_no_go_ack` |
| the Thor A1X-C read finished (`ZZNT_ALL_DONE chosen=21837`) | before any arm's navtest read | `ZZREFUSE_a1xc_read_not_done` |

Settled from the tip (66b2744a): runs.d env name `r10s3_prelaunch.sh:278` (`$OUTROOT/runs.d/$ARM.env`, `export COMMIT=` at :299); G-EVAL override `r10s3_prelaunch.sh:80` (`$CODE/stack/ops/refcv8nt_eval_remap_thor.json`, passed :244). The S3 launch tree is `$NT/launch_tree_r10s3_<c12>` (:74-78); this kit unpacks its own read tree under `code/tree_r10_*` as the first kit does.

## Tests and deletion results
`tests/`: 422 passed, 0 skipped (`results/pytest_full_2026-12-13.txt`). Refusal deletion: `results/MUTATION_SUMMARY.md` (130 of 149 sites RED singly, 3 paired groups RED, 19 explained).
Thor dry run (bash only, kit copied to the NEW dir thor_kit3): `results/thor_dry_queue3_2026-12-13.txt` (queue: `would_refuse_total=173` while R10-BEV trains, no S3 run, no pins, no sealed texts).

## Dev-box pull
`dev/thor_pull_s3.sh <h|f> <0|1> <nt|sample|mech|run|all>` (ssh `tanitad-thor`, tar streams, read only).
