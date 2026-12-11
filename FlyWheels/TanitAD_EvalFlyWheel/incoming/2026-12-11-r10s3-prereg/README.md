# 2026-12-11-r10s3-prereg: the refcv10 S3 pre-registration card (DRAFT, NOT SEALED)

## What this is

`PREREG_R10S3.md` is the pre-registration card for refcv10 S3. Status: **DRAFT for the Master Mind to seal**. It is pre-data: no S3 arm has been bound, gated, trained, rolled or read.

It covers the hierarchy test on Thor:
* **R10-H** is the live hierarchy, including its uplink training.
* **R10-F** is its OFF twin. Every hierarchy-to-planner feed is a sealed constant; the build, the losses and the data order are identical.
* Both arms run at two training seeds. Seed 1 comes from `--r10-reseed 1`.
* Both arms are read at EMA 21,837 against each other and against the control A1X-C.

The card states HIER-1 and R10-DD exactly as `SPEC_REFCV10_S3.md` sec. 1.6. It carries:
* the pre-committed stop rule;
* the convergence guard, ADOPTED by the MM as written;
* the four metric families, with each instrument named;
* the three-variance estimator section;
* an outcome table with a named next arm for every non-PASS row;
* the controls that must read known values;
* the admissibility statements (goal input, vision + nav + measured ego motion at inference);
* the open items, each with its owner.

## The eight sections

1. Hypotheses
2. Arms, order and stop rule, with the MM decisions Q1-Q11 already taken
3. Bars
4. Families
5. Estimator
6. Outcomes and controls
7. Admissibility
8. Open items and MM questions

Every definition the SPEC leaves implicit is marked **PROPOSED**. Every number carries its evidence class. Nothing here is a new measurement. "MEASURED re-read" marks the few numbers the drafting agent opened in their artifact:
* A1X-C 84.0609 / 84.0963 / 84.0254 and the sample F_inf 0.18363, from `…/2026-12-06-a1xc-read/results/read/`;
* the s3fam A1X-C STRATEGIC row.

## How it is sealed (the MM, not the drafter)

1. Review the PROPOSED items and the MM questions (card sec. 8).
2. Write the sha256 into `PREREG_R10S3.sha256`.
3. Write the file's git blob into `stack/scripts/launch_gate.py` `_R10S3_PREREG_BLOB`. This closes the gate's open item `R10S3-PREREG`, and is a reviewed code change: re-run the launch-gate tests, because a pin edit moves profile fingerprints.

Later changes go in `PREREG_R10S3_AMENDMENT<n>.md`, each with its sha256, written before the data it concerns.

## Open items before any S3 token can PASS (owners in card sec. 8)

| item | owner |
|---|---|
| R10S3-PREREG | MM |
| R10S3-ADMITTED | MM |
| R10S3-COSTCAP | PI |
| R10S3-STR-LABELS | MM / WP10 |
| R10S3-HIER-CONST | MM / WP10 |
| Q8, the situation-query mask | **PI, pending**; the card is written for the UNMASKED R10-H |

Before the reads and the stop rule:

| item | owner |
|---|---|
| R10S3-XTAC-A1 | PI go |
| R10S3-MECH (the X-TAC kit has no O-TGP4 arm yet) | MM / build agent + PI go |
| R10S3-STOP-NEXT | MM |
| R10S3-READKIT (incl. the run-finished check, which cannot pass for a `--stop-at-step` run today) | MM / build agent |
| R10S3-ZG-F | MM |
| R10S3-REHEARSE | MM |
| PI read go's (D5) | PI |

## Provenance

* Drafted 2026-12-11 by a documents-only agent from the export `C:/Users/Admin/s3prereg/` of tip `bc588869884bc411c30b54a6fd2cf714caee01d6`, plus read-only `git show` of `CLAUDE.md`, `GOALS_AND_CLAIMS.md`, `MODEL_REGISTRY.md` and the code paths cited in the card header.
* Brief: `C:/Users/Admin/s3prereg/BRIEF.md` (MM 4a3d05).
* No code, runs, network, commits or pushes.
