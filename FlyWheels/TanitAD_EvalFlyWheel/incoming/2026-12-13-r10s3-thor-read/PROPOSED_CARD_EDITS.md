# PROPOSED CARD EDITS -- R10-S3 reads move from the pod to Thor (2026-12-13)

Card: `2026-12-11-r10s3-prereg/PREREG_R10S3.md` (UNSEALED draft; line numbers are of the tip copy, 66b2744a). X-TAC: `2026-12-11-xtac/PREREG_XTAC_AMENDMENT4_DRAFT.md`.
**No bar, estimator, outcome row, arm, token set or inference seed changes.** Only the machine, the schedule and the three controls whose instrument was a pod-only record. Evidence class of every time below: ESTIMATED unless a source is named.

## A. Sentences naming the pod (old text -> new text)

| # | where | old | new |
|---|---|---|---|
| E1 | l.37 | `backend B_POD = **T1-family**` | `backend B_THOR (Thor; every delta pairs Thor with Thor, AMENDMENT_B_THOR) = **T1-family**` |
| E2 | l.116 | `2. **R10-F s0 starts on Thor as soon as R10-H s0 ends**, so Thor does not idle. R10-H s0's mechanism check runs on the pod while R10-F s0 trains.` | `2. **R10-H s0's mechanism check runs on Thor between R10-H s0's end and R10-F s0's start** (Thor is one machine; it cannot train and read at once). R10-F s0 starts as soon as the check's last scoring job has finished. Thor idles only for the check's ~2.1-2.4 h.` |
| E3 | l.117 | `zero training, pod)` | `zero training, Thor)` |
| E4 | l.124 | `both inference seeds, B_POD;` | `both inference seeds, B_THOR;` |
| E5 | l.132 | `well inside R10-F s0's ~26 h, so this costs Thor no idle time unless the go is missing. A missing go is then a named blocker.` | `and now runs on Thor in the gap before R10-F s0, so it costs ~2.1-2.4 h of Thor time, once (see C). A missing go is then a named blocker.` |
| E6 | l.91 | `its banked read at EMA 21,837` | `its Thor read at EMA 21,837 (the queued `thor_read/a1xc`; the pod read is context only, see B)` |
| E7 | l.136-139 | `read ONCE at EMA 21,837 (MEASURED re-read, `A1XC_VERDICT.json`):` ... P_X 84.0609 / seed 0 84.0963 / seed 1 84.0254 / F_inf 0.0709 | same four numbers, prefixed `POD read (context, never in a delta):`; add `The Thor A1X-C read's own P_X, per-seed values and navtest F_inf replace them in every delta, beside row and cap guard; read from its `THOR_MARKERS.txt` `ZZNT_ALL_DONE chosen=21837`.` |
| E8 | l.145, l.242, l.354 | `EQ-A1XC ... A1X-C's ckpt re-rolled on SMOKE20 reproduces its banked rows` | unchanged wording; "banked rows" = the **Thor** A1X-C read's SMOKE20 rows (`xc_SMOKE20`), not the pod rows |
| E9 | l.168 | `~52 A5000 GPU-min + ~3.8 CPU-h (SPEC sec. 3.8)` | `~0.9 GPU-h (4 full arms) + ~0.4 GPU-h (SELF, D1, smoke) + ~0.75-1.0 h scoring on Thor = ~2.1-2.4 h wall (ESTIMATED, scaled from AMENDMENT_XTAC_THOR sec. 3)` |
| E10 | l.169 | `A5000 GPU-h + CPU-h` | `Thor: 4 rolls x 396 s (0.179 s/forward x 2,089 tokens, MEASURED, AMENDMENT_XTAC_THOR sec. 3) + scoring ~0.65 h per arm-seed (2 snapshots), x4 = ~2.6 h` |
| E11 | l.170 | `navtest reads (4) | per the R10 read kit; not priced here` | `4 x ~1.7 h on Thor (~80 GPU-min + 15-25 CPU-min per read, AMENDMENT_B_THOR sec. 6, + smoke/EQ ~0.1 h) = ~6.8 h` |
| E12 | l.183 (Q5) | `The X-TAC pod read asks the PI for a go.` | `The X-TAC read on Thor asks the PI for a go (`AMENDMENT_ACK_THOR_R10S3MECH.txt`); every navtest read has its own (`..._R10S3{H,F}_S{0,1}.txt`), the sample reads and C-D1 one (`..._R10S3SAMPLE.txt`).` |
| E13 | l.359 (C-COUNT) | `K0-POD identity` | `K0 and KD identity of the launcher's own per-roll CUDA control (`cuda_controls.json`, Thor)` |
| E14 | l.456-457 | `In the SPEC order this costs nothing: R10-F s0 trains on Thor (~25 h) while R10-H s0's read and mechanism check run on the pod.` | `On one machine it costs ~2.1-2.4 h: the mechanism check runs after R10-H s0 and before R10-F s0.` |
| E15 | l.479 | `the pod re-roll of R10-H's EMA-21,837 under R10-F's tree (open item R10S3-EQHF)` | `the Thor re-roll ...` (kit: `thor_s3_eqhf.sh`; SAME_TREE marker when the commits are equal, no roll) |
| E16 | Amendment 4 l.12 | `B_POD` | `B_THOR` |
| E17 | Amendment 4 A4.6 | C1 = OWN vs banked pod rows | C1-THOR: OWN replicated on Thor (`OWNREP` arm), PASS iff max abs PDMS difference <= 1e-5; NOT-ANCHORED is reported, never a stop |
| E18 | Amendment 4 A4.8 / l.58 | "S3 pod chain" | "S3 Thor runner `thor_s3_mech.sh` (needs this amendment's Thor text + sha256 placed under `xtac/`, else `ZZREFUSE_amendment4_not_sealed`)" |
| E20 | l.216, l.224, l.233 | the A1X-C sample F_inf 0.18363 and navtest F_inf 0.0709 "beside" mentions | prefix "(POD number, context only)"; no other word changes |
| E19 | C-D1 row | D1 run on SMOKE20 navtest tokens | D1 (F bit-identical, H moves, mutate arm) runs on the **first 20 tokens of the navtrain sample** with `--d1-scale 2.0` (the landed X-TAC kit has no navtest D1); say so in the card |

## B. Comparators: what the queued Thor A1X-C read (`/home/nvidia/r8ns/nt/thor_read/a1xc`, EMA 21,837) serves

| comparator (card) | served by Thor A1X-C? | replacement / what it can no longer detect |
|---|---|---|
| A1X-C matched read, D-b (R10-H s0 - A1X-C), CAP GUARD, beside rows | **yes** (same backend, same windows) | none; numbers come from the Thor read |
| EQ-A1XC (C-EQ) | **yes**: the Thor read's `xc_SMOKE20` rows are the reference | pod rows retired; what it can no longer detect: a drift between the pod and Thor eval trees (irrelevant now, no pod number is paired) |
| H vs F (pair_hf) | n/a, both on Thor | none |
| C-EQHF | n/a | kit: SAME_TREE or one Thor re-roll of H under F's tree on SMOKE20 (<= 1e-4 m) |
| K0-POD (pod identity record) | no | dropped; replaced by the launcher's per-roll K0 and KD (`cuda_controls.json`). Can no longer detect: a pod-vs-Thor identity break, which no delta uses |
| X-TAC C1 (OWN vs banked pod rows) | no | **C1-THOR**: OWN replicate on Thor, max abs PDMS diff <= 1e-5 (value committed here, before any data). Can no longer detect: drift against an earlier configuration (only same-run repeatability) |
| sample F_inf beside value 0.18363 (A1X-C pod) | no, and none is needed | card l.224 defines it, l.233 says "the S3 reads' own sample F_inf ... taken as the max over the four runs. A1X-C's 0.18363 is quoted beside" and l.216 "Beside": it enters no delta and no bar, so (MM ruling 3) it is labelled "POD number, context only" and NOT re-read on Thor |
| banked pod rows (any) | no | never in a delta (BACKEND CHECK bar 0.446 PDMS applies to A1X-C Thor-vs-pod only) |

## C. Serial schedule on Thor (hours)

| step | hours | source |
|---|---|---|
| 4 trainings | 103-109 | card sec. 2.4 (25.7-27.3 each) |
| mechanism check (R10-H s0) | 2.1-2.4 | E9 |
| 4 navtest reads | 6.8 | E11 |
| 4 arm-seed sample reads (2 snapshots each) | 2.6 | E10 |
| EQ / D1 / EQHF | ~0.5 | kit smoke20 rolls, ESTIMATED |
| **extra over training** | **~12-13** | sum |
| **total** | **~115-122 h (4.8-5.1 days)** vs the card's 4.3-4.6 | |

Order (Option A): H s0 -> mech check -> R10-F s0 -> [reads of H s0, F s0 after the seed-1 start or in the gaps] -> H s1 -> F s1 -> reads. Reads of a finished arm may wait for the next gap; each is a separate queue item (`thor_run_queue3.sh arm:h0 arm:f0 ...`).

## D. Effect on the stop rule (sec. 2.3 item 3, MM sec. 9 item 1) -- Option A only (MM ruling 2026-12-13)

The rule itself (STOP iff K-SHUF DECORATIVE at both inference seeds AND O-TGP4 < 1.0 PDMS headroom at both) is unchanged. The mechanism check runs on Thor between R10-H s0's end and R10-F s0's start: it costs ~2.1-2.4 h once, and the rule keeps its full saving (25.7-27.3 h per stopped run; 51-55 h more for the seed-1 pair).
Rejected, one line: Option B (start R10-F s0 first, check afterwards) -- the work is serial on Thor either way, so the total is the same, and only A keeps the rule's full saving.
