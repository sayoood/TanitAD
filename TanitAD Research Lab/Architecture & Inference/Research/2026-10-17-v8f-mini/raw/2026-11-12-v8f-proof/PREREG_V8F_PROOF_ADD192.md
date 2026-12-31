# PREREG ADD192 (CONDREAD) — is the hierarchy's advantage kept in the driving conditions the training set holds less of? (banked dumps, no training)

**Status: FROZEN 2026-12-14 by the coordinator, before any HIERREP arm difference was split by road class or by day and night.**

## 1. Why

* Row 286 (ADD191): the world model's states carry no linear information about the planner's residuals above the reader's limit, and v8F does not read its world model at inference. The claim "plans by imagination" cannot be tested on v8F as built.
* The design element with replicated evidence is the hierarchy: row PROOF-40, after the own-state fine-tune DAG − FLATDAG = -0.0923 m ADE6 [-0.1678, -0.0246], six of six seeds. From scratch it is not established.
* Phase C asks for generalisation. A held-out-condition training run costs about 5 h per pair and seed on box 2. This read prices that run and picks its condition. It is NOT a generalisation result: every arm was trained on all conditions.

## 2. Objects

24 arms (HIER, FLAT, DAG, FLATDAG; seeds 0 to 5), banked T1-kin dumps, 2,399 windows, 141 clips. Conditions per clip from the release's selection manifest: road class (urban 92, intersection 26, highway 23 clips; 65 %, 19 %, 16 % of training) and `daynight_clock` (day 76, night 65; a 07 to 19 h clock rule, not measured light). Primary stage: DAG − FLATDAG. HIER − FLAT beside.

## 3. Read (T1-kin, never driving performance)

Per condition, the ten family rows and ADE6 of `hierrep_read.py`, unedited, with its two-level bootstrap (seeds, then clips; B 2,000). Interactions on ADE6: D(intersection and highway) − D(urban), D(night) − D(day), same bootstrap draws for both sides. STRATEGIC: the two arms differ only in what O reads, so S's own route read is not a contrast of this card; stated, not skipped.

**Price of the held-out run:** for n = 2, 3 seeds and each of the conditions night, highway, intersection and highway: SE(n) = standard deviation over 2,000 two-level draws of n seeds and the condition's clips; detectable difference = 2.8 × SE(n) (80 % power at the 5 % level). The seeds' spread after training on fewer conditions is assumed equal to today's.

## 4. Controls (any failure = row 1)

1. DAG − FLATDAG on all windows reproduces -0.0923 [-0.1678, -0.0246] and HIER − FLAT +0.0519, to 1e-4.
2. Window identity across the 24 arms; 141 of 141 clips have both condition fields; clip counts as in section 2.
3. Road class exchanged at random between clips (200 draws): the interaction's interval excludes 0 in at most 10 % of draws.

## 5. Names (DAG − FLATDAG, ADE6), first matching

| # | name | condition |
|---|---|---|
| 1 | `CONDREAD-INVALID` | a control fails |
| 2 | `CONDREAD-REVERSES` | in some condition the lower bound is above 0 (the flat arm is better there) |
| 3 | `CONDREAD-GROWS` | an interaction's upper bound is below 0 (the advantage is larger in the rarer conditions, or at night) |
| 4 | `CONDREAD-SHRINKS` | an interaction's lower bound is above 0 |
| 5 | `CONDREAD-EVEN` | neither interaction separated, and the point value is below 0 in all five conditions |
| 6 | `CONDREAD-MIXED` | anything else |

**Committed next step, whatever the name except row 1:** the condition with the smallest detectable difference at n = 3 is the held-out candidate. If that difference is at most 0.20 m, card ADD193 trains DAG and FLATDAG without that condition on box 2 (three seeds, about 15 h). If it is above 0.20 m, box 2 cannot answer the question with three seeds, the run is not started, and the PI gets the price of a version that can.

## 6. Limits

One evaluation set, few clips per condition (23 to 92). Expected before the read: EVEN or MIXED; detectable difference at n = 3 of 0.15 to 0.35 m.
