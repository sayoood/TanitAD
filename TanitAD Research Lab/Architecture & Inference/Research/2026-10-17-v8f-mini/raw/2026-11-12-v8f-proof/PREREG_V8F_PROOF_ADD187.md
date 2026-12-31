# PREREG ADD187 — third fine-tune seed of the ×3√3 vector action-consistency dose, box 2

**Status: FROZEN 2026-12-14 by the coordinator, before any training step of this card.** Parent, unedited: `PREREG_V8F_PROOF_ADD186.md` (sha256 2df093e1…), row 3 (THIRD-SEED): "seed 200 of that arm and of the control on box 2, own note".

## 0. Activation, and what was known at the freeze

* This card LAUNCHES only if ADD186's assembler names the card `ACTCONS-V2EF-THIRD-SEED` with candidate dose F (×3√3). Any other name parks this note unused.
* **Seen before the freeze:** the four families of all four ADD186 arms (bar 3), and the A3 / A4 reads and reader ceilings of the two ×9 arms. ×3√3 seed 0 is separated worse on the goal-position cells at 30, 50 and 80 m; the 80 m cell (D +0.706 m) lies outside the seed floor (+0.579 m). ×3√3 seed 100 is separated BETTER on the same three cells (80 m: −0.772 m).
* **Not seen at the freeze:** every A3 / A4 read and ceiling of the two ×3√3 arms (extractions still running).

## 1. Arms (3,000 steps each, box 2, in this order)

| run | `--w-act-cons` | seed | read pseudo seed |
|---|---|---|---|
| C0R0Bc_s0 | 0 (ADD185 control recipe, argv of C0R0B_s0 except seed and out) | 200 | 9055 |
| V2Fc_s0 | 2.51125e-05 (argv of V2F_s0 except seed and out) | 200 | 9054 |

One difference from the parents: the seed. Same machine, tree (873 files), cache manifest and torch; the chain refuses on any difference. Cost about 1.35 GPU-h; STOP when realised plus projected time exceeds **2.5 GPU-h**.

## 2. Reads

ADD186's readers, cells and bars, unchanged. Three own-seed pairs: V2F_s0 − C0R0B_s0, V2Fb_s0 − C0R0Bb_s0, V2Fc_s0 − C0R0Bc_s0. The bar 4 floor is the largest absolute A4 L2 k5 difference among the three control pairs, never below 0.26270. The cost floor of a family cell is the largest |D| among the three control pairs on that cell.

## 3. Names, first matching

"Holds" means at least 2 of the 3 seeds. "Cost" means a family cell separated worse against its own-seed control.

| # | name | condition | committed next lever |
|---|---|---|---|
| 1 | `V2F3-INVALID` | a control fails on any arm | fix the reader or the build first |
| 2 | `V2F3-COST-REPL` | the SAME family cell is separated worse in at least 2 of the 3 pairs | reach set without `act_embed` at ×3√3 plus its twin, own card |
| 3 | `V2F3-LEVEL` | bar 2 fails on at least 2 of the 3 seeds | failing cell `speed` (on any failing seed): two-regressor target; `lead_gap` only: the vector target on the R1 rollout recipe (`--wm-rollout-k 10 7 3`). Own card |
| 4 | `V2F3-CARRY` | bars 1, 2 and 4 pass together on at least 2 of the 3 seeds | RH_s1 / RH_s2 replication at ×3√3 (β and ρ per base), own note |
| 5 | `V2F3-OVER` | s / c* > 1.5 on at least 2 of the 3 seeds | dose 1.90814e-05 plus its twin, own note |
| 6 | `V2F3-LOW` | s / c* < 0.5 on at least 2 of the 3 seeds | ×9 is the dose that reaches the response: the LEVEL lever of row 3 at ×9, named by ×9's failing cell in ADD186; if ×9 kept bar 2 on both seeds, the split target |
| 7 | `V2F3-MIXED` | anything else | no carry; the LEVEL lever at ×9, as row 6 |

A CARRY here is single-base and one of two doses looked at. It stays PENDING until the RH_s1 / RH_s2 note reads, and every single-seed cost is listed beside it.

## 4. Beside (decide no name)

* All 13 family cells pooled over the three pairs (paired episode-cluster bootstrap, B 2,000), with the per-seed D of each. This interval answers "another draw of episodes", not "another training run".
* The three control pairs' goal-position differences, so the strategic seed noise is read from three controls.
* A3 L2 k15 `speed` and `lead_gap` skill per arm against its own control. ×9 loses most of the control's speed skill (0.318 to −0.095 on seed 0, 0.258 to −0.142 on seed 100); bar 2 only sees it once it is worse than copy.
* Distance keeping (LONGITUDINAL): the three-seed headway read, quoted only if its controls pass.

## 5. Controls

As ADD186 section 6: selfcheck PASS per arm bound to argv, tree and cache sha; `levers.w_act_cons` equal to the table; the argv difference audit (seed, out and nothing else); the reader controls of ADD186.

## 6. Limits

T0 diagnostics for A3 and A4, T1-kin/hb0.2 for the families; never driving performance. One base, three fine-tune seeds, one machine.
