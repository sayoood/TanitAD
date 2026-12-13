# PREREG ADD186 — the vector action-consistency target at two higher doses, box 2

**Status: FROZEN 2026-12-13 by the coordinator, before any training step of this card.** Parents, unedited: `PREREG_V8F_PROOF_ADD185.md` (4b1d5f91…), its AM2 (4c923501…) and AM3 (75f0ffff…).

## 1. Why

ADD185 read **ACTCONS-V2D-LOW** (`C:/Users/Admin/v8proof_reads_a185b2/RESULT_A185B2.json`, T0, A4 L2 k5 lead-gap slope s, box 2):

| run | W_V factor | s [95 %] | s / c* | bar 2 | shift over own control |
|---|---|---|---|---|---|
| C0R0B_s0 / C0R0Bb_s0 | 0 | −0.979 / −1.241 | | | |
| V2TB_s0 | ×1 | −0.191 | | kept | +0.788 |
| V2DB_s0 | ×3 | +0.049 [−0.002, +0.099] | 0.292 | kept | +1.028 |
| V2DBb_s0 (seed 100) | ×3 | +0.058 [+0.006, +0.110] | 0.338 | kept | +1.299 |

The wrong sign is gone on both seeds and the level is kept, but the response is under half of the ceiling c* ≈ 0.169. The LOW row commits **W_V × 9 with its seed-100 twin**. This card runs that, and adds one declared dose between ×3 and ×9.

**Why the extra dose.** The level is close to its limit at ×3: copy minus imagined on A3 L2 k15 `lead_gap` reads [−123.7, +1.2] on V2DB_s0, and bar 2 fails when the upper end is below 0. ×9 may reach the response and lose the level. A dose between the two is the cheapest way to see whether a window exists where both hold.

## 2. Arms (3,000 steps each, box 2, in this order)

ONE lever against ADD185's V2DB_s0 / V2DBb_s0: `--w-act-cons`. Everything else is unchanged.

| run | dose | `--w-act-cons` | seed | read pseudo seed |
|---|---|---|---|---|
| V2E_s0 | ×9 (named by ADD185) | 4.34961e-05 | 0 | 9050 |
| V2Eb_s0 | ×9 | 4.34961e-05 | 100 | 9051 |
| V2F_s0 | ×3√3 | 2.51125e-05 | 0 | 9052 |
| V2Fb_s0 | ×3√3 | 2.51125e-05 | 100 | 9053 |

Factors are against ADD184's 4.8329e-06. Controls C0R0B_s0 (seed 0) and C0R0Bb_s0 (seed 100) are REUSED from ADD185: same machine, same tree (873 files), same environment. The chain refuses to start if the tree, the cache manifest or the torch version differs from ADD185's run record.

## 3. Predictions (ESTIMATED, beside, decide no name)

* Response: one more ×3 step adds between +0.08 and +0.24 (scalar curve's step W/10 → W/3, and the vector curve's step ×1 → ×3). So ×9: s +0.13 to +0.29, s / c* 0.8 to 1.7. ×3√3: s +0.09 to +0.17, s / c* 0.5 to 1.0.
* Mechanism: `predictors.1` sqrt(v) RMS ratio to the own-seed control at step 3,000 = sqrt(1 + (52,700 × 1.14988 × W_V)²) = 2.82 at ×9 and 1.82 at ×3√3, within ±25 %.
* Train log: last-sixth `act_cons_par` falls with the dose, below V2DB_s0's 1.796.

## 4. Reads and bars

Frozen readers, cells, bars 1 to 5, floor rule and cost rule exactly as ADD185 with AM2 and AM3. Pairs: V2E_s0 − C0R0B_s0, V2Eb_s0 − C0R0Bb_s0, V2F_s0 − C0R0B_s0, V2Fb_s0 − C0R0Bb_s0. Cost floor pair: C0R0Bb_s0 − C0R0B_s0. The bar 4 floor is therefore the value already read, 0.26270.

**Distance keeping (LONGITUDINAL family).** The single-seed headway read of ADD180 to ADD185 could not pass its own planted-fault control, because one control seed has no spread; those cards have no headway result from that file. This card reads both seeds together: arm seeds {0, 100} against control seeds {0, 100}, spread from the two controls. It stays beside and decides no name. The same read on ADD185, done before this freeze, passes all controls and finds no separated cell (11 of 11 OPEN; unsafe rate D −0.0009 [−0.0050, +0.0020]).

## 5. Names

**Per dose**, ADD185's table (with AM3's row and the rows LOW-LEVEL, OVER-LEVEL, UNRESOLVED) applied to the dose's two arms. STILL-SHORT is not used: this card's LOW row takes its lever.

**Card name, first matching.** "Response reached" means s / c* ≥ 0.5 on the dose's seed-0 arm.

| # | card name | condition | committed next lever |
|---|---|---|---|
| 1 | `ACTCONS-V2EF-INVALID` | any control fails on any arm | fix the reader or the build first |
| 2 | `ACTCONS-V2EF-CARRY` | at least one dose reads CARRY; if both do, the lower dose is the candidate | RH_s1 / RH_s2 replication at that dose (β and ρ per base), own note |
| 3 | `ACTCONS-V2EF-THIRD-SEED` | at least one dose reads UNREPLICATED, UNRESOLVED, INSIDE-FLOOR or FAIL-COST-FLOOR (lower dose first) | seed 200 of that arm and of the control on box 2, own note |
| 4 | `ACTCONS-V2EF-COST-REPL` | a dose has a replicated cost | reach set without `act_embed` at the lowest such dose, plus its seed-100 twin, own card |
| 5 | `ACTCONS-V2EF-BRACKETED` | ×3√3 reads LOW with bar 2 kept and ×9 has s / c* > 1.5, whatever its bar 2 | dose at the geometric mean, 3.30499e-05, plus its twin, own note |
| 6 | `ACTCONS-V2EF-OVER` | ×3√3 has s / c* > 1.5 with bar 2 kept, whatever ×9 reads | dose at the geometric mean of ×3 and ×3√3, 1.90814e-05, plus its twin, own note |
| 7 | `ACTCONS-V2EF-LEVEL` | bar 2 fails at a dose, whatever its response | failing cell `speed`: two-regressor target. `lead_gap` only: the vector target on the R1 rollout recipe (`--wm-rollout-k 10 7 3`) at the lowest dose whose response is reached, else at ×9. Own card |
| 8 | `ACTCONS-V2EF-LOW` | bar 2 kept; ×9 reads LOW | the dose is spent: the split target of ADD185's STILL-SHORT row, own card |
| 9 | `ACTCONS-V2EF-UNCLASSIFIED` | anything else | the coordinator reads the bars; the read kit's enumeration test lists every state that lands here before any checkpoint is read |

Two doses give two chances to read CARRY. A CARRY is therefore single-base, counted as one of two looks, and PENDING until the RH_s1 / RH_s2 note reads.

## 6. Controls and launch rules

As ADD185 section 6 and AM2 section 5: selfcheck PASS per arm bound to argv, tree and cache sha; `levers.w_act_cons` equal to the table; a 60-step smoke on V2E_s0. **STOP** when realised plus projected time exceeds **5 GPU-h** on box 2. An out-of-memory stop ends the card; a batch change needs an amendment.

## 7. Limits

T0 diagnostics for A3 and A4, T1-kin/hb0.2 for the families; never driving performance. One base, two fine-tune seeds, one machine. The controls were trained before this card and are shared by both doses, so the two doses' shifts are not independent.
