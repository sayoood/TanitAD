# ASSEMBLE_AXRK4 — the step that turns the three AXRK4 reads into the AXRK4 result and the dose contrast

Tier: A3/A4 and head read T0; four families T1-kin/hb0.2. Evidence class of every output: MEASURED (ours). Nothing here names a branch; the coordinator maps outputs to AM4 section 4 and 5.
All scripts are new files beside the originals (originals, cards and pinned files unedited). CPU only.

## Start condition (all three)
| read | done marker | failure marker |
|---|---|---|
| A3/A4 | `C:/Users/Admin/v8proof_reads/AXRK4_READS_DONE.txt` | `STOP.txt` in the same folder naming AXRK4 |
| head read | `next_arms/headread/HEADREAD_AXRK4.done` | `HEADREAD_AXRK4.STOP` |
| box-2 families | `ZZAXRK4-DONE` in `anticopy/b2fam/drive_axrk4.out` (pulled dumps `fam/pull/AC_AXRK4_s0`, `_s1`) | `ZZAXRK4-STOP <why>` |

## One command per read (or all five steps: `bash next_arms/run_assemble_axrk4.sh`)
Python = `C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -B`; R = `C:/Users/Admin/v8proof_reads`; V = `F:/TanitAD-scratch/v8proof`.

| step | command (cwd) | inputs | outputs |
|---|---|---|---|
| 1 A3/A4 + dose | `assemble_reads_axrk4.py --arm AXRK4 --ref RKHI --dose-ref AXRK` (V/anticopy/read2) | R/anticopy/AXRK4_s{0,1}/imag/ and imag_near/imag/RESULT_IMAG_s9013, s9014; the banked CTL, CTLb, RKHI, AXRK results; R/AXRK4_s*/I1_LOCAL.json; V/../v8proof_runs/AXRK4_s*/selfcheck.json | R/READ_A3A4_AXRK4.json and .md (READ_A3A4.json is never written) |
| 2 families | `read_acfam_axrk4.py --arm AXRK4 --dose-ref AXRK --pull R/fam/pull --out R/fam/read/acfam_axrk4` (V/anticopy/read2) | R/fam/pull/AC_{AXRK4,AXRK,CTL,CTLb,RKHI}_s* dumps and ticks; pinned read_rhacc10k.py (sha asserted) | R/fam/read/acfam_axrk4/READ_ACFAM.json and .md (pairs AXRK4-CTL deciding, AXRK4-RKHI and AXRK4-AXRK beside, floor CTLb-CTL, bar 3 block `ADD174-AM4`) |
| 3 headway | `headway_read_r2.py read --t1-root R/fam/pull --pairs AC_AXRK4:AC_CTL,AC_AXRK4:AC_RKHI,AC_AXRK4:AC_AXRK --seeds 0,1 --spread-arm AC_CTL --spread-seeds 0,1 --out-dir R/fam/read/hw_axrk4` (V/headway, env as in run_assemble_axrk4.sh) | same pull | R/fam/read/hw_axrk4/RESULT_HEADWAY.json. The floor is the banked R/fam/read/hw_floor2 (CTLb-CTL, `--spread-seeds 0,1`, all six controls PASS), re-used unchanged: it does not depend on AXRK4 |
| 4 assemble | `assemble_acfam_axrk4.py --arm AXRK4 --dose-ref AXRK` (V/anticopy/b2fam/read) | outputs of steps 1 to 3 + hw_floor2 | V/anticopy/b2fam/read/RESULT_ACFAM_AXRK4.json and VERDICT_ACFAM_AXRK4.md |
| 5 head read | `summarise_headread_axrk4.py --arm AXRK4 --dose-ref AXRK --a3 R/READ_A3A4_AXRK4.json` (V/next_arms/headread) | next_arms/headread/out/AXRK4_s{0,1}/HEADREAD_AXRK4_s*.json (AXRK x 1 beside from out/AXRK_s*) | next_arms/headread/out/HEADREAD_SUMMARY_AXRK4.json and .md |

Tests (CPU, about 1 min): `next_arms/test_assemble_axrk4.py` (see its docstring).

## Where each AM4 quantity comes from
* Bar 1: `READ_A3A4_AXRK4.json` ADD174.`AXRK4_vs_RKHI_bar4`.bar1_pass (A4 L1 k10 and L2 k5 `lon|lead_gap` labels, near bin, both bases). Same key in RESULT_ACFAM_AXRK4.json `bars_1_2_4_detail`.
* Bar 2: same block, bar2_pass (no WORSE-THAN-COPY lead_gap cell, at least one IMAGINES at L1 k10 / L2 k5, lead_closing not UNREADABLE at one of them).
* Bar 3: RESULT_ACFAM_AXRK4.json `bars["3"]` and `separated_worse_family_cells_q3_strategic["AXRK4-CTL"]` (four families, LONGITUDINAL / LATERAL / TACTICAL / STRATEGIC in full; B 2,000; paired episode-cluster bootstrap); headway cells U/C/F in `headway` (beside, with the floor).
* Bar 4: `bar4_A4_L1_slope` and `bar4_A3_L1k10_lead_gap_skill` in the same block: AXRK4 minus RKHI at RH_s0 against |CTLb - CTL|.
* Controls: `controls_all_pass` (A3/A4 controls incl. AXRK4 i1 and init read-back, q3, strategic s1-s9, headway h1-h6 incl. floor).
* Dose effect AXRK4 minus AXRK (beside, decides nothing): `READ_A3A4_AXRK4.json` `dose_contrast_beside` (per-cell A3 skill and A4 slope deltas per base, labels side by side, near and unbinned, bar-4 cells against the floor); RESULT_ACFAM_AXRK4.json `dose_cells_beside` and `headway["AXRK4-AXRK (dose, beside)"]`.
* Head read: `HEADREAD_SUMMARY_AXRK4.json` `cells[<cell>].label` per NOTE section 2 (imag_minus_copy ci and control (a); not decision_input) and `another_direction_condition`.

## Mapping from outputs to AM4's named branches (the script writes no name; `name_written` is null)
First failing in the card's order, as AM4 section 4:
| output reads | AM4 name | AM4 section 5 consequence text |
|---|---|---|
| `controls_all_pass` false | AUXIMAG4-INVALID | fix the failing instrument and re-read |
| bar 3 false (`bars_failing` has 3) | AUXIMAG4-FAIL-COST | AX1 clears bar 3 (banked): next arm AXRKLO at 5.503; if AX1 also fails 3, W / 4 on AXRK |
| bar 2 false | AUXIMAG4-FAIL-NOTLEARNED | the head's own read decides: `another_direction_condition` true in HEADREAD_SUMMARY_AXRK4 = "the probe reads another direction" (A3 through a probe fitted on imagined states); false = "the imagined states do not carry it" (auxiliary on context-1 rollouts) |
| bar 1 or 4 false (2 and 3 true) | AUXIMAG4-FAIL-A4 | ADD157's consistency term on AXRK4's base, through ADD157's frozen probe |
| bars 1 to 4 true, controls true | AUXIMAG4-PASS | AXRK4's recipe replaces RKHI as ADD157's world-model factor; A5 and B5 follow |
Bars reading `null` in `bars` (listed in `bars_unknown`) mean an input was incomplete (bar 3 INCOMPLETE or results missing): read the named input, do not map.
The dose contrast, the unbinned cells and the AXRK x 1 head read sit beside every row and decide none of them.
