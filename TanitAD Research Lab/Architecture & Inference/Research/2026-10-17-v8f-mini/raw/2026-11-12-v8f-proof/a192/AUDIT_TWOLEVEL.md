# AUDIT_TWOLEVEL -- which v8proof rows rest on a clip draw taken separately per seed

Evidence classes: MEASURED = I read the code line; INHERITED = row text only (row-to-reader mapping is from the row's own words, not re-verified against the argv of each run). Register copy: C:/Users/Admin/v8proof_a186_drive/gac_now.md. Kit root K = F:/TanitAD-scratch/v8proof.

## The engine
K/pod/stageB/hierrep_read.py:149-165 `boot_two_level`; line 155 `counts = rng.multinomial(E, ..., size=(n_boot, S))` (MEASURED). Reached through `read_cell` (line 205), which is imported unchanged by K/spatial/q3/q3_read_r3.py (lines 40, 87, 94), which `read_rhacc10k.sub_read` runs (K/rhacc10k/read/read_rhacc10k.py:475), and by headway_read_r2.py:254/269/395, hiergap/hierrep_gaps.py:315/327/345, integ10k/read_longroll10k.py:580/585, read_handsrc_decomp.py:102, read_agerule_decomp.py:289 (MEASURED, call sites).
Key property (MEASURED, line 152-155): with S = 1 the seed index is always 0 and one clip draw is taken, which is a plain clip-cluster bootstrap. The defect exists only for S >= 2.

## Direction rule (my reading, ESTIMATED)
Intervals are too narrow. A claim that an interval EXCLUDES 0 (HIER, BETTER, WORSE, separated, FAIL on a "not separated worse" bar) can flip. A claim that an interval INCLUDES 0 (OPEN, NOT-SEPARATED, EQUAL, NO-COST, "0 cells separated worse" PASS) can only get more secure.

## Classes by reader code (MEASURED)
| reader | file:line | class |
|---|---|---|
| hierrep_read.boot_two_level and everything importing it with S>=2 | pod/stageB/hierrep_read.py:155 | SEPARATE |
| q3_read_r3 family cells, S = number of bases | spatial/q3/q3_read_r3.py:87,94 | SEPARATE when S>=2, SHARED-equivalent when S=1 |
| imag_read / latvis2 lv2_read `boot_plan` (C has shape (B,K), one draw per slot) | imaghead/imag_read.py:90-96; latvis2/lv2_read.py:41-46 | SEPARATE |
| hiergap/hierrep_gaps stat_cell, auc_cell | hiergap/hierrep_gaps.py:327,345 | SEPARATE |
| leadscr plan_lead_read (clip index drawn inside the per-seed loop) | leadscr/n1/plan_lead_read.py:129-132 | SEPARATE |
| a192 first reader (control 3 failed at 21.5 %) | a192/code/read_a192.py:23 | SEPARATE (replaced by read2_a192.py:23, one draw, SHARED) |
| closeread boot_totals | closeread/closeread_fit.py:234-246 | SHARED |
| dscale_lead, finegrid_r `two_level` (inner="shared" is the decision form; "per_seed" only in the beside block) | dscale_lead/dscale_lead_read.py:93-104; finegrid_r/finegrid_r_read.py:93-104 | SHARED |
| kinclose4, kinclose6 | kinclose/kinclose4.py:150-152; kinclose6.py:115-117 | SHARED |
| a189, a190, a191 readers (one W per base, contrast per base) | a189/code/reader_a189.py:141,183; a190/code/reader_a190.py:146,196; a191/code/reader_a191.py:178 | PER-SEED (safe) |
| a183..a188 acfam readers: a184, a185, a185b2, a186, a187 lever pairs, a188 all run ONE base (SEEDS_ALL tuples of length 1) | a184/reads/read_acfam_a184.py:32; a185 :33; a186 :32; a187 :SEEDS_ALL; a188 :33 | PER-SEED (S=1, safe) |
| a183 acfam reader (bases 0 and 1) | a183/reads/read_acfam_a183.py:10-11,42 | SEPARATE |
| a187 POOLED READ over three own-seed pairs (seeds 0,1,2 through the same engine; the card was stopped, row 281) | a187/reads/read_acfam_a187.py:9 (pooled_read) | SEPARATE, but never produced a quoted number |
| strategic family engine strat_roll_read.boot | integ10k/strat_roll_read.py:242-255 | PER-SEED (one draw) |
| anticopy/read2 readers for ADD157 (2 bases), ADD156/174/177 families (CTL, RKHI, RKLO, AXRK, AX1, AXRK4, AXC1: 2 bases), ADD179 (3 bases) | anticopy/read2/read_acfam*.py (EST_FAM string, seeds tuples) | SEPARATE |

## Rows
| row | name / claim | class | at risk | data to recompute | recompute |
|---|---|---|---|---|---|
| PROOF-40 HIERREP | HIER-DOMINATES (all-window ADE6 -0.0923 [-0.1678, -0.0246]; critical -0.1953 [-0.2930, -0.0982]; 10 family rows) | SEPARATE (hierrep_read:155, S=6) | YES. Upper bound -0.0246 sits 0.34 half-widths from 0 (half-width 0.0716). ALREADY RE-READ with one shared draw: a192/out/RESULT_A192_AM1.json gives all-window ADE6 -0.0923 [-0.1990, +0.0163] (the interval now includes 0), critical -0.1953 [-0.3404, -0.0463] still separated, NAME_PROOF40 = HIERREP-HOLDS-CRITICAL-ONLY. In the same file, DAG-FLATDAG all-window curvature -0.0261 [-0.0524, -0.0007] becomes separated; tactical-band ADE -0.1444 [-0.3052, +0.0143] is not. HIER-FLAT: critical ADE6 -0.1582 [-0.3045, -0.0082] stays separated. | per-window dumps pulled under C:/Users/Admin/v8proof_reads and K/hier/ (the a192 reader already read them) | DONE (a192) |
| PROOF-38, 42, 45 (DATAEFF, SPATIALREP, six-seed names HIER-GAP-EQUAL, SELECT-EQUAL, DATA-SATURATED, KNEE-1/8, GRID-NO-COST) | INHERITED mapping to hierrep/q3/hiergap engines | SEPARATE | Names are mostly "equal / no cost" (safe direction). Exposed pieces: row 42 Q3 `WORSE` cells [+0.4619, +1.0573], [+0.1705, +0.5617] (far from 0, low risk); row 38 text itself says two seeds interval is wide. | dataeff/read/out_final*, spatial/q3/out_final | yes (CPU) |
| PROOF-48 HEADWAY, PROOF-204/205 HW3 (headway_read_r2, S=3 via read_cell) | DISTANCE-EQUAL, HW3-NOT-SEPARATED | SEPARATE | no (names assert inclusion of 0). The C* beside value +0.0160 [+0.0070, +0.0266] "worse side" is exposed but decides nothing. | headway/ out folders, hw3root | yes |
| PROOF-64, 66 RULEOWN | OWN-RULE-FLAT, OWN-RULE-L1-FLAT use "two-level interval over two bases includes 0" | SEPARATE (S=2 bases) | no for the names (include 0; narrow intervals still include 0). Contact-rate and cost cells quoted as separated are exposed. | rulefc/, distrule/ pulled dumps | yes |
| PROOF-68, 70, 73, 76, 77, 80, 86, 88, 92, 96 (IMAGLEAD, LATVIS-2, ACTCONS ladders; imag_read, lv2_read) | IMAG-HEAD-ADDS, TOKENS-IMAGINED, LOW-WEIGHT-CONFIRMED, LEVEL-... | SEPARATE (imag_read.py:93; lv2_read.py:44), INHERITED row mapping | YES for names that require an interval above or below 0 (IMAG-HEAD-ADDS, TOKENS-IMAGINED, LOW-WEIGHT-RESPONDS); row 92's "level kept" clause uses "two-level interval of H1 not below 0". Row 92 text says two-level bootstrap over bases, then episodes. | imaghead/, latvis2/ dumps | yes (CPU) |
| PROOF-97, 99, 117, 135, 192, 194, 195 (finegrid_r, dscale_lead, closeread-type probes) | row 117 even prints the independent-draw variant beside | SHARED (decision form) | no | n/a | n/a |
| PROOF-103, 122, 126, 132, 133, 134 (integ10k family reader of ADD46, two-level over two model seeds; handsrc/agerule decomp) | names of the form -BETTER, -WORSE, -LOWER; row 126 cells "four families BETTER each" and `ACC-...-WORSE` | SEPARATE (read_longroll10k.py:580; read_handsrc_decomp.py:102; read_agerule_decomp.py:289) | YES for every BETTER/WORSE family name; row 126 contact -0.0350 [-0.0598, -0.0136] and falling-behind +0.0273 [+0.0007, ...] are close to 0 (second one lower bound 0.0007). Decomposition parts in row 132 are far from 0 (+6.687 etc.), low risk. | integ10k/ out folders and T1-kin dumps (box 2 pulls) | yes if dumps are on F: |
| PROOF-206 RHK10K and the ROLLHIST lever-3 read (row at line 17964, "two levels, pooled over seeds 0 and 1") | family names with spread bar | SEPARATE | yes where a name needs separation | rhacc10k/read_rhk/ | yes |
| PROOF-224, 225, 226 (ADD156 families, 2 bases pooled) | bar 3 PASS "0 cells separated worse" | SEPARATE (anticopy/read2/read_acfam.py) | no (PASS is the safe direction); "one separated cell in RKLO's favour" is exposed but beside | v8proof_reads/fam/ (AC_CTL, AC_RKHI, AC_RKLO dumps) | yes |
| PROOF-227, 228, 229 (ADD157, 2 bases) | bar 3 holds, 0 of 13 separated worse; one separated-better STRATEGIC cell | SEPARATE (read_acfam_a157.py:129, seeds (0,1)) | no for bar 3; "separated better pos_80m_tick3 -0.344 [-0.616, -0.076]" is exposed but beside | v8proof_reads_a157/fam/pull | yes |
| PROOF-251, 257, 258 (AXRK, AX1, AXRK4, AXC1 bar 3) | bar 3 PASSES, no cell separated worse | SEPARATE (read_acfam_axrk4.py:31, read_acfam_axc1.py:31) | no (safe direction) | v8proof_reads/AXRK*_s*, fam/ | yes |
| PROOF-261 (ADD179, 3 bases) | bar 3 PASSES, 0 of 13 worse | SEPARATE (read_acfam_a179.py:129, seeds (0,1,2)) | no (safe direction) | v8proof_reads_a179/ | yes |
| PROOF-256 (ADD176 INT-COSTS) | name rests on ONE cell: LATERAL yaw-rate +0.2173 [+0.0182, +0.4343], pooled over 2 bases | SEPARATE (add176/reads/read_acfam_a176.py; engine hierrep) | YES, highest. Lower bound 0.0182 is 0.09 half-widths from 0 (half-width 0.2080), so a shared draw very probably includes 0 and the name would change (INT-NO-COST or the like by the card rules). Its floor reading (CTLb minus CTL -0.1631) is also on the same engine. | C:/Users/Admin/v8proof_reads_a176/fam/pull (AC_INT_s0/s1, AC_CTLr_s0/s1, AC_CTL, AC_CTLb present) | YES, CPU, same reader with a shared-draw engine |
| PROOF-272 (ADD183, INTW vs CTLrW, two bases; levers INT-COSTS, names INTW-HELPS/-NO-COST/-COSTS) | OPEN in the register; reader a183/reads/read_acfam_a183.py is SEPARATE | YES if it is read with this reader | pulled dumps for a183 not found under C:/Users/Admin (no v8proof_reads_a183 folder) | check box 2 / F: a183/pod_in | blocked on finding the dumps |
| PROOF-270, 273, 274, 275, 276, 278 (a180-a186, one base) | lever pairs, bar 3 | PER-SEED (S=1) | no | n/a | n/a |
| PROOF-279, 281 (ADD187, stopped) | no result | SEPARATE pooled path only | no (no numbers) | n/a | n/a |
| PROOF-282, 283 (ADD188, R1-CARRY, bars 1-3, pairs per seed 100 and 200) | `R1-CARRY` | PER-SEED (read_acfam_a188.py:33, S=1; T0 reads are per-seed clip-cluster) | no. The "mean +0.0347 [+0.0088, +0.0634]" of two seeds is a T0 pooled number; its engine is the A3 reader (not the family engine); not read in detail here (INHERITED). | a188/reads, v8proof_reads_a188 | yes |
| PROOF-284, 285 (ADD189, ADD190) | LEADSTATE-INVALID, LEADSTATE2-INVALID | PER-SEED (one W per base, a189/a190 readers) | no | n/a | n/a |
| PROOF-286+ (a191, a192) | a191 PER-SEED; a192 first reader SEPARATE (read_a192.py:23), rerun SHARED (read2_a192.py:23) | a192 first run is already identified by its own control 3 | n/a | a192/out | done |

## What I did not find or did not verify
* Mapping of rows 1-37, 51-63, 78-91, 100-116, 118-121, 123-125, 127-131, 136-223 to a reader was not done row by row; I scanned the register for the wordings you listed (two-level, seeds then, pooled over seeds, both bases pooled, 2-level) and read the reader code families, so rows that name no estimator are not classed.
* ADD183 dumps (INTW, CTLrW) were not found on C:; the row is OPEN anyway.
* Exact S of each run in rows 64-66, 103, 122-134, 206 comes from row text (two bases / two model seeds), INHERITED.
* The one-cell question for row 256 can be settled on CPU in minutes with the pulled a176 dumps.
