# Test card: the two training seeds of the full arm decide together (H-HACT2-4)

Frozen 2026-12-25, before any full run was trained and before the arm of the third card (Ga0) was read. It follows `PREREG_HACT2.md` (section 2: a full arm has two training seeds). PI go, 2026-12-25: "Analyze all weaknisses, improve them then retrain. Our declared goal is defintely a world model and hirarchacy driven 95 + score". The sha256 is in `PREREG_HACT2D.md.sha256`.

## 1. What was seen before this card (exploratory, MEASURED on stored picks, NAVSIM v1.1 PDMS, open loop; `read/H2_TWO_HEADS.txt`)

Every HAct 2 arm believes its own picks are safer than they are (Ma0: 98.9 % keep distance by its own word, 95.0 % do). Picking the best of 149 plans favours the plans on which the model errs upwards. Two separately trained heads rarely err on the same plan, so the mean of their scores should be harder to fool.

| two heads, mean of scores | D, against the mean of the two alone | R1, against the mean of the two alone | D, against PL |
|---|---|---|---|
| Ma0, Wa0 | +0.40 [+0.22, +0.60] | +0.52 [+0.12, +0.93] | +1.51 [+0.85, +2.24] |
| Ma0, Na0 | +0.28 [+0.11, +0.45] | +0.63 [+0.27, +0.99] | +1.16 [+0.45, +1.93] |
| Na0, Qa0 | +0.25 [+0.05, +0.45] | +0.78 [+0.50, +1.08] | |
| Wa0, Ca0 | +0.35 [+0.16, +0.54] | +0.33 [+0.13, +0.51] | |
| PL, its two seeds (one recipe) | +0.23 [+0.09, +0.40] | +0.07 [-0.14, +0.28] | |

(The last column was read with the mean of the beliefs; the two ways differ by at most 0.02 on D.) With Ma0 and Wa0 the distance row is level with PL (D -0.12 [-0.71, +0.42], R1 -0.02 [-0.99, +1.02]). Only PL's row shows two seeds of ONE recipe, and there the gain is smaller. That is what this card tests on HAct 2.

## 2. The change

The full arm's two training seeds, f0 and f1, each score all 149 plans; the pick is the plan with the highest mean score. Nothing is trained for it, nothing is tuned, both weigh the same. The image encoder runs once; the second head adds 10.3 M weights used at inference. The whole comes to about 302 M, **2 M above the 300 M goal**. If this arm is adopted, bringing it back under 300 M is owed (named levers: parts of the planner that only training uses, or the encoder cut one block earlier).

## 3. Bars

J = the joint pick, S = the mean of the two seeds each picking alone (the full arm of the first card).

1. **Two are better than one:** J minus S at least +0.2 PDMS on D, interval above 0.
2. **Bar 3 of the first card, unchanged, for the final arm:** minus PL at least +1.0 on D, interval above 0; on R1 not separated worse than PL.

**Final arm:** J if bar 1 holds, else S. Only the final arm has to pass bar 2, and navtest is read once, for the final arm, against bar 4 of the first card as written there (at least +1.0 over PL, interval above 0; NC, DAC, TTC, EP none separated worse than PL; turn command and direction not separated worse than the planner). The other of the two is shown beside it in the same read and decides nothing.

## 4. What follows, decided now

| result | next |
|---|---|
| bars 1 and 2 hold | navtest with J |
| bar 1 fails, bar 2 holds for S | navtest with S |
| bar 2 fails | navtest is not read |

If J reaches navtest, the next lever is to teach one head what the two know together, which brings the size back to 292 M.

Expectation, written now: J minus S +0.2 to +0.4 on D; the final arm minus PL +1.5 to +2.5 on D; navtest 91 to 93. 95 is not expected from this step.

## 5. Interval

Paired bootstrap over logs, B 2,000. For S the two seeds are averaged per scene on one draw. It answers "another draw of drives"; with two training seeds the luck of a training run is seen, not measured well.
