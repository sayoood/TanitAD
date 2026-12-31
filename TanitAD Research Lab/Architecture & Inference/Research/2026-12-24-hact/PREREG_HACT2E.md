# Test card: a more careful rule for joining the sub-scores (H-HACT2-5)

Frozen 2026-12-25, while the first full run (Mf0) trains and before any full run is read. It follows `PREREG_HACT2D.md`. PI go, 2026-12-25: "Analyze all weaknisses, improve them then retrain. Our declared goal is defintely a world model and hirarchacy driven 95 + score". The sha256 is in `PREREG_HACT2E.md.sha256`.

## 1. What was seen before this card (exploratory, MEASURED on stored picks of the small heads, NAVSIM v1.1 PDMS, open loop; `read/H2_CAREFUL.txt`)

The third card's arm (Ga0) did not cure "comes too close". What is wrong is not mainly the belief over all plans (Ma0 says 70.6 %, 70.0 % is true) but the belief about the plan that is PICKED (98.9 % against 95.0 %): the best of 149 plans is one on which the model errs upwards. The score formula takes that belief at face value.

Two numbers in the rule that joins the head's own five beliefs are changed: **distance kept counts 15 instead of 5, driving in the direction of traffic 0.20 instead of 0.05.** The score that is measured (PDMS) stays as it is.

| careful minus built-in | D: score | D: distance kept | D: distance kept against PL | D: direction against planner | R1: score |
|---|---|---|---|---|---|
| Ma0 | +0.07 [-0.16, +0.33] | +0.84 [+0.53, +1.19] | -0.27 [-0.86, +0.32] | +0.02 [-0.23, +0.28] | +0.58 [+0.07, +1.08] |
| Na0 | +0.14 [-0.06, +0.34] | +1.13 [+0.85, +1.44] | -0.08 [-0.76, +0.61] | -0.15 [-0.44, +0.13] | +0.41 [+0.00, +0.81] |
| Ga0 | +0.12 [-0.07, +0.31] | +0.77 [+0.50, +1.06] | -0.18 [-0.85, +0.50] | +0.00 [-0.27, +0.27] | +0.40 [-0.09, +0.98] |
| Wa0 | +0.00 [-0.17, +0.19] | +0.77 [+0.53, +1.05] | +0.65 [-0.00, +1.24] | **-0.56 [-0.96, -0.22]** | +0.09 [-0.28, +0.42] |
| Ma0 and Na0 together | +0.36 [+0.11, +0.61] | +1.14 [+0.82, +1.49] | +0.41 [-0.16, +0.96] | -0.07 [-0.34, +0.17] | +0.27 [-0.32, +0.93] |

It is paid with progress (-0.72 to -0.98 on D, separated in every arm) and some turn command (which stays far above the planner). The two rows in which Ma0 was separated worse, distance kept against PL and direction against the planner, are not separated any more.

**How the two numbers were found:** 15 by looking at one-value families on D and R1 for ten heads or pairs; chosen on nine tenths of D's drives and measured on the tenth left out, the weight is worth +0.08 to +0.36 in nine of ten and -0.02 in one. 0.20 because it is the smallest value tried (0.05, 0.10, 0.20, 0.40) at which direction is not separated worse than the planner in any of Ma0, Na0 and Ga0. D and R1 have therefore been used to choose them; the full arms and navtest have not.

## 2. The test

The final form of the fourth card (J or S, decided first and under the built-in rule, exactly as written there) is read on D under both rules. Every head is put under the careful rule first, then the scores are averaged. The two numbers are fixed; nothing is tuned on the full arms.

**The careful rule is taken** if, careful minus built-in on D:
1. PDMS is not below 0, and
2. distance kept is better with an interval above 0, and
3. collisions, road and direction are not separated worse.

Otherwise the built-in rule stays.

The arm that comes out has to pass bar 3 of the first card (at least +1.0 over PL on D, interval above 0; on R1 not separated worse than PL). Then navtest is read once, for that arm, against bar 4 as written in the first card. The same form under the other rule is shown beside it and decides nothing.

`thor/nt2_bar3.py` holds these rules and `thor/nt2_careful.py` the two numbers; `thor/t_nt2.py` checks both (31 checks), and the whole path was rehearsed on R1.

## 3. What this is not

No new knowledge: the head sees and imagines what it did before. It is a price list. The value of knowing better is far larger: with the truth in place of its belief about distance kept, Ma0 would stand at 95.70 on D instead of 92.86 (road 94.21, progress 95.53, which contains collisions and road). More than half of the too-close picks concern standing cars and objects. So the next lever after the full runs is seeing them better (finer cells near the car), as the third card already names.

## 4. Expectation, written now

Careful minus built-in on D for the full arms: PDMS 0.0 to +0.3, distance kept +0.5 to +1.0, progress -0.5 to -0.9. The full arms have seen three times as many scenes and may be less over-confident; then the careful rule gains less and may fail its first condition. Navtest expectation stays 91 to 93.

## 5. Interval

Paired bootstrap over logs, B 2,000: another draw of drives, not another training run.
