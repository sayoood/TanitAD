# Test card: HAct 2 learns how much room a plan leaves (H-HACT2-3)

Frozen 2026-12-25, before any training of the arms below and before the imagined arm of the second card (Ma0) was read. It follows `PREREG_HACT2B.md`. PI go, 2026-12-25: "Analyze all weaknisses, improve them then retrain. Our declared goal is defintely a world model and hirarchacy driven 95 + score". The sha256 is in `PREREG_HACT2C.md.sha256`.

## 1. What was seen before this card (MEASURED, NAVSIM v1.1 PDMS, open loop, non-reactive, one training seed, paired bootstrap over logs)

The second card's choice of the teaching is read: without the planning loss is better (Na0 92.52, Qa0 91.98 on D), so Ma0, its twin with imagination, is training.

| Na0 minus PL | D (8,424 scenes, 75 logs) | R1 (2,089 scenes, 30 logs, Las Vegas) |
|---|---|---|
| PDMS | +0.73 [+0.06, +1.48] | -0.38 [-1.31, +0.37] |
| distance kept (TTC) | **-1.20 [-1.96, -0.45]** | **-2.61 [-3.76, -1.56]** |
| progress (EP) | +1.97 [+1.41, +2.60] | +1.82 [+0.93, +2.49] |
| turn command | +6.38 [+4.59, +8.47] | +7.91 [+4.57, +11.33] |

* **Coming too close is the one row in which every HAct 2 arm so far is separated worse than PL.** The first card's bar 4 (navtest) forbids that, so it has to go before any navtest read.
* **When and with whom** (`thor/close.py`): of Na0's too-close picks 72 % (D) and 81 % (R1) start only 3 to 4 s ahead, mostly with a car beside ours that drives the same way or stands. The model gave these picks a chance of 98 % (median) of keeping away. A plan that keeps away existed in every one of these scenes.
* **What the check looks at:** NAVSIM carries the car straight on for up to 0.9 s, in its full width. With the true road users, on 81,900 plans of D (`thor/gapfit.py`): where the car carried on touches one, 83 % of the plans fail the check; with up to 0.25 m left 24 %; 0.25 to 0.5 m 10 %; 0.5 to 1 m 4 %; more than 1 m 1 to 2 %.
* **What the model looks at and learns:** ahead of the car only its middle line, not where its two sides will be; and only yes or no per step, never how close it was. Its ground cells are 1.3 to 1.7 m wide where a neighbouring car is.

## 2. The change

Two options, one purpose, tested together:
* `--ahead corners`: every plan also reads the map and the picture where the car's two sides will be 0.5 s and 1 s ahead of each step (12 points instead of 8);
* `--w-gap 0.2`: at every step from 0.5 to 4 s the plan's own state also has to say how many metres are left to the nearest road user while the car is carried straight on for 0 to 0.9 s (0 to 3 m). The label comes from the recorded boxes and is used in training only; at inference nothing but camera, turn command and measured own motion is read, as before. The score formula does not change: the prediction has no say of its own.

Every other value is that of the parent arm. The arms that existed before build the same weights and the same gradients in the new code, bit for bit (`thor/old_same.py`).

## 3. Arm

**Ga0** if the second card sends the imagined arm to the full run, **Ha0** if it sends the control: 25,163 scenes, 10 passes, seed 0. The parent is Ma0 or Na0.

## 4. Bars on D

1. **The fault goes:** TTC of the arm minus its parent at least +0.5 points, interval above 0.
2. **Nothing is paid for it:** PDMS of the arm minus its parent not below 0; NC and DAC not separated worse.

**Adopted** if both hold: the full run of the second card is then made with these two options, and the first card's bars 3 to 5 apply to it unchanged. **A claim that the score itself is better** needs at least +0.44 (twice the distance of PL's two seeds) with an interval above 0, else seed 1 of both arms first.

The full run waits for this read (about two hours), because it takes four to five hours and would have to be repeated. If the second card sends no arm to the full run, this arm is still trained, on the better parent, as the next lever on that design.

Read beside: R1 (TTC, PDMS, four families), the error of the predicted metres where it is tight, when and with whom the picks still come too close, every separated-worse row.

## 5. What follows, decided now

| result | next |
|---|---|
| both bars pass | full run with the two options |
| bar 1 passes, bar 2 fails | not adopted; full run of the parent; the trade is shown |
| bar 1 fails | not adopted; full run of the parent; next lever for this fault: finer cells beside the car (0.6 m) and the metres as a map of their own |

Expectation, written now: TTC +0.5 to +1.2, PDMS +0.2 to +0.7. This closes about half of the distance row's gap to PL on R1; the larger training set is expected to close more, because Na0's picks are believed 3.2 points safer than they are and that gap shrinks with more scenes.
