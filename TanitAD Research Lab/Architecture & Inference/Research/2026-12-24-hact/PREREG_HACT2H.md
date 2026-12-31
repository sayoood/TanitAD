# Test card: two older pictures (H-HACT2-8)

Frozen 2026-12-26, before any training of the arms below and before any full run of HAct 2 was read (Mf0 was training, step 5,000 of 20,744, unread). PI go, 2026-12-25: "Analyze all weaknisses, improve them then retrain. Our declared goal is defintely a world model and hirarchacy driven 95 + score". The sha256 is in `PREREG_HACT2H.md.sha256`.

## 1. What was found (MEASURED on D, no training; `RESULTS_HACT2G.md` section 4, `read/H2_NOPREV.txt`)

* What the picks lack is less the place of everybody now (+0.47 over a control) than what they will do (+1.52 with their recorded future).
* **The one picture from before is worth a lot.** Ma0 learned with 18 % of its scenes having no picture of 0.5 s ago, so leaving it out is a case it knows. Without it Ma0 loses **1.42 points [1.02, 1.82]** on the 6,955 scenes of D that have it, 1.97 of distance kept [1.38, 2.57]; above 5 m/s 2.09 [1.37, 2.92] and 3.15 [2.10, 4.33]; standing nothing.
* HAct 2 reads the pictures of now and 0.5 s ago. NAVSIM gives every scene four: also those of 1.0 and 1.5 s ago. They show how others change their speed, and what now stands beside the car, outside the three front cameras.

## 2. The change

* The pictures of 1.0 and 1.5 s ago go through the same frozen encoder and the same reading as the other two, laid on the same ground map by the places the car itself recorded (NAVSIM's own input; worked out from speed and turning alone they would be off by 0.3 m and 0.3 degrees in the middle case, by 4 degrees in one scene of ten). One more layer adds them to the fused map: 51,680 weights. Nothing else changes; every other weight starts as in Ma0.
* No picture has to be made for training: 69 % and 59 % of the scenes of D and of the training sets find theirs among the stored ones (both in 57 %: 4,772 scenes of D), the others are told that it is missing. On R1 and navtest every scene has all four.
* Inference stays vision, turn command and the car's own measured motion.

## 3. Arm (25,163 scenes, 10 passes, seed 0)

**La0** = Ma0 with the two older pictures. Parent Ma0.

## 4. Bars

D is read on **the scenes that have both older pictures**, because every navtest scene has them. All of D is reported beside it.

1. **Claim** "older pictures make better picks": La0 minus Ma0 at least +0.5 PDMS on these scenes, interval above 0 (one seed is enough by the first card's rule: twice the distance of PL's two seeds is 0.44).
2. **Recipe of the full runs:** the older pictures cost no weight worth naming and are there on navtest, so they are taken up on less than the claim: La0 minus Ma0 at least **+0.2** on these scenes, interval above 0; NC, DAC and distance kept not separated worse there; the mean over all of D not below 0; R1 not separated worse. Otherwise Mf0 goes on where it stopped and the full runs stay as they were.
3. Read beside it and reported whatever it says: every separated-worse row, the four families on R1, levels removed, present map in place of the imagined one, a random other future, points left on the training scenes.

## 5. Order of work, changed by this card before any full run was read

Mf0 saves itself and stops; it goes on from there if the recipe stays M. La0 trains and is read. Then the full runs of the recipe, seeds 0 and 1. Then, unchanged: `PREREG_HACT2D.md` (joint pick or single), `PREREG_HACT2E.md` (careful rule or built-in), bar 3 of `PREREG_HACT2.md`, navtest once if it holds, against bar 4 there as written. One layout at inference (`PREREG_HACT2G.md`, bar 4).

## 6. Expectation, written now

La0 minus Ma0 on the scenes with both: +0.2 to +0.8 PDMS, distance kept +0.3 to +1.0, more above 5 m/s, nothing when standing. The second older picture brings less than the first. Navtest 91.5 to 94; 95 is not expected from this step.

## 7. Interval

Paired bootstrap over logs, B 2,000: another draw of drives, not another training run. NAVSIM v1.1 PDMS, open loop, other traffic does not react.
