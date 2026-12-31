# Test card: a plan is the drive the car makes of it (H-HACT2-6)

Frozen 2026-12-25, before any training of the arms below. The full run Mf0 was running; nothing of it was read. It follows `PREREG_HACT2C.md` to `PREREG_HACT2E.md`. PI go, 2026-12-25: "Analyze all weaknisses, improve them then retrain. Our declared goal is defintely a world model and hirarchacy driven 95 + score". The sha256 is in `PREREG_HACT2F.md.sha256`.

## 1. What was found (MEASURED; `read/H2_CAUSE.txt`, `read/H2_DRIVE_LOOK.txt`)

NAVSIM does not score a plan as drawn. It gives the plan to a tracker and a bicycle model with lag and scores the drive that comes out. HAct 2 was taught with the scores of that drive but read its maps along the plan as drawn. On 1,059 scenes of D (157,791 plans):

* the drive lies 0.3 m further along at the median, over 1.3 m off in a tenth of the plans after 4 s; 0.6 to 0.8 m aside and 6 to 8 degrees of heading in a tenth of them from 2 s on;
* of Ma0's 421 too-close picks on D, 59 % show a conflict with the true road users on the plan as drawn, **95 % on the drive** (PL 64 % and 93 %);
* among the planner's 16 best plans of a scene the true boxes explain the distance verdict of 91.0 % of the plans as drawn, 97.2 % as driven.

The drive follows from the plan and the measured forward speed and acceleration at t0 by arithmetic. `stack/tanitad/models/vehicle.py` does it in torch; against NAVSIM's own simulator the largest difference over the 157,791 plans is 0.03 mm (`thor/veh_check.py`; a fixture of 288 plans in `tests/test_vehicle.py`). No map, road user or label goes in. The packs hold the length of the speed vector instead of its forward part; that matters in 0.6 % of the plans, by up to 1.9 m, in scenes where the car slides or creeps backwards, and is left as it is.

It is also one more difference that goes away: NAVSIM draws the curve between a plan's points with another end condition than HAct 2 did.

## 2. The change

`--path driven`: from the first line of the scoring on, a plan IS its drive: every level reads the maps and the picture where and when the car really gets there, with its real heading and speed; the length, the comparison with the typed goals and the actions are those of the drive. After 4 s, where NAVSIM ends, the plan's own steps are carried on. No weight is added (292 M in all, as before). The arms that existed before build the same weights and gradients in the new code, bit for bit (`thor/old_same.py`).

In the hierarchy this is knowledge of the operative level: what the own car does with a plan. On a real car it is that car's tracking controller; here it is NAVSIM's.

## 3. Arms (25,163 scenes, 10 passes, seed 0)

* **Da0** = Ma0 with `--path driven`. Parent Ma0.
* **Ea0** = Ga0 with `--path driven` (reads also where the car's two sides will be, learns the metres left). In Ga0 those metres were measured on the plan as drawn, so its label did not belong to the verdict it was meant to explain. Trained only after Da0, whatever Da0 gives.

## 4. Bars on D

1. **The real drive helps:** Da0 minus Ma0 at least +0.5 PDMS, interval above 0. (+0.5 lies above twice the distance of PL's two seeds, 0.44, so one seed is enough by the first card's rule.)
2. **It helps where it should:** distance kept (TTC) Da0 minus Ma0 above 0, interval above 0; NC, DAC and EP not separated worse.
3. **The recipe of the full runs:** Ea0 if Ea0 minus Da0 is at least +0.2 PDMS with an interval above 0 and Ea0 minus Ma0 is at least +0.5 with an interval above 0; else Da0 if bar 1 holds; else Ma0, whose full run is then taken up again from its checkpoint.

Read beside: R1, the four families, levels removed, present map in place of the imagined one, a random other future, honesty of the picks, every separated-worse row.

## 5. Order of work, changed by this card before any full run was read

Mf0 is stopped at a checkpoint to free the machine. Then Da0, Ea0, the full run of the recipe chosen in bar 3 with seeds 0 and 1, then the choice of the final form (`PREREG_HACT2D.md`, then `PREREG_HACT2E.md`), bar 3 of the first card, and navtest once if it holds, against bar 4 of the first card as written there. Navtest is not read for M if D or E is adopted.

What is known about imagination does not carry over by itself: Ka0, the copy control of Da0, follows after navtest if a claim about imagination on this recipe is wanted.

## 6. Expectation, written now

Da0 minus Ma0: PDMS +0.7 to +1.5 on D, distance kept +1 to +2, collisions and road slightly better. Ea0 minus Da0: 0.0 to +0.3. With three times the scenes, two heads and the careful rule: +2.5 to +3.5 over PL on D; navtest 91.5 to 93.5 (PL 89.74). 95 on navtest is not expected from this step.

## 7. Interval

Paired bootstrap over logs, B 2,000: another draw of drives, not another training run. NAVSIM v1.1 PDMS, open loop, other traffic does not react.
