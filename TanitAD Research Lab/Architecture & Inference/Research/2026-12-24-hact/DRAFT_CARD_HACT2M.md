# Draft card: the model is shown the road itself while it learns (H-HACT2-13)

**CLOSED before sealing, 2026-12-27, by two measurements without training (`read/H2_ROAD_READ.txt`, exploratory):**

* The encoder's stored numbers do hold the road's edge finely. A small network, trained on 6,000 scenes of the training drives and read on 2,000 of D: median error 0.20 m at 6 to 9 m ahead, 0.25 m at 12 to 16 m, 0.35 m at 20 to 25 m, 0.60 m at 30 to 40 m. Controls: with another scene's picture 2.5 to 2.8 m (a constant: 2.8 to 2.95 m), with the true line 0.10 m. By section 4 this alone would have sealed the card.
* **It does not make the picks better.** A fine road map read from the picture (9,000 training scenes; right at 95.3 % of the places within 20 m ahead and 8 m across) was laid under every plan of D beside the model's own belief: **+0.01 [-0.10, +0.12]** for Bf0 and -0.01 [-0.13, +0.10] for Tf0; +0.1 to +0.4 had been expected. The true road on the same grid +0.52 [+0.32, +0.75], another scene's road +0.01 [-0.09, +0.11]. In the quarter of the scenes in which the reader is wrong at 0.9 % of the places it brings -0.01 [-0.06, +0.04]. The model already knows of the road what this reader gets out of the picture.

What this does not say: the reader is small and was learned in 17 minutes; a much better one was not tried. The text below stays as drafted.

DRAFT, 2026-12-27. Not sealed, no code written, nothing trained. It needs a new trainer option with its own launch check, so the PI's OK comes before any training.

## 1. Why

`RESULTS_HACT2L.md`: to know exactly where others stand brings nothing, what they do next cannot be told from one moment. The road is different. It is fixed now, 95 % of the plans that leave it do so at a place inside the picture, and to know it exactly is worth +1.01 [+0.68, +1.39] on D. On navtest the road is about 1.1 points short of the best published system. The model has never been shown the road: it learns it from which of 149 plans leave it.

How well the road has to be seen (exploratory, `read/H2_TEACH_EDGE.txt`; the road the scorer uses, moved by a random error, beside Bf0's own belief):

| the road is seen with an error of | gain on D | road term | progress term |
|---|---|---|---|
| 0.10 m | +0.59 [+0.36, +0.87] | +0.45 | +0.67 |
| 0.25 m | **+0.38 [+0.20, +0.60]** | +0.38 | +0.39 |
| 0.50 m | +0.12 [-0.09, +0.35] | +0.21 | +0.07 |
| 1.00 m | +0.10 [-0.03, +0.25] | +0.24 | -0.03 |
| 2.00 m | +0.04 [-0.07, +0.17] | +0.17 | -0.07 |

(Error: one random shift per scene, that size sideways and ahead, with 2 degrees per metre. Without any error the check agrees with the scorer on 99.7 % of the plans and reads +0.65 [+0.32, +1.05], less than the truth's +1.01: a plan that clears the edge by a hand's width is where the points are.) **So the road has to be read to about a quarter of a metre; half a metre is worth nothing beyond what the model believes already.**

## 2. The arm

**R0**, twin Bf0: same start, scenes, order, steps and rates; one change. While training, the ground map also has to say

* for every cell, cut into 4 by 4 parts: road or not (the areas the scorer uses), and the direction of the lane;
* for every plan and step: how many metres the car's four corners keep to the edge of the road, 0 to 3 m (negative when over it).

Labels are cut from the scoring caches (MEASURED: 103,288 are on the Thor, 0.09 s each to open; for the 82,977 training scenes about 20 minutes on eight cores, ESTIMATED). At inference nothing new goes in: pictures, command, measured motion.

Goal and situation: the label is the road's shape, not the route and not a situation class.

## 3. Bars (D, 8,424 scenes, 75 logs)

1. **Claim:** R0 minus Bf0 at least +0.25, interval above 0, and the road term separated better.
2. **Recipe:** at least +0.15, interval above 0; collisions, distance, direction and R1 not separated worse. Then the next full run learns this way.
3. If the road term does not move (interval holds 0), teaching the road beside the plans is closed for this encoder, and the next step is a finer picture near the road's edge.
4. Reported whatever it says: four families, every separated-worse row, points left on trained scenes, how exactly the road is read (metres at the edge, by distance ahead) against the table above.

## 4. Order and cost

**First, without training the model:** how finely can the road's edge be read from the encoder's stored numbers? A small network, trained on scenes of the training drives, says for a place on the road how far the edge is; read on D by distance ahead. Median error up to 25 m ahead at most 0.3 m: the card is sealed and put to the PI. Coarser: the lever is closed for this encoder.

After the long run Zf0 (`PREREG_HACT2J.md`, runs, unchanged). One arm, about 75 minutes, with launch check and reads about 2 hours. No navtest read from this card.

## 5. Expectation, written now

+0.05 to +0.25 on D, most of it in Pittsburgh. Against it: the same kind of label for other cars (metres left to the nearest one, `RESULTS_HACT2C.md`) brought +0.15 [-0.20, +0.51] in the distance term where +0.5 was needed; two thirds of the gain sit in 0.78 % of the scenes, so the interval will be wide.
