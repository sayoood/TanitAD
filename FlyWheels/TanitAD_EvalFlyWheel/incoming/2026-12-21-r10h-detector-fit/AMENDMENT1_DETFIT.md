# AMENDMENT 1 to PREREG_DETFIT (sha256 55a84590) -- written after the sec. 4 outcome, before any navtest number of a new point (MM 4a3d05, 2026-12-21)

## What happened under the sealed rule (reported as written)
Both heads NOT ADMITTED on clause (b) only (`det_fit_result.json`): box3d r 1.5 m / gate 0.218 -> navtest boxes per detected object 1.481
[1.437, 1.518] > 1.20 (raw at the same gate 2.722); agent r 2.0 m / gate 0.182 -> 1.348 [1.322, 1.373]. Clauses (a), (c), (d) held:
box3d AP@2 m 0.341 -> 0.424 (delta [+0.074, +0.091]), conf_ratio 1.104, shuffle 0.024; agent 0.217 -> 0.387 (delta [+0.156, +0.184]),
1.101, 0.023. The raw APs reproduce DETREAD exactly (0.3414 / 0.2172). The FIT set already showed the failure: navtrain boxes per object
at the chosen point 1.584 (box3d) / 1.399 (agent). The sealed radius rule (max AP) does not look at duplicates at all.

## The amended fit rule (navtrain only; sec. 2.2 replaced, everything else unchanged)
r = the SMALLEST radius in R_GRID whose NAVTRAIN boxes per detected object, at that radius's own NAVTRAIN P = R gate after NMS, is <= 1.20.
If no radius reaches 1.20, r = the radius with the lowest navtrain boxes per object (tie -> smaller), and the head is NOT ADMITTED.
Gate = that radius's navtrain P = R gate (sec. 2.3). The navtest decision rule (sec. 4 (a)-(d)) is unchanged and applied once to the new
point. No other radius or gate is read on navtest.

## If the amended point is not admitted
Next lever (named now): footprint-overlap NMS (suppress a box whose BEV footprint overlaps a kept box by IoU >= t; t fitted on navtrain by
the same smallest-passing rule over {0.05, 0.1, 0.2, 0.3}), because the measured localisation error is longitudinal (WPD-SCORE-PLACEMENT-
BLIND), so duplicates lie along the object's length, where a centre radius cannot separate them from a neighbour.
