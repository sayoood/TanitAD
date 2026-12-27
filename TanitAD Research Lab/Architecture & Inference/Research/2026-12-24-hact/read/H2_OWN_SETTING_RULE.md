# How the strength of the spread term is chosen (written 2026-12-27, 22:31 German time, before the runs "tied4" and "shared" and before step 120 of "tied" were read)

Known at this point: "tied" (0.0005) at step 60 on unseen scenes: foresight O +0.04, T +0.16, S +0.21; spread 0.90, 0.91, 0.89; effective numbers 18, 17, 9 (at the start 29, 26, 17, read by an untrained layer).

Candidates: 0.0005 (the ratio H-JEPA uses between spread and prediction, converted to 2,048 samples) and 0.002. The stronger one is taken if, at step 60, all three hold:
1. every level foresees better than "nothing changes";
2. its effective numbers are higher than with 0.0005 in at least two of the three levels, and lower in none by more than a tenth;
3. what the common world part must do does not suffer: places of road users at the tactical times (occ_T) and the three goals together are not worse than with 0.0005 by more than 5 %.
Otherwise 0.0005 stays.

The pass mark for the numbers in use: a quarter of the width was drafted without a measurement. An untrained reading of the parent's own states uses 29 of 96, 26 of 64 and 17 of 32. The mark becomes half of that: 15, 13, 9. It asks that a level keeps at least half as many directions as the state it is read from offers.
