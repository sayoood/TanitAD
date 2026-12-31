# The reference driver of 18 new moments, and why the new labels are lower (2026-12-30, 07:35Z)

MEASURED on the Thor, part 0 of 8 of HAct 2's own plans for the new moments (9,390 scenes). Tier: labels, no driving result. Card H-HACT2-21, not a mark.

* The label check refused part 0: in 18 scenes of 3 recordings NAVSIM's reference driver (PDM-Closed) had driven up to 22.74 m farther than in the training pack. Everything else in the 18 records is equal (route, centre line, road users); only the reference trajectory differs.
* Built again in a run of these 18 scenes alone, all 18 give the pack's distance to the last digit. The difference belongs to the long run (9,390 scenes in 5 processes). **The cause inside NAVSIM is not found.** Trying seeds says nothing: the builder sets its own.
* Repair (`thor/ref_fix.py`, called by `thor/new_plans.sh`): only such scenes are built and scored again; it refuses above 1 % of the scenes, if a distance is still not the pack's, or if more than the progress score moved. Tested on a copy: right records taken, wrong ones refused, a second call changes nothing. Part 0: progress score off by up to 0.976, mean 0.198 in the 18 scenes; all else equal.
* Blind spot: a scene whose reference is wrong in the pack AND in the new records is not seen.
* The labels are lower than in the earlier sets because the moments are harder, not because the labels are wrong. Where the planner has a plan above 90, HAct 2's best own plan reaches 99.2 (earlier set 99.7). In 4.1 % of the scenes neither has a plan above 0 (earlier 0.0 %), mostly because no plan stays on the mapped road. The plan liked best: 84.4 (95.5); left 77.5, straight 86.9, right 73.2, command unknown 93.4.
* Written before the arm exists: the moments without any passing plan teach no ranking. All 63,135 stay in, as the card says. If the claim fails, leaving them out is a candidate for the next arm, on a go of its own.
