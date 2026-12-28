# How the words of card H-HACT2-23 are read (addition to `PREREG_HACT2X.md`)

Written 2026-12-28, before arm Vf0 was started and before any number of a model with six cameras exists. The card and its marks stay as sealed (sha256 1a626a115aa13d7e…); where its words allow two readings, this says which one is judged. The other one is printed beside it and never replaces it.

| mark | words of the card | judged | beside |
|---|---|---|---|
| 1 | "score with six cameras against Tf0" | Tf0's stored picks on D (94.17), the adopted form | Tf0 read on the pictures the way Vf0 is |
| 2 | "a road user stands here now" | one question per cell: a vehicle, a person or a bicycle. Cones, barriers and other objects are no road users | the mean of one question for vehicles and one for persons and bicycles; other objects counted too |
| 2 | "nothing moves" | the true map of now taken as the forecast for 2 s | |
| 3 | "each loses at most 0.5 points against six" | the mean difference | its interval, with a remark if the upper end is over 0.5 |
| 5 | "without the two at most 1.0 point lost (lower end at least -1.0); the 4 s goal follows a false speed by at most half (upper end at most 0.5)" | these two conditions, on the same 1,168 scenes and twins; the control asks 98 % repeated picks | the exchange of pictures in the form of mark 3 of card H-HACT2-22 |

* **The 40 scenes** of road users outside today's picture are the card's own list; the recount of the same day (47 scenes, 0.36 points, `RETR-2026-12-28-REARBOX`) stands beside it.
* **Labels behind the car:** the packs hold road users only to 12 m behind. The arm learns and mark 2 is read with the missing ones added (45 to 12 m behind, `hact2_around.py`, fields `rear_*`); the front labels are the packs' own.
* **The mix of cameras:** if the launch check measures more than 14.0 s per step, the card's other mix runs (profile `h2-Vf0-short`, `around` 0.55).
* **A picture broken in the published archive** is missing for good and does not stop the run; any other missing picture does.

Judge: `thor/six_read.py`; run: `thor/chain_six.sh`; exchanges: `thor/six_ego.py`. Tests: `thor/test_six_read.py` (27 made-up cases with known answers), `thor/test_chain_blocks.sh` (33).
