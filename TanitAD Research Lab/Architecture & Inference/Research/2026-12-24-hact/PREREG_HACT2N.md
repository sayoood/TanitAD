# Test card: do more moments of the same recordings help, or only more recordings? (H-HACT2-14)

Frozen 2026-12-27, before its arm has trained. The sha256 is in `PREREG_HACT2N.md.sha256`. A diagnosis for a decision about data; no arm of it is a candidate for the car.

## 1. Why

More recorded scenes is the one lever that has worked since the first version: from 25,163 scenes (305 recordings) to 82,977 (989 recordings) brought +1.05 on D at equal steps, and every city gained. Simulated scenes (+0.04), the learning encoder (+0.03), older pictures, layouts, the true road users and the road read from the picture (+0.01) brought nothing.

MEASURED (`read/H2_MORE_SCENES.txt`): the training recordings hold about 548,000 further whole moments that are not in the official training list and not in a held-back recording. Outside Las Vegas there are 146,309 moments we do not train on (some thousands of them are in the official list), with whole held-back drives left out; we train on 29,324 there. The official list leaves out moments that are easy for a car that keeps its speed, or in which the human's own drive scores badly. Their pictures are public (OpenScene, 200 archives, 1.24 TB). We train on scenes that are 65 % Las Vegas; navtest is 33 %.

They come from recordings we mostly know already. If only new recordings teach something, they are not worth fetching.

It is not simply street knowledge: scenes of D that already had a trained scene within 2 m gained as much from the full set (+1.24 [+0.81, +1.71]) as those that came that near with it.

## 2. The arm

**Sa0**: the recipe of Ma0 (same settings, seed 0, 10 passes, 7,860 steps, encoder as published), with as many scenes, the same number per city, but spread evenly over 983 of the 989 recordings, about 15 a recording. Tokens sha256 7462e04426220f43; made by `thor/thin.py`. Launch check: profile h2-Ma0, unchanged, on commit 96356c468156.

| | scenes | recordings | steps | D |
|---|---|---|---|---|
| Ma0 | 25,163 | 305 | 7,860 | 92.86 |
| **Sa0** | 25,163 | 983 | 7,860 | to be read |
| the full run after 3 passes | 82,977 | 989 | 7,779 | 93.91 |

* **Recordings** = Sa0 minus Ma0.
* **Moments** = the full run after 3 passes minus Sa0.

## 3. What follows from it (D, 8,424 scenes, 75 logs), fixed now

1. **Moments at least +0.4, interval above 0:** more moments of known recordings teach. The further moments of Boston, Pittsburgh and Singapore are the next training data.
2. **Moments at most +0.2:** only recordings count. The further moments are not used; what is left to add is the recordings held back for choices, once the recipe is fixed.
3. **Between, or the interval holds 0:** undecided. Then a first part only (the 118 recordings that are not in the list at all, and one city) is tried before the rest.

Reported whatever it says: both differences on D and R1 with every separated row, by city, and four families on R1.

## 4. Order, cost, scope

After the long run Zf0 and all its reads, before the rest of the second seed Tf1. About 1 h 45 min. No navtest read. One training seed per arm; paired bootstrap over logs, B 2,000 (another draw of drives, not another training run). NAVSIM v1.1 PDMS, open loop, other traffic does not react. The full run after 3 passes had not lowered its learning rate yet, the other two had: that is to the disadvantage of "moments". D has been read many times for design choices.

## 5. Expectation, written now

Recordings +0.4 to +0.8, moments +0.2 to +0.6.
