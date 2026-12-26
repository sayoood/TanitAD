# Test card: the picture encoder learns, too (H-HACT2-9)

Frozen 2026-12-26, before any training of the arms below and before any full run of HAct 2 was read (Mf0 was training, step 9,250 of 20,744, unread). PI go, 2026-12-25: "Analyze all weaknisses, improve them then retrain. Our declared goal is defintely a world model and hirarchacy driven 95 + score". The sha256 is in `PREREG_HACT2I.md.sha256`.

## 1. Why this lever

* **Five changes around a frozen encoder brought nothing on D** (MEASURED, NAVSIM v1.1 PDMS, open loop): room around a plan, the real drive, both, scenes laid out anew with dropout, two older pictures (La0 minus Ma0 -0.14 [-0.70, +0.37] on the scenes that have both). La0 does use the older pictures (without them it loses 1.81 [1.18, 2.43]), but they tell it little that the first two did not.
* What the picks lack most is what others will do. That has to be seen in the pictures, and the encoder has never been told what matters on a road.
* **PUBLISHED, read in the papers themselves** (navtest PDMS): DA-WAM, a world model that ranks plans (arXiv 2608.19085, table 4): encoder frozen 91.95, with small learned corrections (LoRA) 92.98, and 93.68 when the later pictures are encoded by a running average of the corrected encoder instead of the frozen one. DriveZero (arXiv 2609.06055, tables 4 and 7): 94.8 with LoRA of rank 32 on queries and values, 95.3 with 237,000 simulated scenes more; with a small DINOv3 in place of its own encoder 93.88. So the highest published value we hold is **95.3**, not 93.7 as our earlier cards say.

## 2. The change

* DINOv3 ViT-L stays as published. Its last 8 of 14 blocks get corrections of rank 32 to queries and values, zero at the start; the 1024-to-96 directions per patch become learnable and start as the stored ones. Together 884,736 weights. The published weights take no gradient.
* The encoder learns from the present picture of each scene. The picture of 0.5 s ago and **one** later picture per scene (drawn anew each step) go through the same corrected encoder without a gradient: the later one is what the world model has to foresee, so its target moves with the encoder.
* Both arms start from the averaged weights of the full run Mf0 after 3 of its 8 passes (step 7,779, sha256 8c01f5a718fb17e8...) and train two more passes over the 82,977 scenes: 5,186 steps, learning rate 0.0002 (corrections 0.0001), 300 steps of warm-up, half a cosine down to a twentieth.
* Inference stays vision, turn command and the car's own measured motion. The size grows by 0.9 M.

## 3. Arms (seed 0)

| arm | encoder | what it is for |
|---|---|---|
| **Tf0** | learns | the lever |
| **Bf0** | as published | its twin: the same start, scenes, order, steps and rates |
| Mf0 | as published | the full run as planned: 8 passes from the beginning |

## 4. Bars (D, 8,424 scenes, 75 drives)

1. **Claim** "teaching the encoder makes better picks": Tf0 minus Bf0 at least **+0.5** PDMS, interval above 0.
2. **Recipe:** Tf0 minus Mf0 at least **+0.2**, interval above 0; NC, DAC and distance kept not separated worse; R1 not separated worse. Mf0 saw every scene 8 times, Tf0 5 times (3 of them before its encoder learned).
3. **Final form if bar 2 holds:** J = Tf0 and Mf0 decide together (mean of their scores, nothing tuned, no training) if J minus Tf0 is at least +0.2 with its interval above 0, else Tf0 alone. If bar 2 fails: Mf1 is trained and everything goes on as `PREREG_HACT2D.md` says.
4. Then, unchanged: the careful rule or the built-in one (`PREREG_HACT2E.md`), bar 3 of `PREREG_HACT2.md` for the final form (minus PL at least +1.0 on D, interval above 0, R1 not separated worse), and only then navtest, once, against bar 4 there as written.
5. Reported whatever it says: every separated-worse row, the four families on R1, levels removed, present map in place of the imagined one, a random other future, points left on the training scenes.

## 5. Order of work, changed by this card before any full run was read

Mf0 finishes and is read. Mf1 waits. Tf0, Bf0, the read, then as section 4 says. A second training seed of Tf0 is owed before the size of its gain is quoted as more than one run's.

**Seen before this card was sealed, after its bars were written:** the scripts were rehearsed on R1 with a stand-in, the common start (Mf0 after 3 passes) with small random corrections in its encoder. With the careful rule it scored 95.4 on R1 (PL 94.0, Ma0 93.9 with the built-in rule). That is a glimpse of how good the start is on R1. It says nothing about Tf0 against Bf0 or Mf0; D was not read; no bar was changed.

## 6. Expectation, written now

Tf0 minus Bf0 +0.5 to +1.5; Tf0 minus Mf0 +0.3 to +1.3, most of it in distance kept and road; navtest 92 to 94.5. 95 is possible only if everything lands at its upper end.

## 7. Interval

Paired bootstrap over logs, B 2,000: another draw of drives, not another training run. One training seed per arm. NAVSIM v1.1 PDMS, open loop, other traffic does not react.
