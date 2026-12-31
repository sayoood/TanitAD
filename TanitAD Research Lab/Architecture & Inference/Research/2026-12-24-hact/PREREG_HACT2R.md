# Card H-HACT2-17: every level predicts in a latent space of its own (arm Fj0, or Ft0)

PI, 2026-12-27: "Yes, build and run", to the question whether to build the version in which each level gets its own latent space as in H-JEPA, and to train it once on the Thor. Go for ONE training run. Sealed before the run starts.

## Why

HAct 2 has three levels with their own clocks, goals and predictors, and one encoder block per level on top of the level below. What they predict is held against ONE space: the picture features of the later frame, for the strategic level only averaged 2 x 2. In that respect it follows Hierarchical Planning with Latent World Models (arXiv 2604.03208), not H-JEPA (arXiv 2610.06805, PUBLISHED, read from our banked PDF), where every level encodes the level below into a space of its own, predicts there, and may leave out what it cannot foresee over its horizon. H-JEPA's own evidence is mixed: separate spaces reach nearly twice the success of the shared one on Visual AntMaze, on two of four environments both do equally well. The strategic level is worth 1.46 points today, the tactical one 9.85 (MEASURED, Tf0 on D, the pick with that level's say removed): if a space of its own helps anywhere, it should help there.

## The arm

One option: `w_spread` 0.002 (0 = the common space, bit for bit the model as it was). With it:

| | before | now |
|---|---|---|
| target of a level | picture features of the later frame, no gradient | what the LEVEL ITSELF makes of the later frame: the frame goes through the same encoder blocks up to that level, without the car's motion and without the command, so nothing but the picture can be in the target. The gradient reaches both sides, as in H-JEPA |
| the space | 160 numbers per place, one for all | O 96, T 64, S 32 numbers per place, read off the level's state and off its imagined states by the same linear layer |
| against collapse | one spread term on the picture features (stays) | one spread term per level besides, over the scenes of the batch place by place: what a place always shows does not count as spread |
| against a space that holds only what never changes in a scene | - | those numbers must tell where road users are at the later time (labels used in training already). H-JEPA needs a second term for this, too (its Proposition 1): it has the actions between two states told; on our common map of t0 the car's own motion is taken out, what ties two moments together is how the others moved |

The grid of places stays for all levels: plans look up collisions at places. Nothing changes at inference: same inputs, same size, same speed.

**Which recipe.** Fj0 = Jf0 plus this option if Jf0 keeps its score (row A of `PREREG_HACT2P.md`), else Ft0 = Tf0 plus this option. The rule is read by the script, not by hand. The twin is the arm without the option: same parent (`8c01f5a718fb17e8`), scenes, order, seed 0, 2 passes. Everything else is the twin's.

**Stop line.** From step 1,000 on, mean of the last 10 log lines: a level whose numbers spread less than 0.5 (1 = as wanted), or whose imagined state is worse than "nothing changes", stops the run. It then counts as COLLAPSED, is kept for the diagnosis, and no driving number is read from it.

## Checked before sealing

All on the Thor's processor (MEASURED; raw: `read/H2_OWN_CHECK.txt`).

* **Off is off.** With `w_spread` 0 the new code gives the same losses, gradients and scores as the code of Jf0, bit for bit, in five kinds of model (`thor/own_ident.py`).
* **Does a level collapse, and how strong must the spread term be?** From the parent's weights, world part only, stored picture numbers of the real encoder, 720 scenes, batch 8; read on 64 unseen scenes with all their pictures (effective number of directions; an untrained reading of the parent's states uses 29, 26, 17):

| after 60 steps | foresees better than "nothing changes", O / T / S | spread (1 = as wanted) | directions in use | places of road users, tactical (loss) | three goals (loss) |
|---|---|---|---|---|---|
| common space (twin) | 0.38 / 0.41 / 0.49, in a space of its own, not comparable | | | 0.1331 | 0.369 |
| 0.0005 | 0.04 / 0.16 / 0.21 | 0.90 / 0.91 / 0.89 | 18 / 17 / 9 | 0.1381 | 0.356 |
| **0.002** | **0.09 / 0.20 / 0.24** | 0.94 / 0.96 / 0.97 | **23 / 23 / 12** | 0.1400 | 0.360 |
| 0.0005 after 120 steps | 0.12 / 0.23 / 0.29 | 0.93 / 0.94 / 0.89 | 19 / 19 / 10 | 0.1407 | 0.398 |

No level collapses, and the numbers in use stop falling (0.0005, from step 60 to 120; 0.002 was read at step 60 only). By the rule written before these numbers were read (`read/H2_OWN_SETTING_RULE.md`) the setting is **0.002**: better in the first two respects, worse by 1.4 % and 1.2 % in the third, where 5 % was allowed. The operative goal alone is 32 % worse than with 0.0005 (0.062 against 0.047, 64 scenes); the rule looks at the three together.
* **What to watch.** At the start, over one batch of 8, the shared layers feel the spread term at 0.0005 with 0.40, the road-user tie with 0.28, the prediction with 0.12, the hazard term, which the pick lives on, with 0.05; at 0.002 the first is about 1.6. The term itself falls to about a seventh within 60 steps, as the spaces spread out; its pull was not measured again. Gradients are cut at a common length, so the pick may learn more slowly in the first few hundred steps. The check above has no plans in it: what that costs, only the run can show (row A).
* **Enough scenes per step.** Spread is measured over the scenes of a batch. A step of 32 brings 19, 26 and 14 scenes for O, T and S on average, at least 7 for S in 99 % of the steps, never fewer than 4 (1,500 steps drawn as the trainer draws them). In the small check above, with 8 and two of the four later pictures, half of the steps bring fewer than 4 for S: its single steps say nothing, its evaluations with 16 scenes and all their pictures do.
* **The launch check ahead of time**, both recipes, small batches, a light stand-in for the encoder (`thor/own_rehearsal.py`): the build is as declared; every loss term is there, finite, and reaches its weights; the finished model is rebuilt from its file; planted faults in the new option and in the weight it shares are seen; the option without imagination is refused. It fails only in what the small sample changes (count of scenes, batch, hours, test record). Run at 0.0005; the real check at 0.002 comes before the start.
* **The tests see faults.** Eight planted faults (no gradient into the target; the car's motion in the target; one step late; road users of another time; what a place always shows counted as spread; the other set at full weight; the common space still learning; the road-user tie left out) each turn the test named beside them red (`thor/own_faults.py`).
* **The reads** ran end to end with a stand-in encoder for both recipes, and the two judges give the right verdict on five made-up cases each.

## How it is judged

**D** = 8,424 navtrain scenes of recordings no arm trained on. Intervals: paired, 95 %, B 2,000, over recordings. One training seed: an interval says nothing about another training run; a claim about the option itself needs a second seed.

| | question | passes if |
|---|---|---|
| A | the score | HELPS: arm minus twin, lower end above 0. HOLDS: at least -0.2 and lower end at least -0.5. Else COSTS |
| B | no collapse | every fourth scene of D, every level: what was imagined is nearer to the later picture's state than the present state is (lower end above 0); the effective number of directions in use is at least 15 for O, 13 for T, 9 for S, half of what an untrained reading of the parent's own states uses; at least 5 % of what tells two scenes apart changes within a scene |
| C | is an upper level more abstract? | at the same later picture (2 s) the share that changes within a scene falls from O to T and from T to S, both intervals below 0 |
| D | does the strategic level count more? | points lost on D when S says nothing, arm minus twin: lower end above 0 |

**ADOPT** (the model to go on from) if B passes and A HELPS, or A HOLDS and D passes. Navtest is then read once. Whatever fails is reported as failed.

The arm has two things its twin does not: the space of its own, and labels of road users on the LATER pictures' own states (the twin has them on imagined states only). What the two contribute is not told apart here; that needs an arm with the labels alone.

Reported beside it, no pass mark: what O and T are worth without their say; the same numbers in the twin's common space; the four metric families on R1; and if the arm is Fj0 the whole card of Jf0 (places up to 30 s, what comes next, manoeuvres, goal, cameras). B and C are T0 diagnostics, no driving result; A and D are official NAVSIM v1.1 terms on recorded traffic.

## Expectation, written before the run

A: between -0.3 and +0.4, most likely not separated. B: passes. C: passes from T to S, open from O to T. D: open; at best +0.5.

## If it fails

Collapsed or B fails: the paper's own second term, told per level from two states each laid out where its picture was taken. A COSTS: the common space stays for O and T, only S gets its own. A HOLDS, D fails: the levels' content is not the lever, the plans are (H-HACT2-16) and the twin stays.

## What this run cannot show

That levels with their own spaces help with a longer training: both arms start from the same parent, which learned three passes in the common space, and have two passes left. A from-scratch pair would need about 14 hours more per arm.
