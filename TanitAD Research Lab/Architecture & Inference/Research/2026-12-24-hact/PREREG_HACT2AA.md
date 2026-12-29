# Card H-HACT2-26: do several trainings of HAct 2 choose better together? (no training, no graphics card)

Sealed 2026-12-29, before any pick of several runs together was made or scored. Follows `RESULTS_HACT2O.md`: single trainings of one recipe pick the same plan in 91 % of the scenes, so in the other 9 % at least one is not at the best.

**Three runs:** Tp0 (own plans), Tf0 (adopted), Tf1 (its second seed). Their judgements of every plan are stored (`work2/free/look`). **Common plans:** the 149 fixed driven shapes and the planner's 149, which are the same for all runs. Plans through a run's own goals differ from run to run and are left out here.

**Together** = the mean over the runs of: score - 4.5 x (c x doubt + 0.006 x distance from its own goals), form B of card H-HACT2-25. The plan with the highest mean is picked. The price c is chosen on R1 by score for every row by itself, from 0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.6, 3.4, 4.5; the smaller at a tie. D (8,424 scenes, 75 recordings) is read once. Tier: open loop, NAVSIM v1.1 PDMS, other traffic does not react. Paired bootstrap over recordings, B 2,000, 95 %: another draw of drives, not another training run.

| mark | passes if |
|---|---|
| **1 TOGETHER IS BETTER** | all three together against Tp0 alone, same plans, on D: lower end above 0; no collision, on the road, time to collision not separated worse |
| **2 THE RECIPE ITSELF** | Tf0 and Tf1 together against the mean score of Tf0 alone and Tf1 alone, same plans: lower end above 0 |
| **3 WORTH CARRYING ON** | all three together against Tp0's best form of card H-HACT2-25 (B with its own goal plans, 94.84): at least +0.15 |

Beside, whatever comes out: every term, turn command, direction; the four families on R1 against Tp0 alone with every separated-worse row and every room-ahead row whose interval leaves out 0.

**Nothing is adopted here.** Three models cost three times the time. If 1 and 3 pass, the next step is one model that holds the gain: the mean of the weights of Tf0 and Tf1 (same parent, same recipe), then a student of the three; each is a card and a question to the PI. If 1 fails, the lever is closed: the runs miss the same scenes, and only new information helps (new moments, more cameras).

Control: Tp0, Tf0 and Tf1 alone, on their full plan sets, repeat the stored picks of card H-HACT2-25 at the stored prices in 100 % of the scenes.

Expectation, written now: together against Tp0 +0.1 to +0.4; chance of mark 1 about one in two, of mark 3 about one in three.
