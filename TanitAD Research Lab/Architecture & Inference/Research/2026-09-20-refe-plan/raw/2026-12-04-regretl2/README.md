# REGRET-L2: the ready script for PREREG_L3SH_L2.md sec 5 item 1 (MM, 2026-12-04)

REGRET-L2 is the oracle-of-64 decomposition of a pick's remaining regret on the Level 2 navtrain pool (7,760 tokens, 107 logs, tracked T1 labels). It uses the PLAN_REFE_9455 sec 1.2 definition, which is `raw/2026-11-26-refe-next/oracle_decomp.py`:
- Each token's regret is charged to the **first** sub-score, in the order nc, dac, ddc, ttc, ep, c, on which the pick is worse than the best-of-64 proposal.
- The card's decision reads the EP share. At 25 % or more, EP-HEAD-L2 is eligible (its own card, a GPU decision). Below 25 %, the progress lever is closed at this rig.

The script was built and tested **before** any Level 2 OOF, CV or navtest number existed. It changes nothing frozen; the card defines REGRET-L2 and this script implements that definition.

## Tests
`python -I test_regret_l2.py` passes 6 of 6 (synthetic data):
- an oracle pick has exactly zero regret;
- the cause per token equals the frozen rule written out in plain Python;
- the term shares add up exactly to the total;
- dac is charged before ep;
- the 25 % bar holds at exactly 0.25;
- **mutation:** putting ep first in the order disagrees with the frozen rule (goes RED).

## Reference, MEASURED 2026-12-04
`out/regret_C1_pool.json` is C1's own cached pick on the pool (Level 2's step-0 column). These numbers are **descriptive and in-sample for C1**: navtrain was C1's training split. They are not a navtest number.

| | value |
|---|---|
| C1 pick PDMS x100 | 94.635 |
| Oracle best-of-64 PDMS x100 | 99.405 |
| Mean regret x100 | 4.770 (3,830 of 7,760 tokens carry regret) |

Mean regret by first-worse term:

| term | regret x100 | share | tokens |
|---|---|---|---|
| nc | 0.597 | 12.5 % | 48 |
| dac | 1.204 | 25.2 % | 96 |
| ddc | 0.152 | 3.2 % | 202 |
| ttc | 0.738 | 15.5 % | 134 |
| ep | 2.076 | 43.5 % | 3,349 |
| c | 0.002 | 0.0 % | 1 |

- EP share: 0.435, log-cluster bootstrap 95 % interval [0.388, 0.490] (B = 2000).
- Safety share (nc, dac, ddc, ttc): 0.565, interval [0.510, 0.612].

## Run on a Level 2 ADOPT, or on any non-ADOPT read, in the same turn

```
python -I regret_l2.py --index E:/Projects/TanitAD-artifacts/level2/build/index_l2/index_l2.csv \
   --oof-dir F:/l2_run/oof --arm s0 --step <S*> --cv-select F:/l2_run/cv_select_s0.json --label "L2_s0 pick" \
   --out E:/Projects/TanitAD-artifacts/regretl2/out/regret_L2_s0.json
```

- On the L3-SH picks, pass `--picks-npy <[n] int array in canonical pool order>` instead.
- The script refuses a step that Level 2's cv_select did not choose as both chosen and eligible.
- It runs on CPU in about 26 s.
