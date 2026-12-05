# L7-NS-0 Stage A re-ranker kit (CPU)
Implements `PREREG_L7NS0_RERANK.md` (sealed, untouched) + `PREREG_L7NS0_RERANK.AMENDMENT-1.md` (MM, landed before the full read: C1's
predictor is one_hot(sel_idx), because the dumped sel_score is A1's pre-graft score; the sealed C1 is kept as a FAIL diagnostic).
`BUILD_NOTES.md` records the build agent's finding (A1) and the other resolved ambiguities.

| file | what |
|---|---|
| `code/l7ns0_rerank.py` | the whole Stage A: 23 fan-only features, 5 log folds, HGB, pick, G per cell + bootstrap, F_train/F_inf, controls C1, C1-MUT, C2, C3, C4 (+leak arm), C5 before the outcome, beside items; writes `L7NS0_VERDICT.json`, `read.out`, `picks_train{0,1}_{s0,s1}.npz` |
| `pod/pod_l7ns0_fam.sh`, `pod/l7ns0_mkseam.py` | pod: families of the training-seed-0 picks vs own (mirrors `pod_fanhead.sh`); kit dir `/workspace/r8ns/x2x3kit/fanhead/` (flat, also needs `fan_headroom.py`, `paired_families_navsim.py`); input `picks_train0_s{0,1}.npz` in `$FHD/l7ns0/` |
| `tests/` (+`pytest.ini`) | 17 tests, `python -m pytest -q --basetemp=<dir> tests` (~55 s) |
| `smoke_out/` | the real-data smoke's outputs and logs |

Full read (dev box; python = `C:/Users/Admin/venvs/tanitad/Scripts/python.exe`; D = `.../fanhead_out/workspace/r8ns/nt/x2x3/fanhead`):
```
python code/l7ns0_rerank.py --fan-s0 $D/roll_fh12478/bridge/fan_R8_LEGAL.npz --fan-s1 $D/roll_fh12478/bridge/fan_R8_LEGAL_s1.npz \
  --scores-s0 $D/scores_s0 --scores-s1 $D/scores_s1 --tokens-json inputs/NAVTRAIN_SAMPLE_TOKENS.json \
  --navsim-ci <taniteval/adapters/navsim_ci.py> --banked-verdict $D/verdict/FANHEAD_VERDICT.json --out <outdir>
```
(`--smoke` for the pilot; pass `--amendment PREREG_L7NS0_RERANK.AMENDMENT-1.md` so its sha256 is recorded.) Then copy `picks_train0_s0.npz`, `picks_train0_s1.npz` to the pod and run `pod_l7ns0_fam.sh`.

Measured timing (24-core dev box): `--smoke` 55 s wall (37 s of it loading the 4,178 score files cold); one uncapped fold (1,895 training tokens, 282k rows) fits in
3.5-4.5 s (early stopping), so ESTIMATED full read = 5 folds x (1 leak + 4 cells x 2 models) = 45 fits ~ 4-5 min incl. loading. Not measured end to end.
