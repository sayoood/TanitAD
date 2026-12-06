# SSPOOL build, MM addendum 1 (2026-12-06 ~13:10Z): the judge index, and pod staging

## 1. Defect caught before any run: the judge would have read training labels
- `ssp_chain.sh` ran OOF and CV with `--index $IDX_L2P`. `l2_cv.py` takes its labels from `--index` (`C.Pool(a.index)`, l2_cv.py:158; label reads at :33-65).
- Under `AMENDMENT_1_SSPOOL` (sha `d4ed4a12...`) the L2p arm TRAINS on `index_l2md` (metadata-route `tr_*`), and section 1.3 says the judge reads the DB-route `tr_*` of `index_l2.csv` only.
  With `IDX_L2P` pointing at `index_l2md`'s pod index, every OOF / CV / `cv5m` number would have been scored on metadata-route labels. Nothing in the chain would have caught it.
- **Fix (in `work/refe/ssp_chain.sh`, backup `ssp_chain.sh.before_judge`):**
  - `IDX_JUDGE` (default `$R/ssp/index_judge_pod.csv`) is what OOF and CV read.
  - `IDX_L2P` (`index_l2md`) trains only.
  - PRE adds `ssp_pod_check.py` (judge pod index vs `dev/index_l2.csv`) and `ssp_judge_align.py` (CTRL-JUDGE-ALIGN).
  - `DEV_L2` defaults to `dev/index_l2md.csv`.
  - REPRO keeps `IDX_L2P`: logits, props and frames are bit-identical in both indexes, so it is label-free.
- Not touched: the parent card, the amendment, every bar.
- `ssp_controls.ctrl_union` reports `l2_sha_matches_card_prefix`. Under the amendment it reads False, because the union's real rows are `index_l2md`'s. That field is descriptive and decides nothing.

## 2. New tools (all in `work/refe/`)

### `ssp_stage_pod.py`
Writes the pod's Level-3-style compact tables, keeping exact source dtypes:
- `labels7760md.npz` and `labels_ss.npz`;
- `index_l2p_pod.csv` and `index_ss_pod.csv` (real rows byte-identical);
- `index_judge_pod.csv` (index_l2 rows, pointing at the pod's existing `labels/labels7760.npz`, sha256 `874263af...`).

CTRL-STAGE-CONTENT = Pool(dev index) equals Pool(staged index) bit for bit, for both pools.

### `ssp_judge_align.py`
CTRL-JUDGE-ALIGN passes when all of these hold:
- the judge and training indexes match row for row on token, log, split, src, fold, oos and frames;
- the judge's table sha256 equals `874263af...`, both in the index and in the actual file;
- the judge index does not share a table with the training index;
- there is no SimScale row.

### `test_ssp_stage_pod.py`
**7 / 7 PASS** (MEASURED), including the RED arms:
- a perturbed logit;
- a union built on another real index;
- judge == train;
- a row swap and a fold change;
- a missing table.

**Real data (MEASURED):** `index_judge_pod.csv` built from the sealed `index_l2.csv` equals the pod's Level 3 `index_l3_pod.csv` up to line endings. sha256 `70b459ec...` on both sides.

⚠ The pod's `/workspace/refe/index_l2_pod.csv` still carries dev-box `F:\` paths in `file`. It is not a usable judge index.

### `ssp_pod_mint.sh` (added 13:25Z, NOT EXECUTED)
Level 3's `pod_mint.sh` adapted to the four SSPOOL arms (SS_S0RED, L2P_S0RED, SS_S1, L2P_S1 -> profiles refe_ss_* / refe_l2p_*).
- `pkg <commit>`, `suite <ARM>`, `mint <ARM>` (CONFIRM_MINT=yes), `verify <ARM>`; tokens go to `$RUN/LAUNCH_TOKEN_<ARM>.json`, the names the chain reads.
- The argv is read from the chain's own DRY output; it refuses unless exactly one TRAIN line matches the arm, and unless the landed `refe/ssp_chain.sh` equals the chain in `$RUN`.
- It never deletes: a leftover gate dir from an earlier attempt is refused, not removed.

**Chain DRY (MEASURED, dev box):** SS arms train on `index_ss_pod.csv` and L2p arms on `index_l2p_pod.csv`. All 20 OOF and all 6 CV invocations read `index_judge_pod.csv`. PRE checks all three indexes.

## 3. Next (in order)
1. Relabel chain CHECK.
2. SimScale labels.
3. `ss_merge.py`.
4. `ssp_union.py --l2-index index_l2md.csv`.
5. `ssp_stage_pod.py`.
6. Upload the tables and indexes to `/workspace/refe/ssp/` (+ `dev/` copies), about 0.52 GB (ESTIMATED).
7. Land after L3 ends (closure).
8. Mint, PRE, REPRO, PACE, train.
