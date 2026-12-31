# PREREG_V8F_PROOF_ADD172_N1 — FINELABEL note 1: the built label, its hashes and counts (frozen before the box-2 chain starts)

Card `PREREG_V8F_PROOF_ADD172.md` sha256 d8f9336136be5ea4 and amendment 1 `..._AM1.md` 5ac8853ed01d2367 are unchanged. This note records section 1's build; it changes no rule. Evidence class MEASURED (ours): `rulefc/finelabel/FINELABEL.json` sha256 dc7a38971f4e9af0, written by `build_labels.py` with amendment 1's rule. Label side only; no head was trained or read.

## Inputs (sha256, first 16)

| file | sha256 | rows | clips | rows at odd k (0.1 s) |
|---|---|---|---|---|
| `lead_train4572.npz` (ADD150 to ADD158's label file) | 25494fd9b490c2e4 | 849,263 | 4,427 | 424,719 |
| `lead_eval139.npz` | d59e1c74654f6279 | 26,394 | 139 | 13,198 |
| `join_eval141.npz` (ADD158's eval label) | f0ea722f59c1a4d8 | | 141 | |
| ADD158 `STORE_MANIFEST.jsonl` (the split) | edbd097a6b399c93 | | 4,568 | |
| `finelabel.py` (with amendment 1) | 96d287870b35ed51 | | | |

Fine-label digest over the 3,984 fit clips (the training targets of the `F` arms): 67ad432220215a1b. The trainer records the same digest as `train_label_digest`.

## Controls

* l1 identity: PASS, 4,427 of 4,427 train clips, 0 differing.
* l2 eval agreement (amendment 1's rule): PASS, 139 clips, 14,035 frames, presence 1.000, gap 1.000 on the 3,986 frames present in both.
* l3 the label moved: PASS, the fine 1 s change differs from the coarse one on 104,590 of 108,653 fit frames where both are finite.
* l4 coverage: PASS, 0.989 held out and 0.982 on the 139 eval clips.

## Counts against ADD158's (label side: closing finite = S frames; closing finite at f and f - 5 = A frames; the reads add the head's frame 9 onwards and the speed, so ADD158's read counts are lower)

| split | clips | S coarse | S fine | A coarse | A fine | ADD158 read n_S / n_A |
|---|---|---|---|---|---|---|
| fit | 3,984 | 122,373 | 121,362 | 110,155 | 108,653 | |
| held out | 443 | 12,453 | 12,376 | 11,123 | 11,006 | 11,623 / 10,325 |
| eval | 141 (139 with fine rows) | 3,719 | 3,684 | 3,301 | 3,242 | 3,430 / 3,035 |

The eval clips without 0.1 s rows: `204b15b4-bd0a-4155-b01e-572c55197d0e`, `38fe80c1-caf1-45ea-810b-2681ea488c6d`.

## Label facts (name nothing)

* On the fit frames where both exist, the fine and the coarse 1 s change of the closing correlate at r 0.957; their standard deviations are 1.033 and 1.068 m/s. The fine label moves almost every value a little and the spread a little; how much of that is noise the head could not fit is what the arms measure.
* The eval label of record (`join_eval141.npz`) carries a lead-validity flag the train labels do not: 562 frames on 60 eval clips have a lead and a gap in the 0.1 s file and in the join, with `lead_valid` = 0 in the join (amendment 1). The train and held-out labels have no such flag. This is recorded for the read; it changes no bar.
