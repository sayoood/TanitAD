# AMENDMENT 2 to PREREG_R9_PROGRESS_RESIDUAL (MM 4a3d05, 2026-12-05 ~23:00Z)

**Written BEFORE any V1 cell exists.** The V1 forward roll has not run, and no V1 fit has been computed. **No bar, threshold, seed count, estimator or arm is changed.** This amendment does two things only.

## 1. The V1 rule table gets a row for its two gaps (found by the V1 kit build, AMBIGUITIES_V1 AM-V1-4)

The sealed §5 V1 table is not a partition. Two combinations of its own clauses match no row:

| case | clauses | mapped to | why |
|---|---|---|---|
| **A** | TS-D lowers FD vs E3 raw at both seeds, BUT (O2 signature OR TS-D separated worse than TS-S on `ade_m`), AND TS-S does NOT lower FD | **V1-N** | The only FD gain comes with memorisation or an `ade_m` cost, and the vision-blind form gives none. No form is clean enough for V2. As the sealed V1-N row says, λ_z = 1 then becomes a PI Thor decision carrying this evidence. |
| **B** | TS-D does NOT lower FD, TS-S lowers FD at both seeds, no O2 signature, and TS-D not separated worse than TS-S on `ade_m` | **V1-M** | Only the scalar form lowers FD. That is PR-S, which the sealed V1-M row already makes a PI question (§7 item 2). |

**Reporting.** The evaluator (`stack/ops/r9e3_read/r9_pr_v1_rule.py`) keeps the sealed reading as `outcome` = `V1-UNDEFINED` with the case named. It reports this amendment's mapping beside it, as `amendment2_outcome`. Both are quoted together, so a reader always sees that the mapping came from an amendment.

**Both mappings end at a PI decision** (V1-N: the λ_z = 1 Thor slot; V1-M: PR-S). Neither can launch V2 on its own authority.

## 2. The V1 subset digest is defined (AMBIGUITIES_V1 AM-V1-1)

`aed6d0dc28d8` = the first 12 hex of sha256 over the **newline-joined raw clip ids**, in sha256(clip_id) order. The ids are the first 300 of the train4572 pool. That pool is the keys of `refcv8_train4572_eval139_extrinsics.json` whose sha256(id)[:12] is not in `v9_labels_eval139.npz` `clip__sha12`.

This is the definition used by the MM script that produced the number on 2026-12-05 ~09:30Z (LOOP_STATE). The V1 kit's `select` now implements it. **MEASURED** on the real pool (`v1/check_digest.log`):
- pool 4,572, 300 picked, 0 overlap with eval139;
- digest `aed6d0dc28d8`, a MATCH.
- Control: the kit's earlier sha12-list definition gives `784c4268d019`, so the Thor `inputs` phase would have refused it.
