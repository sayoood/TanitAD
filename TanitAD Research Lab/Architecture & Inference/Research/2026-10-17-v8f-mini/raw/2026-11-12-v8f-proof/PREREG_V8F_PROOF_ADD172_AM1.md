# PREREG_V8F_PROOF_ADD172_AM1 — FINELABEL amendment 1: the eval fine label takes the join's own lead-validity flag

Frozen after the label build of card ADD172 section 1 and before any tool is shipped to box 2, any head is trained, or any head is read. Card `PREREG_V8F_PROOF_ADD172.md` sha256 d8f9336136be5ea4 is unchanged; this amendment changes one rule of its section 1 and nothing else.

## 1. What failed (MEASURED, `rulefc/finelabel/FINELABEL.json`, `DIAG_L2.json`)

* Control **l2 FAILED as written**: on the 139 eval clips with 0.1 s rows (14,035 token frames), presence agrees on **0.960** of frames against the 0.99 the card needs. Gap agreement on the 3,986 frames present in both is **1.000** (to 0.01 m).
* l1 passed (4,427 of 4,427 train clips identical, 0 differing), l3 passed (the fine 1 s change differs from the coarse one on 104,590 of 108,653 fit frames), l4 passed (coverage 0.989 held out, 0.982 on the eval clips with fine rows).

## 2. Diagnosis (label side only; no head read)

* The disagreement is **one-sided**: 562 frames on 60 clips are present in `lead_eval139.npz` and absent from the eval label of `join_eval141.npz`; **0 frames the other way**.
* On all 562 frames the join holds a finite gap **equal to the 0.1 s file's to 0.01 m**, with `lead_valid` = 0 (5 of them also with `has` = 0). The join applies a validity flag that the 0.1 s file does not carry; the gap values themselves agree everywhere.
* So the eval fine label as first defined would count a lead on frames where the read of record (R1, ADD158's eval label) says there is none.

## 3. The rule from now on

* **Eval clips:** a fine-label row at even k = 2j counts only if the join's own eval label has the lead at token frame j (`has` = 1 and `lead_valid` = 1, the presence rule of R1's eval label). Odd rows are unchanged; a run that would cross an even row the join excludes stops there, by the card's run rule.
* **Train and held-out clips:** unchanged. Their R1 label is read from the same file as the fine label, so there is no second flag to align with.
* **l2 is re-run under this rule** and must give presence agreement 1.000 and gap agreement >= 0.99 on the 139 clips; otherwise no run starts.
* The rule is implemented once, in `finelabel.fine_labels(..., valid_even=...)`, and used by both the label build and the read job (R2 on eval).
* Nothing else changes: arms, seeds, reads, names, the consequence and its bars are those of the card.
