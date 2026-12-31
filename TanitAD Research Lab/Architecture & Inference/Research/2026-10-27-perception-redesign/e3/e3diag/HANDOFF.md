# HANDOFF — e3diag (E3 MAP-5 root cause / planner reach / W1 attribution), 2026-12-05

**State.** Source diagnosis DONE (`DIAGNOSIS.md` §1-4); pre-registration DRAFT DONE (`PREREG_E3_MASKFIX_DRAFT.md`); proposed
adapter fix written, NOT applied (`PATCH_map_planes_unobs_mask.diff`). The three CPU data runs are behind the MM memory gate
(python only at ≥ 10 GB free commit; the dev box read 4.1-8.0 GB during this session).

**The background chain** (started 2026-12-05T01:43Z, my own process, `nohup bash package/scripts/chain_gated.sh`):
1. smoke: `e3diag_map5_w1.py --limit 40` → `run/smoke/` (must exit 0)
2. wire mutation: `wire_mask_mutation.py` → `evidence/WIRE_MASK_MUTATION.json` (rc 1 = a check not as expected: read the JSON)
3. full: `e3diag_map5_w1.py` → `evidence/E3DIAG_MAP5_W1.json`

Each step waits up to 8 h for the gate. Status: `C:/Users/Admin/e3diag_work/run/CHAIN_STATUS.txt` (`CHAIN_DONE` at the end);
per step `run/<smoke|mut|full>/gate.log` (free-commit samples, `GATE_OPEN`, `RC=`) and `run.log` (stdout/stderr).
If the chain is gone (reboot), relaunch: `nohup bash C:/Users/Admin/e3diag_work/package/scripts/chain_gated.sh > C:/Users/Admin/e3diag_work/run/chain.log 2>&1 &`.

**Exact next step for the fresh agent (Sonnet is enough):**
1. Read `E3DIAG_MAP5_W1.json`. FIRST check its controls: `part1.controls.*.pass` (MAP-5 totals and nf_prec 0-5 m reproduce
   EVAL_R9.json) and `seed{0,1}.controls.*_reproduces_w12.pass`. Any FALSE ⇒ the numbers are not quotable; fix the script.
2. Fill `DIAGNOSIS.md` §5 (replace the status table) with: part1 psw histogram on unobs cells (mass at u8 120-135 vs confident
   values ⇒ max-entropy vs T1v inpainting), the band x lateral location of the 49.4 M flags, precision of unobs flags vs GT on
   GT-seen unobs cells vs observed cells, refcv8's flags on the same cells; part2 FD/MD r9 vs r8raw vs r8h2cn per seed and read
   PREREG §C outcome C1/C2/C3; part3 correlations with the refcv8 placebo and read the §C residue rule; the mutation JSON's
   `all_as_expected` (expected TRUE: planner wires mask, adapter leaks, patched adapter holds).
3. Hand back to the MM (≤ 300 words). Every number: evidence class, tier, estimator, "one training run per arm".

**Escalations (MM's, not the agent's):** land `PATCH_map_planes_unobs_mask.diff` + its 3 tests (§B of the prereg) before the
next banded read; seal or edit the prereg; MAP-5 should be re-specified as a writer identity PLUS a planner mutation identity.

**Cleanup (rule 1, at the end of the job that made it):** `C:/Users/Admin/e3diag_work/run/` (logs + smoke JSON, < 5 MB) may be
deleted after the full JSON is banked. Nothing else here is temporary.
Deletion log (this session): `C:/Users/Admin/e3diag_work/ref/REFCV9_DESIGN.md` (59,791 B; my own `git show 05101748:` export,
re-creatable) and the then-empty `C:/Users/Admin/e3diag_work/ref/`.
Process note: I ran three tiny JSON-reading `python` one-liners (< 100 MB) before I first measured free commit (5.4 GB); every
later python job is behind the gate.
