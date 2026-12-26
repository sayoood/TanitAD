# BRIEF: a MEASURED G-HYG clause for the L2B arms in kit10 (MM, 2026-12-08)

## Operating rules (binding)
Same as `kit10/BRIEF_KIT10.md` sections "Operating rules", "Rule 1 for THIS package", "Do not" and "Machine notes": read them first;
they bind here unchanged (F: only, no git add / commit / push, no GPU, no go record, no mint, no training, never touch other sessions'
files or processes, delete only your own temp by literal path and log it in `deepbank/DELETIONS.log`, pytest basetemp + TMP on F:,
memory gate >= 6 GiB before each test run). Hand-back <= 200 words + paths.

## Why
`kit10/l2b_evidence.py` keeps `hyg` INHERITED from UE stage A. The checker's `hyg_problems` asserts the arm's built cfg and trainable
count equal B_s0's (7,214,495). For an L2B arm that is FALSE: the along head adds parameters and the cfg carries `along_head: on`. A gate
passing on that record would pass on evidence about another model. The L2B arm needs its own MEASURED hygiene, read from its own
GPU-smoke selfcheck (the real argv, the real built model).

## The numbers (MEASURED by the MM from source, 2026-12-08)
* T6_s0 and T6_s1 selfchecks (`C:/Users/Admin/lever3/runs/T6_sK/selfcheck/selfcheck.json`): `levers.n_params_trainable` 7,214,495;
  `levers.params` {adapter 275712, cond 25088, S 1321737, T 1463868, O 2120216, WM 2007874}.
* The along head on the L2B argv: d 256, n_q 4, fl = n_q * d = 1024; MLP(fl, d, 1) = 1024*256 + 256 + 256 + 1 = **262,657**
  (analytic = module count, both computed).
* So an L2B selfcheck must read `levers.params` == {the six T6 groups unchanged, "ALONG": 262657} and `levers.n_params_trainable` ==
  7,477,152.

## Do
1. In `kit10/patch_checker_l2b.py`, add asserted replacement(s) so the derived `dscale10k_check_l2b.py` gets, inside
   `l2b_selfcheck_problems` (or a new `l2b_hyg_problems` it calls), the clause above with module constants
   `L2B_BASE_GROUPS` (the six T6 groups), `L2B_ALONG_PARAMS = 262657`, `L2B_N_TRAINABLE = BASE_PARAMS + L2B_ALONG_PARAMS`, and an
   assert at import that `sum(L2B_BASE_GROUPS.values()) == BASE_PARAMS`. Recomputed from the selfcheck's numbers, never from a pass flag.
   Regenerate the checker with the patcher (never edit the derived file by hand) and show the patcher reproduces it byte for byte.
2. `kit10/l2b_evidence.py`: keep `reach` and `clock` INHERITED (the head adds no loss term and no label; G-LIVE of the head is the
   selfcheck), but record `hyg` as superseded-by-measurement: the note must say the arm's hygiene is MEASURED in C-L2B-PINS from its own
   selfcheck, with the numbers above. (Wording in .md files avoids the banned words listed in the main brief.)
3. Tests: update the synthetic green selfcheck in `test_l2b_gate.py` (and in `dry_mint_plumbing_l2b.py`, `test_l2b_chain_dry.py` if they
   build one) to carry the correct params, and add cases that must FAIL: ALONG missing, ALONG 262656, a base group changed by 1,
   n_params_trainable equal to 7,214,495, an extra group. Add 2 mutants to `run_l2b_mutants.py` (the clause removed; the ALONG
   constant changed) that must go RED. Re-run the whole `test_l2b_gate.py`, the mutants, the dry plumbing (green + mutants) and the
   kit7/kit8/kit9 gate tests against the regenerated checker. Update the result files and `KIT10_LAUNCH.md` (the UNVERIFIED item 4
   becomes: hyg MEASURED per arm, reach and clock INHERITED with the reason).
4. Do NOT touch `l2b_suite.py`, the running G-SUITE (`l2b_suite.out`, `F:/TanitAD-scratch/rollhist/deepbank/l2b_suite*`), the running
   records job (`run_l2b_records_rest.cmd`, `records_resume.log`), tree_l2b, tree_recov_f, or anything outside kit10/.
