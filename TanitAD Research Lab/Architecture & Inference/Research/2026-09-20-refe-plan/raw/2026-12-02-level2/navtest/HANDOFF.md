# HANDOFF: Level 2 navtest read stage (build agent, 2026-12-03)

Card: `level2/PREREG_LEVEL2.md` 4.2 / 5 / 6, Amendment 1 sec 2.6 / 6, Amendments 2 and 3. **Built, tested and DRY-rehearsed on CPU. NOT launched on real data, no GPU used.**
Runs only if `cv_select_s0.json` says L2_s0 is CV-eligible (a step > 0 chosen AND listed eligible).

## Files (all in `level2/navtest/`, none staged in git, nothing committed)
| file | what |
|---|---|
| `l2_nav_common.py` | shared: step choice, full-pool scorer loader, `ctrl_det`, `identity_control`, `picks_from_logits` (= `safehead_data.select`, float32 argmax of agg32, the function `l2_cv.py` uses). Imports `level2/build` (read-only, `L2_BUILD`). |
| `l2_select.py` | the seam launcher, `ens_select.py` pattern: patches `REFePlanner` in-process. One C1 forward per token (its own `infer`); on the SAME 64x20x3 set and the SAME scoring context (pre-hook on `score_dec[0]`) it scores `id` (copy of C1's own modules), L2_s0 and L2_s1 (`<arm>/full` of the chosen step files). Seam row stays C1's pick, so the seam / proposals npz are comparable bit for bit with the banked C1 seam. Clears model caches (Amendment 3) before the first forward; reads the TF32 flags back into the dump meta. |
| `l2_nav_seam.py` | wrapper as `ens_run_seam.py` (C1 sha pin, yaw-table pin, refuse-if-exists, `stage2_sft.take_lock` GPU lock). `--dry` prints the command. |
| `l2_nav_arms.py` | `gate` (NULL-CV decision; reads only the three cv_select files) and `arms` (CTRL-DET, identity, picks, arm seams `stage2_l2_s0/_s1` in the form convert / pass-1 / `stage2_sft` consume; DET or identity FAIL = rc 3, builds nothing). |
| `l2_navtest_read.py` | reader (mirrors `ens_read.py`). Bars / outcomes typed once at the top. |
| `l2_navtest_chain.sh`, `run_l2_navtest.cmd` (CRLF) | the chain; WMI-detach like the others. |
| `dry/dry_fixture.py`, `dry/DRYRUN_navtest.log`, `dry/run/**` | 20-token fixture (tiny REAL REFe, fake planner, harness stand-in) + the DRY log. Bulk fixture data deleted (rebuild: `dry_fixture.py build --root <dir>`). |
| `tests/test_l2_navtest.py` | 15 tests. |
| `CODE.sha256` | sha256 of the nine files; the chain's START check verifies it. Regenerate after ANY edit. |

## Seam chosen for CTRL-DET (MEASURED)
`E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.npz` sha256 `8df306ff940e50d6699942b9e61836c8193b4ed5ef21c32ec0d755859d349995` and `...stage2_p5c_c1.proposals.npz` sha256 `b258e50a722101c090861c6f1f0c26d05b38de966fffeb84f0ea17c3dce95007` (12,146 tokens, `proposals` [N,64,8,3], `logits` [N,64,6], `pick`, `pick20`). Harness CSV `data/refe_navtest/score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv` sha `7ae39f85...` (the ENS pin). Tables `scorer_gym_20261107/p5c_next/propscore/full_C1_s{0,1}of2.jsonl`, shas match `ens_read.py`.
Second probe: `stage2_ens_ens1.proposals.npz` (an independent, sharded run on a later date) has `proposals` and `logits` **bit-identical** to the banked C1 file (max |diff| 0.0, 0 differing values), so bit equality across runs is achievable. Also measured: the seam row `poses` == `proposals[pick]` exactly, which is why the arm seams can be built offline from the dump.

## Run layout of the real run (chain writes under `F:/l2_run/navtest/`)
`seam_c1pass/{seam.npz, seam.proposals.npz, l2_dump.npz}` -> `out/{gate.json, ctrl_det.json, picks.npz}` -> arm seams in `data/refe_navtest/seams/stage2_l2_s0.*`, `stage2_l2_s1.*` -> harness CSVs `score/refe_stage2_l2_s{0,1}/` -> p5c convert / tactical / strategic / pass-1 / identity / families for L2s0 vs C1 (as `run_ens_read.sh`) -> `out/{read_L2.json, report_L2.txt, VERDICT_L2.txt}`. Markers in `navtest/markers`; resumable; `inputs/HOLD` brake; the V8PROOF_GAP window is honoured.
Launch (MM): `export CMDFILE='E:\Projects\TanitAD-artifacts\level2\navtest\run_l2_navtest.cmd'; powershell -NoProfile -Command - < /e/Projects/TanitAD-artifacts/ttcveto/hist/launch_chain.ps1.txt`.

## Compute
- **GPU: the seam only.** MEASURED banked C1 seam: 17,658 s = **4.9 h** (`stage2_p5c_c1.report.json`). The card's "~3.5 GPU-h" is ESTIMATED and looks low against this; plan 5 GPU-h. The three scorers add ~0.01 s/token (ESTIMATED).
- Commit for the seam process: 7,000 MB x 1.1 = 7,700 MB gate, ESTIMATED from the ENS chain's 6 GB gate (single model here). Harness scoring (CPU, gate 4,000), pass-1 (7,000), families (4,000): ~2-3 h wall, ESTIMATED.

## Tests (MEASURED, driverl-eval python, CPU, behind cgate)
15 passed in ~3.6 s. Regression arms that must go RED and do: swapped scorer (identity), one float32 ulp in one proposal (CTRL-DET), a changed 20-pose set (DET cross-check), table vs harness CSV disagreement (CTRL-T c -> INVALID). NULL-CV gate test makes every seam / table / dump / arm reader raise and the gate still returns NULL-CV; the reader on a NULL-CV gate needs no table.
MUTATION: `identity_control`'s `ctrl(bool(len(mism) == 0), ...)` -> `ctrl(True, ...)`: **1 failed, 14 passed** (the swapped-scorer test). Second mutation: the `proposals_8pose` comparison in `ctrl_det` removed: **1 failed, 14 passed** (the perturbed-proposal test). Both restored, sha verified.

## DRY rehearsal (MEASURED, `dry/DRYRUN_navtest.log`)
`DRY=1 DRY_STUB=seam,score` on the 20-token fixture: wait -> gate ELIGIBLE -> START checks PASS (real C1 sha, yaw table, read tip) -> fixture seam through the REAL `l2_select.install` -> ARMS PASS (CTRL-DET PASS, identity PASS) -> harness stand-in -> reader. Reader stamp REHEARSAL; CTRL-T(b), families, tactical, strategic PENDING (printed commands, not run), outcome not ADOPT. Fixture numbers decide nothing.
**Not rehearsed in bash: the NULL-CV chain path** (see the disclosure). Command once the window is closed: build the null fixture (`dry_fixture.py build --root <dir> --null-cv`), `DRY=1 L2_RUN=<dir>/run L2N_DATA=<dir>/data L2N_CONFIG=<dir>/config.json bash l2_navtest_chain.sh`; expect `NULL_CV.DONE` and no `seam_c1pass` output. The unit test covers the same decision.

## Disclosure
`mm/seq/V8PROOF_GAP_OK` appeared at 12:42:38 local (11:42:38Z). I saw it after the fact: my DRY chain run started 11:43:31Z and ended 11:45:04Z (CPU only, three short python processes, no GPU, each under ~2 GB), i.e. inside the window. Nothing was started after I noticed it (no pytest, no python). The 15-test runs and both mutation runs finished before the file existed (timestamps not logged by me: the last pytest output preceded the DRY run).

## Open questions for the MM
1. **Tip for the seam.** The seam runs on `F:/TanitAD_p5cread_tip` (the ENS / C1r read tip; banked C1 seams came from this code family), not the L2 tip export, because CTRL-DET needs the same planner. OK?
2. **Precision.** The seam path runs C1's own forward at the planner's fp32 with torch default flags (needed for CTRL-DET); the L2 scorers see the planner's context. The REPRO-picked trunk precision / tf32 (training and OOF) is only RECORDED, `--scorer-precision` is applied (autocast on the scorer only). If REPRO picks tf32 off, navtest is not run under it. This is the deployed state (Amendment 3 sec 1 "Why admissible") but the card does not say it; amend or accept.
3. **Judged route** = table lookup at the pick (card 4.2); the CSV delta is not computed separately, CTRL-T(c) requires CSV == table at the pick (<= 1e-6) for C1, L2_s0 and L2_s1. ENS judged on the CSV. Say if you want the CSV delta printed too.
4. **"Binding component"** (card 5.6) is not defined in the card; I used: every LONGITUDINAL / LATERAL component with a decidable polarity (`p5c_read.entry_adverse`, executed_tracked), TACTICAL turn-active command-adherence accuracy delta, STRATEGIC `S_DEC` turn-active accuracy delta. Confirm or name the list.
5. **Identity logits** are within 1e-5 informational; the binding identity is pick equality on all 12,146 tokens (as the brief says).
6. Pass-1 / identity (CTRL-T b) / families / tactical / strategic are built for **L2_s0 vs C1 only**; L2_s1 gets table + CSV only (R and F need only PDMS / sub-scores). Say if s1 needs families.
7. Earlier-stage controls (`ctrl_repro.json`, `ctrl_pass_real.json`, `ctrl_frozen.json`, CTRL-CV, CTRL-RED) are read from `F:/l2_run` and any FAIL makes the read INVALID; today CTRL-REPRO and CTRL-PASS read FAIL, so a real read would be INVALID until those are repaired.
8. Integration: the nine files need landing (the chain's START check verifies `CODE.sha256` against `level2/navtest/`; if you land them under the package, point `NAVD` in the chain and regenerate `CODE.sha256`).

## Deletions (this agent, literal paths)
`level2/navtest/dry/_banked` (3 MB), `dry/data` (17 MB), `dry/run/runs` (4 MB), `dry/run/navtest/seam_c1pass` (4 MB): fixture data, re-creatable. `C:/Users/Admin/l2nav_scratch` (1.4 MB), `C:/Users/Admin/l2nav_pytest_base` (3.5 MB): my scratch and pytest basetemp. `level2/navtest/__pycache__` (1 MB). Sizes are `du -sk` cluster-rounded (exFAT).
