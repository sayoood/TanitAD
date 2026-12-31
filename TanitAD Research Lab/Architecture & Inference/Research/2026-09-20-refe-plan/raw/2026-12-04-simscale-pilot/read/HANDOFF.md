# HANDOFF: SSPOOL read-side tools (build agent, 2026-12-06)
Card: `simscale/card/PREREG_SSPOOL.md` 4.1/4.3/5/6 + AMENDMENT_1 (+NOTE_1). **Built and tested on CPU fixtures only. No GPU, pod, download or real-data run. Nothing staged or committed.**

## Files (all in `simscale/read/`; `CODE.sha256` covers the 11 code files; the chain's START check verifies it, regenerate after ANY edit)
| file | what |
|---|---|
| `ssp_oof_paired.py` | **P1.** R8 paired OOF table SS minus L2p (s0, red, optional s1) on the 7,760 real tokens, each arm at its cv_select step, 107-log bootstrap (p5c_read.Boot, 10,000, seed 20260927). DESCRIPTIVE, writes no outcome. Also strata (2.5), REGRET-L2 shares, pool-form clause T, and D_dev POOL form (`--d-dev-pool`). REFUSES (rc 2) a row-misaligned / SimScale-contaminated OOF, differing token shas between the pair, bad shape/NaN, a foreign or ineligible cv_select, a SimScale row in the judge index. |
| `ssp_regret.py` | REGRET-L2 `decompose` (verbatim copy, tested equal to `regretl2/regret_l2.py`) + clause T on navtest picks (D_t terms sum to Delta0, closure asserted). |
| `ssp_nav_common.py`, `ssp_select.py`, `ssp_nav_seam.py` | **P2**, copied from `level2/navtest/` and edited (originals untouched). Generic over scorer labels `ss_s0 ss_s1 l2p_s0 l2p_s1 l2_s0 l2_s1`. |
| `ssp_nav_arms.py` | `gate` (SS_s0 CV-eligible else rc 10; comparator by L2p's own cv; D_dev form; scorer plan) and `arms` (CTRL-DET, identity, CTRL-SCORER-SET, CTRL-COMP, picks, seams `stage2_<label>`). |
| `ssp_navtest_read.py` | reader: bars, outcome precedence typed once at top; F = max(F_SS, F_L2, F_L2p, D_dev); G; R; T; bar D; four families vs comp_0; next arm per card 9. |
| `ssp_navtest_chain.sh` | WAIT -> PAIRED -> GATE (NULL-CV ends, navtest never opened) -> START -> SEAM -> ARMS -> SCORE -> READ. |
| `dry/`, `tests/` | fixture, `run_dry.sh`, `DRYRUN_navtest.log`; 44 tests. |

## Which D_dev form applies (MEASURED, `F:/l2_run/navtest/out/read_L2.json`, `gate.json`)
Level 2's read is **NULL-CV, "navtest not read"** (s0 and s1 both chose step 0). No valid Level 2 navtest read and no banked L2 navtest picks exist, so **D_dev takes its POOL form** (card 5): |pooled OOF tr_pdms(L2p_s0) - pooled OOF tr_pdms(L2_s0)|, L2_s0 at step 0 = C1's cached pick; Level 2's OOF exists (`F:/l2_run/oof`, tokens_sha256 816ec458...). **CTRL-COMP is NOT APPLICABLE** (printed so; not a pass). The L2 scorers stay out of the seam pass. The gate switches to the navtest form by itself if a valid Level 2 read appears (then pass `SSP_L2_ARMS="--arm l2_s0,<run>,s0,<cv> --arm l2_s1,..."`).

## Launch sequence (MM)
1. Pod chain done (`DONE_S0`); pull to `$SSP_RUN/pod` (default `F:/ssp_run/pod`): `cv_select_*.json`, `ctrl_*.json`, `pre_check_*.json`, `run_*/ctrl_frozen.json`, `oof_ss_s0red`, `oof_l2p_s0red` (+ s1 dirs), and ONLY the chosen-step checkpoints `run_<arm>/ckpt/stepNNNNN.pt` (the gate names them). Copy markers `DONE_S0`.
2. `export SSP_JUDGE_INDEX=<index_l2.csv, sha 55b07a8e...> SSP_UNION_INDEX=<index_ss.csv>` then `bash simscale/read/ssp_navtest_chain.sh` (DRY=1 first; WMI-detach like Level 2's `run_l2_navtest.cmd`, I did not write a .cmd). The pod chain's S1 stage (`S1_GO`) happens between: run the chain again afterwards so the s1 pair joins the gate.
3. Fill `ssp_navtest_read.py` config (`--config`, keys in `REAL`): `pod_run`, `dev_controls` {CTRL-UNION, -FOLDMAP, -LEAK-SS, -LABEL-ID, -RELABEL-*, -OOFREAL, -PASS -> json with a `pass` key}, `oof_paired` = `$OUT/oof_paired.json`. Unset = PENDING, which withholds ADOPT.
4. Unit tests: `PYTHONDONTWRITEBYTECODE=1 C:/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=<C: dir> simscale/read/tests` (44 passed, ~14 s).

## Compute (ESTIMATED unless marked)
Seam ~5 GPU-h (MEASURED banked C1 seam 4.9 h; extra scorers ~0.01 s/token each); harness scoring x3-4 arms + pass-1 + families 3-5 h CPU wall; paired OOF table minutes CPU.

## UNVERIFIED / needs the MM (escalate)
1. **F_L2**: card says "as Level 2's read reports it"; Level 2 reports none. Implemented: both L2 steps 0 => both ARE C1 => 0.0, labelled INTERPRETATION in the verdict. Confirm or rule otherwise.
2. **Card gaps**: bar D failing, or a family separated worse, with P1 P2 G R T clear has no named outcome; reader prints `NOT ADOPTED (bar D)` / `NOT ADOPTED (families)`.
3. Real-run JSON names for the dev-box controls and the p5c stage CLI (convert/tactical/strategic/families with comparator `L2ps0`) are copied from Level 2's chain: **not run on real data**; `ctrl_*` pod file names are read from `ssp_chain.sh`.
4. Pod `ssp_chain.sh` writes CTRL-OOFREAL only to the log, so `dev_controls["CTRL-OOFREAL"]` needs a json (P1 enforces the same check on every pair).
5. Seam device (Q5): chain defaults to the dev box; if on the pod set `SSP_COMP_SAME_DEVICE`/amend. Bar-D "deployed = L2_s0" (Level 2 ADOPT) needs the L2 scorer in the pass; reader says PENDING otherwise.
6. Strata TOO-SMALL tag (<500 tokens or <12 logs) is this tool's display rule, not a card bar.
