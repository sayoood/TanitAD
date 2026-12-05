# LEVEL 3 land plan (prepared 2026-12-04 by the land-prep agent; the MM lands)

Built against the mirror tip `origin/agent/arch-inf-20260803` = **b871e5e62906afc6603e63908b43f921b3ddbef7** (fetched 2026-12-04). Plan: `landprep/items_plan.json` (16 items, `[repo_path, local_src, "raw", "base=<blob at tip>|absent"]`, longest repo path 105 chars). Staged copies: `landprep/stage/` (all LF; `.gitattributes` = `*.py text eol=lf`). Regenerate with `python landprep/make_plan.py` (re-reads the tip blobs).

PK = `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan`; everything lands under `PK/refe/`.

## 1. ONE closure, land together AFTER the running Level 2 arms finish (tokens minted between would be void)
| file | base blob at tip | what |
|---|---|---|
| launch_gate.py | d0a727ed (unchanged since the build base) | `launch_gate.diff` re-applied to the tip blob with `patch -p1 --binary`: **0 conflicts, no offset**; the staged file is byte-identical to tip+diff (cmp) |
| test_div_gate / test_dose_gate / test_field_p7_profile / test_rep_gate / test_s1zsm_gate / test_safehead_ds / test_scorer1p6_gate / test_scorerft_profile / test_vdac_gate | 52fdb57d, ... (see items_plan.json) | the 9 pin tests, 69 -> 73 profiles: exactly ONE changed line each (the count/name set + a `# + the 4 LEVEL 3 profiles` comment); every other line equals the tip blob (diffed) |
| l3_train.py, l3_gate.py, test_l3.py, test_l3_gate.py, test_l3_resume.py, tiny3.py | absent | NEW. `synth.py` (identical to tip's, cmp) and `conftest.py` (L2 did not land one either) are NOT landed |

## 2. Three defects found in the build while preparing this plan (fixed in `stage/`, MM please review the fixes; none touches the PREREG or Level 2)
1. **G-SUITE could never pass.** `l3_gate.SUITE` ran `test_l3_train.py` (does not exist) expecting `ZZL2TRAIN_PASS` (printed by no Level 3 file). Fix (l3_gate.py): SUITE = `test_l3.py` (`ZZL3_PASS`, its main already existed), `test_l3_resume.py` (`ZZL3RESUME_PASS`, new `__main__` block), `test_l3_gate.py` (`ZZL3GATE_PASS`, main existed), then the three Level 2 entries unchanged. Same class as Level 2's section-4 defect (`l2_suite_mains.patch`).
2. **No Level 3 token could ever mint: "DECLARED, NOT BUILT".** `launch_gate.profile_refusals` requires every `live_terms` entry (`qfl_nc ... qfl_ddc`) to appear QUOTED in `refe/l3_train.py`; the build had `TERMS = L2.TERMS` so all six read "never emits it". Found with `launch_gate.py refusals` on the pod (`ZZGATE-REFUSEDZZ`, 6 REASONs); after the fix `ZZGATE-CLEANZZ`. Fix (l3_train.py): spell the tuple out + `assert TERMS == tuple(L2.TERMS)`. New regression test in test_l3_gate.py (`test_launch_gate_profile_refusals_are_clean_for_every_registered_argv`, all four profiles through the REAL `launch_gate.profile_refusals`).
3. **Chain/token mismatch** (not a landed file; see POD_MINT.md section 2): trainer location (`HERE.parent` must be the pkg) and one token for two profiles. Proposed `landprep/l3_chain.v2.sh`.

## 3. Pin-test question (`test_safehead_ds.py::test_cv5_unchanged`)
**Pre-existing and environment-dependent; NOT caused by the patch.** Run as the G-SUITE form (`python test_safehead_ds.py --fast`) on two F: exports:
- driverl-eval venv (torch 2.7.1+cu128, numpy 1.26.4, py3.11): tip AND patched both FAIL at the same assert with the SAME hash: `` `--select cv5` moved: 3f7bccaa81006c19... != be809fc682974c8f...`` (the pinned `CV5_PROBE`). Identical got-hash on both trees => the patch does not move it.
- tanitad venv (torch 2.11.0+cu128, numpy 2.5.1, py3.13): tip and patched both PASS `ok 07 CTRL-SH-UNCHANGED (cv5)` (the same venv Level 2's land plan verified with, `ZZSHDS_PASS 21`).
The probe is a sha over trained head weights, so it is BLAS/torch-version specific. `test_safehead_ds.py` is not a member of any Level 3 G-SUITE, so it cannot block a Level 3 mint. (Under plain pytest the file errors on `fixture 'tmp' not found`: it is a script test, as Level 2's plan already records.)

## 4. Test runs on the patched tree (F: export of tip + stage; whole files, as scripts = the G-SUITE form)
RESULTS: see section at the end of this file (filled from `F:/l3prep_tmp/logs/all_patched/SUMMARY.txt`).
