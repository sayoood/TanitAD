# LEVEL 2 + VAGT-FORECAST: ONE gate-closure land (staged 2026-12-02, base d5b35dde72729648287f33ba07049ec866c8b30d)

PK = `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan`. Everything lands under `PK/refe/`. Apply patches from inside `PK/refe` with `patch -p1`.
Regenerate the three generated files: `python make_combined.py --base <sha>` (this directory; reads the mirror with `git show`, touches nothing).
Tip source files are LF. Several Level 2 build files are CRLF (see section 3).

## 1. Apply order (one closure; do NOT land in two steps, tokens minted between would be void)

1. `patch -p1 < E:/Projects/TanitAD-artifacts/vagt/forecast/build/gate_stage/vagt_gate_forecast.patch`   (edits `refe/vagt_gate.py`, +3 profiles refe_vagt_hf8 / _hf8_s1 / _hf8_rep)
2. `patch -p1 < combined/launch_gate_l2.diff`    (edits `refe/launch_gate.py`: 3 hunks, +11 lines: import+`PROFILES.update(L2G.profiles())` after the VAG block; `l2_rules` refusal; `runner == "l2"` branch)
3. `patch -p1 < combined/test_profile_pins_f_l2.patch`   (9 REFe tests, 62 -> 69 profiles; REPLACES `vagt/forecast/build/gate_stage/test_profile_pins.patch`, do NOT also apply that one)
4. copy the NEW files of section 2 into `PK/refe/` (flat) and `PK/refe/tests/` (the VAGT-forecast tests), then `cd PK/refe/tests && patch --binary -p1 < combined/test_vagt_gate_forecast_landed.patch` (skips ONE live-gate comparison that has no counterpart once landed)
5. `patch --binary -p1 < combined/l2_suite_mains.patch`  (--binary is REQUIRED: the CRLF test copies reject text-mode hunks)   (appends a `__main__` block to the 3 Level 2 test copies, see section 4: WITHOUT it G-SUITE cannot pass)

Verified: steps 1-3 apply with rc 0, no offset, no fuzz (the three patches touch disjoint files).

## 2. Files to land

### Modified (base blob at d5b35dde)
| file | base blob | by |
|---|---|---|
| refe/launch_gate.py | e07c1df805c0ec11aa2215e33710e2cf658bd125 | launch_gate_l2.diff |
| refe/vagt_gate.py | 7a7438e6e4927594acdf75ecf127cd94738e5632 | vagt_gate_forecast.patch |
| refe/test_div_gate.py | b8d14299266c9af7473f31a9db72c0d752e8ac36 | pins patch |
| refe/test_dose_gate.py | 6abff2ef021733beee8e7b9dc5fc022b9ad34090 | pins patch |
| refe/test_field_p7_profile.py | 33bd27bf626203ba5501813cccfaada040e1a628 | pins patch |
| refe/test_rep_gate.py | dc5a20096c012fb76bf1ffaf8954e909879583df | pins patch |
| refe/test_s1zsm_gate.py | 62166f64a8bc12d10a38ad891ee82fbb8358c0f9 | pins patch |
| refe/test_safehead_ds.py | 59771ca4cb779f1d6c9cc5b90af255ae5b1e6f94 | pins patch |
| refe/test_scorer1p6_gate.py | 51258164e5c3a969b1809132f48f84eddf3e5578 | pins patch |
| refe/test_scorerft_profile.py | ae2d52740c0c241ee049bd104f1eefde39e5eb73 | pins patch |
| refe/test_vdac_gate.py | 9db68bf3b2f53a6b326c98cb787a786d4f24b7c2 | pins patch |

### New (none exists at the base; all sources under E:/Projects/TanitAD-artifacts)
| refe/ name | source | role |
|---|---|---|
| l2_gate.py | level2/build/gate_stage/l2_gate.py | profiles / refusals / checks |
| l2_train.py | level2/build/l2_train.py | the trainer (profile `trainer: refe/l2_train.py`) |
| l2_common.py | level2/build/l2_common.py | imported by l2_train, l2_gate, l2_cv, l2_repro, l2_controls, build_index_l2, tests |
| l2_controls.py | level2/build/l2_controls.py | imported by test_l2_train |
| l2_cv.py | level2/build/l2_cv.py | imported by test_l2_data, test_l2_oof; selection CLI |
| l2_repro.py | level2/build/l2_repro.py | imported by test_l2_data; CTRL-REPRO CLI |
| build_index_l2.py | level2/build/build_index_l2.py | imported by test_l2_data; index sealing CLI |
| test_l2_train.py / test_l2_data.py / test_l2_gate.py / test_l2_oof.py | level2/build/tests/ | Level 2 tests (3 of them are l2_gate.SUITE members) |
| synth.py, tiny.py | level2/build/tests/ | test helpers (imported by test_l2_data/_gate/_oof/_train as `synth`, `tiny`) |

### New, VAGT-FORECAST closure gap (added 2026-12-02b: the staged vagt_gate expects these next to refe/vagt_gate.py; verify_all_20261202.log failed `No module named forecast_train` without them)
Repo path = `PK/` + the name. Sources under `E:/Projects/TanitAD-artifacts/vagt`. `git hash-object --no-filters` (first 12) in the last column.
| repo path (under PK/) | source | role | blob |
|---|---|---|---|
| refe/forecast_train.py | forecast/build/forecast_train.py | trainer of the 3 hf8 profiles | 4c42b43c637f |
| refe/forecast_head.py | forecast/build/forecast_head.py | head (imported by forecast_train, zg_forecast) | 21284750fa89 |
| refe/hist_frames.py | forecast/build/hist_frames.py | history-frame index (imported by forecast_train) | 03af2204078e |
| refe/zg_forecast.py | forecast/build/zg_forecast.py | zero-grad check of the forecast head | 7a345fcde0e1 |
| refe/vagt_zerograd.py | chain/vagt_zerograd.py | imported by zg_forecast; byte-identical (sha256 e462a44b...) to the tip blob raw/2026-11-29-vagt/chain/vagt_zerograd.py | 7145d447c879 |
| refe/HF_POOL_KEYS.txt, refe/HF_POOL_KEYS.sha256 | forecast/build/ | pinned key list (HF_KEYS_SHA256 91903bac); tests/test_hist_frames.py reads it as parents[1]/ | 82b324e29de1, 3e6c73e160f2 |
| refe/HC40_F_READY.txt, .sha256 | forecast/build/ | read by test_hist_frames via POOL_KEYS.with_name() | d048a6ea9d2e, 729537e6fbe1 |
| refe/HC40_F_PROBE_RULE.txt, .sha256 | forecast/build/ | same | defcd09f6738, 8830d3457e24 |
| refe/tests/test_forecast_head.py | forecast/build/tests/ | SUITE_HF member (vagt_gate.py:59) | cede94462c24 |
| refe/tests/test_forecast_train.py | forecast/build/tests/ | SUITE_HF member; imported by test_vagt_gate_forecast as `test_forecast_train` | 67ea0666d34a |
| refe/tests/test_zg_forecast.py | forecast/build/tests/ | SUITE_HF member | 76fe2cd8eee8 |
| refe/tests/test_hist_frames.py | forecast/build/tests/ | NOT a suite member; needs the real F:/E: stores, so it is NOT RUN in verify | f878ba603f02 |
| refe/tests/test_vagt_gate_forecast.py | forecast/build/gate_stage/test_vagt_gate_forecast.py + `test_vagt_gate_forecast_landed.patch` | forecast gate test. MOVED from flat refe/ to refe/tests/ (its l.20-40 path logic gives STAGE=refe only from tests/). The patch makes `test_old_arms_are_byte_identical_to_the_live_gate` SKIP when `vagt/build/vagt_gate.py` is absent (landed layout) | 6ce06b8acfa3 |

Landed-layout path audit: forecast_head/hist_frames/zg_forecast/forecast_train add `parents[2]/"build"` or `parents[1]/"chain"` to sys.path: those dirs do not exist once landed (harmless), and `agent_head`, `vagt_labels`, `vagt_zerograd`, `vagt_paths` resolve from refe/ itself (all present at the tip or added above). Tests insert `parents[1]` = refe. The gate's SUITE_HF runs `pytest tests/<t>` from refe/, matching.
Also needed in the verify export (not in the closure, already at the tip): `eval/rls1{b,c,d,e}_arms.json` (read by test_launch_gate / p7_ship_list), `eval/p5c`.

Import closure, from source (all other imports are stdlib / numpy / torch / cv2, and parent modules that ALREADY exist at the base in refe/: safehead_data 9ab9e4fe, safehead_train 3b7ec684, safehead_cvm 3479b6e7, model 189e1ac0, ckpt_io 7e74b9824, gate_checks 29a0fd88, gate_token e18c418a; plus `eval/p5c/p5c_read.py` reached by safehead_cvm):
- l2_train.py:30 `import l2_common`; :134 `import safehead_train`; :329 `import gate_token`; :330 `import l2_gate` (lazy, in require_token)
- l2_common.py:30 `import safehead_data`; :229 `from model import REFe, REFeConfig`; :230 `import ckpt_io`; :203 `import cv2` (lazy; the dev-box tanitad venv has no cv2: real runs need one)
- l2_gate.py:38 `import l2_common`; :41 `import gate_checks`; :42 `import safehead_data`; :83/93/134 `import gate_token`; :94,151,224,302 `importlib.import_module(prof["parser_module"])` = `l2_train`
- l2_controls.py:19-20 `l2_common`, `l2_train`; l2_cv.py:24,26 `l2_common`, `safehead_cvm`; l2_repro.py:28 `l2_common`, :82 `l2_train`; build_index_l2.py:27 `l2_common`
- tests: test_l2_data.py:13-17 `build_index_l2, l2_common, l2_cv, l2_repro, synth`; test_l2_gate.py:16-20 `l2_common, l2_gate, l2_train, synth, tiny`; test_l2_oof.py:13-17 `l2_common, l2_cv, l2_train, synth, tiny`; test_l2_train.py:11-14 `l2_common, l2_controls, l2_train, tiny`; synth.py:8 and tiny.py:5 `l2_common`; tiny.py:7 `from model import ...`
- NOT shipped, not needed: `level2/build/_parent/` (l2_common.py:22 falls back to it only when `refe/safehead_data.py` is NOT beside it: `_PATHS` at :23 is `(HERE,)` once landed), `index_l2/`, `MM_COMMANDS.txt`, `index_build.log`.

## 3. Path / environment caveats
- Path-by-location imports: every Level 2 module does `sys.path.insert(0, HERE)` or `HERE.parent`-style inserts (l2_train.py:29, l2_controls.py:18, l2_cv.py:23, l2_repro.py:27, l2_gate.py:35, test_l2_gate.py:9-10 `HERE.parent` and `HERE.parent/"gate_stage"`, test_l2_oof.py:7, test_l2_train.py:5, synth.py:7, tiny.py:4 `parents[1]`). Once everything sits flat in `refe/` the extra entries (PK, PK/gate_stage) are harmless and the sibling imports resolve via HERE. Nothing breaks, but `tests/` is NOT a sub-folder when shipped: land the Level 2 tests flat in refe/ (as the first table says); the VAGT-forecast tests go in `refe/tests/` (second table).
- `l2_train.py:336` and `l2_gate.py:39,143,163` find the trainer / tree as `HERE` (landed) vs `HERE.parent` (staged): both branches are already handled; `verify_token(..., HERE.parent, ...)` is the same convention as safehead_train.py:126.
- Hard-coded F:/E: paths exist only as CLI defaults of l2_repro.py / build_index_l2.py (runtime flags, not import-time).
- `synth.py` and `tiny.py` are generic names in a flat dir: no collision at the base (checked), but a later module of the same name would clash. Rename is possible but would change 4 test imports; left as is.
- Line endings: base files are LF. Build files l2_common, l2_controls, l2_repro, l2_train, build_index_l2, l2_gate, test_l2_train, test_l2_oof are CRLF; test_l2_gate is MIXED (191 CR of 202 lines); l2_cv, tiny, synth, test_l2_data, test_vagt_gate_forecast are LF. No source hash of any of these is pinned in a profile (REGISTERED holds flags and the C1 sha only). If the lander normalises CRLF -> LF, do it BEFORE minting any token (the token binds the tree), and apply l2_suite_mains.patch to the normalised copy (regenerate it: it preserves per-file EOL).

## 4. G-SUITE defect found (fixed by l2_suite_mains.patch)
`l2_gate.py:59-60` SUITE runs `test_l2_train.py`, `test_l2_data.py`, `test_l2_gate.py` as SCRIPTS with `--fast` and requires the tokens `ZZL2TRAIN_PASS`, `ZZL2DATA_PASS`, `ZZL2GATE_PASS` on stdout (gate_checks.check_suite: rc 0 AND token seen). The build tests are plain pytest modules: no `__main__`, and the tokens occur in no file of level2/build. As staged, G-SUITE would FAIL on the first real gate run. `l2_suite_mains.patch` appends the missing `if __name__ == "__main__"` block (pytest.main on the file, token on rc 0). Results of running them as scripts are in section 5.

## 5. Verification (scratch export of d5b35dde + the three patches + the new files + l2_suite_mains.patch)
Run as scripts (the G-SUITE form) one at a time behind `cgate.py 7000 7200`. A pin test is a module-level script: pytest collects 0 tests from it ("no tests ran" = import and all asserts passed), so the script run is the real verdict.
Torch-free probe (no commit gate needed, `torch` not in sys.modules): `len(launch_gate.PROFILES) == 69` (62 + 3 forecast + 4 Level 2); `sorted(l2_gate.profiles()) == [refe_l2_red, refe_l2_s0, refe_l2_s0red, refe_l2_s1]` (N = 4).

| file | result |
|---|---|
| test_div_gate | PASS (ZZTEST_PASS) |
| test_dose_gate | PASS (ZZTEST_PASS) |
| test_field_p7_profile | PASS (ZZFIELDP7PROF_PASS 542) |
| test_rep_gate | PASS (ZZTEST_PASS; its subtracted-set count stays 19) |
| test_s1zsm_gate | PASS (ZZTEST_PASS) |
| test_safehead_ds | PASS as script (ZZSHDS_PASS 21). Under plain pytest it ERRORS 11/16 on `fixture 'tmp' not found`: a pre-existing home-grown fixture of that file, unrelated to the patches (the file only has the one pin-line changed; it is a script test) |
| test_scorer1p6_gate, test_scorerft_profile, test_vdac_gate, test_launch_gate (--static --no-banked), test_vagt_gate_forecast, test_l2_data, test_l2_gate, test_l2_oof, test_l2_train | **NOT RUN.** All import torch; free commit on this box fell from ~9 GB to 3.2-4.3 GB (a deepbank bank-gen job, PID 50172, holds ~3.7 GB) and never reached the 7,000 MB floor for 40 min; cgate waits up to 2 h per run. I stopped my own runs rather than break the memory rule. Partial log: `verify_partial.log` |

Static checks that did run (no torch): the 3 patches apply rc 0 on the export; `l2_suite_mains.patch` applies with `--binary` to the three test copies and all three parse (`ast`); the staged `vagt_gate.py` equals the forecast stage's file after patching (cmp identical).

To finish the 9 not-run files (CPU, ~minutes each, when the commit gate opens): `bash verify_all.sh <NEW empty work dir>` (rebuilds the export, applies everything, runs all 15 files sequentially behind cgate, prints one verdict line per file). Delete the work dir afterwards.

## 6. Full GREEN run (2026-12-02b): `verify_all_20261202b.log`
`bash verify_all.sh C:/Users/Admin/l2verify_20261202b` (new work dir on C:, TMP/TEMP/TMPDIR inside it): profiles line `69 [refe_l2_red, refe_l2_s0, refe_l2_s0red, refe_l2_s1]`; 19 test files, every one rc 0 behind `cgate.py 7000 7200`: the 9 pin tests, test_safehead_ds, test_launch_gate (--static --no-banked, ZZLG_STATIC_PASS 1180), tests/test_forecast_head (12), tests/test_forecast_train (29), tests/test_zg_forecast (11), tests/test_vagt_gate_forecast (14 passed, 1 skipped = the live-gate comparison, see the landed patch), test_l2_data (12), test_l2_gate (22), test_l2_oof (3), test_l2_train (12).
Not run: tests/test_hist_frames.py (reads the real F:/E: stores; not a suite member). The verify export also needs eval/rls1{b,c,d,e}_arms.json (fixed in verify_all.sh).
