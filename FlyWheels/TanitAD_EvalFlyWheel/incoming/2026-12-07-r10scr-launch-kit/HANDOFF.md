# R10-SCR launch kit: HANDOFF (2026-12-07, dev box; nothing ran on Thor except read-only probes)

Base: mirror tip `7ea7184ceaeafc1c052d546312600963bd7d1e06` (`origin/agent/arch-inf-20260803`). Staged, never committed.

## Files (all NEW; single copy under `C:/Users/Admin/r10scr_kit/stage/`; land by repo-relative path)
| path | derived from (base blob) |
|---|---|
| `stack/scripts/r10scr_prelaunch.sh` | `stack/scripts/r10wps_prelaunch.sh` d16dd1f0d0ee (edits S0-S13 listed in its header; generator `r10scr_kit/gen/mk_kit.py`) |
| `stack/scripts/r10scr_fill_argv.py` | precedent `stack/scripts/r10bev_fill_argv.py` cce3eb93b55d (rewritten standalone, env R10SCR_METRIC_CACHE / R10SCR_PDM_CODE_DIR) |
| `stack/tests/test_r10scr_prelaunch.py` | `stack/tests/test_r10wps_prelaunch.py` 3069bcea8691 |
| `stack/ops/r10_cal/RUNBOOK_R10SCR_LAUNCH.md` | `RUNBOOK_R10WPS_LAUNCH.md` 54ec5a6982f8 |
No existing file is modified. Land `stack/` only (LF). Tests need nothing else.

## Tests (venv tanitad, CUDA_VISIBLE_DEVICES=-1, whole files, tree = tip + overlay)
Before (existing files, same run): 105 passed, 1 skipped (wps + bev prelaunch, warm_exemptions, r10_scorer, r10_gate). After (+ new test_r10scr_prelaunch.py, 54 tests): 159 passed, 1 skipped, 0 failed (6 files; no test_r10_scr*/test_r10scr* files existed besides mine). First run had 1 failure (test string mismatch, fixed) and one fill-script regex typo (fixed); mutants all go as asserted.

## RED arms (each: bad input refused; each guard also has a MUTANT arm = guard deleted from a copy of the kit, same input no longer refused by it)
other-run training (live supervisor, live trainer, unfinished `runs/<arm>`, `done:false`; controls: own arm, idle box, all done) | `@@FILL` unresolved per env var x 3 modes, relative/whitespace path, conflict with a literal, PENDING / foreign `@@FILL` token, changed copy "never rewritten" | prereg unsealed x 3 modes | `--code` = `nt/launch_tree` (with/without slash) x 3 modes | labeller env: NAVSIM v2 (no COMFORTABLE) fails import probe, missing `navsim_dac.py` / `rasterio` / `navsim`, staged bridge differs, `--r10-label-python` absent | metric cache short count / `*sample*` path / absent (skip in dry, fail real) | cost approval: real gate with none, wrong arm (A1, BEV), 0, bool, no `pi_verbatim`, missing file; kit never writes one | wrong arm x 4 | real gate keeps open item R10-LABEL-ENV named.

## Facts for the MM (all MEASURED unless marked)
* **Metric cache: DOES NOT EXIST on Thor.** Expected path: none fixed anywhere (argv holds `@@FILL:r10_metric_cache@@`; PREREG S4 says "a NEW directory", layout `<root>/<log>/<scenario_type>/<token>/metric_cache.pkl`, 99,400 rows, ~42 GB, ~38.9 CPU-h). Read-only `find /home/nvidia -maxdepth 6 -name 'metric_cache*'` found only `r8ns/navtrain/nsexp/r8sel_navtrain/metric_cache_navtrain_sample` (31 logs), `navtest/.../metric_cache_navtest`, `nhwu_assets/exp/metric_cache_{warmup,navhard}_two_stage`. `/` has 20 G free (98 %). The "~07:00Z 2026-12-07 cache" the brief mentions is not there. Builder candidate (UNVERIFIED): `taniteval/taniteval/bench/navsim/cache_build.py`.
* **Labeller env: present, not re-proven.** `/home/nvidia/r8ns/nt/r10_code` exists (REFe files + `taniteval/` package + links), `/home/nvidia/venvs/navsim-cpu` exists. PREREG S2 measured it on 12-04 (1.50 CPU-s/token). The kit's gate preflight re-proves it by an import probe under `--r10-label-python`.
* **Prereg seal: SEALED.** `launch_gate._R10_PREREG_BLOB = 64d8319f46a57367e1313cce25e2032d4ce412f0` == `git rev-parse` of PREREG_R10SCR.md at the tip. Kit refuses if None.
* R10-BEV is training now (step 13,000, no summary.json); `nt-a1-s0`, `nt-a1x-cont-s0` have `done: true`. `pi_cost_approval_nt-a1-s0_20261025.json` and `..._nt-r10bev-s0_20261206.json` (10.5) exist; none for SCR.
* Warm-restart line: `[r10] warm restart: 6 new `core.decoder.r10_scr.*` tensors admitted, optimiser re-keyed by position` (`refc_v3_train.py:11483`; 6 = 3 Linear x w,b; ONE head set; pinned by test).

## OPEN ITEMS (the gate stays shut until each is closed)
**PI:** (1) cost approval for nt-r10scr-s0 (ESTIMATED 11.7-12.4 s/step vs 9.8/10.5 caps; S3 stop line 13.0 is separate); (2) disk: ~42 GB cache vs 20 G free on Thor `/` (banking/delete decision, asked 12-05 per PREREG S4).
**MM:** (3) build the navtrain cache into a NEW dir, verify rows == 99,400, set `R10SCR_METRIC_CACHE`; (4) close `R10-LABEL-ENV` in `launch_gate._r10scr_profile` (still open in source: `profile-closed` preflight fails and names it) after (3); (5) **argv lacks `--r10-label-python`** although PREREG S2 names it: add `/home/nvidia/venvs/navsim-cpu/bin/python`, reland (kit preflight `argv-r10-label-python` fails until then; tests pin both states); (6) workers: argv 8 vs PREREG S2 "10", but the profile pins `--r10-label-workers`="8": change both together or keep 8; (7) bridge.py byte-identity (launch tree vs `r10_code`); (8) full suite + dev-box G-SUITE-PINNED + Thor suite verdict on the closure commit; (9) **ambiguity**: brief said "`--code` must equal `nt/launch_tree`"; the kit follows the WPS precedent and brief's RED list (REFUSES `nt/launch_tree`, SCR tree is `launch_tree_r10scr_<c12>`). Confirm. Also `A1X_TOOLS` default dir name on Thor is `a1x_tools_bde8fb192c0c` (plain `a1x_tools` not seen), set `A1X_TOOLS` accordingly.

## Deletions (own temp data)
`C:/Users/Admin/r10scr_kit/tree/` and `bt/` and `gen/` scratch removed at the end (see hand-back for sizes). `stage/` and this file are kept.
