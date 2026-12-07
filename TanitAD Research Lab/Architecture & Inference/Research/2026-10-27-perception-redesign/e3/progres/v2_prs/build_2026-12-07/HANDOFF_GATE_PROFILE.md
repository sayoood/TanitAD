# HANDOFF: launch-gate profile `refcv9-full-pr` (BUILD_SPEC B4 + T9), PR-S form

Status: built, staged, NOT landed. Mirror tip used: `78e81b90` (origin/agent/arch-inf-20260803). Code + tests only; no GPU, no Thor.
PI go: 2026-12-06 "PR-S scalar-only V2 (Recommended)", prereg s7 Q5.

## Integration (MM)
* Land under `stack/` (all CRLF/LF preserved as in the base: `launch_gate.py` is CRLF, tests are as listed). Base blobs below.
* Needs the 8 PR-S files from `C:/Users/Admin/prs_build/stage/stack/` landed FIRST or together (T9 runs the real trainer with `--r9-prog-joint`; the argv draft names the new flags).
* Landing a `launch_gate.py` edit voids any bound launch-gate token / pinned fingerprint (memory: closure/pin edits). Mint tokens after landing.

## Files (stage root `C:/Users/Admin/prs_gate/stage/`)
| path | base blob | new blob |
|---|---|---|
| stack/scripts/launch_gate.py (+~52 lines, 5 hunks) | a76398124db6 | f99e01ba0a05 |
| stack/tests/test_launch_gate_refcv9_full_pr.py (NEW, T9, 11 tests) | none | new |
| stack/ops/runs.d/r9e3_K2DC02_pr.argv.json (NEW, DRAFT V2 argv) | none | new |
| stack/tests/test_launch_gate_e1rig.py | cef843d596 | 3d30e5ba37 |
| stack/tests/test_launch_gate_e1rig_e1rec2.py | a4107bacca | 14ba4df93a |
| stack/tests/test_launch_gate_e1rig_e1rec3.py | a5831fb732 | 8876824b3a |
| stack/tests/test_launch_gate_e1rig_own_record.py | 88f206fe60 | 997e233f91 |
| stack/tests/test_launch_gate_r9_wcost.py | 0d8603204b | 3e35099a43 |
| stack/tests/test_launch_gate_r9f_t1h.py | a09dd389b3 | 7911a7bafd |
| stack/tests/test_launch_gate_d1_build_inputs.py | bcaf1d67f5 | be1e674b3d |

The 7 existing-test edits are one-token additions of `"refcv9-full-pr"` to tuples that enumerate the D1-derived profiles (the same edit FL1/FL2 needed); they are a CONSEQUENCE of the gate edit, not new coverage.

## The profile (`launch_gate.py`, after FL2)
* `PROFILES["refcv9-full-pr"]` = `dict(PROFILES["refcv9-full-d1"], ...)` like FL1: `wsd_branch_rule = dict(_FAM1_BRANCH, optional_delta=_PR_DELTA_FLAGS)` (src 60,500 / decay 12,780 / steps 73,280, SHA256 file bound).
* `_PR_DELTA_FLAGS` (admitted by exact name HERE only): `--r9-progress-head --r9-prog-joint --r9-prog-scalar-only --r9-prog-ztac-grad --r9-decision --w-r9-prog --r9-hidden --r9-seed`.
* required_flags += `--r9-progress-head --r9-prog-joint --r9-prog-scalar-only`; required_values += `--r9-decision none`, `--w-r9-prog 1.0`, `--r9-hidden 128`, `--r9-prog-ztac-grad 0.0` (+ steps 73280, branch decay 12780). `--r9-seed` admitted, not required.
* forbidden_levers: the `_R9W_PF_FLAGS` entry is replaced by `--r9-calib-stage --w-r9-regime --r9-decel-tau`. Every other profile keeps `_R9W_PF_FLAGS` and R9F-UNCLASSIFIED-LEVER (open item classified on this profile only, via `_pr_open_items`).
* `lever_attach_needles["--r9-prog-joint"]` = `        elif cfg.refcv9.joint:` (the B2b hop).
* G-LIVE: `LIVE_WEIGHT_RULES["w_r9_prog"]` predicate = head AND (calib OR joint) (the trainer's own predicate, `refc_v3_train.py:3122`), so `r9_l_prog` must be present and finite. NEW `judge_live(required_group_tokens=)` driven by profile key `live_required_group_tokens=("r9_prog",)`: at least one leaf group carries `r9_prog` and EVERY such group has a non-zero gradient. Inert on every other profile.
* Also registered: `_R9F_WCOST_PROFILES` (carries the drivable critic like FL1/FL2) and `BUILD_INPUT_EXTRA["refcv9-full-pr"] = ("--wsd-branch-from",)`.
* NOT added to `PINNED_SPLIT_PROFILES` (D1/FL1/FL2 only; the PI approved that split per profile). Open item 1 below.
* Judge call text kept as `admitted_dead=admitted, absent_terms=absent)` (a pinned source-text test in test_launch_gate_e1rig.py reads it).

## Draft V2 argv `r9e3_K2DC02_pr.argv.json` (DRAFT in its `status`/`note`)
D1 doc's argv with the FL rig (`--out .../r9e3-K2DC02-pr`, branch from `fl_src/e3_s60500/ckpt.pt`, decay 12780, steps 73280; share controller kept, as FL2) + `--r9-progress-head --r9-prog-joint --r9-prog-scalar-only --r9-prog-ztac-grad 0.0 --r9-decision none --w-r9-prog 1.0 --r9-hidden 128`. No path invented (all copied from the D1 doc). It has no placeholders; the static rules add nothing beyond what D1's own doc reads on this host.

## Tests
T9 = `test_launch_gate_refcv9_full_pr.py`, 11 passed. RED arms (each verified): non-PR delta refused (`--lr`, `--r9-map-hires-detach-trunk`, `--w-trunk-l2sp`); `--r9-calib-stage` / `--w-r9-regime` / `--r9-decel-tau` refused; every other refcv9 profile still refuses `--r9-progress-head`; each required value has a RED arm (decision regime, weight 0.5, hidden 64, ztac 1.0, steps, decay) and each required flag/value dropped goes RED; attach needle deleted goes RED; judge_live RED on absent / non-finite `r9_l_prog`, a dead `r9_prog` group, or no `r9_prog` group; G-LIVE regression arm on the real trainer (hop deleted via `PRT._mutant_trainer`): real trainer PASS, hop-less FAIL with "received ZERO gradient".
Mutation proof (5 mutants, launch_gate.py restored byte-identically, sha256 c0370f17... before = after): admission removed -> 2 T9 tests RED; open-item classification removed -> 1; group clause removed -> 2; calib refusal removed -> 1; w_r9_prog rule reverted -> 1. (Proof was run on the pre-call-reorder file; the reorder only swapped kwarg order.)
Batch (rule 9): `test_launch_gate*.py` is 30 files, ~900 tests, not 69. `test_launch_gate.py` (152 tests) NOT run: it is over the guard and `C:/Users/Admin/r10bev_gate/devbox_1eaeb36a.done` did not exist. The other 29 files were run ONE FILE PER PROCESS (each <= 99 tests): AFTER = all pass (incl. T9). BEFORE (base launch_gate.py + original tests, the 7 files the edit touches): e1rig 99, e1rec2 43, e1rec3 58, own_record 12, r9_wcost 68, r9f_t1h 26, d1_build_inputs 14 = 320 passed; AFTER with the gate edit and the unchanged tests: 6 files FAILED (pin-moves, fixed by the one-token test edits). AFTER final: all 29 files pass, plus T9 11.
Run note: use `python -m pytest` WITHOUT `-I` (with `-I`, PYTHONPATH is ignored and `tanitad` can resolve from a G: .pth; the dev-box memory note says the same).

## Still to run (guard)
`cd stack; CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="<tree>/stack;<tree>/stack/scripts;<tree>" python -m pytest tests/test_launch_gate.py -q --basetemp <C: scratch>` (152 tests) once the .done file exists; expected unaffected (no profile-set pin seen in it: UNVERIFIED).

## Open items
1. Pinned split: PR-S has no `PINNED_SPLIT_PROFILES` entry, so its G-SUITE-PINNED runs whole on one host (the dev box's x86 limit; Thor-only data). Add it only if the PI wants the D1-style split (needs its own approval).
2. G-DVB rows for the three PR flags already exist (T8, landed with the PR-S code); the gate's own G-DVB reachability for this profile is the attach needle only.
3. Post-training: `zerograd_gate` must show Adam state for all 4 `r9_prog.*` params (spec).
4. Smoke argv rewrite: `wsd_smoke_rewrite` drops the branch flags for the 50-step smoke; with `--r9-prog-joint` on a fresh model (no branch) the trainer's warm-restart path is NOT exercised by the gate smoke. PR-S handoff already asks for a 2-step CPU smoke of `train()` from a branch ckpt before Thor.
5. A real G-LIVE run of this profile (actual `launch_gate.py` smoke with the DD optimiser) was not done here (needs the data caches / Thor); the G-LIVE clause is proven on the trainer's loss path and on `judge_live`, not on a full smoke.

## Temp data
Deleted at the end (literal paths): `C:/Users/Admin/prs_gate/tree`, `C:/Users/Admin/prs_gate/bt`, plus scratch (`lg_base.py`, `lg_good.py`, `lg_final.py`, `lg.txt`, `orig_tests/`, `batch_*.txt`, `patch_*.py`, `mk_pr_argv.py`, `run_batch.sh`). Kept: `stage/`, `HANDOFF.md`.
