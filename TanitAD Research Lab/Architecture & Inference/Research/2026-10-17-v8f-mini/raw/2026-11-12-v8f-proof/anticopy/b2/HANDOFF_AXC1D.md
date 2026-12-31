# HANDOFF AXC1D build (card ADD178, sha256 90cca596406e... verified, not edited). No GPU step, no training, nothing committed or pushed.

## Files (sha256; dev = pod where shipped)
* `anticopy/b2/tree_d1` (3,428 files; pod tree 3,427, all equal: `tree_d1_MANIFEST.sha256` against `tree_d1_POD_MANIFEST.sha256`, only the dev-only `COPY_VERIFY.json` differs in presence). Differs from tree_c1 in exactly two files: `stack/tanitad/models/v8f_mini.py` 4dd86355a50be2e2e531c3d67bbd86bf5db3f5b1de47417d82ef6ec3a0089ca0, `stack/scripts/v8f_mini_train.py` e702a0770f56a35f48acbb47fb0936ad9d850f0ac24225e091e3c2f7ff6eff5e. Diff `tree_d1.diff` 3b9a78fb2245a2728434497634a262a4d734849300070165222f99b453b26380; note with R1 file:line trace `tree_d1_BUILD_NOTE.md`; patch script `d1/patch_d1.py` 44e20e907e0b...b61.
* `next_arms/axc1d_chain.py` f0152ec24a005d362280497ccc8485dcee49ebeb63babc0bfa168f70a90ee694 (dev = pod `/workspace/v8proof/pod/axc1d_chain.py`); `next_arms/watch_axc1d.sh` ebfea25ddc75bdc459bb4e0147bdd53618a62d7b323d771de0d8ceeef588f345 (dev only); `pod/p2prime_real.py` 2c232c45c3a7...6cb6 (dev only, pod copy deleted).
* Tests: `tests_d1/test_axc1d.py` d1014506dee0...03b0c, `tests_d1/test_add177_on_d1.py` be616c2c5b48...d1c7b, `tests_d1/mut_run_d1.py` d2f4f1ac8a08...9b52.
* Pod: `/workspace/v8proof/tree_d1`, `/workspace/v8proof/pod/axc1d_chain.py`, run folder `/workspace/v8proof/run_axc1d`.

## Tests (CPU, synthetic, run whole)
`test_axc1d.py` 16 passed (226 s, `work_d1/pytest_axc1d.log`); ADD177 section 4 re-run on this tree (`test_add177_on_d1.py`) 15 passed (162 s, `work_d1/pytest_add177_on_d1.log`). Evidence `work_d1/EVIDENCE_AXC1D_TESTS.json`, `work_d1/EVIDENCE_ADD177_SEC4_ON_D1.json`.

## D1 / D2 / D3
* D1 (a) equal counts per depth: exactly 0.0 (integer reduction test, a model-level equal-count batch, and in every selfcheck); unequal counts read non-zero. (b) reach (1,1,1): balanced minus flat exactly 0.0 (synthetic, pod s0 and s1). (c) W = 0 and the all-masked batch: head and predictor gradient differences exactly 0.0 with the balanced reduction on.
* D2 on the real pod probe batch: term balanced minus flat s0 -6.69e-4, s1 -4.76e-3 (non-zero); the depth-10 share of the level-1 head gradient flat to balanced 0.0577 -> 0.0959 (s0), 0.0556 -> 0.0969 (s1); per-depth weights of the BUILT term flat 0.064 (depth 1) to 0.032 (depth 10), balanced 0.050 at every depth.
* D3 each RED (rc 1, no SELFCHECK PASS): m1 reduction back to flat -> D2 "balanced term equals the flat term exactly"; m2 make_config applies 0 -> "declared 1 but built 0" and reduction ['flat']; m3 detach on the balanced term -> predictor gradient exactly [0.0, 0.0, 0.0].

## Pod selfchecks (CPU, nice 10, 1 worker), both PASS: `pod_selfcheck_axc1d/selfcheck_AXC1D_s{0,1}_PASS.json`
Weight 22.0100 (declared 22.01); ctx readback aux [[1],[1],[1]], level loss [[3],[3],[3]]; depth reduction [['bal'],['bal'],['bal']]; R2 predictor gradient s0 [12424, 10128, 2838], s1 [11492, 6318, 2197] (all > 0); c1 0.0, c2 first step [0,0,0] and later steps > 0; all controls exactly 0.0; i2 true. Step-0 share beside: 0.9998 (s0), 1.0656 (s1). Selfcheck of AXC1_s0's argv with the flag absent on tree_d1 (`P1PRIME.json`): levers, declared-vs-built, live and wm_aux_probe equal to AXC1_s0's; one difference, the argv hash. Render: only `--out` (position 7) and the appended `--wm-aux-depth-bal 1` (72, 73) differ from AXC1's argv; argv sha256 s0 2d517e39cc1a8b89, s1 04b379e67678ba7d (`AXC1D_RENDER.json`).

## p1'' real data: PASS (`pod_selfcheck_axc1d/P2PRIME_REALDATA.json`)
AXC1_s0 argv (`--wm-aux-ctx 1`), 20 CPU steps, depth flag absent: tree_c1 against tree_d1 282 of 282 model tensors bit-identical, same keys, 774 optimizer-state tensors bit-identical. Regression (tree_d1, lr 1.1e-4): 258 tensors and 516 optimizer-state tensors differ. Synthetic form also done (flag absent and `--wm-aux-depth-bal 0`: bit-identical; flag 1: 252 of 282 differ). Pod scratch deleted by literal path (logged in `DELETIONS.log`).

## Stops in the chain (card section 6)
Realised GPU time above 3,880 GPU-s (checked before and after each run) -> STOP.txt; after AXC1D_s0 a `gpu_s` above 1,940 -> no s1, report. Kept: flock `/workspace/locks/gpu.lock`, PRIORITY_refcv9 yield, SHARING.md posts, resume from `ckpt_last.pt`, `GPU_USED_S.json`, `AXC1D_CHAIN.DONE`. The AXC1 pace stop (0.60 s/step) is not in this chain (the card names the two stops above).

## GPU launch (detached; the selfcheck steps are done and bound by PASS)
`bash F:/TanitAD-scratch/v8proof/pod/pssh.sh "cd /workspace/v8proof && nohup setsid ./venv/bin/python -P pod/axc1d_chain.py > run_axc1d_stdout.log 2>&1 < /dev/null & echo started" < /dev/null` (wrap in `timeout 25`: the ssh call can keep its channel open after "started").
Watcher: `bash F:/TanitAD-scratch/v8proof/next_arms/watch_axc1d.sh` (background; one EVENT line on DONE, STOP or DEAD; exact script-name match on a python command line). The coordinator posts the launch in SHARING.md as before.

## Not done / notes
GPU pace not measured; the chain's GPU path, both stops and SHARING.md posts are untested by design; the watcher was not run (built from the tested watch_axc1.sh by renaming). `D1 (a)` at model level reads 0.0 on one constructed batch; on float data in general the two reductions agree only to rounding, so the exact-0.0 form is the integer construction. Two small helper scripts (`waitpod.sh`, `waitp2.sh`) were written into the session scratchpad and left there (nothing deleted in it). Deletions: logged in `DELETIONS.log`.
