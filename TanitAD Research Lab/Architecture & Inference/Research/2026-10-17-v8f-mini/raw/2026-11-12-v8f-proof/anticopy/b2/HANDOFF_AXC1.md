# HANDOFF AXC1 build (card ADD177, sha256 3af6e663... verified, not edited). No GPU step, no training, nothing committed or pushed.

Files (sha256, dev = pod where shipped): `anticopy/b2/tree_c1` (3,428 files; pod tree 3,427, all equal; manifests `tree_c1_MANIFEST.sha256`, `tree_c1_POD_MANIFEST.sha256`); patched `v8f_mini.py` 64c76f0d18bf...cdb, `v8f_mini_train.py` e9adbb4e9a2f...1997; diff `tree_c1.diff` 813f12404a62...a48; note `tree_c1_BUILD_NOTE.md` (R1 file:line trace); `next_arms/axc1_chain.py` 159ea4600d7f...d1e; `next_arms/watch_axc1.sh` 64dc6480002b...5c5 (dev only); tests `tests_c1/test_axc1.py` + `mut_run_c1.py`.
Pod: `/workspace/v8proof/tree_c1`, `/workspace/v8proof/pod/axc1_chain.py`, folder `/workspace/v8proof/run_axc1`.

Tests: `test_axc1.py` run whole, 15 passed (`work_c1/pytest_axc1.log`). Evidence `work_c1/EVIDENCE_AXC1_TESTS.json`: R2, R3 c1 to c4, R4 m1 to m4 each REFUSED, p1' synthetic (282 tensors bit-identical over 20 steps, tree_b2 against tree_c1 at ctx 0), i1 export.

Pod selfcheck-only (CPU, nice 10, 2 x 1 thread), both PASS, `anticopy/b2/pod_selfcheck_axc1/`: `selfcheck_AXC1_s{0,1}_PASS.json`. Weight 22.0100 (declared 22.01), ctx readback aux [[1],[1],[1]], level loss [[3],[3],[3]], R2 predictor gradient s0 [10930, 8287, 2551], s1 [9837, 4894, 1925], c1 0.0, c2 first step [0,0,0], later steps > 0, all controls exactly 0.0, i2 true. Step-0 share beside: 1.0006 (s0), 1.0706 (s1). p1' real data: `P1PRIME.json`, levers, declared-vs-built, live and wm_aux_probe equal to AXRK4_s0's; one difference, the argv hash.
Render: only `--out` and the appended `--wm-aux-ctx 1` differ (positions 7, 70, 71); argv sha256 s0 0e6b6263f289ca59, s1 1977972104355774.

GPU launch (detached; selfcheck steps are already done and bound by PASS):
`bash F:/TanitAD-scratch/v8proof/pod/pssh.sh "cd /workspace/v8proof && nohup setsid ./venv/bin/python -P pod/axc1_chain.py > run_axc1_stdout.log 2>&1 < /dev/null & echo started"`
Watcher: `bash F:/TanitAD-scratch/v8proof/next_arms/watch_axc1.sh` (run in the background; one EVENT line on DONE, STOP or DEAD; tested: DEAD at count 0, ALIVE 1 on a dummy, no self-match).

Not done: p1' 20 real-data CPU steps (only the real-data selfcheck half and the synthetic 20-step half); GPU pace not measured; the chain's GPU path, stop (2) and SHARING.md posts are untested by design. The coordinator posts the launch in SHARING.md as before.
Deletions: only git-bash temp files, logged in `DELETIONS.log`.

## Addendum: p1' real data, 20 CPU steps (pod, nice 10, 1 thread, CUDA hidden) -- PASS
`pod_selfcheck_axc1/P1PRIME_REALDATA.json`: AXRK4_s0 argv, 20 steps on tree_b2 and tree_c1 (flag absent): 282 of 282 model tensors bit-identical, same keys, 774 optimizer-state tensors bit-identical. Regression (tree_c1, lr 1.1e-4): 258 tensors and 516 optimizer-state tensors differ. Scratch on the pod deleted (logged in DELETIONS.log). Script `pod/p1prime_real.py`.
