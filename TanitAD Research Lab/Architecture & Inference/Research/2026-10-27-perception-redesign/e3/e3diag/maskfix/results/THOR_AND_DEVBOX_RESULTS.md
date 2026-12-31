MAP-5 adapter patch on Thor CPU (2026-12-05T05:22Z, MM 4a3d05): a clean git export of 21d0c5fe (stack + taniteval) plus the two patched files (map_planes.py, test_map_planes.py); venv /home/nvidia/venvs/tanitad-train, pytest side folder /home/nvidia/refcv8_audit/pyt, CUDA hidden, OMP 2, nice 19.
4 files (test_map_planes, test_r9_e1_eval_mapprim, test_r9_map_near20, test_text_encoding_is_explicit): 1 failed, 34 passed, 4 skipped.
test_map_planes.py -rA: 9 PASSED, including all 4 map5 tests. 1 FAILED = test_refcv8_scores_identically_through_the_nearfield_reader, the already-pinned Thor ENV id (no scipy; in launch_gate_thor_env_failures_x4c.json and _mapft.json).
=> landing the patch adds NO Thor failure outside the pin.
Dev box (tests.log): patched 49 passed / 4 skipped; unpatched (the old test file) 45 passed / 4 skipped; mutated (both mask statements deleted) -k map5: test_map5_unobs_logits_cannot_reach_psw_pedge_code goes RED (rc 1).
