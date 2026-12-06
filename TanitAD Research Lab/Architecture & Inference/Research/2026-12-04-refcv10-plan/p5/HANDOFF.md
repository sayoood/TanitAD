# HANDOFF — refcv10 P5 part 1 (static-obstacle labels), 2026-12-06

State: audit, counts, remap module + tests DONE. No trainer wiring, no GPU, nothing committed or staged.
Key facts: mapping lives in the nt-decide KIT (`nt_common.py:60`, readers `nt_labels.py:92`, `nt_joins.py:139`), NOT stack/. R10-BEV and R10-WPS already carry statics; agent join/box3d/lead do not. PDM: static hit = NC 0.5 (agents 0), DAC not touched directly (`pdm_scorer.py:340,351`). Navtest: statics ahead in 48 % of tokens, +8.9 pp positive rate (74.65 -> 83.51 %), but GT path within 1 m of a static in only 2 tokens.

Files (dev box, F:/p5static/): P5_AUDIT.md, P5_DESIGN.md, HANDOFF.md, p5_class_counts.json, pod/p5_count.py, run_tests.py, tree/stack/tanitad/data/nt_static_remap.py, tree/stack/tests/test_nt_static_remap.py, out/*.json (raw copies).
Pod (a5k, /workspace/p5static/): p5_count.py, navtest_counts.json, navtrain50_counts.json, navtest.log, navtrain.log, p5.fin.
Run tests: `PYTHONDONTWRITEBYTECODE=1 C:/Users/Admin/venvs/tanitad/Scripts/python.exe F:/p5static/run_tests.py` (9 passed).

Exact next step: a lander session copies the 2 stack files + 3 docs + counts into the repo (stack/tanitad/data, stack/tests, the P5 package dir) under the coordinated lander; then the PI decides the slot-vocabulary question (P5_DESIGN.md table row 3) and whether `generic_object` counts as an obstacle. Then part 2 hops in P5_DESIGN.md.
Open: navtrain sample is 50 of 785 complete logs (copy still arriving); rerun `p5_count.py navtrain ... 50`-style on the full set if needed (about 1 s per log on the pod).

Scratch (deletes were denied; delete when done): F:/p5static/bt (pytest basetemp), F:/p5static/out, F:/p5static/src (3 kit files read from git), pod /workspace/p5static/*.log + p5.fin. F: had 3.75 GB free at the start.
