# L7-NS-4 Stage B build package (2026-12-05). NOT SEALED, NOT RUN. Nothing staged in git.
Start with `STAGEB_BUILD_PLAN.md` (module list, cache, estimates, placement, choices) and `TESTS.md`.
`code/`: `l7ns4b_scoredec.py` (score_dec), `l7ns4b_cache.py` (cache + capture hook), `l7ns4b_train.py` (5-arm shared-pass trainer, cv5m), `l7ns4b_gate.py` (profiles l7ns4-b-s0red / -b-s1, checks, mint/verify), `l7ns4b_read.py` (sec. 9.2), `build_argv_b.py`; the other files are Stage A's, unedited (kit copies; `l7ns4_head.py` byte-identical).
`tests/`: the Stage B tests + Stage A's. Run with `L7NS4B_STACK=<stack>:<stack/tests>`, `L7NS4_LAUNCH_GATE_DIR=<export of the commit's stack/scripts>`.
Order of use: Stage B amendment (module list + cache index) -> cache pass (dev box for the 5,000 existing tokens) -> 600-log labels -> `build_argv_b.py` -> `l7ns4b_gate.py run` -> `exec`.

v2 (2026-12-05): `code/l7ns4b_read.py` now has `main` and `make-control`; `POD_PLACEMENT.md` (measured placement on the shared pod); `AMENDMENT_STAGEB_DRAFT.md` (for the MM to seal). Stage B files other than `l7ns4b_read.py` and `tests/test_read_v2.py` are byte-identical to `package/`.
