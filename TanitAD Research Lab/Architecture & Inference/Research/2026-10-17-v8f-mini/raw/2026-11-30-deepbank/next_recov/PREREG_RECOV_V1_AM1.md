# AMENDMENT 1 to PREREG_RECOV_V1.md (execution only; MM, 2026-12-03 ~19:50Z)

Card: `next_recov/PREREG_RECOV_V1.md`, sha256 411d792f6054025e9fa170bd37b54f4610b43f7d9596f1b55105c6fd0e3a1f63, landed in 13c42c1e.
Written before any recov_v1 label cache, mint, training or read. No arm, control, cell, bar, name or estimator changes.

1. **PI go**, first-hand in chat, 2026-12-03 ~19:40Z: "Go". It covers what the card asks for: the recov_v1 label caches for
   banks s0 and s1 (CPU), the gate pins, G-SUITE on tree_recov, the mint, T7_s0 and T7_s1 for 3,000 steps on the dev box
   (about 2 x 0.45 GPU-h), four CPU rollouts and the read of T7 - T6. Not covered: the list in the card's section
   "Not covered by the go this card asks for".
2. **Flag value.** The kind the build defines is `recov_v1` (`RECOV_REASONS`, `LABELLED_KINDS`, `DAGGER_LABELS` in
   `recov_kit/tree_files/stack/tanitad/data/v8f_recovery.py`, sha256 af0add3f...). Where the card's sections "Arm",
   "Build check" and "Compute" write `recovery_v1`, they mean this same kind; the argv carries
   `--dagger-label recov_v1`. The card's Status and Build sections already use `recov_v1`.
3. **Cache build.** The label caches are written by the trainer's own load path (`load_dagger_bank`:
   labeller + `write_label_cache`) of tree_recov, run on CPU outside the GPU lock, with T7_sK's argv. The cache sha256s go
   into the run records and the launch tokens, as the card says.
