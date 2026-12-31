# PREREG_L2_B Amendment 2 (MM, 2026-12-08, before any L2B training, rollout or statistic)

Base: `PREREG_L2_B.md` (sha256 6244b05c...) + `PREREG_L2_B_AM1.md` (0563778e...). Written after the read port was built and before C1
or any rollout ran. No arm exists yet; no L2B number has been seen. Every item records a read-port decision or a control bar.

## 1. C1 bar (control, changed)
C1 re-rolls T6_s0 aged P30 through `read_tree_l2b` on the tool's `--max-windows 64` selection. That run batches 64 windows where the
banked run batched all of them, and batched CPU kernels may round differently; in a rollout with replanning a last-bit difference can
grow. A bit-for-bit bar could then block every name for float noise while the model is the same (TRAPS: cross-environment bit-identity
bars fail). New bar: all 64 windows are found in the banked dump by (clip_index, ws); `eid` equal exactly; every float array
(`g`, `v0`, `cl`, `ol`, `fl`, `ha0`) equal, or within max |diff| <= 1e-3 (m or m/s). The exactly-equal window count and each array's
max |diff| are reported. A model difference (wrong tree, the head built) moves these by centimetres to metres. The model-level
bit-identity of the off path is shown in-process by R4 (`test_v8f_along_head.py`).

## 2. Read-port decisions accepted (recorded, not changed by data)
a. Blind rollouts run through `offset_replay.py`, so each blind run's own record supplies its own-pose reference (a blind mode also
   changes the wrapper's pre-roll). Still 8 blind runs.
b. `D_B^X` takes the `F_along` term of the along excess from the arm's PRIMARY fresh run (blind runs are aged only, as the prereg says).
c. The sentence "if D_B^band keeps a separated gain (upper CI < -F) the card says the gain survives" is kept as information about
   `D_B^off`: "the gain survives with the band off". It names nothing.
d. P0: both prereg files and this amendment must carry their frozen sha256; a mismatch is BLOCKED.
e. C3 also requires a strict load of each arm's checkpoint into `read_tree_l2b`.
f. C2's selfcheck is searched under `runs/L2B_sK/` (`--runs` overrides).
