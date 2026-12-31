# Episode-selection rule (written BEFORE any render; 2026-12-04)
Source: the scored E3 read's per-window dump `E3_R9_pf/dump_s0/ep###.npz` (Thor, inference seed 0, T1 open-loop on logged eval139 frames).
Per-episode score A(e) = mean over the episode's windows and the 4 slots (0.5/1/1.5/2 s) of the L2 distance between `os` (selected plan) and `g` (GT) = ADE_0_2s of that episode.
Pool = all 139 episodes (short clip indices 0..138). Picks, in this order, each skipping an already-picked episode (take the next in the stated order):
 1. LOW x2   : the 2 episodes with the lowest A.
 2. MEDIAN x2: the 2 episodes whose A is nearest to median(A) (ties: lower index).
 3. HIGH x2  : the 2 episodes with the highest A.
 4. TURN x1  : the episode with the largest max_w |lateral y at 6 s| of `gt_future_ext[:, 59, 1]` (ego frame at t0, GT) .
 5. STOP x1  : the episode with the largest max_w (v0 - GT speed at 6 s) = `v0 - gt_future_ext[:, 59, 3]` (GT deceleration: lead/stop/slow-down scene).
No change after seeing renders. If an episode cannot be rendered (missing GT frames etc.) it is replaced by the next in the same order and the swap is logged.
