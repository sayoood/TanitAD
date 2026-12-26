# HANDOFF P9-EXIT (2026-12-06), state: label build done, B3 MISS, wiring NOT started

Done: sealed prereg (sha256 65d64e77...b5b181), builder, counts, 8 tests + 4 mutation arms (all RED as required), P9_BUILD.md.
Patch stores: `F:/p9exit_work/out/exit_nav_patch_{train4572,eval139}.npz` (+ .md5). Counts: `exit_label_counts.json`.
Result: train EXIT_R agree 1,599/5,072 (31.5 %, expected 50-90), EXIT_L 367/796 (46 %, ok); eval139 only 39 rows / 2 clips. B3 MISS, rest green.

Next step (MM): get the PI's ruling on prereg section 9 (Q1 constants, Q2 pre-roll on the approach, Q3 eval power, Q4 disagree rows).
Cheapest next lever on the MISS (Rule Zero): path-FIRST exit detection (ego path leaves by >= 15 deg at 50 m while CoT is anywhere in a window, or CoT-exit
within the clip), then feed the command on the approach. It needs its own prereg; do not retune R-EXIT-1.

Trainer hops the later wiring needs (named, NOT built; other agent owns refc_v3_train.py / launch_gate.py / refcv7_loader.py):
1. Nav vocab size 3 -> 5: `refc_v3_train.py` `R8_V9_NAV_TO_NAV_CMD` (~l.5080) and `refb.NAV_COMMANDS` / `NAV_TOKEN_TO_LEGACY` (~l.319-324, `assert_nav_token_alignment` l.2676); model `nav_emb = nn.Embedding(cfg.n_commands, d_cmd)` (fourbrain.py:58) and v6 `self.nav`; checkpoint shape changes, so G-CKPT and parity pins.
2. Embedding init for rows 3,4 (EXIT_L/R): not zero (zero-grad class), e.g. copy TURN_L/TURN_R row + small noise, or fresh init; decide in the prereg of the arm, and the arm needs a replicate.
3. Patch consumption: loader reads `nav_exit_token` (never `_ttime`: banned input) aligned by row index; check `base_npz_md5`, `row_k_sha256`, `clip_n_rows_sha256` in the patch. `nav_exit_loss_w` multiplies the nav-head loss only. Nav args for EXIT rows (`v9_labels.NAV_INPUT_FIELDS`) are an open design point.
4. Launch gate: G-DVB entry for the new nav vocab size and the patch md5; G-LIVE must show the nav loss term finite and a NON-ZERO gradient on embedding rows 3,4 (with a control that reads exactly 0) on exit rows; G-EVAL twin; a deliberate-regression arm (patch ignored).
5. Eval-loader twin: eval139 exit rows (39 rows / 2 clips) are far too few; needs Q3 answered before any claim. T1 primary; nav-ablated control for tactical.

Deleted scratch (mine, literal paths): F:/p9exit_work/tmp (pytest basetemp, mutation tmp), F:/p9exit_work/{insp,diag,mut,seal}.py, F:/p9exit_work/bv9.py (builder copy).
Kept: F:/p9exit_work/tree (partial export, ~35 MB) and out/ (patch stores). F: had 4.9 GB free at the end (below the 6 GB headroom already at start, 5.3 GB); I wrote < 10 MB.
