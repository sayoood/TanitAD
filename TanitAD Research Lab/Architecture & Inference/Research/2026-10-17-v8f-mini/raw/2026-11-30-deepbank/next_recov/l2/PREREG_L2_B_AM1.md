# PREREG_L2_B Amendment 1 (MM, 2026-12-08, before any L2B training, rollout or statistic)

Base: `PREREG_L2_B.md` sha256 6244b05c... (frozen 11:23:25Z). This amendment changes one blind read and adds one disclosure. Nothing
else changes. Written before any L2B data exists (no arm trained, no rollout, no statistic).

## What was found (MEASURED from source, `deepbank/read/out/t1/I10T6_RR50E1P30_s0/argv.txt`)
T6's banked aged-P30 rollouts, which the primary pairs against, already run the T1 tool with `--limit causal` (the speed band from the
past 20 steps of own speed) and `--nav deadreckon` (the route dead-reckoned from own motion), with `--scene logged`. So at evaluation:
* the band is causal, not the future-derived training band;
* the route is not the ego's future path;
* the open channel is the camera stream (logged frames after t0 carry the human's ego-motion; the tool's own strictness note).

## Changes
1. **Band-blind read:** `--limit off` (band zeroed, `limit_ok` False) in place of `--limit causal`, which is the primary's own mode and
   would read `D_B^band == D_B` by construction. `S_band = 1 - D_B^off / D_B` measures how much of the head's effect needs a band at all.
2. **Camera-frozen read:** unchanged (`--scene frozen` in place of `--scene logged`).
3. **Wording rule for a B-LOWERS (replaces the band clause):** the primary already reads a causal band and a dead-reckoned route, so a
   B-LOWERS is not carried at evaluation by the future-derived band or the future route. The card states that the head was TRAINED with
   the logged (future-derived) band and route as inputs (PI 2026-10-27). If S_band lower CI > 0.5 the card says the gain needs the band
   channel (causal at evaluation). A B-LOWERS is reported as camera-carried only if S_cam lower CI > 0.5, as before.
4. Each blind rollout differs from the arm's primary rollout argv in exactly that one flag value.
