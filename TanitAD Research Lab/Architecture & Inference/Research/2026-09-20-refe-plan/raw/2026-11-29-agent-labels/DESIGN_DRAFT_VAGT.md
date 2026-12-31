# VAGT-TRK design DRAFT: a vision-only agent checker for NC + TTC (MM 2026-11-29; NOT frozen, NOT a pre-registration)

## Why (MEASURED, T1 navtest, oracle, `PK/raw/2026-11-29-selector-lab/SELECTOR_LAB_ADDENDUM_TTC.md`, D-TTC-CEILING-1)
- C1's pick fails TTC on 4.67 % of tokens (NC 1.16 %, DAC 1.78 %).
- Oracle TTC veto: +2.45 with agg32 ranking, +3.63 ranked by p_dac*p_ep. NC&TTC is about equal to TTC alone.
- DAC&TTC (with VDAC-TRK for DAC): up to +5.53.
- So the largest open lever is a checker that perceives agents and forecasts them. C1 outputs no agents (`refe/model.py`).

## Decision gate F (descriptive; read from `E:/Projects/TanitAD-artifacts/ttcveto/TTC_FEASIBILITY.json` when ANALYSE_DONE exists)
Inputs:
- the variant-a cell (agents at t0 perfect, constant-velocity forecast);
- the variant-d cell (t0 agents, true future);
- for checker nc_ttc, rankings agg32 and pdac*p_ep;
- controls 1-4 must PASS, or the gate is void.
Committed before the read:
1. **a CI-lo > 0 and a point >= +0.8:** build the head with box + velocity outputs and the CV forecast first (B-stage below). Future offsets are an add-on.
2. **a weak but d >= +0.8 with CI-lo > 0:** forecasting carries the lever. The head must predict the 8-step future (offsets); CV alone is not built.
3. **d < +0.8, or d's CI-lo <= 0:** t0-visible agents do not explain C1's TTC failures. Do NOT build. Read the decomposition (agents appearing later, the lane/intersection branch, ego-only causes) and pick the next lever from it.
(+0.8 = one third of the oracle +2.45. Perception misses shrink any realisable number further: misses cost far more than false alarms, PART_B.)

## B-stage (only after gate F says build)
- **Labels:** `E:/Projects/TanitAD-artifacts/agentlab/label_store/` (252 DB logs, 23,628 tokens, built from the local nuPlan DBs, no download).
  - Controls C-PKL (vs OpenScene pickles) and C-OBS (vs the navtest metric-cache observation the scorer uses), lag-1 regression arm.
  - Train: 239 non-HC40 logs.
  - Calibrate: HC40. Its 40 pickles carry gt_boxes, and C-PKL shows they equal the DB.
- **Head:**
  - a second aux head in the VDAC-TRK framework (`refe/vdt_train.py`, frozen C1 trunk, visual tap, the same EpochStream / frame index / launch-gate profile pattern);
  - 64 agent queries; 2 x CrossBlock(256, 8) over `visual_ctx` (as `refe/aux_drivable_head.py`) plus query self-attention;
  - per query: existence logit, class {vehicle, pedestrian, bicycle, static}, box (x, y, sin, cos, l, w), velocity (vx, vy), and for outcome 2, 8 x (dx, dy, dyaw) at 0.5 s;
  - loss: Hungarian matching (class + L1 box cost), BCE existence, L1 box / velocity / future masked by validity;
  - **inputs: C1 visual tokens only** (vision-only; no ego, goal, command, map, or situation-classifier output).
- **Checker:** predicted agents with existence > tau replace the observation. NAVSIM's own NC and TTC code runs on them (`ttcveto/ttc_dump.py` mk_obs path). tau is set on HC40 for a pre-registered miss rate; misses are the costly error.
- **Selector:** veto, then ONE pre-registered ranking (agg32 or pdac*p_ep, chosen from gate F before any navtest read of the head).
- **Read:** T1 navtest tracked harness, paired log-cluster bootstrap vs C1. Four metric families, as in the VDAC-TRK card. A replicate seed is required for a lever claim (H-ESTIM-SEED-1).
- **Gates before GPU:** launch_gate profile (G-HYG / G-DVB / G-LIVE with non-zero head gradient and zero-trunk control / G-EVAL / G-CKPT / G-SUITE), plus a zerograd post-train gate.
- **Compute:** a new GPU run, so it **needs a PI go**. It queues behind ENS and VDAC-TRK s0/s1 on the dev box. Frames come from the POOL50 stream (finishes ~00:00Z 11-30 per HANDOFF_CHAIN).

## Open questions for the card
- Joint DAC + agent checker: VDAC-TRK's mask, then the agent check, then the ranking. The combined read must be pre-registered once, not tuned on navtest.
- BEV range: agents behind and beside matter for ACTIVE_LATERAL at-fault cases. Use x in [-32, 72), y in [-32, 32).
- Camera coverage: C1 uses 4 cameras (vdt_train `--backbone vitl16` on 4 cameras). Rear agents may be weakly observed; measure recall by bearing on HC40.
