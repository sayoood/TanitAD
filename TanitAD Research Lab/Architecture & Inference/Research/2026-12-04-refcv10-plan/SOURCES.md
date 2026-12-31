# SOURCES for REFCV10_PLAN.md

* **Mirror and tip.** All repo paths were read from the git mirror `C:/Users/Admin/tanitad-push`, ref `refs/heads/agent/arch-inf-20260803`, tip `3c310d198752e02429b091e7301d814ddc1006fd` (2026-12-04 18:54 +0100). Commands: `git show <ref>:<path>` and `git ls-tree`.
* **Re-verified.** "Re-verified" means the raw JSON was parsed in this session.
* **Not touched.** No Thor, pod or box-2 file was read. No GPU was used.

## Operating standard and rules
- `Project Steering/AGENT_OPERATING_STANDARD.md`
- `E:/Projects/TanitAD/CLAUDE.md` and `C:/Users/Admin/.claude/CLAUDE.md` (session context)
- auto-memory index `C:/Users/Admin/.claude/projects/E--Projects-TanitAD/memory/MEMORY.md` (session context: PI rulings on horizon bands, strategic unpaused 11-16, no additional pods 11-22, shared A5000 pod 12-03, yaw rate not steer)

## The gap analysis (starting point)
- `TanitAD Research Lab/Architecture & Inference/Research/2026-12-02-refc-vs-diffusiondrive-gap/GAP_ANALYSIS.md`
- `…/2026-12-02-refc-vs-diffusiondrive-gap/REFC_LINE_RECIPE.md`
- `…/2026-12-02-refc-vs-diffusiondrive-gap/WORKS_RECIPE.md`

## A1 (NT-DECIDE) and its reads
- `TanitAD Research Lab/Architecture & Inference/Research/2026-10-21-nt-decide/PREREG_NT_DECIDE.md`
- `…/2026-10-21-nt-decide/DESIGN_AND_COSTING.md` (camera stitch, LTF citation)
- `…/2026-10-21-nt-decide/PREREG_NT_DECIDE_AMENDMENT2.md` (A1X-C)
- `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-02-nt-a1-navtest-read/results/x2_pod/verdict/X2_VERDICT.json` — **re-verified** (P, A0, paired deltas, selection means, D, D_M, sub-scores, cells, floors)
- `…/results/x3_pod/verdict/X3_VERDICT.json` — **re-verified** (gate values, knocked PDMS, costs)
- `…/results/fanhead_pod/verdict/FANHEAD_VERDICT.json` — **re-verified** (own, oracle, H, per-sub-score gap, Spearman)
- `…/results/gatek_pod/verdict/GATEK_VERDICT.json`, `…/results/l7ns0/verdict/L7NS0_VERDICT.json`, `…/results/l7ns1/verdict/L7NS1_VERDICT.json`, `…/results/l7ns2/devbox/L7NS2_VERDICT.json`, `…/results/l7ns3/L7NS3_VERDICT.json` (read through their register rows, not parsed)
- `…/l7ns4/PREREG_L7NS4_TRAINHEAD.md` (draft, unsealed), `…/l7ns4/MM_DECISIONS_2026-12-04.md`, `…/l7ns4/build/HANDOFF.md`
- `…/a1ext/A1EXT_PREP.md`
- `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-03-a1x-build/RUNBOOK.md`
- `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-nt-a1-zerograd/README.md`, `…/zg_allow_nt.json` (map supervision off on A1)
- `stack/ops/runs.d/nt-a1-s0.argv.json` (A1 flags: `--steps 12478 --batch 16 --bev-coupling --bev-source map_hires_pool --map-min-coverage 0.0 --no-strategic --grad-share-at 1000,6250,12450`)

## Register and registry
- `Project Steering/GOALS_AND_CLAIMS.md`. Rows read:
  - D-REFC-DDGAP-1, D-X2X3-FREEZE;
  - H-NT-DECIDE-1 (X2, X3) READs, E-NS-HEAD, L7-NS-0/1/2/3, E-GATE-K;
  - R8-ORACLE REGISTERED RESULT;
  - H-R9-E2, H-R9-E2-K2DC02, H-R9-E2-K2DC02S1, H-R9-E2-ACCEPT, H-R9-D1-K2DC02, H-R9-*-LEVER-1;
  - H-REFE-LEVEL2-1, H-REFE-LEVEL3-1, H-REFE-DATASCALE-1.
- `Project Steering/MODEL_REGISTRY.md`. Sections read:
  - §14.3 P6, §14.4 P7, §14.5 F/C, §14.6 C1/C0/C1r/SCORER-FT;
  - §15.4 refcv7 (sub-scores verified);
  - §16.4 refcv8 navtest, §16.8 WiSE;
  - §18 nt-a1-s0.
- `Project Steering/ROADMAP.md`: read. It is stale (July 2026, Phase-0 single-camera framing), so it is not used for any number.

## refcv9
- `TanitAD Research Lab/Architecture & Inference/Research/2026-10-27-perception-redesign/REFCV9_DESIGN.md` (§5.2 bars, §5.4 next steps)
- `…/2026-10-27-perception-redesign/e3/e3read/HANDOFF_E3READ.md` (E3 read cost, ~8.6 h ESTIMATED)
- `…/e2/read_K2M1N20/read/E2_VERDICT.md`, `…/e2/read_K2DC02/`, `…/e2/read_K2DC02s1/`, `…/e3/d1read/result/read/D1_VERDICT.json` (via register rows)

## REFe
- `TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/` (directory listing; `TRAINING_TIME.md` P6 cost note)
- `…/2026-09-20-refe-plan/raw/2026-11-09-p6-navtest-read/P6_RESULT.md` (cited via registry §14.3)
- `…/2026-09-20-refe-plan/raw/2026-11-20-p5c-read/read.json`, `VERDICT.txt` (cited via registry §14.6)

## DiffusionDrive analysis
- `TanitAD Research Lab/Architecture & Inference/Research/2026-09-05-diffusiondrive-v2-analysis/RESULT.md` (§0, §1.1–1.2)

## refcv7 / refcv8 artifacts (cited via the registry)
- `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/raw/milestones/step50400/thor_scores/navtest/summary_navtest_vmaxoff_legal.THOR.json`
- `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-21-refcv8-navtest-read/result/`
- `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-21-refcv8-wiseft/result/stage2_navtest/`

## Papers (banked in `TanitAD Research Lab/Library/`, keys from `library.json`; sha256 prefixes)

| key | title | sha256 | how used |
|---|---|---|---|
| `2411.15139` | DiffusionDrive | 6ad4f8a3 | Tab. 1 / 3 values via WORKS_RECIPE / GAP_ANALYSIS (read from the PDF there) |
| `2512.07745` | DiffusionDriveV2 | 076ce47e | Tab. 1 / 9 values via WORKS_RECIPE and DDv2 RESULT.md |
| `2406.06978` | Hydra-MDP | 8927b0ff | multi-target vs single-target, via the L7-NS-4 card (checked against the PDF there 12-04) |
| `2506.06659` | DriveSuprim | 33cf828e | via the L7-NS-4 card |
| `2506.06664` | GTRS | 8ecd35af | via the L7-NS-4 card |
| `2503.05689` | GoalFlow | 4206cc1b | named as the goal-conditioned generation precedent; numbers not quoted |
| `2205.15997` | TransFuser | 132d462b | BEV semantic auxiliary (named) |
| `2406.15349` | NAVSIM | d3bc66d3 | LTF 83.8 primary; not re-read (INHERITED) |
| `2508.10104` | DINOv3 | c68dc50b | model list not re-read |
| `2609.06055` | DriveZero | 82a00048 | REFe's paper; 94.55 INHERITED via the registry |
| `2601.05083` | Driving on Registers | 571ddbe7 | REFe register tokens (named) |
| `2203.05625` | PETR | ba1c6a94 | REFe camera rig (named) |

No new paper was banked: every paper cited is already in the Library.

## Not found / not read
- Any learned grad-share record of A1 (the records may be on Thor; not probed).
- The NAVSIM v2 EPDMS rule-term list primary.
- The source of CLAUDE.md's "goal point +4.7 PDMS".
