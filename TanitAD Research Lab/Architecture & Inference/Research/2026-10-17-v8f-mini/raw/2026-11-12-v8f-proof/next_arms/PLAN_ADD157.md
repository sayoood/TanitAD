# PLAN ADD157 (ACTCONS-RH), state read from files 2026-12-06, preparation agent. No file outside next_arms written; nothing run.

Card `PREREG_V8F_PROOF_ADD157.md` (frozen 11-28), N1. ADD156 named FAIL-A4, so R1 = `--wm-rollout-k 10 7 3` (card section 4, committed). 10 runs, DAgger off in every arm.

## What exists (MEASURED from files)
| item | state | evidence |
|---|---|---|
| Port onto the RH tree | built, CPU-tested: new `act_cons_rh.py`, trainer 72d85ede… from RH's f97f0b43…, 18 tests pass | `actcons_rh/tree_patch/`, `checks/pytest_act_cons_rh.log`, `PINS_ACTCONS_RH.sha256` |
| G-DVB / G-LIVE entries | landed IN THE TRAINER (`FLAG_CHECKS` x4, `bad_act_cons`, selfcheck `act_cons_probe`), g1 to g7 and both mutations go RED in tests (synthetic) | HANDOFF_ADD157.md |
| `launch_gate.py` `v8f_mini` profile (handoff item 2, N1 point 2) | NOT BUILT: no `actcons_rh/launch_gate_v8f_mini/` folder, no landed diff. Not a precondition under N1. ADD156 and ADD174 ran without one (AM1 B2, ADD174 section 10 A1) | folder listing |
| Frozen L2 probes | FITTED 11-28 on 226 train clips, eval-141 disjoint: PROBE_RH_s0 22defd35… (CV R^2 0.364), PROBE_RH_s1 8e24cf55… (0.411), NEG 6b3e63ae… / 7a5cfde8…; lambda 100 is the grid edge (stated limit). Shas not yet written into a build note, which the card requires before the first arm | `actcons_rh/probe/` |
| Suite | patched 1,348 pass / 180 fail, base 1,329 / 181; patch-caused failures 0 | `anticopy/ADD157_SUITE_BASELINE.md` |
| a1 identity | 3 shapes x 100 steps, max abs diff 0.0 | `checks/a1_identity.json` |
| Arms' argv | deltas only (`ARMS_ADD157.md`); no rendered argv existed. Now: `dry_add157/*.argv.json` (10 files) with pod paths, from the pod's CTL_s<b> argv minus the 5 bank tokens and the 2 tree_b2-only flags, `--dagger-p 0`, R1, probe paths and shas | `render_add157.py`, `RENDER_ADD157.json` |
| Real-data selfcheck / smoke / pace | NONE. Only synthetic. Real `act_cons_probe.n_valid`, gradient norms and s/step are unmeasured | handoff item 3 undone |
| Pod tree | none: the pod has `tree_b2` (cdb + the ADD174 aux patch). RH trainer + port is a different file set (RH tree equals cdb except the trainer and `v8f_dagger_bank.py`) | pod listing |

## Remaining steps to a pod launch
| # | step | cost | owner |
|---|---|---|---|
| 1 | Decide the gate route: trainer's own G-DVB / G-LIVE + real selfcheck (as ADD156 / ADD174) or a staged `launch_gate.py` `v8f_mini` profile. PI standing rule 09-26 asks for a launch_gate token; AM1 accepted the trainer route for ADD156 / ADD174 | decision | PI or coordinator |
| 2 | If the profile is wanted: design, regression arms, run the ~72 launch_gate tests (~21 min), stage unlanded; landing needs the MM's OK | about 1 agent-day (Opus design) | build agent, MM |
| 3 | Build `tree_a157` on the pod: copy `tree_b2`, overwrite with RH-tree files (trainer 72d85ede, `act_cons_rh.py`, `v8f_dagger_bank.py`, `v8f_mini_data.py` 2cf0b10e; `v8f_mini.py`, `hjepa.py` from `tree_cdb_pin`), delete `leadspeed.py` and `v8f_wm_aux_export.py`, sha-verify every file against `rhacc10k/tree` + patch | CPU about 20 min, small push (< 1 MB) | agent |
| 4 | Ship the 4 probe files (3 KB each) to `/workspace/v8proof/a157/probe/`, write their shas into the build note; check probe base sha equals the pod RH ckpt sha (351bb5f2… for s0) | minutes | agent |
| 5 | Pod chain `a157_chain.py` (copy of `axrk4_chain.py`: render from `dry_add157`, selfcheck of 10 arms, run, no i1 export since the term adds no parameter), plus the per-arm expectation strings of `ARMS_ADD157.md` | about 0.5 agent-day | agent |
| 6 | Real-data selfcheck on the pod, CPU, 10 arms (3 at a time, about 35 min under load); needs `act_cons_probe.n_valid > 0` and grad norms from handoff | about 35 min CPU | chain |
| 7 | 60-step GPU smoke of C1R1_s0 for pace | about 2 GPU-min | chain |
| 8 | Runs: ESTIMATED 3.5 GPU-h (s/step C0R0 about 0.20, C0R1 0.30, C1 arms +? for two 5-step L2 rollouts, about 400 s start-up each; UNMEASURED). Propose a stop of 5 GPU-h. Shared with ruled's 5.5 GPU-h fourth set | 3.5 GPU-h | pod, PI go |
| 9 | Pull, bank on HF, reads: A3 / A4 on the dev box, families on box 2 (frozen readers; r3, NEG regression read) | dev box CPU about 1 day, box 2 | agent |

## Flags for the PI / coordinator
* Gate route (step 1). The PI said "Yes, add the entries" on 11-28; the build interpreted it as trainer entries and left the `launch_gate.py` profile (N1 point 2) undone.
* Compute: the card's 11-28 compute line (ZeroGPU 2 USD, 40 min a day, box 2) is out of date; the pod is the route since 12-04. A go for about 3.5 GPU-h on the pod is needed.
* The probes are fit on the dev-box encode; the pod's union part differs by about 2.4 % per token (card section 8, stated limit).
* ADD157's controls train with DAgger off, so none of ADD156's checkpoints is a cell of this card (card section 0).
