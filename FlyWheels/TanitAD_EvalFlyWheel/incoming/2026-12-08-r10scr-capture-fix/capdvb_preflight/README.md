# Capture-point G-DVB preflight — real-model controls and placement fix (MM 2026-12-08)

**What it is.** `stack/scripts/capture_dvb_preflight.py` runs the launch gate's own model job (`launch_gate.job_model(ctx, ["G-DVB"])`) on the model as the
gate captures it (`trainer_capture` stops `train()` at the first data-source call), CPU only, no data, no GPU. It exists because the R10-SCR gate at
b2f076ce refused on G-DVB only after a ~2 h Thor bind (`../REPORT.md`, GOALS D-R10SCR-CAPTURE-1).

## Real-model controls (MEASURED, dev box CPU, 2026-12-08)
Thor's five model-build inputs (`--anchors`, `--agent-rig-extrinsics`, `--nav-compliance-tau-file`, `--map-hires-class-weights`, `--join-defect-masks`)
were copied to the dev box and mapped with `--path-map /home/nvidia=<local copy>`. Trees are `git archive` exports of the commits named.

| arm | tree | argv | verdict | file |
|---|---|---|---|---|
| R10-SCR, fixed | c030884d (contains 1fd86c8c + 3ef9b2a9) | Thor's filled argv for 3ef9b2a9 (sha256 ed84465f3ec23dfc…) | **PASS** | `capdvb_scr_xtip.json` |
| R10-SCR, **refused control** | b2f076ce | same | **FAIL**, `declared_vs_built: 5 mismatch(es)` led by `--online-pdm-scorer: declared True but BUILT False` — the Thor gate's same 5 rows | `capdvb_scr_xb2f.json` |
| R10-WPS, Amendment 2 | c030884d + the R10-WPS gate change (`C:/Users/Admin/r10wps_gate/out`) | `stack/ops/runs.d/nt-r10wps-s0.argv.json` (Amendment 2) | **PASS**, build 22.3 s, 100,699,570 params | `capdvb_wps.json` |

⇒ The refusal that cost ~2 h of Thor GPU at b2f076ce is reproduced in about a minute on the dev box. That is the preflight's must-FAIL control; the
must-PASS control is the fixed tree.

## Two defects fixed before landing
1. **Placement** (`REPORT_A_kit_placement.md`): the three kits ran the preflight BEFORE `gpu_take`, in the real AND the `--dry-run` bind — a Python model
   build on a Thor that may be training (unified memory; the rule is no Python/RAM job on a training Thor), and against the kit's own promise that a dry
   run "touches nothing". It now runs after the first `gpu_take`; a dry bind prints the command instead. A mutant that puts the call back before the lock goes RED.
2. **Off-Thor use**: `--path-map FROM=TO` (as `launch_gate.py run --path-map`), so the check can run on the dev box while Thor trains; and the script now
   removes its own `capdvb_*` temp dir (21 empty leaked dirs were found and removed).

## What it does NOT cover — G-EVAL (`REPORT_B_geval_design.md`)
G-EVAL cannot be judged faithfully at bind time: `eval_identity` needs the smoke's `config.json` (first written after the data build), data-derived
`tac_goal_stats` / `agent_join_stats`, and a real eval batch. Next lever: a data-free static half of `eval_identity` (a `launch_gate.py` change).
A source check instead (c030884d): the trainer and `refcv7_loader` set the same 12 literal `_w_*` attributes; R10-WPS / R10-BEV weights come from the
same `_r10w.attach` / `_r10b.attach` in both (loader :444-445, trainer :10394-10395); `_w_traj` is set only by `_r10d.sync_weights` (trainer :11574,
after the capture point) — so R10-WPS cannot hit the `_w_r10` refusal class that stopped 1fd86c8c.
