# P4 AUDIT (read-only) -- who reads the box3d slots, what reaches the trunk, how the share is read

Tree: tip `4f976170952ee29dd6ecfcea1e578c4153816c26`, `stack/` export only. Evidence class per line: **MEASURED(src)** = read from the source at that file:line; **INHERITED** = a banked document, not re-run. Paths are under `stack/`.

## (a) Does any planner input read the 3D-box slots?

**At the A1X-C / R10-BEV argv: NO. The slots are trained and never read. The wire to read them exists but is OFF by default and absent from every refcv10 argv.**

| hop | file:line | fact |
|---|---|---|
| produced | `tanitad/models/refcv6_perception_branch.py:701-725` | `PerceptionBranch.forward`: `out["box_slots"] = self.box_dec(mem)` (or the anchored / learned-ref / heat variants) when `box_dec` is built (`--w-box3d > 0`, branch built at `scripts/refc_v3_train.py:10340`). |
| consumed by the LOSS | `scripts/refc_v3_train.py:6936` and `:7506` (`_w_b3d`), rows at `:7114` / `:7684` (`_bbf.box3d_row`) | the only consumer on a default arm. |
| consumed by a PLANNER input | `tanitad/refs/refc.py:5162-5169` | `if getattr(self, "box_tok_r9", None) is not None:` the top-32 slots become tokens appended to the agent-token set. `box_tok_r9` is built only by `tanitad/train/plan_wires_flag.py:94-108` (`attach`, `--r9-plan-box-tokens`, `BOX_FLAG` at `:19`). Same wire reaches the tactical decoder through `box_gate` (`tanitad/refs/refcv6_tactical.py:388,411,632`) and the planner layers (`tanitad/refs/refc.py:1603,1619`), all zero-init. |
| eval twin | `tanitad/eval/refcv7_loader.py:722` | replays the wire from the run's argv (so eval reads the slots iff train did). |
| other readers | `tanitad/eval/camblind_r9.py:585` (a tap), `tanitad/models/slot_query_select.py:216` (reads `box_dec.n_queries`) | diagnostics / decoder-internal, not planner inputs. |
| the argv | `ops/runs.d/nt-a1x-cont-s0.argv.json`, `nt-r10bev-s0.argv.json`, `nt-r10scr-s0.argv.json` | `--w-box3d 1.0`, `--w-agent 1.0`, `--agents head`; **`grep -c r9-plan-box-tokens` = 0 in all three** (control: it is present in `ops/runs.d/r9e2_K2*.argv.json`). |

Consequence: on A1X-C the box3d term pays 1.0 x its loss into the trunk, and the planner reads **the agent head's slots** (`refc.py:5155-5160`), never `box_slots`. Even if the wire is switched on, its gate is zero-init, so the planner-side gradient into the box path is 0 until the gate moves (the gate parameter itself gets a gradient).

## (b) Loss terms that reach the shared trunk today (`core.encoder.*`), and through which tensors

Source of the list: `CONFLICT_PERCEPTION_TERMS` `scripts/refc_v3_train.py:9836-9877`, `grad_share.TERMS` `tanitad/train/grad_share.py:52`, `weights_of` `:246`.

| term | weight attr | tensor path to the trunk |
|---|---|---|
| `traj` (plan) | `TRAJ_WEIGHT` | decoder -> `fmap` / pooled ctx -> encoder. |
| `agent` | `_w_agent` | `agent_head(fmap.flatten(...))` `refc.py:5155-5160` -> `fmap`. |
| `box3d` | `_w_box3d` | `fmap_s16` -> `box_mem` -> `box_dec` (`refcv6_perception_branch.py:701`); also via `bev_feats` when the pool is the BEV source (`:697`). **Read by no planner input** (a). |
| `map_hires` | `_w_map_hires` | stride-8 tap (`stem..layer2`), and under A6 the shared 0.25 m encoder (`refc_v3_train.py:9869-9870` comment). |
| `map` (0.5 m) | `_w_map` | `fmap_s16` -> `BEVLift`; 0 on refcv7+ arms (A6). |
| `tac_v6` | `_w_tac_v6` | tactical decoder's BEV tokens -> pooled BEV -> trunk. |
| `r7_wta`, `r7_scorer` | `_w_r7_*` | scorer path (DrivoR-style gradient into the encoder). |
| `r8` | `r8_enabled` | refcv8 critics / listwise terms, enters at weight 1. |
| `r10_bev_sem` | `_w_r10_bev_sem` | head on the pooled planner BEV: `refcv10_bevsem.py` reads `perception["bev_feats"]` (`:262`) -> pool -> trunk. |
| `bev` | `_w_bev_aux` | WP-D aux. |

## (c) How R10-BEV's controller measures a share

Files: `tanitad/train/bev_dose_ctl.py` (names + hops) on `tanitad/train/map_dose_ctl.py` (maths, unchanged) and `grad_share.py`.

* **Tensor:** the trunk parameter group (`GROUP_PREFIXES["trunk"] = ("core.encoder.",)`), via `groups_for` `bev_dose_ctl.py:~135`; the term tensor is `w * loss_term` from `grad_share.term_tensors(..., (TERM,))`; total = `losses["loss"]` (`read_after_losses`).
* **Statistic:** `grad_share.measure` `grad_share.py:179-243`: `proj = <g_term, g_tot> / |g_tot|^2` (projection share) and `norm = |g_term|`, `norm_total`, float64, `autograd.grad(retain_graph=True)`, `.grad` untouched. Under a bf16 trunk the reading is taken on an fp32 replay (`probe_before_forward`).
* **How often:** every `--r10-bev-share-every` rows (default 250; must divide `--log-every` and be <= `--steps`, `pin_args`).
* **Decision:** `TermDoseController.fire` (`bev_dose_ctl.py:~110`): `recover(na, nt, pr, w)` -> `(a1sq, a1b, B2)`, then `solve` bisects `s(k) = target` on `[lo, hi]` (`map_dose_ctl.py:90-125`); the weight is set to the root; applied after backward (`apply_weight`, trainer `refc_v3_train.py:12240`).
* **At the bounds:** no root inside `[lo, hi]` -> `solve` returns the end whose share is nearest and `clamped = True` (`dcb_clamped` = 1). A non-finite reading, `a1sq <= 0` or `B2 < 0` -> the weight is **held**, silently. **There is no band and no deadband**: it re-solves to a point target at every firing. **A zero share is not an error** (`a1sq == 0` -> hold), which is the gap `ShareDoseController` closes (it raises).

## (d) "Trajectory share ~1.1 %": verify / refute

Source of the number: `Project Steering/GOALS_AND_CLAIMS.md` row D-R10-EP0-1 (INHERITED): "Thor metrics `cd_*` (grad_conflict.py; traj = the trajectory loss only, aux = all live perception + tactical terms ... pre-clip). Pooled trunk median traj share of the gradient norm: A1 1.06 % [0.83, 1.30] (250 rows; squared-norm 0.012 %), A1X-C 1.19 % (8 rows), aux/traj ~93x, cos ~0.02."

* **The field:** `cd_ratio = |g_aux| / |g_traj|` (`tanitad/train/grad_conflict.py:272`, row key `:438`), plus `cd_gn_traj`, `cd_gn_aux`, `cd_cos`, `cd_proj`. `PLAN_SIDE` (`:153`) = the trajectory loss alone; the aux side is the summed live terms of (b) (`refc_v3_train.py:9887-9897`).
* **What 1.1 % is:** **MEASURED arithmetic** `1 / (1 + 93) = 1.064 %` -- it is the **norm ratio** `|g_traj| / (|g_traj| + |g_aux|)`, **not** the projection share. The claim's own "squared-norm 0.012 %" is `1 / 93^2 = 0.0116 %`, consistent.
* **It is not the statistic the dose controller, grad_share or the SHARE-ALARM read.** With `ratio = 93`, `cos = 0.02` (INHERITED): `<g_t, g_aux> = 0.02 x 93 |g_t|^2 = 1.86 |g_t|^2`, `|g|^2 ~ 8,649 |g_t|^2`, so **projection share ~ (1 + 1.86) / 8,654 ~ 0.033 %** (ESTIMATED, medians combined as if joint). That agrees in order with P-GRAD's directly measured **traj 0.02 %** (`grad_share.py:3-6`, MEASURED on refcv7-50,400, weights 1.0; agent 50.1 %, box3d 35.7 %).
* **Verdict:** the 1.1 % is a real, correctly-labelled norm ratio, but quoting it as a "share" against a `[0.05, 0.15]` band is a **category error by a factor of ~30**: on the controller's own statistic the plan loss is ~0.02-0.03 %, i.e. ~2 orders below the band floor, not 1/5 of it. Also: the A1X-C argv names `--grad-share-terms tac_v6,map_hires`, so **no `gs_*_proj_traj`, `gs_*_proj_agent` or `gs_*_proj_box3d` field exists in that run** (traj/agent/box3d fold into `rest`); the 86 % (agent + box3d) is from refcv7's P-GRAD, not A1X-C (INHERITED, scope differs).
* **Not re-run** (no GPU, no checkpoint): the A1X-C projection shares of traj / agent / box3d are UNMEASURED; the first P4 step must read them (design hop 0).
