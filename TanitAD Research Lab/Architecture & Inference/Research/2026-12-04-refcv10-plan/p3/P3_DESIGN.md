# P3 — waypoint-indexed agent access (+ second frame): audit, design, measured cost
Dev box, CPU only, 2026-12-06. Base commit `68e9a8e8fbe4007a63be968146318361ff43bfd3` (mirror `FETCH_HEAD`, branch `agent/arch-inf-20260803`). Evidence classes: M = MEASURED (this package, logs under `logs/`), E = ESTIMATED, U = UNVERIFIED.
Scope of this deliverable: **part 1 (`--wp-index`) built, proven reachable, warm-restart-launchable. Part 2 (second frame) is NOT built — named blocker, sec. 2.**

## 0. Headline
1. `--wp-index` IS reachable from the A1X-C caller (sec. 1) — **but the arm could not have started**: A1X-C resumes A1's `ckpt.pt` with a STRICT `load_state_dict` (`refc_v3_train.py:11475-11476`, EMA set-equality `:12006`), and `--wp-index on` adds 4 bias heads absent from that checkpoint. Finding #1, fixed: `refcv10_wpi_resume.py` + trainer wiring (sec. 1.3).
2. At the warm-restart state the new heads' gradients have analytic values the G-LIVE gate must expect (sec. 1.4).
3. Part 2 is blocked: the cached NAVSIM episodes carry **one image per window** (sec. 2).

## 1. Reachability audit of `--wp-index` from the nt-a1x-cont-s0 argv (+ `--wp-index on`)
### 1.1 Hop trace (file:line at base commit; LF/CRLF line numbers identical)
| hop | where | proven by |
|---|---|---|
| argparse | `scripts/refc_v3_train.py:13378` `--wp-index {off,on}`, `:13394-13430` five knobs | `test_p3_wpi_reach::test_1c` parses the full A1X-C argv + the flag; `check_effective_weights` does not raise; `r9_plan_box_tokens` is False (the one refused combination, `plan_wires_flag.py:40`) |
| namespace -> config | `refc_v3_train.py:1754-1783` builds `WaypointIndexConfig`; refuses `--agents off` and every dead knob when off | `test_1`, `test_1b` |
| model attribute | `refc.py:4491-4493` `RefCModel.__init__` -> `attach_wp_index` (`refc.py:2654-2690`): one `WaypointIndexBias` per decoder layer | `test_1`: smoke 8 tensors / 840 params (H=4); real line: 4 layers x 552 = **2,208** |
| forward, address | `refc.py:5177` `agent_pos = agent_slots["box"][...,:2]` -> `_decode` `:2835` (classifier pass) and `_decode_ctrl` `:2879` (sampler pass, the F1-F6 training route) -> `build_relation` | `test_2`: `_agent_index` returns non-None from BOTH, 4 bias-head calls = 2 passes x 2 layers |
| forward, bias | `CrossAttnLayer.forward` `:1624` -> `_attend_agents` `:1659` -> `_agent_bias` `:1652` -> `attn_mask=` of `cross_agent` `:1693` | `test_2`: `_agent_bias` non-null 4 times |
| loss -> backward | `compute_losses_v3(mode="diffusion")` total | `test_3`: finite loss, gradient on the new tensors (values in 1.4) |
| optimiser | `build_optimizer` `--opt dd` (`:9462-9500`) | `test_4`: all new tensors in the **head** group (full lr, not the 0.5x encoder group) |
| G-DVB | `declared_vs_built._c_wp_index` `:627-645` (flag, mode, detach, radius, hidden, scale) | `test_6b`: real build passes, a mutant that does not attach is named `--wp-index` |

### 1.2 Mutations (the checks must go RED)
* `test_6`: replace `index = self._agent_index(x_est, agent_pos)` and `...(x_path, agent_pos)` by `index = None` -> the head's gradient reads **None** (never reached); each site alone leaves a live but different gradient (both sites are load-bearing).
* `test_6b`: trainer with `_wpx = "off"` -> declared `on`, built nothing, **G-DVB names `--wp-index`**.
* Default OFF bit-unchanged: `test_5` (explicit `off` == flag absent: state dict and every loss bitwise), `test_5b` (shared `core.*` weights bitwise at the shipped init), plus the pre-existing 46 `test_wp_index.py` / agent-gt tests (re-run, green).

### 1.3 Finding #1: the warm restart (fixed)
`ck.exists()` branch of `train()`: strict `model.load_state_dict`, strict `opt.load_state_dict`, strict EMA `load_state_dict`. R10-SCR/BEV/WPS each have a narrow exemption (`refcv10_*_resume.py`); `--wp-index` had none, so **`--wp-index on` + A1's staged `ckpt.pt` raised `Missing key(s)`** (`test_p3_wpi_resume::test_c2` reproduces it on a trainer without the new `elif`). Added `tanitad/refs/refcv10_wpi_resume.py` (same contract: missing keys must be EXACTLY `*.wp_index.*`, no unexpected key, optimiser re-keyed by position, EMA shadow extended from the live init) and wired it at `refc_v3_train.py` (import, the `elif` after R10-WPS's, the one-head-set-per-launch guard, the EMA extension, `config.json["p3_wp_index_warm_restart"]`). Proven through the REAL `train()` (agent labels stubbed at the dataset boundary): off -> `on` warm restart (8 new keys admitted) -> `on` again (STRICT, record None).
**Not exercised dynamically (U):** the guard against stacking with an R10 head set (source-level test only: R10-WPS needs a BEV-coupled build the smoke rig lacks).

### 1.4 Gradient values at the warm-restart state (M, `logs/glive_steps.json`, `test_3*`)
The bias head is `Linear(8,32) -> GELU -> Linear(32,H)` with a ZERO-INIT output layer, behind the agent gate (`agent_gate`, A1-trained, non-zero).
* gate = 0.5 (warm): `mlp.2.weight` ~1.6e-5 / 3.1e-5 (live); `mlp.0.{weight,bias}` **exactly 0.0** (analytic: dL/dhidden = W_out^T g = 0); `mlp.2.bias` ~1e-10 (**softmax shift-invariance**: a per-head constant over the key axis cannot change the attention — 8 of 552 params per layer are structurally dead; harmless, AdamW decays them).
* gate = 0 (fresh init, the shipped zero-init): **every** new tensor reads exactly 0.0 (control `test_3b`); after one optimiser step the gate moves.
* G-LIVE consequence: leaf group `...wp_index.mlp.2` is live from smoke step 1 (warm) / 2 (fresh), `...wp_index.mlp.0` from step 2 / 3 (`grad_table` counts a leaf live once ANY tensor has a non-zero gradient). **A G-LIVE smoke of < 3 optimiser steps would flag `mlp.0` dead.** (lr warm-up as A1X-C: step k at 1e-4*k/1000.)
* Trunk gradient through the address into the agent head: present, and cut exactly by `--wp-index-detach` (`test_3d`).
* Side finding (pinned in `test_5b`): `RefCModel` attaches the heads last, but `RefCV3Model` builds more modules after `core`, so a FRESH `on` build is not the `off` build + heads (phi_tac etc. draw a shifted RNG). Irrelevant to a warm restart (all loaded from the checkpoint); it matters only if someone runs the arm from scratch and calls it seed-matched.

### 1.5 Information flow (CLAUDE.md 08-03 goal/classifier ruling; vision-only ruling)
The address is `build_relation(wp, pos, cfg)`; `wp` = the decoder's current waypoint estimate (metres), `pos` = `agent_slots["box"][..., :2]`, the **image-only** agent head's decoded centres (`AgentSlotDecoder.forward(fmap)`, the `--agents head` path; the oracle path is not used by this arm). `test_7` pins the signatures: no situation-classifier output, no goal, no nav, no ego-state tensor can enter. The trunk is shared with the agent head and the situation path, as in every refc arm — a shared trunk, not a back door: the index adds no new connection from the tactical/situation heads to the planner.

## 2. The second frame (t-0.5 s)
### 2.1 Is it in the cached data Thor trains from? **No (builder source checked; the Thor cache itself NOT inspected — no Thor access, U on-disk).**
* `2026-10-21-nt-decide/build/data/nt_e1.py:250-257` `build_payload`: the token episode stores `jpeg_buf = [t0_png (+ law_png)]`; `frame_index = zeros(30)` with rows `>= LAW_FIRST_RAW (10)` mapped to image 1. Rows 0..9 — the whole K=3 stack at the window's NOW row (`RAW_NOW = 9`) — are the SAME t0 image. So the trunk's 3-frame stack is three copies of one frame: **the model has no motion signal at all** on the NAVSIM line (the PhysicalAI line has real 100 ms stacks).
* The history frames exist in the source: `export_navtest_inputs.py:85-107` reads `num_history_frames=4` with per-frame camera paths (2 Hz, so t-0.5 s is history index 2; `nt_e1.history_knot_start`/`:193` use `frames[pos-3+i]`). The v2ep payload format already supports several unique images through `frame_index` (`tanitad/data/v2_dataset.py:111-121`, pinned by `tests/test_v2_dataset_frame_index.py`: "stores each UNIQUE frame once").
### 2.2 Named blocker and what unblocks it
BLOCKER: the NAVSIM v2ep cache (`/home/nvidia/r8ns/nt/v2ep_a1`, 99,824 tokens) must be REBUILT with one more stitched PNG per token (frames[pos-1], 0.5 s back) and `frame_index` rows 7-8 pointed at it, plus the same for the eval-side frame bank (`build_navtest_frames.py` — whether it stitches history is U). Needs: Thor + the OpenScene sensor blobs (stitcher `build_navtrain_frames.load_stitcher`), cache size ~+50 % (PNG count 2 -> 3), a new parity record (the corpus hash changes), PI go for Thor time. Nothing here is possible from the dev box.
### 2.3 Design (not built; build it only after the cache exists)
Smallest change = **feature difference into the agent head**, flag `--agent-motion-frame` (default off):
* the prior frame goes through the SAME shared trunk **under `torch.no_grad()`** (trunk is frozen-BN/fold-BN already), giving `fmap_prev`; the agent head's memory becomes `fmap + Linear_0(fmap - fmap_prev)` with `Linear_0` **zero-init** (so step 0 = A1X-C's head, bit-identical). Params: `F*F + F` where F is the agent-head memory width (U: not read from the real config; F=256 -> 0.066 M, F=2048 -> 4.2 M; both << the 300 M budget).
* Alternative A (rejected as first step): put the t-0.5 s frame into stack slot 0 of the trunk. 0 new params but the trunk's `concat1x1` fuse was trained on three identical slots (the slot weights are unconstrained), gradients flow through two unique frames, and `trunk_dedup_frames` assumes overlapping stacks.
* Thor s/step delta (E, arithmetic not a measurement): trunk step = F + B = 3F (B ~ 2F). B-option adds one no-grad forward = **+F = +33 % of the trunk time at most**; option A adds a full forward+backward = up to **+100 % of the trunk time**. The trunk's share of the step is U. Data loader: +1 PNG decode per window (CPU, 6 workers: U).
* Tests it will need (same shape as `test_p3_wpi_reach.py`): non-zero grad on `Linear_0` after it moves + exactly 0.0 control while zero, mutation (drop the difference line), default-off bit-identical, G-DVB entry for the flag, and the AGENT `rates` head must read a velocity-ordered signal.

## 3. Param and cost delta (part 1)
2,208 parameters on the A1 line (4 layers x [8*32+32 + 32*8+8] = 552; `param_breakdown` reports it on its own `wp_index` line). 0.0007 % of the 300 M cap. FLOPs: one `[B, N, M, 8]` relation + a 8->32->8 MLP per layer per pass, N=149 candidates, M agent slots — **negligible next to the ResNet-101 trunk** (E; not timed on Thor). Memory: the relation tensor is B*N*M*8 floats per pass.

## 4. What changed (repo-relative)
`stack/tanitad/refs/refcv10_wpi_resume.py` (new) · `stack/scripts/refc_v3_train.py` (+18 lines, 5 hunks) · `stack/scripts/launch_gate.py` (profile `p3wpi`, +25 lines) · `stack/ops/runs.d/nt-p3wpi-s0.argv.json` (A1X-C + `--wp-index on`) · tests `test_p3_wpi_reach.py`, `test_p3_wpi_resume.py`, `test_p3_wpi_gate.py`, `_p3_rig.py`. **No new trainer flag, so no new G-DVB entry** (`--wp-index*` already has them, verified by `test_6b`); the gate profile is the new launch-gate surface.
