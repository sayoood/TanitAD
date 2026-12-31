# K2DC on R10-BEV's `r10_bev_sem` term — design (package_v3)

REFCV10_PLAN L3: "put the loss under the existing map-share dose controller (`H-R9-E2-DOSECTL`)". MM decision: the term is dosed by a controller of the SAME design, not a fixed `--w-r10-bev-sem 1.0`. Tip `483d691d`.

## 1. How (a second instance; the `map_hires` controller is not touched)
`stack/tanitad/train/map_dose_ctl.py` is hard-wired to `map_hires` (`--map-hires-share-*`, `model._w_map_hires`, `dcp_`/`dc_` rows, ckpt key `map_dose_ctl`). Making it term-generic would move a file that ~15 test files, the launch gate and the banked K2DC argvs read. Instead the new `stack/tanitad/train/bev_dose_ctl.py` imports the maths (`recover`, `share_at`, `solve`, `parse_bounds`) and the class (`MapDoseController`: `due`, `config`, `state_dict`, `load_state_dict`) UNCHANGED, and re-states only the names. `map_dose_ctl.py` ships byte-identical to the tip.

| | map controller (K2DC) | new controller |
|---|---|---|
| term / weight | `map_hires` / `model._w_map_hires` | `r10_bev_sem` / `model._w_r10_bev_sem` (what `refcv10_bevsem.loss_term` multiplies by) |
| model attr / ckpt key | `_map_dose_ctl` / `map_dose_ctl` | `_r10_bev_dose_ctl` / `r10_bev_dose_ctl` |
| probe / decision rows | `dcp_*` / `dc_*` | `dcbp_*` / `dcb_*` |

Reading (K7 instrument): `grad_share.measure` on group `trunk` of the WEIGHTED `r10_bev_sem` term against the whole loss, on the controller's own schedule and `dcbp_` prefix (the `gs_*` and `dcp_*` rows are untouched); under the bf16 trunk it is taken on an fp32 replay of the very step (`grad_share.fp32_replay`), exactly as K2DC. For that, `grad_share.TERMS` gains `r10_bev_sem` as its LAST entry and `weights_of` reads `_w_r10_bev_sem` (0.0 when the lever is off = "not a term", so every earlier reading is bit-identical; ON, `--grad-share-terms` may also name it). The trainer calls the same three hops as K2DC: probe before the forward, read after the losses and before backward, apply after backward (the solved weight acts from the next step). Launch gate: static refusals, G-LIVE (`dcb_w_eff` row must exist, weight in bounds, predicted share = target or clamped), smoke argv (exactly one firing), the fp32-replay call count, the G-DVB attach, and the reading cost in NEW-2, all mirrored for the new flags.

Warm restart: A1's `ckpt.pt` predates the controller. `resume_guard(..., warm_restart=True)` is the ONE exemption (the head's own warm restart is in force): `w_eff` starts at the initial `--w-r10-bev-sem`. Every other resume keeps K2DC's refusals (ON without state, OFF with state, changed target/bounds/group/every).

## 2. New flags (all DISABLE by default; any of 2–4 set without the target is refused, as K2DC's)
`--r10-bev-share-target` (default None = OFF, nothing built) · `--r10-bev-share-every` (250) · `--r10-bev-share-group` (`trunk`) · `--r10-bev-w-bounds` (`0.1,10`). Four `built` G-DVB levers (registry pin 346 -> 350); the `r10bev` profile requires all four values; `--w-r10-bev-sem` becomes the INITIAL weight (1.0).

## 3. The target share — PROPOSAL, for the MM to seal in PREREG §8
The plan names no number ("a target share sealed in advance", L3 risks). **PROPOSED: 0.10 of the `trunk` gradient, bounds 0.1–10, every 250, initial 1.0.**
Source: 0.10 is K2DC's own target, the design-2.2 band [0.05, 0.15] (PREREG_K2DC), the only dose with a measured outcome: the undosed map term took 0.39–0.81 of the trunk gradient (K2M1N20, MEASURED) and cost lateral; the dosed K2 recipe's residual lateral cost (+7 mm cross-track) was accepted by the PI (2026-11-23). HI = 10 is TransFuser's own weight for this term (PUBLISHED); LO is an order below the initial. The number is NOT derived for this term: its share at weight 1.0 is unmeasured (read at G-LIVE: the first `dcb_share_read`).

## 4. Findings the MM must see before sealing
1. **The plan's "MEASURED to hold its target" is not what the register says.** `H-R9-E2-DOSECTL` is REFUTED at target 0.02: late shares in band 3/13 and 1/13 (mean 0.080 / 0.060); the one-batch reading noise (sd ~0.02–0.03) is as wide as the band and the dead-beat solve chases it. "Same design" inherits this. At 0.10 the band is ±0.05, wider than that noise, but that is ESTIMATED, not measured for this term. The tools are in the flags: tighten `--r10-bev-w-bounds` (the K2DC02cl clamp) and seal a DOSE-MEAN validity check on the logged `dcb_share_read` (as PREREG_K2DC02CL).
2. **Cost.** One K2DC reading cost 583.76 s on Thor (MEASURED 2026-11-14, a map arm); this term's reading has fewer passes, ESTIMATED ~500 s. This warm restart fires on rows 12,500…24,750 = 50 times ≈ 7 h (ESTIMATED) on top of the plan's ≈ 34 h. The launch gate amortizes over all 99 multiples of 250 up to `--steps` (it ignores the warm start): ≈ +2 s/step on A1's 9.146, i.e. above the profile's PI cost approval — expect PI-DECISION on cost at G-LIVE. `--r10-bev-share-every 500` halves it. Kept at 250 (K2DC parity); the MM chooses.
3. `CONFLICT_PERCEPTION_TERMS` (the in-run grad-conflict detector) does not list `r10_bev_sem` — a pre-existing gap of the lever, not changed here.
