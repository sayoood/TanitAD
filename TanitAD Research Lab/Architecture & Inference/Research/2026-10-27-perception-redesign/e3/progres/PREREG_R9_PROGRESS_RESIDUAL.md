# PRE-REGISTRATION (SEALED 2026-12-05): a TRAINED progress residual over `ha0_ext_pose` for refcv9 (lever "PR")

**Status: SEALED by the MM (4a3d05) on 2026-12-05 at ~09:05Z, before any V0 / V1 / V2 cell was computed.** Drafted by an Opus
design agent the same day and reviewed by the MM. No number in this document was produced after the PI's go; every cell
the ladder will compute was unseen at sealing. The sha256 of this file as landed is the seal: V0's driver records it and
refuses to run on a different blob. Changes after sealing go in a dated AMENDMENT file, never into this text. Register
rows opened at sealing: `H-R9-PR-1` (the lever), `H-R9-PR-V0-1`, `H-R9-PR-V1-1` (the rungs).
MM decisions at sealing: V0 runs now (CPU, no PI decision needed). V1's compute and V2's queue slot are PI questions
(section 7), asked on 12-05.

**PI go (2026-12-05, chat):** *"A trained progress residual for refcv9: yes, and validate its effectiveness."*
Architecture change: approved. Thor order: V2 runs only after the refcv10 S2 arms.

Repo paths below are at mirror tip `ee797111` unless stated. Evidence class on every number:
MEASURED (ours + artifact) · INHERITED (another doc, not re-verified) · ESTIMATED · HYPOTHESIS.

---

## 0. What already exists. Read this first: it changes what "the lever" can mean

1. **refcv9 E3's planner is ALREADY a residual over `ha0_ext_pose`.** MEASURED from argv:
   `stack/ops/runs.d/r9e3_K2DC02_d1.argv.json` carries `--residual-prior ha0_ext_pose`, and so does
   refcv8 (`refcv8-r101-s0.argv.json`: `"--residual-prior","ha0_ext_pose"`). The DD decoder denoises control-space
   residuals `a(t) = a0 + δa(t)`, `κ(t) = κ0 + δκ(t)` over the constant `(a0, κ0)` prior
   (`stack/tanitad/models/kinematic_prior.py:98-121`), and the forward exports the prior as
   `out["residual_prior_path"]`, `"residual_prior_v"` and `"residual_prior_ctrl"` (`OUT_KEYS`, `kinematic_prior.py:233`).
   ⇒ The W5 prereg's FAIL branch (*"the planner's progress as a RESIDUAL over the ego-kinematic prior"*) cannot mean
   the decoder's parametrisation. E3 already has that, and it still reads FD = floor (below).
2. **E3's false decelerations are the floor's, not refcv8's.** MEASURED (`e3diag/DIAGNOSIS.md` §5.2, T1 open loop,
   S6 compliant GT-cruise n 1,857 / 135 episodes): FD refcv9 0.1842 / 0.1885 vs floor `ha0ext` 0.1782 / 0.1782;
   r9 − floor +0.0059 [−0.0536, 0.0664] / +0.0102 [−0.0499, 0.0712], **not separated**. refcv8 RAW 0.1389;
   refcv8 + H2cn 0.0609. The FD class is read from the plan's LAST chord (5–6 s) against v0
   (`stack/scripts/r9_e3_w12.py:233-240`, importing `s6_lon_decomp.plan_lon_class`). ⇒ HYPOTHESIS: at 5–6 s the
   selected plan keeps the prior's constant-`a0` extrapolation. `a0` is a one-frame backward difference
   (`kinematic_prior.py:58-62`).
3. **An in-model progress head that re-times the selected path is ALREADY BUILT: R9-PF.** It lives in
   `stack/tanitad/refs/refcv9_progress.py` and `refc_v3.py:2111-2155, 2765-2768`. It reads `[z_tac.detach(); 9 t0
   scalars]` (`R9ProgressHead`) and emits an arc-length residual over `arc_at_slots(residual_prior_path)`. Its forward
   re-times the SELECTED path BEFORE `plan_vmax_clamp`, with the path's vertices detached, so lateral is untouched.
   Three properties make it something other than the lever asked for:
   * it has a **3-way hard decision** (decel / cruise / accel) choosing one of 3 profiles;
   * it trains **only** in `--r9-calib-stage` on a clean split, with every other tensor frozen
     (`refcv9_progress.py:286-300`);
   * **outside the calibration stage its loss is never added to `loss`.** `refc_v3_train.py:7260-7268` computes `_l9`,
     logs it, and assigns `loss = _l9` only when `calib_stage_active`.
   ⇒ A "joint" R9-PF today would be **built, trained-for-nothing and unreachable**, the exact class of the
   2026-09-10/11 rule. `pin_args` refuses it on purpose (`refcv9_progress.py:291-295`, citing L1 O2).
4. **Why the clean split was chosen, MEASURED (`H-R9-L1-PROGRESS-1`, INHERITED register row):** a progress head on
   refcv8's frozen `z_tac`, fitted on refcv8's OWN training clips, read **O2 = FAIL**: +0.0264 [+0.0052, +0.0476]
   vs `ha0_ext_pose`, separated worse. Its episode-held-out R² inside train was 0.54 / 0.25 / 0.27 / 0.33 and
   collapsed on eval to 0.41 / −0.27 / −0.49 / −0.55. A train-vs-eval domain classifier read AUC 0.547, so the
   z_tac → progress relation is **clip-memorised**. The **scalar-only** head fitted on the same train clips (H2s)
   was −0.0371 vs the prior, better than the shipped stage (−0.0343). On the clean fresh split, the nonlinear head
   (H2cn) passed with no row worse (`H-R9-L1C-H2CN-1`). The **decision** form failed: R9-PF + LONHEAD reads
   *"the profiles transfer a correct decision but amplify a wrong one"* (`H-R9-R9PF-LH-1`).

**Consequence for the design (this is the core of the pre-registration).** The trained residual is defined
H2cn-shaped: one continuous profile, no decision. Its only new freedom over what exists is that it is **trained
inside the model, in a decay branch, on the train split**. That is exactly the configuration O2 measured as
memorising on refcv8. So the ladder's first job is to measure memorisation on refcv9 **before** any Thor hour, and
the V2 form is fixed by a rule committed now (section 5, V1).

---

## 1. The parametrisation

| item | definition |
|---|---|
| Prior `P` | `ha0_ext_pose`: the decoder's own `out["residual_prior_path"]` [B, 8, 2], no new prior code. Constant `a0` (pose backward difference) and `κ0 = ω0 / max(v0, floor)` from the pose-track yaw rate, forward Euler at 0.1 s, speed clamped at 0 (`kinematic_prior.py:56-62`). Arc length under the unicycle depends only on the speed profile, so `arc(P)` equals the floor `ha0_ext`'s arc up to Euler detail (both share `a0`, `kinematic_prior.py:56-58`). |
| Knots | The model's `anchor_horizons` = ticks [5, 10, 15, 20, 30, 40, 50, 60] = 0.5, 1, 1.5, 2, 3, 4, 5, 6 s. MEASURED: E3 manifest `horizons` (`E3_R9_pf/s6_s0/manifest.json`). S2 = knots 0–3, S6 = knots 1, 3, 4, 5, 6, 7. The 8-knot re-timing is ONE function. Sampling S2 and S6 from it is not SHIP-R8's two separate calls (`retime_stage.py:29-36`); disclosed. |
| Predicted | `Δs ∈ R^8` (metres): the arc-length residual of the plan's progress over `s_P = arc_at_slots(P)` (`refcv9_progress.py:111`). |
| Head | `R9ProgressHead` body with ONE profile and no regime head: `BN(affine=False)` on `[9 scalars; z_tac(512)]` → `Linear(521,128)` → `GELU` → `Linear(128, 8)`. Profile weight ×0.01, bias 0, so `Δs ≈ 0` = the prior at branch start. **67,848 params** (computed from the shapes; H2cn S2 is 67,332 with 4 outputs, `H2CN_TRACE` §1). |
| Scalars | `r9p.SCALAR_NAMES`: v0, a0, ω0, v0·ω0, v0², a0·v0, ceiling, ceiling − v0, ceiling_valid (`refcv9_progress.py:38-41`). These are H2cn's measured inputs. |
| Composition | `s = cummax(clamp_min(s_P + Δs, 0))` (`monotone_progress`). Plan = `retime(selected path, s)`: every point lies on the selected polyline or its end ray, and the vertices are detached (`refcv9_progress.py:121-126`). Then `plan_vmax_clamp` (`refc_v3.py:2769-2782`), so the fed ceiling stays the last word. Applied in `eval()` only, as R9-PF. |
| Loss | `L_PR = w_pr · masked-mean_k |s_P[k] + Δs[k] − arc(GT)[k]|` over valid slots, **every training row**, `w_pr = 1.0`. This is `r9_losses`' progress term with no decision: L1, H2cn's loss. No threshold, no operating point, nothing to tune on eval. |
| `z_tac` gradient | `λ_z ∈ {0, 1}`. 0 = detached (today's R9-PF), 1 = end-to-end. **Fixed by the V1 rule (section 5), never by an eval139 number.** |
| Optimiser | Head params in their own group `r9_prog`: lr = the run's base lr (1e-4) × the branch's WSD multiplier; AdamW weight decay 0.1. That is H2cn's CV-chosen value on both surfaces (`H2CN_FREEZE_INFO.json`, INHERITED via `H2CN_TRACE` §1). Fixed now. |
| Rig (V2) | WSD branch `--wsd-branch-from /home/nvidia/r8ns/r9e3/fl_src/e3_s60500/ckpt.pt --wsd-branch-decay 12780 --steps 73280`. Every other argv token is E3's (`r9e3_K2DC02.argv.json`). This is FL1's rig (`famlever` PREREG §3a), with the PR flags as the only delta. **Source MEASURED 2026-12-05 (read-only ssh):** `STATUS` = `CAPTURED`, `META` step=60500, size 1,563,834,809 B, captured 2026-12-03T02:10:58Z. E3 final (EMA-73,280) is the matched no-lever control; its decay starts 322 steps later (disclosed). "D1 schedule" in the W5 prereg is read as this rig: D1's own 30,000 → 36,000 rig is FL §3a's fallback **only if the capture was missed**, and it was not. |

## 2. Admissibility (inputs at inference; how each leak check passes)

* **Inputs at inference:**
  * `z_tac`: the tactical latent the planner already reads.
  * v0, a0 and the **pose-track yaw rate ω0**: measured ego motion (PI 2026-09-02 / 09-03; `refc_v3.py:144-147`). Per the PI's yaw-rate-not-steer ruling, nothing reads the recorded steer or `ego_state[:, 3]` (`refcv9_progress.py:18`).
  * The fed speed ceiling, an existing admissible input of refcv8 and refcv9.
  * The prior, from the observed pose window only (`POSE_MODES`, `kinematic_prior.py:192`).
* **Goal-input rule:** the head's output feeds the re-timing only. It never feeds goal, nav, selection or the cap's limit (`refcv9_progress.py:19`). It does not read the situation classifier's output: with decision `none` it never reads `tacv6_lon_logits` / `lon_logits_tac`.
* **Vision-only inference rule:** that ruling binds the scenario classifier. The planner's measured-ego inputs are admitted by the rulings above. This lever adds no ego channel the planner does not already read.
* **Leak checks, each a test that must pass before V2 (BUILD_SPEC T6, T5) and re-run on the V2 checkpoint:**
  * **L-1 label:** perturbing `traj_tgt` / future poses (index ≥ n_past) in an eval forward leaves `r9_s_target` and `traj` bit-identical.
  * **L-2 prior causality:** `s_P` and the scalars are bit-identical under the same perturbation. The existing `test_residual_prior.py` refusal of actions for `ha0_ext_pose` stays green.
  * **L-3 no classifier path:** perturbing the lon logits leaves `r9_s_target` bit-identical.
  * **L-4 lateral untouched:** `sel_idx` is identical with PR on and off, and every emitted point is within 1e-5 m of the selected polyline or its end ray.
  * **L-5 inference seed:** `z_tac` is bit-identical across inference seeds (the K6 control of `H-R9-L1-PROGRESS-1`).

## 3. Arms, windows, estimator, tier

* **Arms:**
  * **R9+PR**: the V2 branch, EMA-73,280, the raw model.
  * **E3**: the matched no-lever control.
  * **E3+PRhead**: E3-final's trunk with the branch's frozen head, λ_z = 0 only. This arm isolates the head from the branch's 322-step shift and training noise.
  * **refcv8** (EMA-48,852), **refcv8+H2cn** (`H2CN_DEPLOY8`, the W1/W2 reference), and the **floor** `ha0_ext` on the corrected clock.
* **Windows and instruments:** all of eval139 (`split all`), the SEALED E3 instruments unchanged: `r9_e3_w12.py` (W1/W2, S6 compliant), the egofloor / families readers (W5, FAM-1, S2 `os` arm, 4,754 windows), and `r9_e3_verdict.py`.
* **Tier:** T1 self-action open loop on logged eval139 frames. This is not driving performance.
* **Estimator:** the paired episode-cluster bootstrap, B 2000, seed 0 (`taniteval/ci.py`). For W1/W2 it uses the conservative clock CI exactly as the verdict does. It answers *another draw of EPISODES* only.
* **Seeds:** inference seeds 0 AND 1, never pooled. Both must hold.

## 4. Bars, with BOTH outcomes committed

**Primary (the two bars that triggered the lever, read exactly as E3's verdict reads them):**

| id | bar | PASS | FAIL |
|---|---|---|---|
| **P1 = W1** | FD(R9+PR) − FD(refcv8+H2cn), conservative CI | separated LOWER at both seeds | otherwise |
| **P2 = W5** | R9+PR vs floor on `ade_m` and each family primary (LONGITUDINAL, LATERAL, TACTICAL) | each separated BETTER at both seeds | otherwise |

**Guards (non-inferiority; a breach is a FAIL of the lever even if P1 and P2 pass):**

| id | guard |
|---|---|
| G1 = W2 | MD(R9+PR) − MD(refcv8+H2cn) not separated worse (as written). Disclosed risk: H2cn cost refcv8 +0.057 MD. refcv9's room is MD 0.457 vs 0.535 (MEASURED, DIAGNOSIS §5.2). |
| G2 | LATERAL family vs **E3**: no row separated worse beyond the PI's margins (LAT_cross_mae 0.0074 m, LAT_cross_abs_final 0.0165 m, D-R9-E2-ACCEPT-D). Re-timing moves the point on the path at each knot, so lateral-at-knot rows can move. |
| G3 | TACTICAL family vs E3: no row separated worse. |
| G4 | W4 and MAP-4 stay as E3 read them. For λ_z = 1 only, MAP-1..5 / BOX-1..4 are read beside vs E3 with no bar separated worse. For λ_z = 0 the trunk gets no PR gradient (T2), so those are read once as a check. |
| G5 | STRATEGIC is reported in full beside (unpaused 2026-11-16). It is never a pass and never omitted. |

**Secondary (the lever's own effect; read beside, never the verdict):**

* **S1:** FD and LONGITUDINAL primary, R9+PR − E3, separated lower. **For λ_z = 0 it is read on E3+PRhead − E3**, the same trunk and the same selected path. No training run separates those two arms, so `H-ESTIM-SEED-1`'s training variance is absent by construction (K-PATH in section 6 verifies it).
* **S2:** FD(R9+PR) − FD(refcv8 RAW) not separated worse. This tests whether DIAGNOSIS C2's raw-planner excess of +0.045 / +0.049 is removed.
* **S3:** FAM-1 LONGITUDINAL rows vs refcv8, none separated worse.

**Replicate / seed floor (`H-ESTIM-SEED-1`).**
* λ_z = 0: S1 is claimed on E3+PRhead (no training variance between the arms). The whole-model R9+PR vs E3 difference carries the 322-step shift and is reported with that caveat.
* λ_z = 1: a lever-effect claim needs a no-lever replicate branch (R0: same rig, PR off, ~36 Thor-h ESTIMATED). Without R0, S1 is stated as *"separated; necessary, not sufficient"*.
* The P-bars are the PI's verdict bars and are read as written, like E3's.

**Verdict and the named next arm for each outcome:**

| outcome | reading | next arm (executed, not proposed; Rule Zero) |
|---|---|---|
| **PASS**: P1, P2, all guards | the lever clears W1 and W5 in the raw model | PR becomes part of refcv9's deliverable. FAM-1 / MAP / BOX levers keep their own preregs. |
| **F-W1**: P2 passes, P1 fails | progress repaired at ≤ 2 s, but FD at 5–6 s is still above refcv8+H2cn | if V2 ran λ_z = 0: the λ_z = 1 branch (a PI Thor decision). Otherwise H2cn9's clean-split stage on top of R9+PR's trunk (its own prereg; blocked on the 4.23 GB fresh re-fetch). |
| **F-W5**: P1 passes, P2 fails | progress fixed, but the PATH term keeps `ade_m` or a family above the floor (V0-D predicts this case) | a path lever: selection (MAP-1's critic weight, DIAGNOSIS §4 rank 2) and FL1 for lateral. Not another progress arm. |
| **F-both, S1 separated** | the lever works but is too small | the clean-split form (H2cn9 / R9-PF calibration on the fresh 297) on the branch trunk. |
| **F-both, S1 not separated, O2 signature in V2 telemetry** | memorised, as on refcv8 | the clean-split route only. No further train-split variant. |
| **F-both, S1 not separated, no O2 signature** | z_tac does not carry the progress refcv9 needs | λ_z = 1 if V2 was λ_z = 0; otherwise the H2cn9 route, and the PI is told that the in-model trained form is exhausted. |
| **G-fail** (any guard) | FAIL as written | G1 (MD): the cruise bias of an L1 median → R9-PF's profiles with a clean-split decision (LONHEAD-C, needs unseen windows). G2 / G3: re-timing hurts at knots → restrict PR to knots ≥ 3 s (a new prereg). |

## 5. The validation ladder: cheapest first, each rung with its own pass rule

### V0: zero training, CPU only, from banked dumps (dev box, < 1 GB RAM)

* **Inputs (MEASURED present):**
  * W1: local S6 dumps `C:/Users/Admin/e3read_work/pull/E3_R9_pf/s6_s{0,1}/` (fields `os`, `ha0_ext`, `g`, `v0`, plus `decisions/ep*.npz`: `plan_full_nav_true` [N, 8, 2], `gt_future_ext` [N, 60, 4], `ego_t0`, `ep_poses`).
  * W5 / FAM-1: the S2 dumps on Thor, `/home/nvidia/r8ns/r9e3/runs/E3_READ/E3_R9_pf/dump_s{0,1}` (30 MB, s0) and `floor_dump/s{0,1}` (588 KB, s0). A ~61 MB internal pull.
* **Cells (post-cap emulation of the in-forward layer, disclosed; the 8-knot `plan_full` is re-timed, then sub-sampled):**

| cell | what it is | role |
|---|---|---|
| V0-A | E3 raw | control: must reproduce `w12_s<S>.json` FD/MD and `egofloor_s<S>.json` rows exactly |
| V0-B | floor | control: reproduce |
| V0-C | E3 path + prior progress (Δs = 0) | does E3's path, at the floor's speed, already beat the floor? |
| V0-D | E3 path + GT progress (oracle) | the ceiling of ANY progress lever on W1 and W5 |
| V0-E | E3 path + a **scalar-only** residual, cross-fitted on eval139 (H2cn's MLP recipe without z_tac; 5-fold, episode-grouped; no window scored by a head that saw its episode) | the memorisation-immune achievable part. Diagnostic only: never a deliverable number, never a choice |

* **Identity controls (V0 is REFUSED if any fails):**
  * `retime(plan_full, arc(plan_full))` == `plan_full` at the knots (≤ 1e-5 m);
  * the dump's `os` == `plan_full` sub-sampled (S2: knots 0–3; S6: knots 1, 3, 4, 5, 6, 7);
  * the V0-A rows equal the banked JSONs.
* **Pass rules (committed):**
  * **V0-go-W5** = V0-D `ade_m` separated better than the floor at both seeds. FAIL ⇒ W5 is not reachable by progress alone. That is reported to the PI as F-W5 in advance, and P2 is then expected to fail.
  * **V0-go-W1** = V0-D FD separated lower than refcv8+H2cn at both seeds. FAIL ⇒ the path geometry itself manufactures false decelerations, and the W1 arm of this lever stops.
  * **The ladder continues to V1 iff V0-go-W1 OR V0-go-W5.** V0-C and V0-E are reported beside with both readings stated: whether E3's path beats the floor at the floor's speed, and whether scalars alone clear W1.
* **Cost:** ~1–2 CPU-h including 2 seeds × the bootstrap (ESTIMATED); 0 GPU.

### V1: forward-only GPU roll + CPU fit (decides the V2 form; off Thor if the PI admits it)

* **Why V1 is not a 2–4k-step training branch off Thor (MEASURED blockers):**
  * E3's training peak is **32.447 GB CUDA** (max `cuda_max_mem_gb` over 1,466 rows of Thor `r9e3-K2DC02/metrics.jsonl`), above the A5000's 24 GB.
  * The dev box GPU is an **RTX 4060, 8,188 MiB, 5,644 MiB in use** (`nvidia-smi`, 2026-12-05).
  * The training frames are **366 GB on Thor** (`physicalai-b1-w120-416x1024cyl`; one clip 84,712,783 B).
  * E3's final is a decay-phase checkpoint, which `lr_schedule.branch_preflight` refuses as a source (FL §3a, INHERITED).
  * A reduced-recipe branch (batch ≤ 8, a clip subset) is a different experiment and cannot stand in for V2.
  * **For λ_z = 0 the branch's head receives no gradient path into the trunk**, so a head fitted on E3-final's train-clip z_tac is its offline equivalent, up to the decay-time drift of z_tac (HYPOTHESIS: small; LR ≤ 1e-4 decaying).
* **Roll** (`camblind_roll_r9.py --camera identity` + the battery, as H2cn9 §5.1):
  * E3-final on **300 TRAIN clips**: the first 300 of train4572 by sha256(clip_id), a fixed fit subset; parity unaffected because nothing is trained on it.
  * E3-final on **eval139**: one z_tac bank (seed-independent, L-5). The same bank H2cn9's apply step needs, so the cost is shared.
* **Fits** (CPU; H2cn's recipe exactly: `l1_fit_score.h2n_fit`, 5-fold episode-grouped CV over wd {1e-4, 1e-2, 1e-1} × epochs ≤ 200, L1, seed 0; target `Δs = arc(G) − arc(P)` at the 8 knots):

| fit | inputs, rows | role |
|---|---|---|
| TS-D | z_tac + 9 scalars, train300 | offline proxy of PR at λ_z = 0 |
| TS-S | 9 scalars, train300 | memorisation-immune control (O2's H2s) |
| CF-D | z_tac + scalars, cross-fitted on eval139 | z_tac's progress information on unseen clips. Diagnostic only |
| K-DER | TS-D with z_tac deranged across windows | must not beat TS-S. A probe-validity control |

* **Apply** to E3's per-seed selected 8-knot plans, then the sealed W1 / W5 / FAM-1 readers, at seeds 0 and 1.
* **O2 signature (committed):** the mean over the 4 S2 knots of (R² 5-fold episode-held-out inside train300 − R² on eval139) ≥ 0.20. refcv8's measured drop was 0.13 / 0.52 / 0.76 / 0.88, mean 0.57.
* **Rule → V2 form (committed now):**

| V1 outcome | condition | V2 |
|---|---|---|
| **V1-G** | TS-D: FD separated lower than E3 raw at both seeds, AND `ade_m` not separated worse than TS-S, AND no O2 signature | PR with **λ_z = 0** |
| **V1-M** | (O2 signature OR TS-D separated worse than TS-S on `ade_m`) AND TS-S: FD separated lower than E3 raw at both seeds | **PR-S**: scalar-only head, no z_tac (vision-blind speed; G1 is the binding guard). A **PI question** (section 7). |
| **V1-N** | neither TS-D nor TS-S lowers FD vs E3 raw | **no V2 on this form.** λ_z = 1 is the only untested form, a PI Thor decision carrying this evidence. The H2cn9 route continues under its own prereg. |

* **Go / no-go to Thor:** V2 runs iff (V1-G or V1-M) AND (V0-go-W1 or V0-go-W5), and the PI's queue reaches it.
* **Cost (ESTIMATED):**
  * Roll: 439 clips forward-only. The reference is Thor at ~82 min per arm on eval139 (INHERITED, W5 prereg §3). That gives ~5–6 Thor-h with the separate z_tac pass, or ~5–10 A5000 GPU-h at an unknown speed ratio.
  * GPU memory ≤ 16 GB (inference only, no measurement yet; a 10-window smoke settles it).
  * Upload to the A5000: ~37 GB (300 + 139 clips at ~85 MB) plus the EMA checkpoint.
  * CPU fit: < 1 CPU-h, < 1 GB.

### V2: the full branch on Thor (after the refcv10 S2 arms; PI go on the Thor slot)

* **Run:** the section-1 rig, in the PR form V1 selected, under a new launch-gate profile `refcv9-full-pr` (BUILD_SPEC B4) with its own PASS token. **~36 Thor-h** (12,780 steps at D1's ~10.2 s/step) **+ ~8.6 h read**, ESTIMATED as FL1 (INHERITED, FL §3a).
* **Read:** sections 3–4 on all of eval139, at seeds 0 and 1.
* **E3+PRhead (λ_z = 0):** the branch head applied to V1's E3 eval z_tac bank and E3's dumps on CPU, plus one in-forward GPU roll for exactness if K-PATH is in doubt.
* **Post-training gate:** the Adam-state zero-grad probe (`zerograd_gate`) must show state for every `r9_prog.*` parameter, and the V2 telemetry `r9_l_prog` must fall on train rows. The O2 signature is re-read on V2's train vs eval rows.

## 6. Controls that must read known values

* **K-OFF:** PR flags off ⇒ bit-identical to the tip on a built rig (BUILD_SPEC T1).
* **K-ZERO:** with Δs ≡ 0, the emitted plan is `retime(path, monotone(s_P))`, and a selected path equal to `P` reproduces `P` (BUILD_SPEC T4).
* **K-PATH:** E3+PRhead and E3 have identical `sel_idx` and paths at the same inference seed. Only progress differs.
* **K-GRAD:** the PR term's gradient on every non-head parameter is EXACTLY 0.0 at λ_z = 0, and non-zero on `phi_tac` at λ_z = 1 (BUILD_SPEC T2).
* **K-DER** (V1) and the V0 identity controls above.

## 7. Questions for the PI (not decided here)

1. **V1's compute:** the shared A5000 pod (REFe's; ~37 GB upload) or a ~5–6 h forward-only Thor slot. Either could run before the S2 arms.
2. **If V1 reads V1-M:** may refcv9's speed profile be vision-blind (scalar-only PR-S), or does the PI prefer the clean-split route?
3. **The λ_z = 1 branch** (V1-N or F-W1): its ~36–45 Thor-h, and, if run, the R0 replicate (~36 Thor-h) its lever claim needs.
4. **Queue position** of V2 relative to H2cn9, FL1, BX and F1 after the S2 arms (already asked 2026-12-05 for the other four).
5. **The launch-gate edit** (a new profile and G-LIVE / G-DVB rules) under the architecture go. H-R9-INMODEL-1 treated a gate edit as needing PI authorisation.

## 8. Evidence classes used

* **MEASURED (this package):** the argv residual-prior facts; the 60,500 capture; E3's peak memory; the frame-cache size; dev-box GPU; dump fields; E3 knots; FD/W5 numbers re-read from `w12` / `egofloor` JSONs (identical to DIAGNOSIS §5.2 and E3_VERDICT).
* **INHERITED:** O2 / L1C / H2cn / R9-PF register rows; FL1's cost and rig; the 82-min roll rate; H2cn's wd.
* **ESTIMATED:** every cost above.
* **HYPOTHESIS:** that E3's FD is the prior's `a0` extrapolation, and that a trained continuous residual repairs it in-model without memorising.
