# How speed reaches O in v8f-mini M2b, full vs cut (commit 3e264bbf)

Read-only diagnosis. The source was read with `git show 3e264bbf:<path>` on the mirror. The measurements come from the ADD194 T1 tick dumps `F:/TanitAD-scratch/v8proof/a194/pull/t1/{HIER,FLAT}_s{0,1,2}/ticks/*.npz`, using **tick 0 only**. At tick 0 the ego state is still the logged one, so both arms get identical inputs. Control: the prior `P` is bit-identical between HIER and FLAT at tick 0 in every seed (max diff 0.0), and `plan == tau` (no HACC post-map). The argv come from `runs/{HIER,FLAT}_s0/argv.json`. The two arms differ only in `--o-interface cut`. The T1 run used `limit: causal` (`t1v8f_*.json`).

Evidence tags: **SRC** = confirmed in source (file:line at 3e264bbf), **MEAS** = measured here, **HYP** = hypothesis. `m.py` = `stack/tanitad/models/v8f_mini.py`, `d.py` = `stack/tanitad/data/v8f_mini_data.py`, `fk.py` = `taniteval/taniteval/floors_kin.py`, `t1.py` = `stack/scripts/v8f_t1_eval.py`.

## 1. How speed travels, hop by hop

**Inputs (both arms):**
* The ego speed `v0` sits in `kin3 = (v0, a0, kappa0)` (d.py:334-345). From it come the 8 P10 features `[v, a, k, v², v·a, v·k, v²k, a·k]` (fk.py:66-70) and the kd_x base path, which is a constant-control rollout (d.py:373-384). **SRC**
* `limit` is a 4-way one-hot speed-limit class (30/50/100/120 km/h) plus `limit_ok`. In training it comes from the sidecar (d.py:92-99, 183-185). In this T1 run it is `speed_max_bin` of the highest measured speed over the last 4 s (t1.py:65-69, 247-276). **SRC**
* `nav` (manoeuvre token plus `clip(d_next/100, 0, 3)`, d.py:205): O reads only the NOW frame, so it carries no speed. **SRC**

**S** (m.py:834-843) reads `e_ego(standardised f8)`, `e_nav` and `e_lim(limit, limit_ok)` plus the scene. It outputs checkpoints at fixed arc lengths of 30/50/80 m. These are positions, not speeds. **SRC**

**T** (m.py:845-858) reads the same three tokens plus S's checkpoints. It outputs goal and lat/lon logits plus 26 constraint values. Five of these are speeds: `lon_v_target_ms`, `v_a_ms`, `v_end_ms`, `v_lo_ms`, `v_hi_ms`. They come from a plain Linear head in standardised units: `cons_pred = cs·cons_sd + cons_mu` (m.py:857). **SRC**
* **T does not predict the limit class. It only reads it as an input** (m.py:838, 849). **SRC**

**T's labels:**
* Huber loss on `(cons − cons_mu)/cons_sd` (m.py:1039-1047).
* `cons_mu` and `cons_sd` come from `cons_stats(J)` over every labelled row of the loaded join (m.py:1208-1216, trainer `v8f_mini_train.py:2682`). The argv loads `v8f_mini_full/join_train.npz`, so these constants may include highway rows. **HYP** — this only rescales the values and caps nothing.

**O** (m.py:860-883) builds these tokens: `[e_ego(f8), e_nav, e_lim(limit), e_ck(checkpoints), e_code(T's code), e_age]` plus the scene.
* Output = `upsample(P10(f8, base))` + `basis · (head_o(h) · 2.0)` (m.py:734-737, 880-883).
* P10 is frozen: `base + MLP((f8 − xm)/xs) + ym` (m.py:344-346).

**O's loss:** ADE/FDE on the 0.2 s knots (m.py:1049-1050), plus SPEED/STOP/TURN/LEAD hinge penalties.
* The SPEED penalty uses `cap = min(limit_ms, v_hi)` on knots 10 and later. It is applied once against the GT `v_hi` and once against **T's own predicted `v_hi`** (`w_pen_self` 0.25) (m.py:562-568, 1088-1094, 1114). **SRC**
* Under full, O is teacher-forced on the **GT code**, including the true speed cells, with probability p_gt going 1.0 → 0.2 (m.py:926-934). **SRC**

**What `cut` removes** (m.py:942-945): only S's checkpoints (replaced by fixed nominal values with ok = 0) and T's code (replaced by zeros) as O inputs. **SRC**
* **`cut` does NOT remove `e_lim`, `e_ego` or `e_nav` from O** (m.py:870-873). O still receives the limit class directly. **SRC**
* S and T are still trained in the cut arm, and the self-penalty against T's `v_hi` still acts on O's plan during training. **SRC**

**Decode at eval:** the T1 planner returns `forward_infer(...)["traj30"]` unprojected (t1.py:285-294). `project_speed` exists, but only in the T0 eval's separate `traj30_proj` output (`v8f_mini_eval.py:345-347`). **SRC**

## 2. Places that bound, bin, squash or normalise speed

| where | what | constant and its source | is 36 m/s representable? |
|---|---|---|---|
| `refcv6_max_speed.py:91,134-164` | limit class = smallest step ≥ v; above 120 km/h it is clamped to bin 3 and flagged `over_ceiling` | fixed (30/50/100/120 km/h) | **only as class 3, which was never trained (see below)** |
| `m.py:603-605` `limit_ms_from_onehot` | class → speed, used **only** by the training SPEED penalty and by the eval's `project_speed` | fixed `LIMITS_MS` | 33.3 m/s at most |
| `m.py:722, 838/849/872` `e_lim = Linear(5, d)` | the class enters S, T and O as a learned token, not as a speed | trained weights | class 3: random-init column |
| `kinematic_prior.py:341-343` | `kappa0 = clamp(ω/max(v, 2), ±0.3)` | fixed | yes (curvature, not speed) |
| `fk.py:105` | rollout speed `max(v + a·dt, 0)` | fixed lower bound only | yes |
| `m.py:344-346` P10 | features standardised by `xm`/`xs` | from the P10 fit data (`v8f_mini_full/p10`) | yes; P10 tracks highway well (below) |
| `m.py:857, 1039` | T's speed cells normalised by `cons_mu`/`cons_sd` | computed from the join | yes in form (unbounded linear output) |
| `m.py:880, 734-737` | residual = unbounded MLP output × 2.0 m on a cosine basis that ramps with time | fixed scale | unbounded |
| `m.py:562-568` | SPEED hinge: plan speed from knot 10 on ≤ cap + 0.5 | cap = min(limit, v_hi); training only | cap is at most 27.8 m/s in urban training |
| `t1.py:58` | executor envelope | 60 m/s | yes |
| off in these arms | `LEVEL_SCALE` 10 (m.py:132), ego-perturb `vmax` 8, launch `v0 < 6` | — | not built / weight 0 |

**Class 3 is effectively untrained.** Its embedding column never sees a non-zero input. The coordinator measured that the urban training set holds bin 3 zero times (bins 0/1/2 = 1,059/1,318/550). So the column gets no gradient. It keeps its random `nn.Linear` initialisation, shrunk only by AdamW weight decay: at most ≈ (1 − 3e-4·1e-2)^12,432 ≈ 0.96 (trainer:270-271, 2696-2698). **SRC + ESTIMATED**

## 3. Ranked mechanisms

**Measured on tick 0, mean of 3 seeds, by logged v0.** "End" = mean plan speed over knots 26–30 (5–6 s).

| v0 band (m/s) | GT end | P10 end | HIER plan end | FLAT plan end | HIER T `v_end` | FLAT T `v_end` |
|---|---|---|---|---|---|---|
| 16–19.4 | 17.2 | 17.1 | 16.7 | 16.8 | 16.2 | 16.5 |
| 22–24 | 23.3 | 22.6 | 18.2 | 17.8 | 15.5 | 16.6 |
| 26–27.78 | 27.5 | 26.9 | **15.0** | 18.2 | 14.3 | 15.6 |
| 27.78–30 | 29.3 | 28.9 | **13.1** | 15.4 | **11.2** | 12.1 |
| 30–33 | 31.1 | 30.9 | 15.5 | 17.9 | 11.3 | 12.3 |

* Along-track residual (plan − P10) at 6 s: HIER **−54.6 m**, FLAT **−40.8 m** for v0 ≥ 27.8 (per seed: −61/−54/−48 vs −41/−42/−40).
* At 2 s the same residual is **+2.8 / +3.3 m**.

**MEAS.**

**1. The speed-limit class 3 (120 km/h) is untrained. Wiring CONFIRMED, effect partly MEASURED.**
* T only reads the class. O reads it directly in **both** arms. The hierarchy also reads it through S and T, whose outputs only the full-interface O receives (m.py:838, 849, 872, 942-945).
* Nothing turns the class into a speed request at inference. The model has no fixed per-bin speed. The only class-to-speed conversion is the training cap.
* **MEAS:** T's `v_end` and the plan end speed both **step down at exactly 27.78 m/s**, the edge where the causal class must become 3 (the past 4 s maximum is ≥ v0). HIER T `v_end` goes 14.3 → 11.2. Plan end goes 15.0 → 13.1 (HIER) and 18.2 → 15.4 (FLAT).
* So class 3 does not cap speed numerically. It hands every layer a vector it has never seen, and T's speed request falls rather than rises. Under full, the hierarchy then has no trained way to ask for highway speed: T's `v_hi` stays at about 20–21 m/s and its `v_end` at about 11 m/s, against a true ~31 m/s.
* This hits both arms, so on its own it does not explain the gap. It explains the gap through T's code, which is mechanism 2.
* **Cheapest check (no training):** rerun T1 on the existing checkpoints with `--limit off`, and with the causal class clamped to bin 2. Read T's `v_end` and the plan end speed for v0 ≥ 26. If the step at 27.78 disappears and the HIER−FLAT gap shrinks, this is confirmed. (Clamping needs a one-line eval-side change. `--limit off` exists already, t1.py:65.)

**2. Full O follows T's speed cells, which cannot extrapolate (HIER only). Wiring CONFIRMED; effect HYPOTHESIS, partly supported.**
* Teacher forcing on the GT code teaches O that the code's speed cells say the future speed (m.py:926-934). The self-penalty additionally teaches it to stay under T's `v_hi`, and only the full arm can see that `v_hi`.
* **MEAS:** above 22 m/s, HIER's plan end falls with T's `v_end` (18.2 → 15.0 → 13.1), while FLAT holds at about 18 until 27.78.
* **MEAS, against:** per window, the HIER−FLAT gap does not correlate positively with how far HIER's T sits above FLAT's T (r = −0.43, n = 978). Only band means support this mechanism.
* **Check (inference only):** `forward_diag` with `code_override` = T's own code but with the speed cells (`CODE_KINDS["speed"]`, m.py:75) set to GT, or to v0. If HIER's highway speed error falls to FLAT's level or below, this mechanism is confirmed.

**3. The residual extrapolates from out-of-range ego features (both arms; largest in size). HYPOTHESIS, magnitude MEASURED.**
* P10 stays accurate (P10 end 30.9 vs GT 31.1), yet O's unbounded residual subtracts 41–55 m by 6 s.
* The features grow as v² (fk.py:70), so a GELU network fed them extrapolates without any bound. The residual is about 0 below 19.4 m/s and grows steeply above it.
* This is the main reason both arms fail. HIER is worse by about 14 m at 6 s.
* **Check:** the same T1 rerun with the code override from 2 and `--limit off` together. Whatever residual remains is this mechanism.

**4. The SPEED penalty with T's own `v_hi` caps the plan after 2 s. HYPOTHESIS.**
* The hinge acts only from knot 10 (m.py:524, 566). This matches the residual's shape: positive at 2 s, strongly negative by 6 s.
* **MEAS:** the plan's peak speed after 2 s is ≈ T's `v_hi` (HIER 20.4 vs 20.3 for v0 ≥ 27.8), but FLAT shows the same (21.7 vs 21.4). So this does not discriminate between the arms yet.
* **Check:** retrain with `w_pen_self` = 0. This needs compute.

**5. `cons_mu`/`cons_sd` computed from the full join.** This only rescales; it bounds nothing. Low priority.

## 4. Candidate fix (HYPOTHESIS, not implemented)

T should predict speed targets **relative to v0** (for example `v_end − v0`, or the ratio `v_end/v0`), and O should read the limit class only as a cap, never as a learned token. Then highway windows reuse the urban relation "hold or change by Δ", and class 3 cannot inject an untrained vector. Alongside that, **training needs at least some bin-3 clips**, or the class input should be dropped at inference for classes never seen in training.

**One measurement caveat.** The T1 metric replans every 2 s. At tick 0 the executed part (0–2 s) is close to GT. The −41 to −55 m pull lies in the unexecuted 2–6 s, and it enters T1 through the speed the model executes at the following ticks.
