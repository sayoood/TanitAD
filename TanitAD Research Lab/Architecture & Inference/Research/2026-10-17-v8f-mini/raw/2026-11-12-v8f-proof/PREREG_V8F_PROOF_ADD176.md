# PREREG — card ADD176: the distance-trained encoder inside v8F, full union corpus, on the pod

Allocation (coordinator, 2026-12-06): card ADD176 / row 256 / hold 185.
Raised by: note ADD175_N1, reading N1-REPLICATES (row 254), and note ADD175_N2, reading N2-SURVIVES (row 255).
PI go (2026-12-05, verbatim): *"Full corpus on the pod"*. That go covers the build and a measuring smoke on the pod. The full GPU stage (section 8) waits for the PI to confirm the measured cost.
Tier of the decision: T1-kin/hb0.2 (the model's own actions drive a kinematic rollout over logged frames; the lead does not react). T0 reads are mechanism checks only. Neither tier is driving performance.
Families: LONGITUDINAL, LATERAL, TACTICAL and STRATEGIC, all four (STRATEGIC in full since the PI's 11-16 ruling).
The half-corpus box-2 draft (`PREREG_V8F_PROOF_ADD176_DRAFT.md`) was never frozen and is not run; the PI chose the full corpus.

## 1. Question
Rows 253 to 255 show the following. A camera encoder fine-tuned with a lead-distance loss (E1) makes the 30 to 60 m gap readable from the deployed tokens. This holds on three of three encoder seeds, at both the 8 x 20 and the 4 x 10 grid, without loss of ego speed (T0).
Question: does v8F's stage B, retrained on E1's 4 x 10 tokens by RH's recipe on the same 14,512 clips, drive better at T1-kin than the same recipe on the frozen encoder's tokens? And does it do so with no cost in any family?

## 2. Facts this card rests on (MEASURED unless marked)
**Encoder and tokens**
* At 4 x 10, the E1_s0 minus E0 contrast is +0.2722 [+0.2131, +0.3302] at read seed 0 (row 255). The E1 tokens differ from the cache by rel-L2 0.484 (row 254's re-encode record), so stage B must be retrained on them; re-pointing it at the new tokens is not enough.

**Training recipe of record (ADD156's CTL arms on the pod)**
* `--arm M2b --grid pool4x10 --cache-dir /workspace/v8proof/cache_union` (14,512 clips, 59 GB, one `pool4x10` field per clip).
* `--init-ckpt RH_s<b>`, `--steps 3000 --lr 1e-4 --warmup 100 --dagger-p 0.1`, the DAgger bank `bank/s<b>` (2.0 GB each, readout `causal_g1x`, kappa 0.2), `--batch 64`.
* Argv files: `run/argv/CTL_s0.argv.json`, `CTL_s1.argv.json` and `CTLb_s0.argv.json`.
* ADD156 used 7,160 pod GPU-s for its seven 3,000-step runs, so one run costs at most about 1,020 s (`run/GPU_USED_S.json`).

**The controls already exist and are not re-run**
* CTL_s0, CTL_s1 and CTLb_s0 are trained (pod `run/runs/`).
* Their T1-kin four-family rollouts are queued on box 2 under ADD156/ADD174's acfam queue. This card reads them unchanged.

**Pod (shared RTX A5000)**
* CPU quota 7.65 cores (`cpu.max` 765000/100000).
* 270 GB free on /workspace.
* The GPU is shared under `flock /workspace/locks/gpu.lock`. REFe has priority (`PRIORITY_refcv9`), and the Ruled side session runs blocks of up to 240 clips (about 5.5 GPU-h from 2026-12-05 23:36Z).
* A NAVSIM metric-cache build runs CPU-only at nice 19.

**Encode rate**
* The 4060 on box 2 encodes 11.6 frames/s (row 254).
* The A5000 rate is not measured (ESTIMATED 1.5 to 2.5 times faster).

**Camera data**
* The home mirror holds 4,719 clips in 58 GB, about 12.3 MB per clip.
* Copying from home starves the pod during uplink bursts (PI 12-02, leave Drive running), so every camera clip is downloaded pod-side from the published corpus. Nothing is uploaded from home.

## 3. Arms (all 3,000-step fine-tunes from RH by ADD156's CTL argv; the only change is the token source)
| arm | tokens (train and eval) | bases (init, fine-tune seed) |
|---|---|---|
| **INT (named arm)** | E1 encoder of seed 0 (LoRA head `lora_head_E1_s0.pt`, sha256 a13d99db…, adapters unmerged as in ADD175's re-encode), 4 x 10, all 14,512 clips | RH_s0 seed 0; RH_s1 seed 1 |
| CTL (ADD156, exists) | frozen encoder, `cache_union` unchanged | RH_s0 seed 0; RH_s1 seed 1 |
| CTLb (ADD156, exists) | frozen encoder; replicate with fine-tune seed 100 | RH_s0 only (the noise floor) |

* **Encoder choice, fixed now by rule:** encoder seed 0, the first E1 arm of ADD175, named ENCODED in rows 253 and 255. E1_s1 and E1_s2 are replicate encoders for the scaled run.
* **INT's argv:** INT's argv equals CTL_s<b>'s argv byte for byte except `--cache-dir` (and `--out`).
* **INT's cache:** INT's cache equals `cache_union` file for file. Its manifest is unchanged, and so is every field but `pool4x10`, which is replaced by E1_s0's 4 x 10 tokens of the same frames through the same route (`pool_field(f, 4, 10)`, fp8, `encode_clip_rows` with its true-size final batch).
* **The DAgger bank:**
  * If the bank's records carry no image tokens, INT uses `bank/s<b>` unchanged.
  * If they carry tokens, INT's bank is the same records with only the token fields replaced by E1_s0's tokens of the same frames. Control c6 then checks that nothing else differs.
  * The bank's rollouts were made by RH on frozen tokens for both arms; that is the same for INT and CTL and is stated, not corrected.

## 4. Reads (frozen readers, unedited)
* **Four families (T1-kin/hb0.2, box 2):**
  * Rollouts: the pinned `v8f_t1_eval.py` 61e140ed…, in the same environment and with the same settings as the CTL rollouts of ADD156's acfam queue (readout K, planning cycle 2.0 s, `--nav deadreckon --scene logged --schedule periodic --limit causal`). INT's `--eval-cache` holds E1_s0's 4 x 10 re-encode of eval-141, made on box 2.
  * Read by `read_acfam.py` 3ea258be… (the family rule of `read_rhacc10k.py` 0a4408b1… as a module) and the headway engine (U, C and F of HEADWAY_DEFS D3 to D6).
  * Pairs: INT − CTL per base, paired episode-cluster bootstrap B 2,000, pooled over the two bases. The floor CTLb − CTL (base RH_s0) is reported beside every cell.
* **Mechanism (T0, names nothing):** ADD155's A1 probe of the lead gap at L2/L3, INT vs CTL, in the 30 to 60 m bin. It asks whether the trained state now carries the far gap.

## 5. Bars and names (committed now, before any INT number; pooled over two bases)
| name | rule |
|---|---|
| **INT-HELPS** | U (unsafe rate) or C (contact rate) separated BETTER for INT − CTL, by more than the floor's \|CTLb − CTL\|, AND no cell of the four families separated worse (lower bound above 0 on an error cell) |
| **INT-NO-COST** | no family cell separated worse, and neither U nor C separated better beyond the floor |
| **INT-COSTS** | any family cell separated worse; every such cell is listed |

A one-seed effect is not a lever effect. The two bases carry training variance and CTLb sets the floor (H-ESTIM-SEED-1). Inference is deterministic on this evaluator (ADD155).

## 6. Controls (each must read its known value, or nothing is named)
* **c1 route, on the pod:** E0 (the frozen encoder) re-encoded by INT's pod route at 4 x 10 equals `cache_union`'s `pool4x10` on 50 corpus clips and 50 datascale clips.
  * Exact equality (max abs 0.0) is the bar.
  * If it is not exact, the smoke reports the unequal fraction per clip source, and the card STOPS before the GPU stage. The PI then decides whether a CTLr arm (CTL on pod-re-encoded E0 tokens, one more full re-encode) is added. Nothing is named on a route that does not reproduce the control's tokens.
* **c1b same encoder, two devices:** E1_s0's pod re-encode of the 292 read clips of row 253 reproduces box 2's `tokens/E1_s0` 4 x 10 re-encode of row 255. The bar is max abs 0.0, or the cross-device fraction is reported beside the c1 figure.
* **c2 the arm reads what it says:** a launch-gate PASS token per INT run (G-DVB, G-LIVE, G-SUITE and the rest), with INT's cache manifest sha256 bound into it.
  * Deliberate regression: INT's argv pointed at `cache_union` must FAIL the gate on the manifest.
* **c3 floor:** CTLb − CTL on every cell. A name needs the effect to exceed it.
* **c4 leak:** the encoder's distance labels are used in training only, and inference reads camera tokens only (vision-only rule). Eval-141 is disjoint from the encoder's 1,200 training clips (ADD175 d1 PASS).
* **c5 identity:**
  * INT's cache differs from `cache_union` only in `pool4x10`. Every other field is byte-identical, checked by sha256 over all 14,512 clips.
  * CTL's eval tokens are the cache files, byte for byte.
* **c6 bank:** if the bank is rebuilt with E1 tokens, it differs from `bank/s<b>` only in token fields (record ids, actions, labels and readouts byte-identical).
* **c7 reach:** INT's step-0 checkpoint equals RH bit for bit. INT's selfcheck shows the M2b loss terms finite and a non-zero gradient on the adapter that reads the tokens. The zero control: a frozen parameter reads exactly 0.0.

## 7. Outcomes and next levers (committed before any number)
| outcome | next lever |
|---|---|
| INT-HELPS | the scaled run on the pod the PI reserved for it: E1 stage B as the candidate, with E1_s2 as replicate encoder and full stage-B training rather than a fine-tune |
| INT-NO-COST | the tokens carry the distance but the planner does not use it. One lever: the distance as an auxiliary on the stage-B state (ADD175 section 7 row 2, the joint form), on its own card |
| INT-COSTS | the token shift (rel-L2 0.48) breaks RH's adapter. One lever: adapter-only warm-up on E1 tokens before the 3,000 steps, on its own card. First diagnose which family pays |

A refutation here is a waypoint: the next lever is carded in the same turn as the verdict.

## 8. Compute (ESTIMATED from the MEASURED rates above; the smoke measures the pod's own rates)
| step | where | estimate |
|---|---|---|
| build, gate tests, c5/c6 tooling | dev box CPU | $0 |
| **smoke:** 100 clips downloaded, decoded and encoded (E0 for c1, E1_s0 for the rate); c1, c1b; 50 training steps of INT | pod, ≤ 30 GPU-min under the flock | inside the PI's go |
| camera download, 14,512 clips × ~12.3 MB | pod network | ~178 GB in blocks of ≤ 300 clips (≤ 4 GB on disk), each deleted after its encode |
| decode to frames | pod CPU (shares 7.65 cores; nice 10) | measured in the smoke |
| E1_s0 re-encode, 14,512 × 101 = 1.466 M frames | pod GPU | 16 to 35 GPU-h (4060 rate × 1 to 2.2); measured in the smoke |
| INT_s0, INT_s1, 3,000 steps each | pod GPU | ≤ 0.6 GPU-h |
| eval-141 E1_s0 re-encode, 14,241 frames | box 2 GPU | ~20 min |
| 2 T1-kin rollouts | box 2 | as ADD156's acfam rollouts |
| **STOP** if the GPU stage's realised + projected time exceeds 1.3 × the smoke's projection, or 40 pod GPU-h | | |

Storage on the pod: INT's cache is ~60 GB, a copy of `cache_union` with `pool4x10` replaced. Camera blocks are deleted after each encode. Nothing is deleted outside `/workspace/v8proof`. The CTL checkpoints stay until this card's row lands.

Order:
1. Freeze.
2. Build and tests (dev box CPU; one Sonnet agent).
3. Smoke on the pod.
4. **The measured cost goes to the PI. The full stage starts on the PI's confirmation.**
5. Download, encode and c5 (pod).
6. INT_s0, then INT_s1.
7. Pull the checkpoints and bank them on HF.
8. Box 2, once its lock is free: eval-141 re-encode and rollouts.
9. read_acfam.
10. Land row 256 / hold 185.

Every pod GPU step runs under the flock, yields to `PRIORITY_refcv9`, and is posted in `/workspace/SHARING.md`.

## 9. What would make this card wrong (stated in advance)
* Only encoder seed 0 is integrated. Encoder-seed variance enters only in the scaled run.
* The bank's rollouts were made by RH on frozen tokens. INT is fine-tuned on states a frozen-token RH visited, so a gain may be understated.
* 3,000 steps may be too few to adapt to tokens shifted by rel-L2 0.48. INT-COSTS would then be a recipe limit, not an encoder verdict (the INT-COSTS lever addresses exactly that).
