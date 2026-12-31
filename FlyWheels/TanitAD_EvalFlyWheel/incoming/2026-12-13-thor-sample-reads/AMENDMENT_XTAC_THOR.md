# PREREG_XTAC -- AMENDMENT 5 (THOR backend). Changes ONLY the backend.

**Status: SEALED by the Master Mind on 2026-12-13 (`AMENDMENT_XTAC_THOR.sha256.txt`), before any Thor number of X-TAC exists. On the pod nothing was ever scored.**
Sealed text it amends: `PREREG_XTAC.md` blob `8d6fd8cfe5f4300cafbde41a7e7ab1d216bf2588` (sha256 `d040fd3e3741a50fcda1d104f848709d4832856d6e8a8a627cfda6b1462866ef`, `PREREG_XTAC.sha256.txt`), its Amendments 1-3 and MM answers 1-10. Amendment 4 (R10S3-MECH, opt-in S3 mode) is untouched.
If the MM prefers the numbering, this is "Amendment 5"; the card text is not edited (the runner's sealed-sha check stays on the unchanged card).

## 0. Why
The shared A5000 pod ("B_POD") is gone for good (PI). The card's runs move to the Jetson Thor, following the first Thor amendment (`2026-12-13-thor-navtest-read/AMENDMENT_B_THOR.md`, sealed 2026-12-13), whose rule is: one backend per comparison; cross-environment rolls are not bit-identical (iCEM samples; two inference seeds of one checkpoint move 19.2 % of navtest plans by > 0.5 m there).

## 1. What changes, section by section (nothing else does)
| card section | sealed text | Thor text |
|---|---|---|
| sec. 2 `backend` | "B_POD (shared A5000), CUDA roll + CPU harness scorer; NAVSIM v1.1 PDMS, non-reactive open loop" | **"THOR (Jetson Thor CUDA roll, Thor CPU harness scorer `navtrain_cache_score.py --profile thor`); NAVSIM v1.1 PDMS, non-reactive open loop"**. Tier stamps (T1-family / T0 oracle) unchanged. |
| sec. 5 **C1** | "OWN reproduces A1's banked sample rows (same backend, device class), per-token PDMS max abs diff <= 1e-5, else NOT-ANCHORED (not a stop)" | **C1-THOR, sec. 2 below.** |
| sec. 5 C2-C7, MM answer 7 | C2 bit identity, tol 0; fallback tol **1e-4 m** "MEASURED on this pod" | Rules unchanged (same-backend controls). The fallback number 1e-4 m stays as committed; its pod measurement is replaced by the same value already adopted for Thor in the first Thor amendment (EQ-A1XC Thor vs Thor, same 1e-4 m bar). It is a COMMITTED number, not a Thor measurement. |
| sec. 10 cost | "0.249 s/forward ... ~2.2 A5000 GPU-h; ... no Thor time" | **Thor: ~3 GPU-h + ~2 CPU-h wall, ESTIMATED, sec. 3 below.** |
| sec. 2 `checkpoint` md5 | `0dcb5056...` "the pod_fanhead pin" (INHERITED) | Same md5. Thor-side corroboration: `/home/nvidia/r8ns/nt/a1x_stage_record.json` and `r10scr_stage_record.json` list `ckpt_ema_12478.pt` with that md5 (Thor staging records, 2026-12-05 / 12-08). The runner still `md5sum`s this disk's file before every roll. |
| MM answer 9 (families tool) | shipped beside the kit, `D =` line rewritten | unchanged; the Thor runner rewrites it to `$C/tree` exactly as the pod chain did. |
| header of the runner | `xtac_chain.sh` + `pod_gpu_stage.sh` GPU priority | `thor_xtac.sh`; each roll takes Thor's own GPU lock (`x2x3_gpu_protocol`); the runner REFUSES while a trainer is alive and WAITS for the three r10s3 chains. |
| go | `GO_XTAC.txt` after the PI's read go | **`/home/nvidia/r8ns/nt/AMENDMENT_ACK_THOR_XTAC.txt`** (the MM writes it with the PI's words, the card's and this amendment's blob shas). The runner tests `[ -s file ]` first of everything and never writes it. |

Everything else is unchanged and read from the SAME files: arms, feeds, GT (`build_xtac_gt.py`), K-CUT table rule (OWN sample marginal, MM answer 1), estimator (paired log-cluster bootstrap B 2000 seed 0, 30 logs; `F_inf` = OWN s0 - OWN s1 **on Thor**), both outcome tables (X-TACO, X-TACK), the L8 consequences, the four metric families, the 2,089 tokens, both inference seeds. **Not touched: navtest.**

## 2. The ONE control whose meaning changes: C1 (and the replacement, committed before data)
**What C1 was.** OWN's per-token PDMS must reproduce A1's *banked sample rows* (`$X23/sample/scores/r8sel_ema12478_R8_LEGAL{,_s1}`, the pod's harness run) to 1e-5; failure stamps NOT-ANCHORED (not a stop).
**Can it hold on Thor? No.** Those rows are a POD roll. Iterated planning samples (iCEM), so a Thor OWN roll is not expected to equal them bit for bit (cross-backend, MEASURED in the first Thor amendment sec. 1), and no A1 sample harness rows exist on Thor (searched: `find /home/nvidia -name 'r8sel_ema12478*'` and `/home/nvidia/r8ns/nt/x2x3` do not exist, 2026-12-13).
**Replacement C1-THOR (same-backend, numeric value committed here, before any Thor number):**
* The chain rolls **OWN a second time** (`OWNREP`: same checkpoint, same 2,089 tokens, same flags, same two inference seeds, `--gt` as OWN), scores it with the same scorer, and passes the two OWNREP score csvs to `xtac_read.py read` as `--harness-s0 / --harness-s1`.
* **Value: per-token PDMS max abs difference OWN vs OWNREP <= 1e-5 at BOTH seeds** (the card's own tolerance, unchanged). Failure = **NOT-ANCHORED**, not a stop (the card's own rule), and the readout's `C1_own_reproduces_banked_s{0,1}` rows carry the measured max diff. The runner prints `ZZXTAC_C1_BACKEND thor_own_replicate` before the read so the verdict cannot be mistaken for a pod-anchored one.
* **What it detects:** same-backend run-to-run instability of the OWN roll (kernel nondeterminism, state leaking between invocations, a flaky tap) -- the floor every arm's difference to OWN sits on. A failure also bounds how far apart two honest Thor rolls of one checkpoint are.
* **What it can NO LONGER detect:** that the Thor OWN roll equals the roll A1's *earlier* banked rows came from (drift of checkpoint, config, code tree, input export or scorer between that earlier run and this one). A consistent wrong configuration passes C1-THOR. Partial cover that stays: the md5 pin (`md5sum` of this disk's file before every roll), `G1`/inputs files read from the registered sample paths, the tree commit `fb47a583` stamp, `C2` (SELF == OWN at tol 0) and the sealed K-SHUF/K-CUT readbacks.
* Cost of C1-THOR: one more full arm (OWNREP): GPU ~13 min, scoring ~75 CPU-min.

## 3. Banked B_POD numbers the card compares against (complete list; none is a bar)
1. C1's reference rows: A1 banked sample rows (pod) -> replaced, sec. 2.
2. The 1e-4 m tolerance of MM answer 7 (pod EQ-A1XC measurement) -> kept as a committed number, sec. 1.
3. Pace 0.249 s/forward (INHERITED from the plan, A5000) and "~2.2 A5000 GPU-h": -> **Thor MEASURED rate for the same family: 0.179 s per scene forward (`s_per_scene_forward_mean`) and 396.1 s per inference seed for 2,089 navtrain-sample tokens**, `/home/nvidia/r8ns/navtrain_sel/ema40000/bridge/seam_R8_LEGAL.manifest.json` (and `_s1`: 396.0 s), refcv8 family on Thor, 2026-10-21. NOT measured for A1 or with `tac_probe.py`'s extra hook work: ESTIMATED total = 8 full arms (OWN, OWNREP, K-CUT, K-SHUF, O-SHARP, O-HYP, O-GOAL2, O-ALL) x 2 seeds x ~400 s = **1.8 GPU-h**, + SELF and K-CUT_D1 on the every-10th-log subset (~0.4 GPU-h with launch overhead) + smoke (5 x 20 tokens x 2 seeds, ~0.3 h of launches, each roll repeats K0/KD) = **~2.5-3 GPU-h**; scoring 8 arms x 4,178 plans x ~1.08 cpu-s = ~10 cpu-h, ~1.5-2 h wall at 6 workers on Thor's 14 cores (rate INHERITED from the card sec. 10, not measured on Thor: UNVERIFIED). Roll and scoring are serial in the runner, so ~4-5 h wall.
4. `F_inf` (R8-ORACLE sec. 4): no pod number is used; it is computed in the run from Thor's own OWN s0/s1.
5. The MM answers 1-10 carry no other B_POD number. Sec. 7 bars (1.0, 0.5, 2 x F_inf, CI rules) are fixed constants, not backend measurements.

## 4. Invalidation and what stays open
* Void for the read at hand: a failed Thor K0 (`cuda_controls_<md5>.json`) at any roll; the A1 md5 differing from the pin (`ZZREFUSE_ckpt_md5*`); any roll with a partial seam or a CV stand-in row (the roll's post-gate); C2 failing (the card's own void rule for constraint arms).
* The pod-era `GO_XTAC.txt` is not required (sec. 5).

## 5. Master Mind rulings at sealing (2026-12-13)
* **One go file, `AMENDMENT_ACK_THOR_XTAC.txt`.** The PI approved running X-TAC on 2026-12-11 ("2 yes", to "should I run X-TAC and the selector fix on the shared pod GPU now ... and R10-WPS's read") and moved the work on 2026-12-13 ("The pod is gone. Continue with your thor"). The file quotes both.
* **C1-THOR accepted as written**, with its stated blind spot: a consistently wrong configuration would pass it. The read reports `NOT-ANCHORED` or the measured maximum difference, and never calls the result pod-anchored.
* **Order on Thor:** R10-BEV, the three r10s3 chains, the three navtest reads, then X-TAC, then SCR-REWEIGHT (if the PI gives its go). `thor_run_queue2.sh` is armed with `THOR_Q2_WAIT_Q1=1`; it waits for the starter, the first queue, the chains and every trainer.
