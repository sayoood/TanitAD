# PREREG ADD176 AM1 — the CTLr control arm (route-matched control on pod-re-encoded frozen-encoder tokens)

**Status: frozen by the coordinator after the smoke and the PI's choice, before any full-stage block, token, run or read exists.** Parent card `PREREG_V8F_PROOF_ADD176.md`, sha256 61398d31bf88ec0f9dc4a6e541066e0f3403a0d4ade62db058f70b69be73c1bf, unedited. Row 256 / hold 185 as before.

## 1. Why this amendment exists (MEASURED, smoke `add176/smoke_res/SMOKE_RESULT.json`, 50 corpus + 50 datascale clips)
* c1 FAILED its exact bar, so the parent card's section 6 rule stopped the run before the GPU stage. The frozen encoder E0, re-encoded by the pod route, differs from `cache_union`'s `pool4x10`:

| source | rel-L2 | values that differ | max abs |
|---|---|---|---|
| corpus | 0.0256 | 26.2 % | 0.25 |
| datascale | 0.0231 | 22.9 % | 0.25 |

* For scale, E1_s0 against `cache_union` reads rel-L2 0.375 (corpus) and 0.399 (datascale). The route difference is about 6 % of the encoder change (ESTIMATED ratio).
* c5 PASSED on the 100 clips. The 50 INT_s0 training steps ran with rc 0.
* The cached tokens were made on other devices: the corpus part on the dev box, the datascale part on an RTX 4000 Ada (INHERITED, `add176/FACTS.md` (c)). INT − CTL therefore mixes the encoder with the device and route.
* **PI, 2026-12-06: "Yes add the ctlr arm".**

## 2. The added arm
| arm | tokens (train) | eval tokens (box 2) | bases |
|---|---|---|---|
| **CTLr** | E0 (frozen encoder, no LoRA) re-encoded on the pod by INT's route, from the same frames, at 4 x 10, all 14,512 clips | E0 re-encode of eval-141 on box 2, by the same route and environment as INT's eval re-encode | RH_s0 seed 0; RH_s1 seed 1 |

* **CTLr's argv** equals CTL_s<b>'s argv byte for byte except `--cache-dir` and `--out`, exactly as INT's.
* **CTLr's cache** equals `cache_union` file for file except `pool4x10`, under INT's rule (parent section 3).
* **The frames are built once.** Every block is encoded twice from the same frame files: E0 for CTLr, then E1_s0 for INT. The two caches therefore differ only by the encoder.
* **The DAgger bank:** `bank/s<b>` unchanged, as for INT. MEASURED: it carries no image tokens (`FACTS.md` (a)).
* **Run order, so a partial stage still gives a paired base:** INT_s0, CTLr_s0, INT_s1, CTLr_s1.

## 3. Reads and names (parent sections 4 and 5, with CTL replaced by CTLr)
* **Primary pairs:** INT − CTLr per base, paired episode-cluster bootstrap B 2,000, pooled over the two bases.
* **Names:** the three names INT-HELPS / INT-NO-COST / INT-COSTS keep their rules word for word, with CTLr in place of CTL.
* **Floor:** CTLb − CTL (base RH_s0, ADD156) stays the training-variance floor beside every cell. No CTLr replicate is trained. That a route-matched replicate would read the same floor is ESTIMATED, not measured. This is stated as a limit.
* **Beside, deciding nothing:**
  * INT − CTL (the parent card's pair);
  * CTLr − CTL (the route alone, frozen encoder);
  * the mechanism read (parent section 4) for INT vs CTLr.

## 4. Controls added or changed
* **c1:** reported as measured in section 1 (not exact). The parent's STOP is resolved by this arm and is not re-run.
* **c1r:** in block 0, CTLr's E0 tokens of the 100 smoke clips are reproduced on the same pod, by the same route, with max abs 0.0. If they differ, the stage stops.
* **c2:** a launch-gate PASS token per CTLr run, with CTLr's manifest sha256 bound in. Deliberate regressions, each of which must FAIL:
  * CTLr's argv pointed at `cache_union`;
  * CTLr's argv pointed at INT's cache.
* **c5:** CTLr's cache passes the same check as INT's. Every field except `pool4x10` is byte-identical to `cache_union` over all 14,512 clips. Also checked: INT and CTLr hold the same clip list, order and `n_frames`.
* **c7:** CTLr's step-0 checkpoint equals RH bit for bit, with the same gradient and zero-control checks as INT.

## 5. Compute and stop rules (ESTIMATED from the smoke's MEASURED rates, `add176_project.py`)
| item | estimate |
|---|---|
| pod GPU | 14.2 GPU-h: 2 encodes x 6.5 GPU-h, plus 4 fine-tunes x 0.28 GPU-h |
| frame build | CPU-bound, 4 workers at nice 10; 55 to 107 h wall, set by the other jobs sharing the 7.65-core quota |
| pod disk | 15 GB per block, plus 63 GB per cache (126 GB for INT and CTLr) |
| box 2 | eval-141 re-encodes of E1_s0 and E0 (~20 min each), then 4 T1-kin rollouts |

**STOP if any of these holds:**
* realised + projected pod GPU exceeds 18.5 GPU-h (1.3 x 14.2), or 40 GPU-h;
* pod free disk falls under 40 GB before a block;
* a block's c1r or c5 fails.

Every GPU step runs under the flock, yields to `PRIORITY_refcv9` and is posted in `/workspace/SHARING.md`. Camera files are deleted after each block's two encodes, inside `/workspace/v8proof` only.

## 6. What would make this amendment wrong (stated in advance)
* **The route effect may not be the same on E0 and E1.** If the pod route moves E1's tokens differently from E0's, CTLr does not cancel the route exactly. c1b, E1_s0 on the pod against box 2, reports E1's cross-device size beside E0's.
* **CTLr − CTL may be separated on some cell.** That would be a route effect on driving. It is reported beside, and it is exactly the confound this arm removes from the primary pair.
