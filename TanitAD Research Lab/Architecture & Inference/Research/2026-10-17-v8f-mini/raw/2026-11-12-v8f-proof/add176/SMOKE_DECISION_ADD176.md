# ADD176 smoke: result and the decision it puts to the PI (2026-12-06)

Card: `PREREG_V8F_PROOF_ADD176.md` (sha256 61398d31bf88...), unedited. Smoke result: `smoke_res/SMOKE_RESULT.json` (copy of pod `/workspace/v8proof/add176/smoke/SMOKE_RESULT.json`).
Tier: none (a build check, not a driving number).

## What the smoke measured (MEASURED, 100 clips = 50 corpus + 50 datascale, one block)
| item | value |
|---|---|
| download from NVIDIA | 100 of 100, 12.48 MB/s, 13.05 MB mp4 per clip |
| frame build (production builder, 2 workers, nice 10) | 135.2 clips/h, 36.4 MB frame file per clip |
| encode E0 / E1_s0 on the A5000 | 69.6 / 73.0 frames/s; GPU held 215 s / 208 s per 100 clips |
| 50 INT_s0 training steps | rc 0, GPU held 292 s |
| c5 (only the token files differ; 100 clips) | PASS |
| **c1 (pod E0 re-encode = cache_union, exact)** | **FAIL**: corpus rel-L2 0.0256, 26.2 % of values differ, max abs 0.25; datascale rel-L2 0.0231, 22.9 %, max abs 0.25 |
| E1_s0 vs cache_union (the effect being tested) | corpus rel-L2 0.375, datascale 0.399 |

The cross-device difference is about 6 % of the encoder change it sits under (0.026 / 0.375 and 0.023 / 0.399, ESTIMATED ratio).
The card's rule: c1 not exact, so the run STOPS before the GPU stage and the PI decides on a CTLr arm.

## Full-stage cost (ESTIMATED from the smoke rates, `add176_project.py`, linear in clips)
| | INT only (card as written) | INT + CTLr |
|---|---|---|
| pod GPU-h | 7.1 | 14.2 (second encode 6.5 + two more fine-tunes 0.6) |
| card STOP bar (1.3 x) | 9.2 | 18.5 |
| download | 195 GB, 4.4 h | same (frames built once, both encoders per block) |
| frame build, wall | 107 h at the smoke rate | same |
| pod disk | 15 GB per block + 63 GB INT cache | + 63 GB CTLr cache (pod has 235 GB free) |

**The CPU sets the wall time, not the GPU.** The pod's CPU quota is 7.65 cores, shared with another session's video inference (6 ffmpeg processes at nice 0, about 9 cores' demand when seen at 05:31Z) and a NAVSIM cache job at nice 19.
Our 2 workers at nice 10 got about 53 s per clip each (a pilot on a free pod measured 24.8 s, INHERITED).
With 4 workers at nice 10 the build takes ESTIMATED 55 to 107 h, depending on the other job's CPU use. Adding CTLr adds no wall time.

## Options
1. **Add CTLr** (recommended): E0 re-encoded on the pod from the same frames, and CTLr_s0 and CTLr_s1 trained with CTL's argv on that cache.
   Then INT and CTLr differ only in the encoder, on one device and one frame build. The cost is about 7 more GPU-h and no extra wall time.
   This needs a frozen addendum to the card before the GPU stage: the arms, the STOP bar of 18.5 GPU-h, CTLr as the primary control, and the old CTL as a secondary read.
2. **INT only**: compare against the existing CTL, disclosing the cross-device part (about 6 % of the encoder change) as a confound that the read cannot separate.
