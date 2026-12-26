# VAGT-TRK card: MM decisions on OPEN_DECISIONS.md (2026-11-29 ~20:40Z, BEFORE gate F2 read; F2 had 6 of 123 parts)

PI go (verbatim, 2026-11-29): *"Go for the GPU run once F2 clears"*. It covers the GPU spend for s0, s1 (replicate) and HA-SHUF, only if `ttcveto/mft/gate_f2.py` reads "OUTCOME 2 STANDS (map-free)".

| item | decision | why |
|---|---|---|
| D1 map | **MF-T is the checker.** Every map-derived NC / TTC term is True at inference. Gate F2 decides on the MF-T cells. | PI ruling 2026-11-28: no HD map at inference. MF-T reads no map, and it can only add flags. |
| D2 G and DAC | **Card default: G strict on NC, DAC, TTC, EP, C, plus the outcome TRADE-DAC** (not ADOPT; every separated-worse row goes to the PI; the next arm is the joint VT ∘ VA read). No DAC margin and no DAC term. | A margin chosen with the oracle in view would be a goalpost set on the data. A DAC term is a new lever and belongs to the joint card (D7). |
| D3 HA-SHUF length | **5,000 updates, the s0 recipe, labels deranged (`--vagt-label-derange 1`).** | It differs from s0 by one lever, so it is the strongest control. |
| D4 HC40 tokens | **MM action at freeze**, by the §6 join, once the HC40 tracked scoring (`F:/vdactrk_trk_hc40/`, running) is DONE_all. The list and its sha256 go into the card. | — |
| D5 tau constants | **Defaults:** target `e_miss_vis <= 0.25` on camera-visible failures; false-alarm cap `0.20 + e_fa_floor`; 10-point grid 0.05-0.90; one tau for all classes. | A per-class tau would add selection on HC40. |
| D6 replicate bar R | **The stronger form:** VA-r meets P1 and G (except DAC). | H-ESTIM-SEED-1: a 9.5 % false "separated" rate on a no-lever replicate. |
| D7 joint read | **Not in this card.** It is a dated amendment after VDAC-TRK's verdict and VA's outcome. | One lever per read. |
| D8 P2 | **P2 = 0.2316** (INHERITED from VDAC-TRK §6). Gate F's +0.80 is reported, not deciding. | Programme-consistent ADOPT bar for a selection lever. |
| D9 HC40 in-sample? | **Must be answered before the freeze:** check C1's training log list against the 40 HC40 logs, and report C1's HC40 ship PDMS vs 92.5548. If HC40 is in C1's training set, the card states that tau, the ranking guard and the next-arm rule are calibrated in-sample (optimistic). | Disclose, do not hide. |
| D10 compute | **Three separate head trainings, no merged s0+SHUF pass** (that would change the gate's one-head-per-token assumption). The first B1 real smoke measures s/step, and the run is sized from that, not from either estimate. | — |
| D11 labels | **Train on the 239 DB-labelled logs now.** Labelling all 524 POOL50 logs through the pickle route needs a 7.05 GB re-stream, a separate PI go. It is the named PERCEPTION-LIMITED next arm. | The GPU go does not cover a download. |
| D12 launch gate | `--vagt-backbone` judged **built** (the stricter form); `--vagt-frames` **free** (as VDAC-TRK); G-CLOCK **N/A** because the label store is pinned by per-log sha256 (`agentlab/MANIFEST.json`, `agentlab/hc40/MANIFEST.json`). | — |
| D13 navtest GT agents | **The pickle route** on the scorer's frame sequence (C-OBS-v2 route). | It is the scorer's own frame sequence; the DB-to-log correspondence is UNVERIFIED. |

## Card wording owed at the freeze
- `--vagt-label-derange` is REQUIRED: 0 = off (s0, s1), k >= 1 = the derangement seed (HA-SHUF uses 1).
- Profiles: `refe_vagt_f8` (s0), `refe_vagt_f8_s1`, `refe_vagt_f8_shuf`.
- **Launch order:** land the VAGT `launch_gate` patch only AFTER the VDAC-TRK arms have launched (a closure change voids bound records). Then mint the tokens through the gate; tokens are never hand-written.

## D9 answered (MEASURED 2026-11-29 ~21:05Z; HC40 tracked scoring `F:/vdactrk_trk_hc40/lab/*.lab.npz` x `F:/vdactrk_hc40_c1/hc40_dump.npz` k_ship; T1 tracked)
- C1 on HC40 (3,482 tokens, 40 logs): ship PDMS **95.917** (navtest 92.555), best-of-64 99.599 (navtest 99.353). Ship failure rates: NC 0.26 % (navtest 1.16 %), DAC 0.43 % (1.78 %), TTC 2.56 % (4.67 %).
- HC40 is navtrain, and C1 trained on navtrain (registry section 14), so HC40 is consistent with being IN-SAMPLE for C1. Its failing picks are few: about 9 NC, 15 DAC and 89 TTC.
- Consequence, stated in the card: tau, the ranking guard and the next-arm rule are calibrated on an easier, likely in-sample population. The miss target is computed over ALL proposals' camera-visible failures, not only C1's pick, which has far more positives. The ranking guard's HC40 gain rests on about 89 TTC-failing picks and is noisy. The same disclosure applies to VDAC-TRK's m* (15 DAC-failing picks on HC40).
