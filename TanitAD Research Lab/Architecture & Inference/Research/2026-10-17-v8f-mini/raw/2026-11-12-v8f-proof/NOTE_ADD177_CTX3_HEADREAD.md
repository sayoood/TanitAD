# NOTE to ADD177 — the ctx-3 head read, card section 8 Q3

**Status: frozen by the coordinator on 2026-12-06, before any AXC1 checkpoint was pulled or read. Drafted by a preparation agent before any ctx-3 read was run; the ctx-1 identity run and the ctx-3 reads of AXRK4 and AXRK (section 3b) ran after the draft and before this freeze, and decide nothing.** It fixes the instrument that section 8 Q3 of `PREREG_V8F_PROOF_ADD177.md` (sha256 3af6e663…) commits to, so its sha256 can be frozen before any AXC1 read. ADD177, ADD174, AM1 to AM5 and `NOTE_ADD174_AM4_HEADREAD.md` (sha256 9427ef43…) stand unedited. Nothing in this note decides a bar or names a branch.

## 1. What the read is
* The head's own read of NOTE_ADD174_AM4_HEADREAD section 2, unchanged: same trained auxiliary head (`wm.aux_heads.*` of the unstripped checkpoint), same contrast (head R^2 on imagined states minus the copy baseline's R^2), same controls (a) to (d), same 47 near clips / 967 rows / 2,520 near frames, same cells (L1 k10 and L2 k5), same clip-cluster bootstrap (B 2,000, weights = `wua_a1.boot_w` over the 141 clips, rng seed 0), same labels.
* The one difference: the imagined states come from free runs at **context 3** (the training form: step h of the run conditions on the last min(h + 1, 3) states, the predictor's own context, `hjepa.py:454`) instead of context 1. Mechanically, `headread_ctx.py` imports `headread.py` unedited and swaps the `rollouts` function of the pinned `wua_extract.py` for a line-for-line copy whose `st.rollout(..., context=ctx)` takes the context as an argument; nothing else changes.
* It answers the H-state question of ADD177 section 2: whether the head, fitted on ctx-3 imagined states, reads the gap on ctx-3 states where it reads copy or worse on ctx-1 states. It reads trained checkpoints only (zero training, CPU, T0, MEASURED).

## 2. Instrument (all under `next_arms/headread/`, sha256)
| file | sha256 |
|---|---|
| `headread.py` (unedited) | be63218e5aadc516a7d1859bb667cc42fdeed5914d3350fdd74ebcbcd50800c7 |
| `headread_ctx.py` (new; `--ctx N`, default 3, out `out_ctx<N>/`) | 5289ee8a7dc7c60ba5a3f885499427a853b50a04e4fe3fd7030c2dcb926f6b17 |
| `headread_axc1.py` (new; runs `headread.py` itself on AXC1_s0 / AXC1_s1 at context 1, pseudo seeds 9015 / 9016) | f3ba5cf40900ea65acf0559d9503592ebd79f8387d98bde92d3689f2810ded7f |
| `test_headread_ctx.py` (new) | 2758f09d7d62781d5621edc8fe585f317f9afc7f9bc7effe435290bbfd9876d5 |
| `summarise_headread_axc1.py` (new; applies NOTE section 2, per cell and base) | 7a6ae98b826d5e130499a28dbfcda055dbf0eca8106e847e04881e13df7200d6 |

## 3. Controls of the instrument
* **Identity control:** `--ctx 1` reproduces the banked `headread.py` result of AXRK_s0 (`out/AXRK_s0/HEADREAD_AXRK_s0.json`): `cells`, `controls`, `decision_input`, `beside_a3_ridge` equal exactly, and the extracted states arrays are equal element for element. The rollout function at ctx 1 is also asserted bit-equal to the pinned `wua_extract.rollouts` on real states.
* **Deliberate regressions (must differ):** ctx 3 changes the L1 k10 imagined R^2 of AXRK_s0 against the banked one; ctx 2 differs from ctx 3; control (a) (encoded true-future states) and the copy baseline do not change with the context (they hold no rollout), which the test asserts; a rollout of one step is identical under every context (one state of history), a three-step rollout is not.
* The context is refused outside 1 to 3 (the predictor's context is 3).

## 3b. Run before this draft was frozen (beside, MEASURED, T0)
Identity run `headread_ctx.py all AXRK_s0 --ctx 1` (out_ctx1/): cells, controls, decision_input and beside_a3_ridge equal the banked `out/AXRK_s0/HEADREAD_AXRK_s0.json` exactly. The ctx-3 reads of AXRK4_s0/s1 and AXRK_s0/s1 are in `out_ctx3/`; their numbers are in `HANDOFF_AXC1_READS.md` and decide nothing.

## 4. What it reads, and what it decides
* Run on AXRK4_s0/s1 and AXRK_s0/s1 (checkpoints already local), outputs `next_arms/headread/out_ctx3/<RUN>/HEADREAD_<RUN>.json`; on AXC1_s0/s1 once pulled, beside the ctx-1 read of the same checkpoint.
* **Beside, deciding nothing** (section 8 Q3): whatever it reads, AXC1 is the arm ADD177 committed and runs as written, and every AXC1 name is chosen by the card's section 7 from the ctx-1 head read. The per-cell label follows NOTE section 2 (IMAGINES needs the lower bound of imagined minus copy above 0 at both bases; a cell where control (a) is not green at both bases is INSTRUMENT-LIMITED), reported per cell with its interval, never as a decision input.
