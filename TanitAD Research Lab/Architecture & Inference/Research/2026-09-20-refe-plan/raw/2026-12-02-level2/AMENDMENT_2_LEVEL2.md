# PREREG_LEVEL2 AMENDMENT 2: two more CTRL-REPRO settings after the Amendment 1 list read INVALID (MM, 2026-12-02 ~23:12Z)

- **Made before any reading of the settings it adds.** The only Level 2 numbers that exist are CTRL-REPRO's Amendment 1 sweep
  (`F:/l2_run/controls/ctrl_repro.json`, landed at `PK/raw/2026-12-02-level2/controls/ctrl_repro.json`, registered as
  H-REFE-LEVEL2-1 "CTRL-REPRO INVALID"). No training, OOF or navtest number exists.
- **The bar does not move.** Argmax-agg32 agreement >= 99 % AND median over tokens of max-|dlogit| <= 0.01, on the same first 300 sorted pool tokens.
- **Amendment 1's verdict stands and is reported as written:** under its two settings Level 2 is INVALID.

## 1. Why adding settings is admissible here

CTRL-REPRO is a **fidelity check**: it compares the on-the-fly C1 logits with the **cached C1 logits** and never reads a label, a tracked score or an outcome
(Amendment 1 sec 2.3, last bullet). A setting that passes it makes the training input closer to the cached one; it cannot select for a better Level 2 result.
What would NOT be admissible, and is not done: changing the bar, the token set, or choosing among passing settings by anything other than list order.

## 2. What the Amendment 1 reading showed (MEASURED)

| setting | agreement | median max-\|dlogit\| | p95 |
|---|---|---|---|
| (a) trunk bf16 / scorer fp32 | 0.970 | 0.0551 | 0.105 |
| (b) trunk fp32 / scorer fp32 | 0.9933 | 0.0122 | 0.026 |

(b) fails on the median only. Two fp32 module objects with identical weights differ by ~5e-7 (Amendment 1 sec 2.4), so 0.012 is not dtype rounding of the trunk.
MEASURED the same day in the VAGT dump process: `torch.backends.cudnn.allow_tf32 = True` (the torch default), `matmul.allow_tf32 = False`
(`PK/raw/2026-11-29-vagt/dump/diag/ctx_diag_cuda.json`). With cudnn TF32 on, the ViT patch-embedding convolution runs in TF32 (10-bit mantissa).
HYPOTHESIS: that, and/or the batch size (4 here; the cached logits' run is not recorded at batch 4), is the 0.012.

## 3. The list, extended (order fixed now)

After (a) and (b), unchanged:
- **(c)** trunk fp32 / scorer fp32 / calib table, **TF32 off** (`torch.backends.cudnn.allow_tf32 = False`, `torch.backends.cuda.matmul.allow_tf32 = False`), batch 4.
- **(d)** as (c), at **batch 1**.

The first of (a)-(d) that PASSes is used for training, OOF and navtest alike, with its TF32 and batch settings carried by flags that the launch gate checks
(G-DVB). **None passes => INVALID stands**, and the next step is a frame-source probe (the cached logits' frames vs the local four-camera frames), under its own amendment.

## 4. Cost and order

One CTRL-REPRO run (300 tokens, two settings, ~10 GPU-min, ~7 GB commit). It runs after the VAGT dump frees the GPU and the commit budget, because the VAGT
dump is the path to the D7 read. Build owed first: a `--tf32 {on,off}` flag on `l2_repro.py` and `l2_train.py` (and the OOF / navtest scorers), its G-DVB entry
with a deliberate-regression arm, and the sweep order above in `l2_pre.sh`.
