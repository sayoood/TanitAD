# PREREG_L7NS1_QRERANK -- AMENDMENT-1: the tapped head is the diffusion cascade's emitting head, and Q1 compares it with its own output

Master Mind, 2026-12-03 ~20:15Z. Amends `PREREG_L7NS1_QRERANK.md` (sealed 4141556b, sha256 ec60e387). **Written before any `q`
has been dumped and before any L7-NS-1 number exists** (the build agent ran only synthetic data). Sealed by the sha256 in
`PREREG_L7NS1_QRERANK.AMENDMENT-1.sha256.txt`.

## What was wrong in the sealed text
Section 2 names "the input of the `conf_head` call that produced the fan's `refined_logits`", and Q1 requires `conf_head(q)` to
reproduce `refined_logits`. On A1's build (config: `sampler ddim`, `f3_per_layer true`, `f5_emitting_conf true`) neither holds:
* `refined_logits` = `_apply_grafts(s_conf, terms, ...)` (`stack/tanitad/refs/refc.py:3728`, returned at `:4005`), i.e. the
  emitting head's output PLUS graft terms (the priors shared with the classifier surface);
* `s_conf` comes from the sampler's emitting pass: `c_i, du_i = self.cascade.emit(i, q)` (`refc.py` ~`:2910`), i.e.
  `cascade.conf_heads[-1](q)` on the last layer; the code itself keeps that query as `self._r8_last_q` ("the emitting pass's
  per-candidate query");
* `conf_head` (`refc.py:2844`) scores only the 117-anchor classifier pass.
(Traced by the L7-NS-1 build agent on tip 4141556b; the MM re-read refc.py:3722-3730, 2905-2925 and 4003-4006 on the tip.)

## What changes
1. **Section 2, the input:** `q` = the input of `cascade.conf_heads[-1]` in the emitting (last) pass, all 149 candidates in
   candidate order (the fan's own order), fp32. The hook also stores that head's output as `conf_pre` (the PRE-graft logits).
2. **Q1:** `cascade.conf_heads[-1]`, with its weights loaded from the checkpoint on CPU, applied to the dumped `q` reproduces the
   dumped `conf_pre` within 1e-5 (max abs) on 2,089 / 2,089 tokens, both seeds. Q1-MUT unchanged (candidate rows of `q` permuted
   within each token must FAIL Q1). This proves the dumped tensor is the real input of A1's emitting head and that the
   checkpoint weights reproduce the forward.
3. **Beside, new:** the graft delta `refined_logits - conf_pre` (mean / max abs per seed), and the sealed strict form
   (head(q) vs `refined_logits`) reported as a DIAGNOSTIC that is expected to fail by exactly the graft delta.
4. **Hook fire count:** the hook must fire the number of times the emitting path calls the head per forward, and the captured
   blocks must concatenate to 149 candidates that equal the fan's order; any other count refuses (SMOKE on 20 tokens first).

**Unchanged:** features (23 sealed + `q` columns), model, folds, pick, statistic, outcomes, bars, C1 (L7-NS-0 AMENDMENT-1 form)
to C5, Q2, Q3, Stage B, families.
