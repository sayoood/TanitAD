# VAGT post-training steps, rehearsed under the real interpreter, 2026-11-30 (MM)

**Why.** The failed first mint (`chain/MINT_FIX_20261130.md`) showed that a DRY run and a sweep under another interpreter do not execute the real path. Two later steps had never run for real:
- the chain's post-training zero-grad gate;
- the dump's first step, CTRL-CTX.

Both were run before the chain reaches them. Heads are the launch gate's 3-update SMOKE heads (`F:/vagt_run/gate_<arm>/work/*/smoke`, trained on real data by G-LIVE on 7975681e). Everything ran on CPU, so the GPU stayed with VDAC-TRK.

| step | command (as the chain/runner runs it, except the noted flags) | result (MEASURED) |
|---|---|---|
| zero-grad gate, s0 / s1 / shuf | `CUDA_VISIBLE_DEVICES=-1 $PYD chain/vagt_zerograd.py --train-dir <smoke>` | rc 0 ×3. `PASS params 55 with_state 55 numel 2396965/2396965`, fut_ok, aligned (`zg_smoke/`) |
| zero-grad selftest | `vagt_zerograd.py --selftest` | healthy PASS; fut-state-removed, fut-zero-grad and extra-param each FAIL as designed |
| `expect` s0 / s1 / shuf | `$PYD dump/vagt_dump.py expect --arm <a> --train-dir <smoke>` | rc 0 ×3 |
| `ctrlctx-tokens --set hc40` | as the runner | rc 0. Same 8 tokens in the same order as `F:/vagt_run/inputs/CTRLCTX_TOKENS_EXPECTED.txt`; the bytes differ only by line endings (see below) |
| CTRL-CTX | runner's command, plus `--no-expect --device cpu --no-lock` | rc 0. `ZZCTRLCTX pass=True mode=exact`, max_abs_diff 0.0 on ctx, presence_logit, cls_logits, box, yaw_vec, vel, fut (8 HC40 tokens, 3 heads, C1 sha f09949e2) |

**Why the rehearsal flags differ from the real run.**
- `--no-expect`: the smoke heads hold 3 updates, while `expect` encodes the registered 5,000. The real run passes `--expect`.
- `--device cpu`: the real run is on CUDA, where the pre-registered tolerance applies (ctx <= 2^-7 max|ctx|, fields <= 2^-5). The CPU branch is `exact`, so the CUDA tolerance branch is NOT exercised here.
- `--no-lock`: no GPU was used.

**Line endings (disclosed, not a defect).** `ctrlctx-tokens` uses `Path.write_text`, which writes CRLF on Windows. `ctrlctx_job.py` wrote the expected file with LF. After stripping CR the two files are identical, in order. The runner never compares these bytes, and `ctrlctx` parses the file it is given.

Script: `dump/rehearse_ctrlctx.sh`. Outputs: `rehearsal_20261130/` (originals were in `F:/vagt_run/tmp/rehearse_dump`).
