# VAGT-TRK B2: `vagt_dump.py` (build report, 2026-11-29)

Card `PREREG_VAGT_TRK.md` sec. 14 B2 (:425), sec. 13 item 6, sec. 5 (CTRL-PLAN / CTRL-DET). CPU fixtures only. Nothing launched, no GPU, no real checkpoint read.

## What it is
`vagt_dump.py dump | assemble | expect`. One C1 pass per token yields C1's `s_plan [64,6]`, `k_ship`, `props8 [64,8,3]` and the tapped `visual_ctx`; every head (1 to 3, s0 / s1 / shuf, three separate trainings per D10) runs on that ctx. Output per head: `<out>/<set>__<head>.npz` in the format of `vagt_check_run.py`'s docstring (token, presence_logit, cls_logits, box, yaw_vec, vel, fut, s_plan, props8, k_ship, log).

## Round trip (sec. 13 item 6)
`load_vagt_head`: format `vagt_head/1` (`vagt_train.py:43,455`), `meta.head_config` -> `agent_head.VagtConfig` -> `agent_head.build_head` (trainer's code), strict load, `vdt_train.state_sha256(built) == state_sha256(saved tensors)`. REFUSES (rc 2) on: file sha256 != `done.json` `vagt_head_sha256`, wrong format, config / seed / label_derange / trunk `ckpt_sha256` / update count != the registered argv (`expect` sub-command reads `chain/argv/<arm>.json` + `done.json`, refuses `trunk_unchanged != true` and synthetic frames), strict-load failure, round-trip mismatch (tested with a 1-ulp nudge after load), head trunk sha != the C1 being dumped.

## Reuse
`vdt_dump.py` (landed blob 6e47c795...fbb31, identical to the VDAC build copy): `take_lock/release/memgate` (devbox_gpu.lock + chain_active mark, taken per log, only when device != cpu), `ctrl_plan`, `save_npz_det`. `b6_forward/b6_lib` imported by the HC40 source. Trainer modules via `vagt_paths`.

## Stricter than the VDAC tools (flagged)
- `--require-bit-identical` with no reference, or a named reference that does not exist, REFUSES (vdt_dump compares nothing in that case and passes).
- A CTRL-PLAN-failed log goes to `failed/`, not `<log>.npz`, so a resume does not skip it (vdt_dump saves it and a resume skips).
- `RUNMETA.json` pins heads, C1 and set: a resume with different heads is refused.
- A dump must be complete (any miss = rc 1); assemble requires token set == HC40 card list (sha256 `c952d509...7d50`, 3,482) / the banked navtest seam token set.
- assemble loads every output with the read driver's own `HeadDump` and builds agents for row 0.

## Tests: `tests/test_vagt_dump.py`, 18 passed (8.5 s, tanitad venv, CPU)
Round trip ok; round trip refuses a head built differently (1 ulp); refuses other state sha / file sha / config / trunk / update / dropped tensor / wrong format; CLI rc 2 for a different head and for a missing expectation; trainer save layout pinned by source grep; format loads through `vagt_check_run.HeadDump` and equals the head forward on the tapped ctx bit for bit; one C1 pass serves 3 heads (5 records, not 15); fut=0 head has no `fut`; CTRL-PLAN passes, 1 ulp in a props logit / a proposal / the trk `s_plan` each gives rc 4, soft mode reports; CTRL-PLAN cannot be vacuous; two dumps bit-identical (shards and assembled files) and the CTRL-DET first-N re-dump agrees; resume; C1 mismatch refused; token-set checks; HC40 card list pin (3,482); missing token / bad tap rc 1; GPU lock held per log, chain_active mark waited on, foreign lock never removed (all on temp paths); `expect` from the registered argv.

## UNVERIFIED (cannot run here)
- `NavtestSource` / `Hc40Source` (the real C1 loops): re-expressed from `vdt_dump.main` and `hc40_heads_dump.main` loop bodies; never executed. A refactor of those loops into importable generators would remove the duplication (needs a go).
- That the planner's tapped ctx (fp32/autocast as the planner runs) equals what the trainer fed the head (the trainer trains the head under bf16 autocast on cuda; the dump runs fp32, like vdt_dump). `VT.ctx_parity` is the trainer's own gate for the tap; not exercised on the real trunk.
- Env: vdt_dump expects `TANITAD_REFE_PKG` = the plan dir, `vagt_paths` expects the refe dir; `vagt_dump` sets the former after importing the head modules (`_pk_dir`). Untested with the real tip tree.
- HC40 job (`hc40_job.py`) and `job_navtest.json` token sets vs the card list / seam: checked only at assemble time.
- Throughput (s/token) unknown; 3 heads share one pass, so cost ~ VDAC-TRK's dump.
- `run_vagt_dump.sh` real mode untested (DRY=1 only; writes only under `dump/dry/`).

## Addendum (MM follow-up): precision and CTRL-CTX
- Precision is parsed from `vagt_train.run` (`trainer_precision`): `amp = torch.autocast("cuda", bfloat16) if device.type == "cuda" else nullcontext` (`vagt_train.py:448`), trunk under it (:482), head under it (:484); the dump refuses if that source changes. Device-conditional: a cuda dump runs the head under bf16 autocast (ctx passed as the planner produced it, outputs `.float()`); a cpu dump is fp32. The trunk is the planner's own forward (cannot be changed). `RUNMETA.json` records `precision`; a resume under another precision is refused (tested).
- CTRL-CTX (`ctrlctx`, first runner step, marker `DUMP_CTRLCTX`): 8 fixed training-pool tokens (8 smallest sha256 of `log/token` via the trainer's `StoreKeyIndex`), trainer path (`vdt_train.visual_ctx` under the trainer's autocast) vs the dump's tap, both through every head. Tolerance pre-registered in the module docstring: cpu exact (0.0); cuda ctx <= 2^-7 x max|ctx|, head fields <= 2^-5 x max(1, max|field|), yaw_vec <= 2^-5. FAIL = rc 5 and `dump` refuses without a PASSING report for the same heads / precision (`--ctrlctx-report`).
- UNVERIFIED: `RealTrainerCtx` and the real tap on training-pool tokens (the MM must supply `inputs/CTRLCTX_JOB.json` for the tokens in `ctrlctx_tokens.txt`; the HC40 metadata route may not cover pool logs); the cuda bounds are a stated bf16 argument, not measured.
- Tests: 25 passed (7 new).

## CTRL-CTX token set, 2026-11-30
- MM decision, made BEFORE any real CTRL-CTX run: CTRL-CTX tokens = the 8 smallest sha256('<log>/<token>') over the card's HC40 VAGT token list (`HC40_VAGT_TOKENS.txt`, sha256 c952d509...), `ctrlctx-tokens --set hc40` (now the default; `--set pool` keeps the 2026-11-29 rule). Reason: no pool metadata pickles locally (META_HC40 holds the 40 HC40 logs only); the identity tested (trainer ctx path == dump tap, same token) is token-agnostic. Tolerances unchanged.
- Tokens (5 logs): see `F:/vagt_run/inputs/CTRLCTX_TOKENS_EXPECTED.txt`. Job: `F:/vagt_run/inputs/CTRLCTX_JOB.json` (sha256 in `CTRLCTX_JOB.sha256`: fa1a10cf59b002380bb49a0d7bed182f3bae874b81ad2dd6f93a6a7ccedd06dc), built by `ctrlctx_job.py` (hc40_job.py full job, 3,482 tokens / 40 logs / 13,928 frame paths validated, then filtered to 8; 4 frame paths per token exist and equal the frame index; `Hc40Source(job).logs()` token set == the 8).
- Runner step 0b: generates `$CCT` with the hc40 rule when `inputs/CTRLCTX_SET` is absent or `hc40`. DRY parses and runs.
- Tests: 30 passed (5 new in `tests/test_ctrlctx_tokens_job.py`, incl. tampered list, 8-LARGEST regression arm, 9-token / bad-path / missing-frame job refusals).
- UNVERIFIED: the real CTRL-CTX run itself (needs C1 + GPU); `RealTrainerCtx` on these tokens.
