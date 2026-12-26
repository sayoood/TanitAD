# HANDOFF (vagt dump) 2026-11-30

State: B2 dump tooling built and tested (30 passed, CPU fixtures); NOT run on real data.
CTRL-CTX token set changed to the 8 smallest sha256 of the HC40 card list (MM, before any real run). See DUMP_REPORT.md last section.

Artifacts (E:/Projects/TanitAD-artifacts/vagt/dump/): vagt_dump.py (`ctrlctx-tokens --set hc40|pool`, default hc40; `ctrlctx_tokens_hc40`), run_vagt_dump.sh (step 0b uses CTRLCTX_SET, default hc40), ctrlctx_job.py (job builder), tests/test_ctrlctx_tokens_job.py.
Inputs built: F:/vagt_run/inputs/ CTRLCTX_JOB.json (+ .sha256 fa1a10cf...06dc), ctrlctx_commands.json, ctrlctx_frames.json, CTRLCTX_TOKENS_EXPECTED.txt (8 tokens, 5 logs).
Rebuild: `CUDA_VISIBLE_DEVICES=-1 VAGT_DUMP_FIXTURE=1 <venv python> ctrlctx_job.py` (re-runs hc40_job.py into inputs/ctrlctx_build; --reuse-build to skip).

Exact next step (MM): land the dump dir; after the training chain writes CHAIN.DONE + train_{s0,s1,shuf}, launch run_vagt_dump.cmd (WMI detached). Its first step runs `ctrlctx` on CTRLCTX_JOB.json (GPU, needs dev-box GPU lock held by the launcher, C1 f09949e2...). A CTRL-CTX FAIL = rc 5, no dump.
Unverified: real ctrlctx run, RealTrainerCtx, Hc40Source.setup (needs C1/GPU).
