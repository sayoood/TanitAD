# HANDOFF: VDAC-TRK GPU chain (build agent, 2026-11-29)

## What is armed
- **Mint** (`chain/mint_tokens.sh`, detached): exports commit `8f0f5b81940c30e020c3a70e3fb1be6efe92cec2` (tip of agent/arch-inf-20260803 in the mirror) to `F:/vdactrk_run/tip`, `ship-manifest` (must print ZZSHIP_OK), then for `s0`, `shuf`, `s1`: `launch_gate.py refusals` + `run` under driverl-eval. Gates wait on commit free >= 6 GB (3 consecutive 20 s checks).
  Output `F:/vdactrk_run/gate_<arm>/PASS_*.json` + `gate_<arm>.log`; markers `markers/MINT_<arm>.DONE|FAILED`, `MINT.DONE`.
- **Chain** (`chain/run_vdt_chain.sh`, detached, via `chain/run_chain.cmd`): waits MINT.DONE -> `F:/vdactrk_frames/_fetch/chain.DONE` -> `vdf_verify.py` (POOL50 missing must be 0) -> per arm s0, shuf, s1: memgate, GPU lock (`devbox_gpu.lock`, released after each arm; honours `devbox_gpu.chain_active`), `vdt_train.py` with `TANITAD_VDT_GATE_TOKEN`, then `chain/vdt_zerograd.py` (every optimiser param needs Adam state, exp_avg_sq not all zero, numel == 2,440,450; selftest of its two regression arms PASSED) -> `vdt_dump.py` of the 3 heads with `--require-bit-identical` (per-log lock inside) -> `--assemble` to `F:/vdactrk_run/nt.npz` -> `chain/verify_nt.py` (vdt_read.load_dump, keys/shapes/finite/N=12146).
- HC40 hook: a marked comment block at the end of `run_vdt_chain.sh` (needs B6's tracked states / `F:/vdactrk_hc40_c1/hc40_dump.npz`). Not run.

## How to tell a step finished
`F:/vdactrk_run/markers/`: `MINT.DONE`, `FRAMES_VERIFY.DONE`, `TRAIN_<arm>.DONE`, `ZG_<arm>.DONE`, `DUMP.DONE`, `ASSEMBLE.DONE`, `CHAIN.DONE`; any `*.FAILED` / `CHAIN.FAILED` (content = reason). Timeline: `F:/vdactrk_run/CHAIN.log` (UTC). Per-step logs: `F:/vdactrk_run/logs/`. Train outputs `F:/vdactrk_run/train_<arm>/{aux_drv.pt,done.json,zerograd.json}`; dump `dump_nt/`; result `nt.npz`, `nt_verify.json`.

## Resume rules
- Re-run `run_chain.cmd` (WMI, CreateFlags 0x08000200) to resume; finished steps are skipped by marker. Only one copy may run: check `Get-CimInstance Win32_Process` for `run_vdt_chain.sh` first.
- A failed or killed training leaves a non-empty `train_<arm>/`; the chain refuses to write over it (the token's argv binds `--out`). Move the directory aside (it is only this chain's data) and a NEW token is needed only if the argv changes (it does not, so the existing token works).
- If a ZG gate fails, no head is dumped; fix and retrain that arm.

## Expected wall times (ESTIMATES, not measured)
Frames: the stream was at ~43 archives of 200 at 13:20Z (MEASURED chain.log; ~11 h total for POOL50 per FRAME_COST). Train s0 / s1: 10,000 updates at batch 8, ViT-L trunk forward on 4 cameras per key, ~1-3 h each on the GPU; shuf: 2,000 updates. Dump: 12,146 tokens, per-log lock, ~2-4 h. ENS holds priority on the lock.

## Environment facts
driverl-eval python for everything (gate, trainer, dump). `REFE_BACKBONE_ROOT=E:/Projects/TanitAD/data/backbones`. Scratch (mine, delete when landed/verified): `F:/vdactrk_run/{tip,tmp,gate_*}`.
