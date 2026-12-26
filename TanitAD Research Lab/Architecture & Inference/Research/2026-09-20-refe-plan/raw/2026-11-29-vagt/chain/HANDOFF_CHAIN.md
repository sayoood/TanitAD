# HANDOFF: VAGT-TRK GPU chain (build agent, 2026-11-29). NOT launched.

## What it does (`chain/run_vagt_chain.sh`, one detached script, resumable by markers in `F:/vagt_run/markers`; log `F:/vagt_run/CHAIN.log`)
1. **START GATE.** Waits for `F:/vagt_run/inputs/TIP_COMMIT` (MM writes it after landing the launch_gate patch). Line 1 = the 40-hex commit. Optional line `VAGT_DIR=<repo-relative dir>` = where the VAGT build files were landed (default: `<refe-plan>/refe`, next to `launch_gate.py`; the diff imports `vagt_gate` top-level there). Exports the commit from the mirror (`git -c core.autocrlf=false archive`: `refe splits code eval`, VAGT_DIR, `stack/tanitad`) to `F:/vagt_run/tip` (about 1.3 GB), then:
   (a) card sha256 = `3379186499a1...1145` (file and `.sha256`); (b) exported `launch_gate.py` imports and has `refe_vagt_f8`, `_f8_s1`, `_f8_shuf` with `runner vagt`, `mintable True` (`check_b.py`); (c) VAGT build files identical to `vagt/build` (`check_c.py`; required: vagt_gate, vagt_train, agent_head, vagt_labels, vagt_paths, tests/test_agent_head; CRLF-only differences warn). Any failure => `CHAIN.FAILED` with every reason. Then stages HC40.txt / POOL50_logs.txt into `inputs/` (sha256-checked), `ship-manifest` (must print ZZSHIP_OK), and `argv_tool.py check` (argv vs exported `vagt_gate.refusals` + the card's numbers). Marker `START_GATE.DONE`.
2. **MINT** s0, s1, shuf: `launch_gate.py refusals` + `run` on the card argv (`chain/argv/<arm>.json`), memgate (commit free >= 6000 MB, 3 x 20 s), **GPU lock held** for G-LIVE (the real ViT-L trunk). `MINT_CPU=1` in the launch env: CPU, no lock. Markers `MINT_<arm>.DONE/.FAILED`, `MINT.DONE`. Tokens in `F:/vagt_run/gate_<arm>/PASS_*.json`; never hand-written.
3. **Wait** for VDAC-TRK to be done with the GPU: `F:/vdactrk_run/markers/CHAIN.DONE` or `CHAIN.FAILED` (read only), and `FRAMES_VERIFY.DONE` there. `inputs/SKIP_VDAC_WAIT` (an empty file you create) skips both. **Deviation from the brief:** it names `TRAIN_shuf.DONE`; VDAC-TRK trains s0, shuf, s1 then dumps on the GPU, so `TRAIN_shuf.DONE` is not its last GPU use. Change `vdac_free()` if you disagree.
4. **Train** s0, s1, shuf: memgate, GPU lock (same `devbox_gpu.lock` / `devbox_gpu.chain_active` protocol as VDAC-TRK, so ENS keeps priority), `vagt_train.py` with `TANITAD_VAGT_GATE_TOKEN`, rc 0 and `done.json` `trunk_unchanged: true`; a non-empty `train_<arm>/` without DONE refuses. Then `vagt_zerograd.py` (every head param has Adam state, finite, exp_avg and exp_avg_sq non-zero incl. `fut.*`; optimiser numel = 2,396,965 = the head only). Markers `TRAIN_<arm>`, `ZG_<arm>`. Finally `CHAIN.DONE`. No dumps, no read.

## Launch (MM)
```
# 1. write inputs/TIP_COMMIT (after the patch lands and the VDAC-TRK arms have launched):
printf '%s\nVAGT_DIR=TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/refe\n' <sha> > /f/vagt_run/inputs/TIP_COMMIT     # mkdir -p /f/vagt_run/inputs /f/vagt_run/logs first
# 2. detach (WMI, CreateFlags 0x08000200):
$env:CMDFILE='E:\Projects\TanitAD-artifacts\vagt\chain\run_vagt_chain.cmd'; <chain/wmi_launch.ps1.txt>
```
Check: `tail F:/vagt_run/CHAIN.log`; `ls F:/vagt_run/markers`; a `*.FAILED` / `CHAIN.FAILED` holds the reason. Only one copy runs: `F:/vagt_run/chain.running` (pid) guards it; after a crash verify no `run_vagt_chain.sh` in `Get-CimInstance Win32_Process`, delete that file and `CHAIN.FAILED`, re-run the same cmd. Finished steps are skipped by marker. A failed training leaves a non-empty `train_<arm>/`: move it aside (own scratch); the token still binds the same argv, so no re-mint. Before the real launch, set the same fixture to `DRY=1 bash run_vagt_chain.sh` (writes only under `chain/dry/run`; `DRY_STUB=b,c,argv` stubs checks).

## Facts / UNVERIFIED
- `argv/*.json`: the three profiles' argv (70 tokens each), checked by `argv_tool.py check` against the local `vagt_gate` (OK, 3/3; a mutated argv FAILS) and `FINAL_DIFF_NOTES`/card section 13 numbers. `--vagt-calib` is named (C1 meta `per_sample_calib` UNVERIFIED), labels = `agentlab/label_store`.
- `vagt_zerograd.py --selftest` PASS (healthy; fut state removed; fut grad exactly 0; extra param). UNVERIFIED on a real `vagt_head.pt` (none exists; format read from `vagt_train.py:450-456`).
- The real G-LIVE on GPU and the trainer path from `VAGT_DIR` with `TANITAD_REFE_PKG=$PKG/refe`, `TANITAD_STACK=$TIP/stack` are UNVERIFIED (no landed tree yet).
- Scratch of this chain, delete when verified: `F:/vagt_run/{tip,tmp,gate_*}`.
