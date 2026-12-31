# B6 HANDOFF (2026-11-29)

State: builder + G-IN PASS done. A detached CHAIN (`run_forward_gfwd.cmd` -> `run_forward.sh chain`) was launched: it waits for commit-free >= 6 GB, runs G-FWD (20 navtest tokens, GPU lock), and ONLY IF G-FWD verdict PASS runs the HC40 forward (40 logs, resumable, per-log DONE) and assembles `F:/vdactrk_hc40_c1/hc40_dump.npz`.
Log: `F:/vdactrk_hc40_c1/logs/forward_chain.log`. At launch free commit was ~1.8 GB (other sessions), so it is waiting in `commit gate`.

Check (cheap, no model turns needed):
- `F:/vdactrk_hc40_c1/gfwd/g_fwd.json` (verdict) and `gfwd/DONE_gfwd`
- `F:/vdactrk_hc40_c1/DONE_chain` (`rc=`), `DONE_forward` (`rc= rows=a/3482 logs=n/40`), `done/DONE_<log>` per log
- If G-FWD is not PASS: `DONE_chain` says "HC40 forward NOT started"; diagnose with `gfwd/g_fwd.json` (DB-route reference `F:/safehead_cache/navtest/<log>.npz`, same code path as the banked seam, shows whether the diff is GPU nondeterminism or wiring).
- Relaunch after a kill: same .cmd (resumable; finished logs skipped). Kill only own PIDs (command lines containing b6_forward.py / run_forward.sh).

Next step once `hc40_dump.npz` exists (navsim venv, detached per B2B_REPORT.md):
```
PYTHONPATH=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896 \
C:/Users/Admin/navsim-crun/venv/Scripts/python.exe E:/Projects/TanitAD-artifacts/vdactrk/build/b2b/hc40_mc_run.py \
  --hc40-dump F:/vdactrk_hc40_c1/hc40_dump.npz --work F:/vdactrk_trk_hc40 --dry      # then without --dry, --workers 2
```
(`--meta-dir` default F:/vdactrk_trk_hc40/navsim_logs/trainval already holds the 40 pickles.)
Own temp to delete when done: `F:/vdactrk_hc40_c1/slim/` (re-creatable from the pickles), probe*.py in build/b6.
