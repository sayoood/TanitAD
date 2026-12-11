# HANDOFF_GAPS (2026-11-29)

Done: `--vagt-label-derange` (trainer, G-DVB, G-LIVE dataset proof, tests), profiles `refe_vagt_f8_s1` / `refe_vagt_f8_shuf`. `derange` section alone: 8 passed / 0 failed.
Running: the full sweep `build/run_gate_sweep.cmd` (now 11 sections incl. `derange`, `arms`), logs `vagt/logs/gate_<section>.log`, state `vagt/logs/GATE_SWEEP_STATE.txt`, done marker `GATE_SWEEP_DONE`.
Next: when the marker exists, sum the `SUMMARY:` lines, add the dated section to `vagt/BUILD_REPORT.md`, delete `vagt/tmp/gfx_*` and `vagt/tmp/*.before_derange.py` once verified, hand back.
