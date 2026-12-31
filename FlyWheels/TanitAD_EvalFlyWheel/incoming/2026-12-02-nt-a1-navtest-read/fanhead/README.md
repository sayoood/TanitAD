# fanhead -- E-NS-HEAD (A1 fan headroom on NAVSIM), kit

Prereg: `PREREG_A1_FAN_HEADROOM.md` (sha256 713edb4c..., sealed before any fan) + `AMENDMENT-1` (checkpoint md5 identifier corrected,
R-A1-MD5-1). Scoping: `NAVSIM_PORT_NOTE_2026-12-03.md`.

| file | role |
|---|---|
| `code/fan_dump.py` | wraps the unedited `run_bridge8` (`--fan-dump on/off`, mandatory); a read-only tap on the model returned by `refcv8_bridge.load_refcv8` records `anchor_traj [149,8,2]`, `sel_idx`, `sel_score`... per token; refuses an unreachable tap, a broken (token, seed) pairing, or a dumped pick that differs from the emitted plan |
| `code/fan_headroom.py` | `score`: MetricCache -> `parts` -> `knots_to_navsim` -> REFe `score_plans` (unchanged) per candidate, resumable, <= 6 workers; `read`: H, CI, controls K1/K1-MUT/K2/K3/K4/K5, outcome, beside, oracle seam |
| `code/mk_seamfan.py` | pre-smoke helper: a stand-in fan of A1's own emitted plan (never a headroom number) |
| `pod/pod_fanhead.sh` | runner: refusals (prereg sha, ckpt md5, `$NTD/GO_FANHEAD.txt`), SMOKE (dump on/off identity + mutation, 5-token K2-lite), FULL rolls s0/s1, scoring, read, families |
| `pod/roll_fan.sh` | `x2x3_roll_sample.sh` with the bridge called through `fan_dump.py` |
| `pod/pod_fanhead_presmoke.sh` | CPU-only scoring-path pre-smoke (`presmoke/`: 8 tokens, K2-lite max abs diff 2.4e-08 vs the harness, 1.08 cpu-s/token) |
| `tests/` | 54 CPU tests (+ pod-only / in-repo skips); `_ref/` = verbatim taniteval copies, blob-pinned by `test_ref_pins.py` |

On the pod the kit is FLAT in `/workspace/r8ns/x2x3kit/fanhead/` (code/ and pod/ files side by side) plus a git-exported subset of
REFe's `refe/` (`navsim_pdm_targets.py`, `navsim_dac.py`, `navsim_pdm/`) and the prereg; scoring runs in the harness scorer venv
(`/home/nvidia/venvs/navsim-cpu/bin/python`, PYTHONPATH = NAVSIM v1.1 tree + stubs).
