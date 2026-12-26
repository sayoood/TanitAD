# Level 3 mint 1 (refe_level3_s0red, commit 4645be34): G-CKPT FAIL from a wall-clock field. The trainer is deterministic.

MM, 2026-12-04. The pod mint ran 02:33:49Z to 09:13:43Z on the pod CPU (OMP_NUM_THREADS=6, cgroup quota 7.65 cores, load ~18).

| check | verdict |
|---|---|
| G-HYG, G-DVB, G-LIVE, G-EVAL, G-SUITE | PASS |
| G-CLOCK | NA (label cache fixed and sha-sealed) |
| G-CKPT | **FAIL**: "determinism: two runs of the same argv differ" |

## What differed (MEASURED, files in `m1f/`)
- `A1/metrics.jsonl` against `A2/metrics.jsonl`: 4 lines each. On every line exactly ONE field differs, `step_s` (wall clock per step): 2003.039 / 1971.967, 2079.433 / 1971.707, 1981.38 / 2000.161, 1957.304 / 1897.816. Every loss, gradient and count is equal.
- Model states: the gate's own `_state_sha` (scorer + LoRA + scene_proj, sorted keys) over all 12 models is **equal for 12 of 12 at step 2 and 12 of 12 at step 4**. The "prefix" clause, step 2 of the 4-step run against the 2-step run B, also passed.
- So the trainer is bit-deterministic on CPU. The gate compared `metrics.jsonl` byte for byte, and that file carries `step_s`.

## Why the tests and the dry rehearsal never saw it
The tiny test model steps in under 1 ms, so `round(step_s, 3)` reads 0.0 in both runs and the bytes match. Only a real-size CPU step (~2,000 s) exposes it. This is the "built, tested, and unreachable" class in a new form: a fixture too fast to exercise the field.

## Fix
`l3_gate.py`: `VOLATILE_METRIC_KEYS = ("step_s", "cuda_max_gb")`. These are resource measurements, not training content. `metrics_content()` drops only those top-level keys, and G-CKPT compares the parsed rows. The state-sha comparison is unchanged.

Tests in `test_l3_gate.py`:
- The key set is pinned.
- A changed loss, gradient, nested key or step, or an extra row, still reads as a difference.
- `check_ckpt` uses the content compare and no `read_bytes()`.

Mutations: widening the key set, or restoring the byte compare, must turn the file RED.

No bar moves. The criterion stays "two runs of the same argv give bit-identical model states and identical logged training content".
