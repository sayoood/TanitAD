# A1X-C fire 1 refused: the R2 tool crashed on a 0-dim tensor (2026-12-05, MM 4a3d05)

* The chain at bde8fb19 PASSED the gate (token `gate_bde8fb192c0c_nt-a1x-cont-s0/PASS_bde8fb192c0c.json`). At 06:59Z, fire refused: `a1x_fire1_refused.out`.
* R1 staging PASSED: A1's `ckpt.pt` md5 ab27768c… was staged and verified. R2 (`a1x_r2_check.py`) then CRASHED before writing its JSON: `a1x_r2_fire1_crash.log`, "self.dim() cannot be 0 to view Float as Byte".
* **Root cause:** the bitwise comparison did `t.contiguous().view(torch.uint8)`. A 0-dim tensor cannot be byte-viewed, and A1's real EMA shadow carries 0-dim float parameters.
  - The tool's tests used a fixture with none, so the tool had never run on the real checkpoint.
  - This is the "built, tested, unreachable from its real input" class.
* **Fix:** `reshape(-1)` before the byte view, on both sides.
  - Two new tests: a 0-dim shadow tensor must be COMPARED and pass; a 1e-7 change to it alone must FAIL. The fixture asserts it carries a 0-dim tensor, else the test is vacuous.
* **Checks (MEASURED, Thor CPU):**
  - The fixed tool passes 12/12 tests.
  - The old tool against the new tests: exactly the two new tests go RED.
  - The fixed tool on the REAL staged checkpoint against A1's `model_ema.pt`: **R2_PASS**, 1,035 tensors bit-equal, 0 differ, 0 unmapped, num_updates 12,478, decay 0.9998 (`r2_real_bde8.json`).
* R3's tool, smoke-run on A1's own run dir, parses and answers WAIT ("no logged row with step > 12478 yet"). It does not crash.
* The tools sit outside the launch tree and are not bound by the gate token. The fixed blob replaces the one in Thor's `a1x_tools_bde8fb192c0c/`, verified by `git hash-object`. Fire re-runs at bde8fb19 with the same PASS token.
